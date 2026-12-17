//! Functions in the graph: a sub-DAG over formal parameters, applied through
//! [`Node::Call`](crate::node::Node::Call) nodes.
//!
//! A compact model instantiated a thousand times is one function and a
//! thousand calls. The function's outputs are its terminal currents, internal
//! residual rows, noise densities, operating-point variables -- whatever the
//! frontend lowers once over the formal leaves; a call binds those leaves to
//! one instance's expressions. Everything the engine does with a call is a
//! property of this one construct:
//!
//! - **differentiation** is the chain rule over *derivative outputs*
//!   (`d out_j / d param_i`), which the context differentiates from the body
//!   on first demand and memoises, so the Jacobian of a circuit references
//!   derivative calls into the same function -- no marker names, no parsing;
//! - **inlining** substitutes the arguments into the output expression, which
//!   is how a single-instance module keeps a fully symbolic fragment and how
//!   the differential reference (every instance as its own graph) is produced;
//! - **evaluation** runs the body once per distinct argument list and reads
//!   the outputs, in a compiled tape through its body (its native forms and
//!   lane batching); a batch of calls into one function is what the SIMD
//!   lanes evaluate.
//!
//! An *extern* function has no symbolic body: its outputs, including the
//! derivative outputs it can supply, are slots of a numeric
//! [`crate::extern_fn::ExternBundle`] (a compiled OSDI model).
//! A derivative an extern cannot supply is the zero output.
//!
//! A *root* function has no symbolic body either: its outputs are the root
//! of another function's residuals, which a Newton iteration over that
//! function computes (see [`Graph::root`](crate::graph::Graph::root)), and
//! its derivative is stated at each call by the implicit function theorem
//! (see [`crate::autodiff`]).

use std::sync::Arc;

use rustc_hash::FxHashMap as HashMap;

use crate::extern_fn::ExternBundle;
use crate::node::{ExprId, SymbolId};
use crate::role::{OutputRole, ParamRole};

/// Index of a function in a [`Graph`](crate::graph::Graph).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct FuncId(pub u32);

/// An interned `(function, output index)` pair -- what a `Call` node names.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct OutputId(pub u32);

/// One output of a function.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Output {
    /// A symbolic expression over the function's parameters.
    Expr(ExprId),
    /// Output slot `k` of an extern body.
    Slot(u32),
    /// Identically zero (a derivative the body does not carry).
    Zero,
}

/// What computes the outputs of a function.
#[derive(Clone)]
pub enum Body {
    /// Its expression outputs.
    Exprs,
    /// The slots of a numeric bundle (an extern function).
    Extern(Arc<dyn ExternBundle>),
    /// The root of another function's residuals.
    Root(Root),
}

/// The root of the residuals of `f` as a function of its other parameters
/// (see [`Graph::root`](crate::graph::Graph::root)).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Root {
    /// The function whose residuals vanish at the root.
    pub f: FuncId,
    /// The most Newton steps a call takes.
    pub iterations: u32,
    /// The positions of the parameters of `f` with the role `Free`, the
    /// unknowns, in parameter order.
    pub unknowns: Box<[u32]>,
    /// The outputs of `f` with the role `Residual`, in output order.
    pub residuals: Box<[u32]>,
    /// What one Newton step evaluates, over the first parameters of the
    /// root function (those of `f`): the residuals, then their derivatives
    /// with respect to the unknowns, row-major.
    pub program: Box<[ExprId]>,
}

/// A function of a [`Graph`](crate::graph::Graph), read through its
/// accessors and changed only through the graph, so the derivative index
/// always says what the output roles say.
pub struct Function {
    name: String,
    params: Vec<SymbolId>,
    param_roles: Vec<ParamRole>,
    outputs: Vec<Output>,
    output_roles: Vec<OutputRole>,
    body: Body,
    deriv_index: HashMap<(u32, u32), u32>,
    pub(crate) deps: std::sync::Mutex<Option<Arc<crate::graph::Deps>>>,
    support: std::sync::Mutex<Vec<Option<Arc<[u32]>>>>,
    reads: std::sync::Mutex<HashMap<ReadsKey, Arc<[Arc<[u32]>]>>>,
    pub(crate) globals: std::sync::OnceLock<Globals>,
    composite: std::sync::OnceLock<bool>,
}

pub(crate) type ReadsKey = (crate::graph::Through, Box<[u32]>);

#[doc(hidden)]
pub struct Globals {
    pub exprs: Arc<[ExprId]>,
    pub symbols: Arc<[SymbolId]>,
}

impl Function {
    pub(crate) fn new(
        name: &str,
        params: Vec<SymbolId>,
        param_roles: Vec<ParamRole>,
        body: Body,
    ) -> Function {
        Function {
            name: name.to_string(),
            param_roles,
            params,
            outputs: Vec::new(),
            output_roles: Vec::new(),
            body,
            deriv_index: HashMap::default(),
            deps: Default::default(),
            support: Default::default(),
            reads: Default::default(),
            globals: Default::default(),
            composite: Default::default(),
        }
    }

    pub(crate) fn push_output(&mut self, output: Output, role: OutputRole) -> u32 {
        let may_read_new_globals = !matches!(role, OutputRole::Derivative { .. });
        if may_read_new_globals {
            self.globals = Default::default();
            self.composite = Default::default();
            self.deps = Default::default();
        }
        let k = self.outputs.len() as u32;
        if let OutputRole::Derivative { of, wrt } = role {
            self.deriv_index.insert((of, wrt), k);
        }
        self.outputs.push(output);
        self.output_roles.push(role);
        k
    }

    pub(crate) fn derivative(&self, out: u32, param: u32) -> Option<u32> {
        self.deriv_index.get(&(out, param)).copied()
    }

    #[doc(hidden)]
    pub fn globals_in<K: crate::field::Field>(&self, ctx: &crate::graph::Graph<K>) -> &Globals {
        if let Some(g) = self.globals.get() {
            return g;
        }
        let exprs = self.exprs();
        let params: rustc_hash::FxHashSet<SymbolId> = self.params.iter().copied().collect();
        let mut globals: Vec<(ExprId, SymbolId)> = ctx
            .cone(&exprs, true)
            .nodes
            .iter()
            .filter_map(|&e| match *ctx.node(e) {
                crate::node::Node::Symbol(s) if !params.contains(&s) => Some((e, s)),
                _ => None,
            })
            .collect();
        globals.sort_unstable();
        self.globals.get_or_init(|| Globals {
            exprs: globals.iter().map(|&(e, _)| e).collect(),
            symbols: globals.iter().map(|&(_, s)| s).collect(),
        })
    }

    #[doc(hidden)]
    pub fn composite_in<K: crate::field::Field>(&self, ctx: &crate::graph::Graph<K>) -> bool {
        *self.composite.get_or_init(|| {
            let exprs: Vec<ExprId> = self
                .outputs
                .iter()
                .zip(&self.output_roles)
                .filter_map(|(o, r)| match (*o, r) {
                    (_, OutputRole::Derivative { .. }) => None,
                    (Output::Expr(e), _) => Some(e),
                    _ => None,
                })
                .collect();
            !ctx.free_calls_in(&exprs).is_empty()
        })
    }

    pub(crate) fn cached_reads(&self, key: &ReadsKey) -> Option<Arc<[Arc<[u32]>]>> {
        self.reads.lock().unwrap().get(key).cloned()
    }

    pub(crate) fn cached_support(&self, out: u32) -> Option<Arc<[u32]>> {
        self.support
            .lock()
            .unwrap()
            .get(out as usize)
            .cloned()
            .flatten()
    }

    pub(crate) fn cache_support(&self, out: u32, support: Arc<[u32]>) {
        let mut cache = self.support.lock().unwrap();
        if cache.len() <= out as usize {
            cache.resize(out as usize + 1, None);
        }
        cache[out as usize] = Some(support);
    }

    pub(crate) fn cache_reads(&self, key: ReadsKey, reads: Arc<[Arc<[u32]>]>) {
        self.reads.lock().unwrap().insert(key, reads);
    }

    pub(crate) fn exprs(&self) -> Vec<ExprId> {
        (self.outputs.iter())
            .filter_map(|o| match *o {
                Output::Expr(e) => Some(e),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn outputs_over(&self, exprs: Vec<ExprId>) -> Vec<Output> {
        let mut outputs = self.outputs.clone();
        let is_expr = |o: &Output| matches!(o, Output::Expr(_));
        assert_eq!(outputs.iter().filter(|o| is_expr(o)).count(), exprs.len());
        let slots = outputs.iter_mut().filter(|o| is_expr(o));
        for (o, e) in slots.zip(exprs) {
            *o = Output::Expr(e);
        }
        outputs
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    /// Formal leaves in argument order.
    pub fn params(&self) -> &[SymbolId] {
        &self.params
    }
    /// One role per parameter.
    pub fn param_roles(&self) -> &[ParamRole] {
        &self.param_roles
    }
    pub fn outputs(&self) -> &[Output] {
        &self.outputs
    }
    /// One role per output (derivative outputs are tagged `Derivative`).
    pub fn output_roles(&self) -> &[OutputRole] {
        &self.output_roles
    }
    #[doc(hidden)]
    pub fn extern_body(&self) -> Option<&Arc<dyn ExternBundle>> {
        match &self.body {
            Body::Extern(b) => Some(b),
            _ => None,
        }
    }
    /// What `f` is the root of, for a root function.
    pub fn root(&self) -> Option<&Root> {
        match &self.body {
            Body::Root(r) => Some(r),
            _ => None,
        }
    }
    pub(crate) fn body(&self) -> &Body {
        &self.body
    }

    /// The expression outputs carrying `role`, and their roles, in output
    /// order.
    pub fn exprs_with_role(&self, role: impl Fn(&OutputRole) -> bool) -> Vec<(ExprId, OutputRole)> {
        (self.outputs.iter().zip(&self.output_roles))
            .filter(|(_, r)| role(r))
            .filter_map(|(o, r)| match *o {
                Output::Expr(e) => Some((e, *r)),
                _ => None,
            })
            .collect()
    }

    /// Whether a numeric body computes the outputs, so that there is no
    /// expression to inline or to specialize.
    pub fn is_numeric(&self) -> bool {
        !matches!(self.body, Body::Exprs)
    }
}
