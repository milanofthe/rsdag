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
//! A derivative an extern cannot supply is the zero output. An output of an
//! extern function may also be an expression over its parameters, such as a
//! call of another extern function that computes the derivatives, so that a
//! program that reads only the values does not run that function: a call of
//! such an output is the expression with the arguments in place.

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
    /// A symbolic expression over the function's parameters. A call of
    /// one in an extern function is the expression itself, over the call's
    /// arguments.
    Expr(ExprId),
    /// Output slot `k` of an extern body.
    Slot(u32),
    /// Identically zero (a derivative the body does not carry).
    Zero,
}

/// A function of a [`Graph`](crate::graph::Graph), read through its
/// accessors and changed only through the graph, so the derivative index
/// always says what the output roles say.
pub struct Function {
    name: String,
    name_hash: u64,
    params: Vec<SymbolId>,
    param_roles: Vec<ParamRole>,
    outputs: Vec<Output>,
    output_roles: Vec<OutputRole>,
    extern_body: Option<Arc<dyn ExternBundle>>,
    deriv_index: HashMap<(u32, u32), u32>,
    param_index: std::sync::OnceLock<HashMap<SymbolId, u32>>,
    pub(crate) deps: std::sync::Mutex<Option<Arc<crate::graph::Deps>>>,
    support: std::sync::Mutex<Vec<Option<Arc<[u32]>>>>,
    reads: std::sync::Mutex<[HashMap<Box<[u32]>, Arc<[Arc<[u32]>]>>; 2]>,
    pub(crate) globals: std::sync::OnceLock<Globals>,
    composite: std::sync::OnceLock<bool>,
}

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
        extern_body: Option<Arc<dyn ExternBundle>>,
    ) -> Function {
        Function {
            name: name.to_string(),
            name_hash: crate::node::shape::of_hash(name),
            param_roles,
            params,
            outputs: Vec::new(),
            output_roles: Vec::new(),
            extern_body,
            deriv_index: HashMap::default(),
            param_index: Default::default(),
            deps: Default::default(),
            support: Default::default(),
            reads: Default::default(),
            globals: Default::default(),
            composite: Default::default(),
        }
    }

    #[inline]
    pub(crate) fn name_hash(&self) -> u64 {
        self.name_hash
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

    pub(crate) fn param_index(&self, sym: SymbolId) -> Option<u32> {
        if self.params.len() < crate::constants::PARAM_INDEX_MIN_LEN {
            return self.params.iter().position(|&p| p == sym).map(|i| i as u32);
        }
        let map = self.param_index.get_or_init(|| {
            self.params
                .iter()
                .enumerate()
                .map(|(i, &p)| (p, i as u32))
                .collect()
        });
        map.get(&sym).copied()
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
            ctx.has_call_in(&exprs)
        })
    }

    pub(crate) fn cached_reads(
        &self,
        through: crate::graph::Through,
        moving: &[u32],
    ) -> Option<Arc<[Arc<[u32]>]>> {
        self.reads.lock().unwrap()[through as usize]
            .get(moving)
            .cloned()
    }

    pub(crate) fn cached_support(&self, out: u32) -> Option<Arc<[u32]>> {
        self.support
            .lock()
            .unwrap()
            .get(out as usize)
            .cloned()
            .flatten()
    }

    pub(crate) fn cache_all_support(&self, supports: &[Arc<[u32]>]) {
        let mut cache = self.support.lock().unwrap();
        if cache.len() < supports.len() {
            cache.resize(supports.len(), None);
        }
        for (slot, s) in cache.iter_mut().zip(supports) {
            *slot = Some(s.clone());
        }
    }

    pub(crate) fn cache_reads(
        &self,
        through: crate::graph::Through,
        moving: &[u32],
        reads: Arc<[Arc<[u32]>]>,
    ) {
        self.reads.lock().unwrap()[through as usize].insert(Box::<[u32]>::from(moving), reads);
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
        self.extern_body.as_ref()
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

    pub(crate) fn is_extern(&self) -> bool {
        self.extern_body.is_some()
    }
}
