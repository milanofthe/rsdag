//! The interchange format: a module as data.
//!
//! A [`Graph`] carries the mathematics of a set of functions plus the caches
//! that make building them fast (the hash-cons tables, the traversal memo)
//! and, for a function a solver has compiled, a binding to native code. Only
//! the first of those three is the module; the caches rebuild on load and a
//! compiled body is re-bound by the consumer.
//!
//! [`Module`] is that first part, and it is what a consumer serializes to
//! cache an analysis, to hand a model to code generation, or to export it.
//! Round-tripping a module reproduces every value bit for bit, which is the
//! property the tests pin.
//!
//! ```
//! # use rsdag_graph::{Graph, F64};
//! let mut g: Graph<F64> = Graph::new();
//! let x = g.sym("x");
//! let e = g.sin(x);
//! let f = rsdag_graph::Scope::new(&mut g, "f").close([(e, rsdag_graph::OutputRole::Plain)]);
//! let module = g.to_module();          // plain data, `serde`-serializable
//! let (mut back, map) = Graph::from_module(&module).unwrap();
//! assert_eq!(map.funcs[f.0 as usize], f);
//! # let _ = &mut back;
//! ```

use crate::field::Field;
use std::sync::Arc;

use crate::extern_fn::ExternBundle;
use crate::func::{FuncId, Output, OutputId};
use crate::graph::Graph;
use crate::node::{ArgList, ExprId, Node, SymbolId};
use crate::role::{OutputRole, ParamRole};

/// A function as data: no body binding, no derivative memo.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunctionData {
    pub name: String,
    pub params: Vec<SymbolId>,
    pub param_roles: Vec<ParamRole>,
    pub outputs: Vec<Output>,
    pub output_roles: Vec<OutputRole>,
    /// An extern function names the body it expects; the loader is handed
    /// the bodies by name (see [`Graph::load_module_with`]).
    pub extern_body: Option<String>,
    /// A root function names the function whose residuals it solves and
    /// its number of steps (see [`Graph::root`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub root: Option<(FuncId, u32)>,
}

/// A scatter as data (see [`Graph::scatter`]).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScatterData {
    /// Its entries are the nodes from this one on.
    pub first: ExprId,
    pub parts: Vec<ScatterPart>,
    /// Entry `t` has the terms `starts[t]..starts[t + 1]`.
    pub starts: Vec<u32>,
    /// A term is a part, one of its sites and an output of its function.
    pub terms: Vec<(u32, u32, u32)>,
}

/// The instances of one function a scatter reads.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScatterPart {
    pub func: FuncId,
    /// The context the instances run in, as in
    /// [`Module::call_contexts`].
    pub context: Option<(Vec<u32>, ArgList)>,
    /// The argument list of each instance.
    pub sites: Vec<ArgList>,
}

/// A module as data: the nodes, the constants, the operand pool, the symbol
/// names and the functions. Everything else in a [`Graph`] is a cache.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(bound(serialize = "K: serde::Serialize")))]
#[cfg_attr(
    feature = "serde",
    serde(bound(deserialize = "K: serde::de::DeserializeOwned"))
)]
pub struct Module<K> {
    /// Format version, so a stored module can be rejected rather than
    /// misread when the node vocabulary changes.
    pub version: u32,
    pub nodes: Vec<Node>,
    pub consts: Vec<K>,
    pub arg_pool: Vec<ExprId>,
    pub symbols: Vec<String>,
    pub funcs: Vec<FunctionData>,
    /// The `(function, output)` pairs the `Call` nodes name, in id order.
    pub call_outputs: Vec<(FuncId, u32)>,
    /// Per entry of `call_outputs`, the context its calls run in (see
    /// [`Graph::bind`]): the bound parameters and the list of their
    /// expressions; `None` for none.
    pub call_contexts: Vec<Option<(Vec<u32>, ArgList)>>,
    /// The scatters the `Scatter` nodes name, in id order.
    #[cfg_attr(feature = "serde", serde(default))]
    pub scatters: Vec<ScatterData>,
}

pub use crate::constants::MODULE_VERSION;

/// Why a module cannot be loaded. A module is data from outside (a file, a
/// cache, another process), so the loader checks it whole before it builds
/// anything, and reports rather than panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModuleError {
    /// Written by a build with another [`MODULE_VERSION`].
    Version { found: u32, expected: u32 },
    /// Node `node` names something that is not there, or names a node that
    /// does not precede it.
    Dangling { node: usize, what: &'static str },
    /// Node `node` has an operand list of a length its kind cannot have.
    Shape { node: usize, what: &'static str },
    /// Function `func` names a symbol, node or role slot that is not there.
    Function { func: usize, what: &'static str },
    /// No body was supplied for the extern function of this name.
    MissingExtern(String),
    /// Function `func` is the root of a function that has none.
    Root {
        func: usize,
        why: crate::graph::RootError,
    },
}

impl std::fmt::Display for ModuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModuleError::Version { found, expected } => write!(
                f,
                "module format version {found} cannot be read by this build (expects {expected})"
            ),
            ModuleError::Dangling { node, what } => write!(f, "node {node}: dangling {what}"),
            ModuleError::Shape { node, what } => write!(f, "node {node}: {what}"),
            ModuleError::Function { func, what } => write!(f, "function {func}: {what}"),
            ModuleError::MissingExtern(name) => {
                write!(f, "no body supplied for the extern function '{name}'")
            }
            ModuleError::Root { func, why } => write!(f, "function {func}: {why}"),
        }
    }
}

impl std::error::Error for ModuleError {}

impl<K> Module<K> {
    /// The module with its constants in another field: the graph in exact
    /// rationals, the doubles every execution type starts from.
    pub fn map_consts<L>(self, f: impl FnMut(&K) -> L) -> Module<L> {
        Module {
            version: self.version,
            nodes: self.nodes,
            consts: self.consts.iter().map(f).collect(),
            arg_pool: self.arg_pool,
            symbols: self.symbols,
            funcs: self.funcs,
            call_outputs: self.call_outputs,
            call_contexts: self.call_contexts,
            scatters: self.scatters,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ModuleError> {
        if self.version != MODULE_VERSION {
            return Err(ModuleError::Version {
                found: self.version,
                expected: MODULE_VERSION,
            });
        }
        let n_nodes = self.nodes.len();
        let mut sym_node = vec![usize::MAX; self.symbols.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            if let Node::Symbol(s) = *node {
                if let Some(slot) = sym_node.get_mut(s.0 as usize) {
                    *slot = (*slot).min(i);
                }
            }
        }
        let mut definable_from_node = Vec::with_capacity(self.funcs.len());
        let mut at = 0;
        for (fi, f) in self.funcs.iter().enumerate() {
            let bad = |what| Err(ModuleError::Function { func: fi, what });
            if f.params.iter().any(|s| s.0 as usize >= self.symbols.len()) {
                return bad("parameter symbol out of range");
            }
            let dangling = f.outputs.iter().any(|o| match *o {
                Output::Expr(e) => e.0 as usize >= n_nodes,
                _ => false,
            });
            if dangling {
                return bad("output node out of range");
            }
            if f.param_roles.len() > f.params.len() || f.output_roles.len() > f.outputs.len() {
                return bad("more roles than slots");
            }
            if f.root.is_some_and(|(of, _)| of.0 as usize >= fi) {
                return bad("root of a function that does not precede it");
            }
            for s in &f.params {
                match sym_node[s.0 as usize] {
                    usize::MAX => return bad("parameter symbol without a node"),
                    i => at = at.max(i + 1),
                }
            }
            definable_from_node.push(at);
        }
        if self.call_contexts.len() != self.call_outputs.len() {
            return Err(ModuleError::Function {
                func: 0,
                what: "the call contexts do not match the call outputs",
            });
        }
        for (&(f, k), c) in self.call_outputs.iter().zip(&self.call_contexts) {
            match self.funcs.get(f.0 as usize) {
                Some(data) if (k as usize) < data.outputs.len() => {
                    let fits = c.as_ref().is_none_or(|(at, l)| {
                        at.len() == l.len as usize
                            && at.windows(2).all(|w| w[0] < w[1])
                            && at.iter().all(|&p| (p as usize) < data.params.len())
                            && (l.start + l.len) as usize <= self.arg_pool.len()
                    });
                    if !fits {
                        return Err(ModuleError::Function {
                            func: f.0 as usize,
                            what: "a call context binds parameters that are not there",
                        });
                    }
                }
                _ => {
                    return Err(ModuleError::Function {
                        func: f.0 as usize,
                        what: "a call names an output that is not there",
                    })
                }
            }
        }
        for (i, node) in self.nodes.iter().enumerate() {
            let dangling = |what| Err(ModuleError::Dangling { node: i, what });
            let shape = |what| Err(ModuleError::Shape { node: i, what });
            let before = |e: &ExprId| (e.0 as usize) < i;
            let list = |l: &crate::node::ArgList| {
                let (a, n) = (l.start as usize, l.len as usize);
                self.arg_pool.get(a..a + n)
            };
            match *node {
                Node::Const(c) if c.0 as usize >= self.consts.len() => return dangling("constant"),
                Node::Symbol(s) if s.0 as usize >= self.symbols.len() => return dangling("symbol"),
                Node::Const(_) | Node::Symbol(_) => {}
                Node::Add(a, b) | Node::Mul(a, b) | Node::Cmp(_, a, b) | Node::Binary(_, a, b) => {
                    if !before(&a) || !before(&b) {
                        return dangling("operand");
                    }
                }
                Node::Neg(a) | Node::Pow(a, _) | Node::Unary(_, a) => {
                    if !before(&a) {
                        return dangling("operand");
                    }
                }
                Node::Select(c, t, e) => {
                    if !before(&c) || !before(&t) || !before(&e) {
                        return dangling("operand");
                    }
                }
                Node::Scatter(s, t) => {
                    let Some(data) = self.scatters.get(s.0 as usize) else {
                        return dangling("scatter");
                    };
                    let n = data.starts.len().saturating_sub(1);
                    if t as usize >= n || data.first.0 as usize + t as usize != i {
                        return shape("scatter entry out of its scatter's nodes");
                    }
                    if t != 0 {
                        continue;
                    }
                    let ascending = data.starts.windows(2).all(|w| w[0] <= w[1]);
                    if !ascending || data.starts[n] as usize != data.terms.len() {
                        return shape("scatter entries that are no ranges of its terms");
                    }
                    for p in &data.parts {
                        let Some(f) = self.funcs.get(p.func.0 as usize) else {
                            return dangling("scatter function");
                        };
                        if definable_from_node[p.func.0 as usize] > i {
                            return dangling("callee parameter after its scatter");
                        }
                        let bound = match &p.context {
                            None => 0,
                            Some((at, l)) => {
                                let fits = at.len() == l.len as usize
                                    && at.windows(2).all(|w| w[0] < w[1])
                                    && at.iter().all(|&q| (q as usize) < f.params.len());
                                match list(l) {
                                    Some(exprs) if fits && exprs.iter().all(before) => at.len(),
                                    _ => return dangling("scatter context"),
                                }
                            }
                        };
                        for l in &p.sites {
                            let Some(args) = list(l) else {
                                return dangling("operand list");
                            };
                            if !args.iter().all(before) {
                                return dangling("operand");
                            }
                            if f.params.len() != args.len() + bound {
                                return shape("site with another argument count than its function");
                            }
                        }
                    }
                    for &(part, site, out) in &data.terms {
                        let Some(p) = data.parts.get(part as usize) else {
                            return dangling("scatter part");
                        };
                        let f = &self.funcs[p.func.0 as usize];
                        if site as usize >= p.sites.len() || out as usize >= f.outputs.len() {
                            return dangling("scatter term");
                        }
                        if matches!(f.outputs[out as usize], Output::Expr(e) if !before(&e)) {
                            return dangling("callee output after its scatter");
                        }
                    }
                }
                Node::Reduce(_, l) | Node::Dot(l) | Node::Solve(l, _) | Node::Call(_, l) => {
                    let Some(args) = list(&l) else {
                        return dangling("operand list");
                    };
                    if !args.iter().all(before) {
                        return dangling("operand");
                    }
                    let n = args.len();
                    match *node {
                        Node::Dot(_) if n % 2 != 0 => return shape("dot of uneven halves"),
                        Node::Solve(_, k) => {
                            let m = n.isqrt();
                            if m == 0 || m * m + m != n || k as usize >= m {
                                return shape("solve list of no square system");
                            }
                        }
                        Node::Call(o, _) => {
                            let Some(&(f, k)) = self.call_outputs.get(o.0 as usize) else {
                                return dangling("call output");
                            };
                            let data = &self.funcs[f.0 as usize];
                            let bound = self.call_contexts[o.0 as usize]
                                .as_ref()
                                .map_or(0, |(at, _)| at.len());
                            if data.params.len() != n + bound {
                                return shape("call with another argument count than its function");
                            }
                            if definable_from_node[f.0 as usize] > i {
                                return dangling("callee parameter after its call");
                            }
                            let late = data.outputs[..=k as usize].iter().any(|o| match o {
                                Output::Expr(e) => !before(e),
                                _ => false,
                            });
                            if late {
                                return dangling("callee output after its call");
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }
}

/// How the ids of a loaded module map onto the graph it was loaded into.
/// Loading into an empty graph is the identity, but loading into a graph
/// that already holds nodes is not, so the caller gets the mapping rather
/// than an assumption.
#[derive(Clone, Debug, Default)]
pub struct IdMap {
    pub exprs: Vec<ExprId>,
    pub symbols: Vec<SymbolId>,
    pub funcs: Vec<FuncId>,
}

impl<K: Field> Graph<K> {
    /// This graph as data, ready to serialize.
    ///
    /// A function with an extern body keeps its name and its shape; the body
    /// itself is a binding to compiled code and is not part of the module.
    pub fn to_module(&self) -> Module<K> {
        Module {
            version: MODULE_VERSION,
            nodes: self.nodes_slice().to_vec(),
            consts: self.consts_slice().to_vec(),
            arg_pool: self.arg_pool_slice().to_vec(),
            symbols: (0..self.n_symbols())
                .map(|i| self.symbol_name(SymbolId(i as u32)).to_string())
                .collect(),
            funcs: self
                .funcs_slice()
                .iter()
                .map(|f| FunctionData {
                    name: f.name().to_string(),
                    params: f.params().to_vec(),
                    param_roles: f.param_roles().to_vec(),
                    outputs: f.outputs().to_vec(),
                    output_roles: f.output_roles().to_vec(),
                    extern_body: f.extern_body().map(|_| f.name().to_string()),
                    root: f.root().map(|r| (r.f, r.iterations)),
                })
                .collect(),
            call_outputs: self.call_outputs_slice().to_vec(),
            call_contexts: (0..self.call_outputs_slice().len())
                .map(|o| {
                    self.context(OutputId(o as u32)).map(|(at, _)| {
                        let c = self.context_of(OutputId(o as u32));
                        (at.to_vec(), self.context_list(c))
                    })
                })
                .collect(),
            scatters: (self.scatters_slice().iter())
                .map(|s| {
                    let mut starts = vec![0u32];
                    let mut terms = Vec::with_capacity(s.n_terms());
                    for t in 0..s.n() as u32 {
                        terms.extend(s.reads(t).map(|r| (r.part, r.site, r.out)));
                        starts.push(terms.len() as u32);
                    }
                    ScatterData {
                        first: s.first,
                        parts: (s.parts.iter())
                            .map(|p| ScatterPart {
                                func: p.func,
                                context: self.context_data(p.ctx),
                                sites: p.sites.to_vec(),
                            })
                            .collect(),
                        starts,
                        terms,
                    }
                })
                .collect(),
        }
    }

    fn context_data(&self, c: u32) -> Option<(Vec<u32>, ArgList)> {
        (c != crate::graph::NO_CONTEXT).then(|| (self.context_at(c).to_vec(), self.context_list(c)))
    }

    /// Rebuild a graph from a module, re-interning every node so the
    /// hash-cons tables and the caches are consistent with it.
    ///
    /// Nodes are re-interned in id order, which is a topological order, so a
    /// node's operands are already mapped when it is built. Re-interning
    /// (rather than copying the arena) means a module loaded into a graph
    /// that already holds equal subexpressions shares them, exactly as if it
    /// had been built there.
    pub fn from_module(module: &Module<K>) -> Result<(Graph<K>, IdMap), ModuleError> {
        let mut g = Graph::new();
        let map = g.load_module(module)?;
        Ok((g, map))
    }

    /// Load a module into this graph, returning how its ids map onto it.
    ///
    /// A module with an extern function fails with
    /// [`ModuleError::MissingExtern`]: the body is not part of a module, so
    /// such a module is loaded through [`Graph::load_module_with`], which
    /// is handed the bodies by name.
    pub fn load_module(&mut self, module: &Module<K>) -> Result<IdMap, ModuleError> {
        self.load_module_with(module, |_| None)
    }

    /// As [`Graph::load_module`], with `externs(name)` supplying the body of
    /// each extern function the module declares (`None` when there is none).
    ///
    /// The module is validated first (every id it holds names something
    /// that is there and, for a node's operands, precedes it); nothing is
    /// added to the graph when it fails.
    ///
    /// Nodes are re-interned in id order, which is a dependency order, so a
    /// node's operands are already mapped when it is built. A symbol is
    /// created when its node is met, and a function is defined the first
    /// time a `Call` to it is met (its outputs are nodes with smaller ids,
    /// so they are already mapped by then) or otherwise at the end. So
    /// symbols, functions and calls interleave exactly as they did when the
    /// module was built, and a module loaded into a fresh graph reproduces
    /// its own id layout: `Graph::from_module(&m).0.to_module() == m`.
    ///
    /// Re-interning rather than copying the arena means a module loaded into
    /// a graph that already holds equal subexpressions shares them, exactly
    /// as if it had been built there.
    pub fn load_module_with(
        &mut self,
        module: &Module<K>,
        mut externs: impl FnMut(&str) -> Option<Arc<dyn ExternBundle>>,
    ) -> Result<IdMap, ModuleError> {
        let _s = rsprobe::scope!("load module");
        rsprobe::add!("nodes", module.nodes.len());
        module.validate()?;
        // https://github.com/milanofthe/rsdag/issues/242
        let mut bodies: Vec<Option<Arc<dyn ExternBundle>>> = Vec::with_capacity(module.funcs.len());
        for data in &module.funcs {
            bodies.push(match &data.extern_body {
                Some(name) => {
                    Some(externs(name).ok_or_else(|| ModuleError::MissingExtern(name.clone()))?)
                }
                None => None,
            });
        }
        let mut map = LoadMap {
            exprs: Vec::with_capacity(module.nodes.len()),
            symbols: vec![SymbolId(u32::MAX); module.symbols.len()],
            funcs: Vec::with_capacity(module.funcs.len()),
        };
        let mut ops: Vec<ExprId> = Vec::new();
        let mut entries: Vec<ExprId> = Vec::new();
        for node in &module.nodes {
            ops.clear();
            if !matches!(node, Node::Scatter(..)) {
                ops.extend(
                    node.operands(&module.arg_pool)
                        .iter()
                        .map(|x| map.exprs[x.0 as usize]),
                );
            }
            let e = match *node {
                Node::Const(c) => self.konst(module.consts[c.0 as usize].clone()),
                Node::Symbol(s) => {
                    let e = self.sym(&module.symbols[s.0 as usize]);
                    let Node::Symbol(t) = *self.node(e) else {
                        unreachable!("sym returns a symbol node")
                    };
                    map.symbols[s.0 as usize] = t;
                    e
                }
                Node::Call(o, _) => {
                    let (f, k) = module.call_outputs[o.0 as usize];
                    let id = self.sync_loaded(module, f, &mut map, &bodies)?;
                    match &module.call_contexts[o.0 as usize] {
                        None => self.call(id, k, &ops),
                        Some((at, l)) => {
                            let exprs =
                                &module.arg_pool[l.start as usize..(l.start + l.len) as usize];
                            let pairs: Vec<(u32, ExprId)> = at
                                .iter()
                                .zip(exprs)
                                .map(|(&p, x)| (p, map.exprs[x.0 as usize]))
                                .collect();
                            let b = self.bind(id, &pairs);
                            self.calls_bound(b, &[k], &ops)[0]
                        }
                    }
                }
                Node::Scatter(s, 0) => {
                    entries = self.load_scatter(
                        module,
                        &module.scatters[s.0 as usize],
                        &mut map,
                        &bodies,
                    )?;
                    entries[0]
                }
                Node::Scatter(_, t) => entries[t as usize],
                _ => self.intern_unfolded(*node, &ops),
            };
            map.exprs.push(e);
        }
        if let Some(last) = module.funcs.len().checked_sub(1) {
            self.sync_loaded(module, FuncId(last as u32), &mut map, &bodies)?;
        }
        Ok(IdMap {
            exprs: map.exprs,
            symbols: map.symbols,
            funcs: map.funcs,
        })
    }

    fn load_scatter(
        &mut self,
        module: &Module<K>,
        data: &ScatterData,
        map: &mut LoadMap,
        bodies: &[Option<Arc<dyn ExternBundle>>],
    ) -> Result<Vec<ExprId>, ModuleError> {
        let list = |l: &ArgList, map: &LoadMap| -> Vec<ExprId> {
            module.arg_pool[l.start as usize..(l.start + l.len) as usize]
                .iter()
                .map(|x| map.exprs[x.0 as usize])
                .collect()
        };
        let mut parts = Vec::with_capacity(data.parts.len());
        for p in &data.parts {
            let func = self.sync_loaded(module, p.func, map, bodies)?;
            let ctx = match &p.context {
                None => crate::graph::NO_CONTEXT,
                Some((at, l)) => {
                    let pairs: Vec<(u32, ExprId)> = at.iter().copied().zip(list(l, map)).collect();
                    self.bind(func, &pairs).ctx
                }
            };
            let sites: Vec<ArgList> = (p.sites.iter())
                .map(|l| self.site(ctx, &list(l, map)))
                .collect();
            parts.push(crate::graph::Part {
                func,
                ctx,
                sites: sites.into(),
            });
        }
        let mut placed = Vec::with_capacity(data.terms.len());
        for (t, w) in data.starts.windows(2).enumerate() {
            for &(part, site, out) in &data.terms[w[0] as usize..w[1] as usize] {
                placed.push(crate::graph::Placed {
                    entry: t as u32,
                    part,
                    site,
                    out,
                });
            }
        }
        let mut entries = vec![self.zero(); data.starts.len() - 1];
        for (t, e) in self.scatter_placed(parts, placed) {
            entries[t as usize] = e;
        }
        Ok(entries)
    }

    fn sync_loaded(
        &mut self,
        module: &Module<K>,
        f: FuncId,
        map: &mut LoadMap,
        bodies: &[Option<Arc<dyn ExternBundle>>],
    ) -> Result<FuncId, ModuleError> {
        for g in 0..f.0 as usize {
            self.sync_one(module, g, map, bodies)?;
        }
        self.sync_one(module, f.0 as usize, map, bodies)
    }

    fn sync_one(
        &mut self,
        module: &Module<K>,
        g: usize,
        map: &mut LoadMap,
        bodies: &[Option<Arc<dyn ExternBundle>>],
    ) -> Result<FuncId, ModuleError> {
        let data = &module.funcs[g];
        let id = match map.funcs.get(g) {
            Some(&id) => id,
            None if data.root.is_some() => {
                let (of, iterations) = data.root.expect("a root");
                let of = map.funcs[of.0 as usize];
                let id = (self.root(of, iterations))
                    .map_err(|why| ModuleError::Root { func: g, why })?;
                map.funcs.push(id);
                id
            }
            None => {
                let params = data
                    .params
                    .iter()
                    .map(|s| map.symbols[s.0 as usize])
                    .collect();
                let roles = data.param_roles.clone();
                let body = match &bodies[g] {
                    Some(b) => crate::func::Body::Extern(b.clone()),
                    None => crate::func::Body::Exprs,
                };
                let func = crate::func::Function::new(&data.name, params, roles, body);
                let id = self.push_function(func);
                map.funcs.push(id);
                id
            }
        };
        let start = self.func(id).outputs().len();
        for k in start..data.outputs.len() {
            let o = match data.outputs[k] {
                Output::Expr(e) => match map.exprs.get(e.0 as usize) {
                    Some(&e) => Output::Expr(e),
                    None => break,
                },
                other => other,
            };
            let role = data
                .output_roles
                .get(k)
                .copied()
                .unwrap_or(OutputRole::Plain);
            self.push_output(id, o, role);
        }
        Ok(id)
    }
}

struct LoadMap {
    exprs: Vec<ExprId>,
    symbols: Vec<SymbolId>,
    funcs: Vec<FuncId>,
}
