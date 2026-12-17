use std::sync::Arc;

use rustc_hash::{FxHashMap as HashMap, FxHashSet};

use crate::field::{Field, F64};

use crate::constants::POWF_AS_POWI_MAX;
use crate::extern_fn::ExternBundle;
use crate::func::{FuncId, Function, Output, OutputId};
use crate::node::{
    ArgList, BinOp, CmpOp, ConstId, Elementary, ExprId, Node, Operands, ReduceOp, ScatterId,
    SymbolId, UnaryOp,
};
use crate::role::{OutputRole, ParamRole};
use crate::scratch::Pooled;
use crate::semantics::{binary_f64, unary_f64};

/// Owns the hash-consed symbolic DAG and the symbol table.
///
/// All expressions are built through this context. Smart constructors fold
/// constants and apply a handful of identities so trivially-equal expressions
/// collapse to the same [`ExprId`]. Heavier canonicalisation (factoring,
/// term collection) is left to a later rewrite layer.
///
/// Storage is three dense arenas plus their dedup indices: the 16-byte
/// [`Node`]s, the exact constants they reference by [`ConstId`], and one shared
/// operand pool that every variadic node windows into by [`ArgList`]. A node
/// is interned by hashing 16 bytes; a constant is hashed once when it is first
/// seen; an operand list is interned by content so equal lists share one
/// window (which is what makes `Reduce`/`Dot`/`Call` hash-cons structurally).
pub struct Graph<K: Field = F64> {
    nodes: Vec<Node>,
    // https://github.com/milanofthe/rsdag/issues/242
    shape: Vec<u64>,
    dedup: table::IndexTable<ExprId>,
    consts: Vec<K>,
    const_dedup: table::IndexTable<ConstId>,
    const_by_f64_bits: HashMap<u64, ExprId>,
    arg_pool: Vec<ExprId>,
    arg_dedup: table::IndexTable<ArgList>,
    // https://github.com/milanofthe/rsdag/issues/242
    list_shape: HashMap<(u32, ArgList), u64>,
    zero: ExprId,
    one: ExprId,
    symbol_names: Vec<String>,
    symbol_ids: HashMap<String, SymbolId>,
    funcs: Vec<Function>,
    outputs: Vec<(FuncId, u32)>,
    output_ctx: Vec<u32>,
    output_dedup: HashMap<(FuncId, u32, u32), OutputId>,
    contexts: Vec<Context>,
    context_dedup: HashMap<(FuncId, Box<[u32]>, ArgList), u32>,
    bound_copies: HashMap<(FuncId, Vec<(SymbolId, ExprId)>, bool), FuncId>,
    vjps: HashMap<VjpKey, FuncId>,
    defined: HashMap<FuncKey, FuncId>,
    scatters: Vec<Arc<scatter::Scatter>>,
    scatter_dedup: HashMap<u64, Vec<ScatterId>>,
    id: u64,
}

#[derive(PartialEq, Eq, Hash)]
pub(crate) struct FuncKey {
    pub(crate) params: Box<[SymbolId]>,
    pub(crate) roles: Box<[ParamRole]>,
    pub(crate) outputs_at_definition: Box<[(Output, OutputRole)]>,
    pub(crate) body_address: Option<usize>,
}

#[doc(hidden)]
pub const NO_CONTEXT: u32 = u32::MAX;

pub(crate) struct Context {
    pub(crate) f: FuncId,
    pub(crate) at: Box<[u32]>,
    pub(crate) exprs: ArgList,
    pub(crate) slot: Box<[u32]>,
}

pub(crate) const BOUND: u32 = 1 << 31;

impl Context {
    #[inline]
    pub(crate) fn pick<T: Copy>(&self, p: usize, args: &[T], bound: &[T]) -> T {
        match self.slot[p] {
            s if s & BOUND == 0 => args[s as usize],
            s => bound[(s & !BOUND) as usize],
        }
    }
}

/// What [`Graph::partial`] does with a parameter: bind it to an
/// expression in the function, or pass one per call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg {
    Bind(ExprId),
    Pass(ExprId),
}

/// A function with parameters bound (see [`Graph::bind`]): what a call
/// through it runs, its arguments the parameters left.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Bound {
    pub func: FuncId,
    pub(crate) ctx: u32,
}

pub(crate) trait VjpKeyRef {
    fn key(&self) -> (FuncId, &[u32], &[u32]);
}

impl std::hash::Hash for dyn VjpKeyRef + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

impl PartialEq for dyn VjpKeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for dyn VjpKeyRef + '_ {}

#[derive(PartialEq, Eq, Hash)]
pub(crate) struct VjpKey {
    pub(crate) f: FuncId,
    pub(crate) outs: Box<[u32]>,
    pub(crate) params: Box<[u32]>,
}

impl VjpKeyRef for VjpKey {
    fn key(&self) -> (FuncId, &[u32], &[u32]) {
        (self.f, &self.outs, &self.params)
    }
}

impl VjpKeyRef for (FuncId, &[u32], &[u32]) {
    fn key(&self) -> (FuncId, &[u32], &[u32]) {
        *self
    }
}

impl<'a> std::borrow::Borrow<dyn VjpKeyRef + 'a> for VjpKey {
    fn borrow(&self) -> &(dyn VjpKeyRef + 'a) {
        self
    }
}

#[derive(Default)]
struct TableStore {
    stamp: Vec<u32>,
    val: Vec<u32>,
    cur: u32,
}

// https://github.com/milanofthe/rsdag/issues/242
pub(crate) struct NodeTable<T: Slot> {
    store: Pooled<TableStore>,
    kind: std::marker::PhantomData<T>,
}

pub(crate) trait Slot: Copy {
    fn pack(self) -> u32;
    fn unpack(v: u32) -> Self;
}

impl Slot for ExprId {
    fn pack(self) -> u32 {
        self.0
    }
    fn unpack(v: u32) -> Self {
        ExprId(v)
    }
}

impl Slot for u32 {
    fn pack(self) -> u32 {
        self
    }
    fn unpack(v: u32) -> Self {
        v
    }
}

impl<T: Slot> NodeTable<T> {
    pub(crate) fn new(n: usize) -> Self {
        let mut t = NodeTable {
            store: Pooled::take_uncleared(),
            kind: std::marker::PhantomData,
        };
        t.begin(n);
        t
    }

    pub(crate) fn begin(&mut self, n: usize) {
        let store = &mut *self.store;
        store.cur = store.cur.wrapping_add(1);
        if store.cur == 0 {
            store.stamp.iter_mut().for_each(|e| *e = 0);
            store.cur = 1;
        }
        if store.stamp.len() < n {
            store.stamp.resize(n, 0);
            store.val.resize(n, 0);
        }
    }

    #[inline]
    pub(crate) fn get(&self, e: ExprId) -> Option<T> {
        let k = e.0 as usize;
        let store = &*self.store;
        (k < store.stamp.len() && store.stamp[k] == store.cur).then(|| T::unpack(store.val[k]))
    }

    #[inline]
    pub(crate) fn contains(&self, e: ExprId) -> bool {
        let k = e.0 as usize;
        let store = &*self.store;
        k < store.stamp.len() && store.stamp[k] == store.cur
    }

    #[inline]
    pub(crate) fn set(&mut self, e: ExprId, v: T) {
        let k = e.0 as usize;
        let store = &mut *self.store;
        if k < store.stamp.len() {
            store.stamp[k] = store.cur;
            store.val[k] = v.pack();
        }
    }
}

mod calls;
mod compose;
mod flow;
mod scatter;
mod table;

pub(crate) use calls::Deps;
#[doc(hidden)]
pub use flow::Through;
pub(crate) use flow::{non_diff_prefix, Join, Set};
#[doc(hidden)]
pub use scatter::{Part, Placed, Read, Scatter};
pub use scatter::{Placement, NO_ENTRY};

impl<K: Field> Default for Graph<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Field> Graph<K> {
    pub fn new() -> Self {
        let mut ctx = Graph {
            nodes: Vec::new(),
            shape: Vec::new(),
            dedup: table::IndexTable::new(),
            consts: Vec::new(),
            const_dedup: table::IndexTable::new(),
            const_by_f64_bits: HashMap::default(),
            arg_pool: Vec::new(),
            arg_dedup: table::IndexTable::new(),
            list_shape: HashMap::default(),
            zero: ExprId(0),
            one: ExprId(0),
            symbol_names: Vec::new(),
            symbol_ids: HashMap::default(),
            funcs: Vec::new(),
            outputs: Vec::new(),
            output_ctx: Vec::new(),
            output_dedup: HashMap::default(),
            contexts: Vec::new(),
            context_dedup: HashMap::default(),
            bound_copies: HashMap::default(),
            vjps: HashMap::default(),
            defined: HashMap::default(),
            scatters: Vec::new(),
            scatter_dedup: HashMap::default(),
            id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
        };
        ctx.zero = ctx.konst(K::zero());
        ctx.one = ctx.konst(K::one());
        ctx
    }

    /// Identifies the graph among those of the process.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Number of distinct nodes currently interned (useful for sharing checks).
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Borrow the node behind an id.
    #[inline]
    pub fn node(&self, id: ExprId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    /// Name of a symbol.
    pub fn symbol_name(&self, s: SymbolId) -> &str {
        &self.symbol_names[s.0 as usize]
    }

    #[inline]
    #[doc(hidden)]
    pub fn const_val(&self, c: ConstId) -> &K {
        &self.consts[c.0 as usize]
    }

    /// The operand slice of an interned argument list.
    #[inline]
    pub fn args(&self, l: ArgList) -> &[ExprId] {
        &self.arg_pool[l.start as usize..(l.start + l.len) as usize]
    }

    #[inline]
    #[doc(hidden)]
    pub fn dot_args(&self, l: ArgList) -> (&[ExprId], &[ExprId]) {
        debug_assert_eq!(l.len() % 2, 0, "a dot list holds two equal halves");
        self.args(l).split_at(l.len() / 2)
    }

    /// The operands a node reads (leaves have none); of a call, in its
    /// function's parameter order: an argument, or where the call's
    /// context binds the parameter, the bound expression. Of an entry of a
    /// scatter, the operands of the sites of its terms, one site after the
    /// other.
    #[inline]
    pub fn operands(&self, id: ExprId) -> Operands<'_> {
        match *self.node(id) {
            Node::Call(o, l) if self.output_ctx[o.0 as usize] != NO_CONTEXT => {
                Operands::Owned(self.full_args(o, l).into_owned())
            }
            Node::Scatter(s, t) => Operands::Owned(
                (self.scatter_of(s).reads(t))
                    .flat_map(|r| self.site_args(r.ctx, r.list).into_owned())
                    .collect(),
            ),
            ref node => node.operands(&self.arg_pool),
        }
    }

    #[inline]
    fn intern(&mut self, node: Node) -> ExprId {
        if let Node::Scatter(s, t) = node {
            return self.scatters[s.0 as usize].entry(t);
        }
        let hash = table::fx_hash(&node);
        match self
            .dedup
            .find_or_slot(hash, |id| self.nodes[id.0 as usize] == node)
        {
            Ok(id) => id,
            Err(slot) => {
                let id = ExprId(self.nodes.len() as u32);
                let shape = self.shape_of(&node);
                self.nodes.push(node);
                self.shape.push(shape);
                let nodes = &self.nodes;
                self.dedup
                    .insert_at(slot, hash, id, |e| table::fx_hash(&nodes[e.0 as usize]));
                id
            }
        }
    }

    fn shape_of(&self, node: &Node) -> u64 {
        use crate::node::shape::{mix, of_hash, Tag};
        let f = |e: ExprId| self.shape[e.0 as usize];
        let list = |t: Tag, extra: u64, l: ArgList| {
            self.args(l)
                .iter()
                .fold(mix(t as u64, extra), |h, &a| mix(h, f(a)))
        };
        match *node {
            Node::Const(c) => mix(Tag::Const as u64, self.consts[c.0 as usize].stable_hash()),
            Node::Symbol(s) => mix(
                Tag::Symbol as u64,
                of_hash(self.symbol_names[s.0 as usize].as_str()),
            ),
            Node::Add(a, b) | Node::Mul(a, b) => {
                let (x, y) = (f(a).min(f(b)), f(a).max(f(b)));
                let t = if matches!(node, Node::Add(..)) {
                    Tag::Add
                } else {
                    Tag::Mul
                };
                mix(mix(t as u64, x), y)
            }
            Node::Neg(a) => mix(Tag::Neg as u64, f(a)),
            Node::Pow(a, n) => mix(mix(Tag::Pow as u64, n as u64), f(a)),
            Node::Unary(op, a) => mix(mix(Tag::Unary as u64, op.code() as u64), f(a)),
            Node::Binary(op, a, b) => {
                mix(mix(mix(Tag::Binary as u64, op.code() as u64), f(a)), f(b))
            }
            Node::Cmp(op, a, b) => mix(mix(mix(Tag::Cmp as u64, op as u64), f(a)), f(b)),
            Node::Select(c, t, e) => mix(mix(mix(Tag::Select as u64, f(c)), f(t)), f(e)),
            Node::Reduce(op, l) => list(Tag::Reduce, op as u64, l),
            Node::Dot(l) => list(Tag::Dot, 0, l),
            Node::Call(o, l) => {
                let (func, k) = self.output(o);
                let callee = self.func(func).name_hash();
                let operands = self.list_shape[&(self.output_ctx[o.0 as usize], l)];
                mix(mix(Tag::Call as u64, mix(callee, k as u64)), operands)
            }
            Node::Scatter(..) => unreachable!("an entry has its shape from its scatter"),
        }
    }

    pub(crate) fn intern_args(&mut self, args: &[ExprId]) -> ArgList {
        let hash = table::fx_hash(args);
        match self.arg_dedup.find_or_slot(hash, |l| {
            l.len as usize == args.len()
                && &self.arg_pool[l.start as usize..(l.start + l.len) as usize] == args
        }) {
            Ok(l) => l,
            Err(slot) => {
                let l = ArgList {
                    start: self.arg_pool.len() as u32,
                    len: args.len() as u32,
                };
                self.arg_pool.extend_from_slice(args);
                let pool = &self.arg_pool;
                self.arg_dedup.insert_at(slot, hash, l, |existing| {
                    table::fx_hash(
                        &pool[existing.start as usize..(existing.start + existing.len) as usize],
                    )
                });
                let shape = args.iter().fold(0, |h, &a| {
                    crate::node::shape::mix(h, self.shape[a.0 as usize])
                });
                self.list_shape.insert((NO_CONTEXT, l), shape);
                l
            }
        }
    }

    #[inline]
    pub(crate) fn const_of(&self, id: ExprId) -> Option<&K> {
        match *self.node(id) {
            Node::Const(c) => Some(self.const_val(c)),
            _ => None,
        }
    }

    /// Value of `id` as an `f64` when it is a constant node, else `None`.
    pub fn const_f64(&self, id: ExprId) -> Option<f64> {
        self.const_of(id).map(|r| r.to_f64())
    }

    /// True if `id` is the constant zero.
    #[inline]
    pub fn is_zero(&self, id: ExprId) -> bool {
        id == self.zero
    }

    #[inline]
    pub(crate) fn is_one(&self, id: ExprId) -> bool {
        id == self.one
    }

    pub(crate) fn konst(&mut self, r: K) -> ExprId {
        let hash = table::fx_hash(&r);
        let c = match self
            .const_dedup
            .find_or_slot(hash, |c| self.consts[c.0 as usize] == r)
        {
            Ok(c) => c,
            Err(slot) => {
                let c = ConstId(self.consts.len() as u32);
                self.consts.push(r);
                let consts = &self.consts;
                self.const_dedup
                    .insert_at(slot, hash, c, |e| table::fx_hash(&consts[e.0 as usize]));
                c
            }
        };
        self.intern(Node::Const(c))
    }

    pub fn konst_int(&mut self, n: i64) -> ExprId {
        match n {
            0 => self.zero,
            1 => self.one,
            _ => self.konst(K::from_i64(n)),
        }
    }

    /// The constant `num / den`, exact in a field of rationals.
    pub fn ratio(&mut self, num: i64, den: i64) -> ExprId {
        self.konst(K::from_ratio(num, den))
    }

    /// Exact rational constant from an `f64` (e.g. a model parameter threshold).
    /// Non-finite values fall back to zero.
    pub fn konst_f64(&mut self, x: f64) -> ExprId {
        if let Some(&id) = self.const_by_f64_bits.get(&x.to_bits()) {
            return id;
        }
        let id = match K::from_f64(x) {
            Some(r) => self.konst(r),
            None => self.zero,
        };
        self.const_by_f64_bits.insert(x.to_bits(), id);
        id
    }

    #[inline]
    pub fn zero(&mut self) -> ExprId {
        self.zero
    }

    #[inline]
    pub fn one(&mut self) -> ExprId {
        self.one
    }

    /// The expression node for an existing symbol id.
    pub fn symbol_expr(&mut self, s: SymbolId) -> ExprId {
        self.intern(Node::Symbol(s))
    }

    /// The symbol named `name`, made if new.
    pub fn symbol_id(&mut self, name: &str) -> SymbolId {
        let e = self.sym(name);
        match *self.node(e) {
            Node::Symbol(s) => s,
            _ => unreachable!("sym yields a symbol"),
        }
    }

    pub(crate) fn fresh_symbol(&mut self, prefix: &str) -> SymbolId {
        let mut k = self.symbol_names.len();
        loop {
            let name = format!("{prefix}{k}");
            if !self.symbol_ids.contains_key(name.as_str()) {
                return self.symbol_id(&name);
            }
            k += 1;
        }
    }

    /// The symbol named `name`, if the graph has one.
    pub fn find_symbol(&self, name: &str) -> Option<SymbolId> {
        self.symbol_ids.get(name).copied()
    }

    /// The symbol `e` is, if it is one.
    pub fn as_symbol(&self, e: ExprId) -> Option<SymbolId> {
        match *self.node(e) {
            Node::Symbol(s) => Some(s),
            _ => None,
        }
    }

    /// The terms `e` sums: the operands of a sum, none for zero, else `e`
    /// itself.
    pub fn summands(&self, e: ExprId) -> Vec<ExprId> {
        match *self.node(e) {
            Node::Reduce(ReduceOp::Sum, l) => self.args(l).to_vec(),
            _ if self.is_zero(e) => Vec::new(),
            _ => vec![e],
        }
    }

    /// Look up or create a free symbol by name.
    pub fn sym(&mut self, name: &str) -> ExprId {
        let sid = if let Some(&sid) = self.symbol_ids.get(name) {
            sid
        } else {
            let sid = SymbolId(self.symbol_names.len() as u32);
            self.symbol_names.push(name.to_string());
            self.symbol_ids.insert(name.to_string(), sid);
            sid
        };
        self.intern(Node::Symbol(sid))
    }

    pub fn add(&mut self, a: ExprId, b: ExprId) -> ExprId {
        if a == self.zero {
            return b;
        }
        if b == self.zero {
            return a;
        }
        if let (Some(x), Some(y)) = (self.const_of(a), self.const_of(b)) {
            let v = x.add(y);
            return self.konst(v);
        }
        let (a, b) = commutative_order(a, b);
        self.intern(Node::Add(a, b))
    }

    pub fn sub(&mut self, a: ExprId, b: ExprId) -> ExprId {
        let nb = self.neg(b);
        self.add(a, nb)
    }

    pub fn mul(&mut self, a: ExprId, b: ExprId) -> ExprId {
        if a == self.zero || b == self.zero {
            return self.zero;
        }
        if a == self.one {
            return b;
        }
        if b == self.one {
            return a;
        }
        if let (Some(x), Some(y)) = (self.const_of(a), self.const_of(b)) {
            let v = x.mul(y);
            return self.konst(v);
        }
        let (a, b) = commutative_order(a, b);
        self.intern(Node::Mul(a, b))
    }

    pub fn neg(&mut self, a: ExprId) -> ExprId {
        if a == self.zero {
            return a;
        }
        if let Some(x) = self.const_of(a) {
            let v = x.neg();
            return self.konst(v);
        }
        if let Node::Neg(inner) = *self.node(a) {
            return inner;
        }
        self.intern(Node::Neg(a))
    }

    /// Integer power. Folds constants and collapses nested powers. A
    /// `Pow` node's exponent fits `i32` (what every backend evaluates);
    /// a wider one becomes a real power, `Powf` of the exponent's value.
    pub fn pow_i(&mut self, a: ExprId, n: i64) -> ExprId {
        if n == 0 {
            return self.one;
        }
        if n == 1 {
            return a;
        }
        if i32::try_from(n).is_err() {
            let e = self.konst_f64(n as f64);
            return self.binary(BinOp::Powf, a, e);
        }
        if let Some(x) = self.const_of(a) {
            // https://github.com/milanofthe/rsdag/issues/242
            if let Some(v) = x.powi(n) {
                return self.konst(v);
            }
        }
        if let Node::Pow(base, m) = *self.node(a) {
            if let Some(k) = m.checked_mul(n).filter(|&k| i32::try_from(k).is_ok()) {
                return self.pow_i(base, k);
            }
        }
        self.intern(Node::Pow(a, n))
    }

    pub fn recip(&mut self, a: ExprId) -> ExprId {
        self.pow_i(a, -1)
    }

    /// `a * b^-1`. Two constants fold to their quotient, in a floating
    /// field rounded once, as a tape divides.
    pub fn div(&mut self, a: ExprId, b: ExprId) -> ExprId {
        if !K::is_exact() {
            if let (Some(x), Some(y)) = (self.const_of(a), self.const_of(b)) {
                if !y.is_zero() {
                    if let Some(v) = K::from_f64(x.to_f64() / y.to_f64()) {
                        return self.konst(v);
                    }
                }
            }
        }
        let rb = self.recip(b);
        self.mul(a, rb)
    }

    /// Python's `a // b`.
    pub fn floordiv(&mut self, a: ExprId, b: ExprId) -> ExprId {
        self.binary(BinOp::FloorDiv, a, b)
    }

    /// Python's remainder with the sign of the divisor.
    pub fn floormod(&mut self, a: ExprId, b: ExprId) -> ExprId {
        self.binary(BinOp::FloorMod, a, b)
    }

    /// Apply a unary function, with a few exact-at-special-points identities.
    pub fn unary(&mut self, op: UnaryOp, a: ExprId) -> ExprId {
        if !K::is_exact() {
            if let Some(x) = self.const_of(a) {
                let y = unary_f64(op, x.to_f64());
                let in_domain = !y.is_nan();
                if in_domain {
                    if let Some(v) = K::from_f64(y) {
                        return self.konst(v);
                    }
                }
            }
        }
        if op == UnaryOp::Abs {
            match *self.node(a) {
                Node::Unary(UnaryOp::Abs | UnaryOp::Sqrt, _) => return a,
                Node::Neg(inner) => return self.unary(UnaryOp::Abs, inner),
                _ => {}
            }
        }
        match op {
            UnaryOp::Exp if self.is_zero(a) => self.one,
            UnaryOp::Ln if self.is_one(a) => self.zero,
            UnaryOp::Sin if self.is_zero(a) => self.zero,
            UnaryOp::Cos if self.is_zero(a) => self.one,
            UnaryOp::Sinh if self.is_zero(a) => self.zero,
            UnaryOp::Cosh if self.is_zero(a) => self.one,
            UnaryOp::Tanh if self.is_zero(a) => self.zero,
            UnaryOp::Sqrt if self.is_zero(a) => self.zero,
            UnaryOp::Sqrt if self.is_one(a) => self.one,
            _ => self.intern(Node::Unary(op, a)),
        }
    }

    /// The elementary function `f` of `args` (as many as its arity).
    pub fn elementary(&mut self, f: Elementary, args: &[ExprId]) -> ExprId {
        debug_assert_eq!(
            args.len(),
            f.arity(),
            "{} takes {} arguments",
            f.name(),
            f.arity()
        );
        match f {
            Elementary::Unary(op) => self.unary(op, args[0]),
            Elementary::Binary(op) => self.binary(op, args[0], args[1]),
            Elementary::Min => self.reduce(ReduceOp::Min, args[..2].to_vec()),
            Elementary::Max => self.reduce(ReduceOp::Max, args[..2].to_vec()),
        }
    }

    /// A floating field folds constant operands through the reference math.
    /// Integer exponents reduce to integer powers in every field.
    pub fn binary(&mut self, op: BinOp, a: ExprId, b: ExprId) -> ExprId {
        if op == BinOp::Powf {
            if self.is_zero(b) {
                return self.one;
            }
            if self.is_one(b) {
                return a;
            }
            if let Some(n) = self.const_of(b).and_then(small_integer) {
                return self.pow_i(a, n);
            }
        }
        if !K::is_exact() {
            if let (Some(x), Some(y)) = (self.const_of(a), self.const_of(b)) {
                let z = binary_f64(op, x.to_f64(), y.to_f64());
                if !z.is_nan() && z.to_bits() != (-0.0_f64).to_bits() {
                    if let Some(v) = K::from_f64(z) {
                        return self.konst(v);
                    }
                }
            }
        }
        self.intern(Node::Binary(op, a, b))
    }

    pub fn exp(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Exp, a)
    }
    pub fn ln(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Ln, a)
    }
    pub fn sqrt(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Sqrt, a)
    }
    pub fn sin(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Sin, a)
    }
    pub fn cos(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Cos, a)
    }
    pub fn floor(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Floor, a)
    }
    pub(crate) fn sinh(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Sinh, a)
    }
    pub(crate) fn cosh(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Cosh, a)
    }
    pub fn tanh(&mut self, a: ExprId) -> ExprId {
        self.unary(UnaryOp::Tanh, a)
    }

    /// Comparison node (`1.0`/`0.0`); folds when both operands are constant.
    pub fn cmp(&mut self, op: CmpOp, a: ExprId, b: ExprId) -> ExprId {
        if let (Some(x), Some(y)) = (self.const_of(a), self.const_of(b)) {
            return if crate::semantics::cmp_ordering(op, x.partial_cmp(y)) {
                self.one
            } else {
                self.zero
            };
        }
        self.intern(Node::Cmp(op, a, b))
    }

    /// `cond != 0 ? then : else_`. Folds a constant condition and collapses
    /// equal branches.
    pub fn select(&mut self, cond: ExprId, then: ExprId, else_: ExprId) -> ExprId {
        if let Some(c) = self.const_of(cond) {
            return if c.is_zero() { else_ } else { then };
        }
        if then == else_ {
            return then;
        }
        self.intern(Node::Select(cond, then, else_))
    }

    /// Associative reduction over `args` (one fused node instead of an
    /// Add/Mul-tree). Commutative operands are sorted to maximise sharing; an
    /// empty/singleton list collapses. Constant operands fold together into a
    /// single constant.
    pub fn reduce(&mut self, op: ReduceOp, mut args: Vec<ExprId>) -> ExprId {
        if args.len() <= 1 {
            return self.finish_reduce(op, args);
        }
        let (identity, absorb) = match op {
            ReduceOp::Sum => (Some(self.zero), None),
            ReduceOp::Product => (Some(self.one), Some(self.zero)),
            ReduceOp::Min | ReduceOp::Max => (None, None),
        };
        let mut first_const: Option<(ExprId, ConstId)> = None;
        let mut extra_consts: Vec<ConstId> = Vec::new();
        let mut write = 0;
        for read in 0..args.len() {
            let a = args[read];
            if absorb == Some(a) {
                return a;
            }
            if identity == Some(a) {
                continue;
            }
            if let Node::Const(c) = *self.node(a) {
                match first_const {
                    None => first_const = Some((a, c)),
                    Some((_, first)) => {
                        if extra_consts.is_empty() {
                            extra_consts.push(first);
                        }
                        extra_consts.push(c);
                    }
                }
            } else {
                args[write] = a;
                write += 1;
            }
        }
        args.truncate(write);
        if !extra_consts.is_empty() {
            extra_consts.sort_unstable_by(|a, b| {
                self.consts[a.0 as usize].total_cmp(&self.consts[b.0 as usize])
            });
            let mut acc = self.consts[extra_consts[0].0 as usize].clone();
            for &c in &extra_consts[1..] {
                acc = fold_reduce_const(op, acc, &self.consts[c.0 as usize]);
            }
            if op == ReduceOp::Product && acc.is_zero() {
                return self.zero;
            }
            let is_id = match op {
                ReduceOp::Sum => acc.is_zero(),
                ReduceOp::Product => acc.is_one(),
                ReduceOp::Min | ReduceOp::Max => false,
            };
            if !is_id {
                let k = self.konst(acc);
                args.push(k);
            }
        } else if let Some((a, _)) = first_const {
            args.push(a);
        }
        self.finish_reduce(op, args)
    }

    fn finish_reduce(&mut self, op: ReduceOp, mut args: Vec<ExprId>) -> ExprId {
        match args.len() {
            0 => match op {
                ReduceOp::Sum => self.zero,
                ReduceOp::Product => self.one,
                // https://github.com/milanofthe/rsdag/issues/242
                ReduceOp::Min | ReduceOp::Max => self.zero,
            },
            1 => args[0],
            _ => {
                let fingerprint_then_id = |a: &ExprId| (self.shape[a.0 as usize], a.0);
                args.sort_unstable_by_key(fingerprint_then_id);
                let l = self.intern_args(&args);
                self.intern(Node::Reduce(op, l))
            }
        }
    }

    /// Inner product `sum_i a[i]*b[i]`. The two lists must be equal length; an
    /// empty product is zero and a single pair is a plain multiply.
    pub fn dot(&mut self, a: Vec<ExprId>, b: Vec<ExprId>) -> ExprId {
        assert_eq!(a.len(), b.len(), "dot: operand lists differ in length");
        match a.len() {
            0 => self.zero,
            1 => self.mul(a[0], b[0]),
            _ => {
                let mut all = a;
                all.extend(b);
                let l = self.intern_args(&all);
                self.intern(Node::Dot(l))
            }
        }
    }

    pub(crate) fn nodes_slice(&self) -> &[Node] {
        &self.nodes
    }
    pub(crate) fn consts_slice(&self) -> &[K] {
        &self.consts
    }
    pub(crate) fn arg_pool_slice(&self) -> &[ExprId] {
        &self.arg_pool
    }
    pub(crate) fn funcs_slice(&self) -> &[Function] {
        &self.funcs
    }
    pub(crate) fn call_outputs_slice(&self) -> &[(FuncId, u32)] {
        &self.outputs
    }
    pub(crate) fn scatters_slice(&self) -> &[Arc<Scatter>] {
        &self.scatters
    }
    pub(crate) fn context_at(&self, c: u32) -> &[u32] {
        &self.contexts[c as usize].at
    }

    pub(crate) fn build(&mut self, node: Node, ops: &[ExprId]) -> ExprId {
        match node {
            Node::Const(c) => {
                debug_assert!(
                    (c.0 as usize) < self.consts.len(),
                    "a constant leaf names a constant of this graph"
                );
                self.intern(node)
            }
            Node::Symbol(s) => {
                debug_assert!(
                    (s.0 as usize) < self.symbol_names.len(),
                    "a symbol leaf names a symbol of this graph"
                );
                self.intern(node)
            }
            Node::Add(..) => self.add(ops[0], ops[1]),
            Node::Mul(..) => self.mul(ops[0], ops[1]),
            Node::Neg(_) => self.neg(ops[0]),
            Node::Pow(_, n) => self.pow_i(ops[0], n),
            Node::Unary(op, _) => self.unary(op, ops[0]),
            Node::Binary(op, ..) => self.binary(op, ops[0], ops[1]),
            Node::Cmp(op, ..) => self.cmp(op, ops[0], ops[1]),
            Node::Select(..) => self.select(ops[0], ops[1], ops[2]),
            Node::Reduce(op, _) => self.reduce(op, ops.to_vec()),
            Node::Dot(_) => {
                let (a, b) = ops.split_at(ops.len() / 2);
                self.dot(a.to_vec(), b.to_vec())
            }
            Node::Call(..) => unreachable!("a call is rebuilt over its instance"),
            Node::Scatter(..) => unreachable!("an entry is rebuilt over its sites"),
        }
    }

    pub(crate) fn intern_unfolded(&mut self, node: Node, ops: &[ExprId]) -> ExprId {
        let list = if node.is_variadic() {
            self.intern_args(ops)
        } else {
            ArgList { start: 0, len: 0 }
        };
        self.intern(node.with_operands(ops, list))
    }
}

fn commutative_order(a: ExprId, b: ExprId) -> (ExprId, ExprId) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn fold_reduce_const<K: Field>(op: ReduceOp, s: K, r: &K) -> K {
    match op {
        ReduceOp::Sum => s.add(r),
        ReduceOp::Product => s.mul(r),
        ReduceOp::Min => match s.partial_cmp(r) {
            Some(std::cmp::Ordering::Greater) => r.clone(),
            Some(_) => s,
            None => {
                if s.partial_cmp(&s).is_none() {
                    r.clone()
                } else {
                    s
                }
            }
        },
        ReduceOp::Max => match s.partial_cmp(r) {
            Some(std::cmp::Ordering::Less) => r.clone(),
            Some(_) => s,
            None => {
                if s.partial_cmp(&s).is_none() {
                    r.clone()
                } else {
                    s
                }
            }
        },
    }
}

fn small_integer<K: Field>(k: &K) -> Option<i64> {
    let x = k.to_f64();
    if x.fract() == 0.0 && x.abs() <= POWF_AS_POWI_MAX && K::from_i64(x as i64) == *k {
        Some(x as i64)
    } else {
        None
    }
}
