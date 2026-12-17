//! The one structural analysis: a value per node of a cone, a leaf's from
//! the caller, every other node's the join of its operands', through a call
//! the join of the arguments its output reads. Support, dependence and the
//! sparsity of a Jacobian are this with a different leaf and a different way
//! through calls.
//!
//! What an output of a function reads is found once per function, per way
//! through and per set of its parameters that carry a value (the moving
//! ones): a call that passes a value in a few arguments of hundreds asks
//! only about those few.

use std::rc::Rc;

use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Through {
    Reads,
    Carries,
}

pub(crate) trait Join: Clone {
    fn bottom() -> Self;
    fn is_bottom(&self) -> bool;
    fn join(&mut self, other: &Self);
    /// The join of `parts`, at once (a set merges them in one pass, not
    /// one operand after the other).
    fn join_all<'a>(parts: impl Iterator<Item = &'a Self>) -> Self
    where
        Self: 'a,
    {
        let mut v = Self::bottom();
        for p in parts {
            v.join(p);
        }
        v
    }
}

impl Join for bool {
    fn bottom() -> bool {
        false
    }
    fn is_bottom(&self) -> bool {
        !*self
    }
    fn join(&mut self, other: &bool) {
        *self |= *other;
    }
}

#[derive(Clone, Default, Debug)]
pub(crate) struct Set(Ids);

#[derive(Clone, Default, Debug)]
enum Ids {
    #[default]
    Empty,
    One(u32),
    Sorted(Rc<[u32]>),
    Bits(Rc<[u64]>),
}

impl PartialEq for Set {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

use crate::constants::{BITS_MAX, BITS_MIN_LEN};

const BITS_PER_WORD: usize = u64::BITS as usize;

fn iter_bits(bits: &[u64]) -> impl Iterator<Item = u32> + '_ {
    bits.iter().enumerate().flat_map(|(i, &w)| {
        let mut w = w;
        std::iter::from_fn(move || {
            (w != 0).then(|| {
                let b = w.trailing_zeros();
                w &= w - 1;
                i as u32 * u64::BITS + b
            })
        })
    })
}

fn set_bit(bits: &mut Vec<u64>, k: u32) {
    let w = k as usize / BITS_PER_WORD;
    if bits.len() <= w {
        bits.resize(w + 1, 0);
    }
    bits[w] |= 1u64 << (k % u64::BITS);
}

impl Set {
    pub(crate) fn one(k: u32) -> Set {
        Set(Ids::One(k))
    }

    pub(crate) fn contains(&self, k: u32) -> bool {
        match &self.0 {
            Ids::Empty => false,
            Ids::One(x) => *x == k,
            Ids::Bits(w) => w
                .get(k as usize / BITS_PER_WORD)
                .is_some_and(|&b| b >> (k % u64::BITS) & 1 == 1),
            Ids::Sorted(v) => v.binary_search(&k).is_ok(),
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        let (one, bits, sorted): (Option<u32>, &[u64], &[u32]) = match &self.0 {
            Ids::Empty => (None, &[], &[]),
            Ids::One(k) => (Some(*k), &[], &[]),
            Ids::Bits(w) => (None, w, &[]),
            Ids::Sorted(v) => (None, &[], v),
        };
        one.into_iter()
            .chain(iter_bits(bits))
            .chain(sorted.iter().copied())
    }
}

impl Join for Set {
    fn join_all<'a>(parts: impl Iterator<Item = &'a Set>) -> Set {
        let mut first: Option<&Set> = None;
        let (mut bits, mut sorted): (Vec<u64>, Vec<u32>) = (Vec::new(), Vec::new());
        let add = |p: &Set, bits: &mut Vec<u64>, sorted: &mut Vec<u32>| match &p.0 {
            Ids::Empty => {}
            Ids::One(k) => sorted.push(*k),
            Ids::Sorted(v) => sorted.extend_from_slice(v),
            Ids::Bits(w) => {
                if bits.len() < w.len() {
                    bits.resize(w.len(), 0);
                }
                bits.iter_mut().zip(w.iter()).for_each(|(a, &b)| *a |= b);
            }
        };
        let mut many = false;
        for p in parts.filter(|p| !p.is_bottom()) {
            match first {
                None => first = Some(p),
                Some(f) => {
                    if !many {
                        add(f, &mut bits, &mut sorted);
                        many = true;
                    }
                    add(p, &mut bits, &mut sorted);
                }
            }
        }
        if !many {
            return first.cloned().unwrap_or_default();
        }
        if !bits.is_empty() {
            if sorted.iter().all(|&k| (k as usize) < BITS_MAX) {
                for &k in &sorted {
                    set_bit(&mut bits, k);
                }
                return Set(Ids::Bits(bits.into()));
            }
            sorted.extend(iter_bits(&bits));
            sorted.sort_unstable();
            sorted.dedup();
            return Set(Ids::Sorted(sorted.into()));
        }
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() == 1 {
            return Set(Ids::One(sorted[0]));
        }
        if sorted.len() >= BITS_MIN_LEN && (*sorted.last().unwrap() as usize) < BITS_MAX {
            let max_word = *sorted.last().unwrap() as usize / BITS_PER_WORD;
            let mut bits = vec![0u64; max_word + 1];
            for &k in &sorted {
                bits[k as usize / BITS_PER_WORD] |= 1u64 << (k % u64::BITS);
            }
            return Set(Ids::Bits(bits.into()));
        }
        Set(Ids::Sorted(sorted.into()))
    }
    fn bottom() -> Set {
        Set(Ids::Empty)
    }
    fn is_bottom(&self) -> bool {
        matches!(self.0, Ids::Empty)
    }
    fn join(&mut self, other: &Set) {
        if other.is_bottom() {
            return;
        }
        *self = Set::join_all([&*self, other].into_iter());
    }
}

pub(crate) fn non_diff_prefix(node: &Node) -> usize {
    match node {
        Node::Cmp(..) => 2,
        Node::Select(..) => 1,
        _ => 0,
    }
}

pub(crate) struct Cone {
    pub(crate) nodes: Pooled<Vec<ExprId>>,
    at: NodeTable<u32>,
}

#[derive(Default)]
struct Sites {
    lists: FxHashSet<ArgList>,
    funcs: FxHashSet<FuncId>,
    contexts: FxHashSet<u32>,
}

#[derive(Default)]
struct Walk {
    stack: Vec<(ExprId, bool)>,
    ops: Vec<ExprId>,
}

const VISITED_NOT_FINISHED: u32 = u32::MAX;

impl Cone {
    #[inline]
    pub(crate) fn pos(&self, e: ExprId) -> usize {
        self.at.get(e).expect("a node of the cone") as usize
    }

    #[inline]
    pub(crate) fn try_pos(&self, e: ExprId) -> Option<usize> {
        self.at.get(e).map(|p| p as usize)
    }

    pub(crate) fn in_arena_order(mut self) -> Cone {
        self.nodes.sort_unstable();
        for (k, &e) in self.nodes.iter().enumerate() {
            self.at.set(e, k as u32);
        }
        self
    }
}

pub(crate) struct Flow<V> {
    cone: Cone,
    vals: Vec<V>,
}

impl<V> Flow<V> {
    pub(crate) fn get(&self, e: ExprId) -> &V {
        &self.vals[self.cone.pos(e)]
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (ExprId, &V)> {
        self.cone.nodes.iter().copied().zip(&self.vals)
    }
}

impl<K: Field> Graph<K> {
    pub(crate) fn cone(&self, roots: &[ExprId], call_globals_as_operands: bool) -> Cone {
        let mut sites: Pooled<Sites> = Pooled::take_uncleared();
        let Sites {
            lists,
            funcs,
            contexts,
        } = &mut *sites;
        lists.clear();
        funcs.clear();
        contexts.clear();
        let operands = |e: ExprId, ops: &mut Vec<ExprId>| {
            let mut site = |f: FuncId, c: u32, l: ArgList| {
                if lists.insert(l) {
                    ops.extend_from_slice(self.args(l));
                }
                if c != NO_CONTEXT && contexts.insert(c) {
                    ops.extend_from_slice(self.args(self.contexts[c as usize].exprs));
                }
                if call_globals_as_operands && funcs.insert(f) {
                    ops.extend_from_slice(self.globals_of(f));
                }
            };
            match *self.node(e) {
                Node::Call(o, l) => site(self.output(o).0, self.output_ctx[o.0 as usize], l),
                Node::Scatter(s, t) => {
                    for r in self.scatter_of(s).reads(t) {
                        site(r.func, r.ctx, r.list);
                    }
                }
                ref node => ops.extend_from_slice(&node.operands(&self.arg_pool)),
            }
        };
        self.cone_by(roots, operands, |_| true)
    }

    pub(crate) fn cone_by(
        &self,
        roots: &[ExprId],
        mut operands: impl FnMut(ExprId, &mut Vec<ExprId>),
        enter: impl Fn(ExprId) -> bool,
    ) -> Cone {
        let mut at = NodeTable::new(self.len());
        let mut walk: Pooled<Walk> = Pooled::take_uncleared();
        let Walk { stack, ops } = &mut *walk;
        stack.clear();
        stack.extend(roots.iter().rev().map(|&r| (r, false)));
        let mut nodes: Pooled<Vec<ExprId>> = Pooled::take_uncleared();
        nodes.clear();
        while let Some((e, done)) = stack.pop() {
            if done {
                at.set(e, nodes.len() as u32);
                nodes.push(e);
                continue;
            }
            if at.contains(e) {
                continue;
            }
            at.set(e, VISITED_NOT_FINISHED);
            stack.push((e, true));
            ops.clear();
            operands(e, ops);
            stack.extend(
                (ops.iter().rev())
                    .filter(|&&a| !at.contains(a) && enter(a))
                    .map(|&a| (a, false)),
            );
        }
        Cone { nodes, at }
    }

    pub(crate) fn has_call_in(&self, roots: &[ExprId]) -> bool {
        let mut seen = NodeTable::<u32>::new(self.len());
        let mut stack: Pooled<Vec<ExprId>> = Pooled::take_uncleared();
        stack.clear();
        stack.extend_from_slice(roots);
        while let Some(e) = stack.pop() {
            if seen.contains(e) {
                continue;
            }
            seen.set(e, 1);
            match *self.node(e) {
                Node::Call(..) | Node::Scatter(..) => return true,
                ref node => {
                    for &a in node.operands(&self.arg_pool).iter() {
                        if !seen.contains(a) {
                            stack.push(a);
                        }
                    }
                }
            }
        }
        false
    }

    /// The symbol nodes `f`'s body reads that are not its parameters, its
    /// calls' included, ascending: the globals every call of `f` reads
    /// besides its arguments. A call's operand `p` is its argument `p`, and
    /// past the arguments global `p - arity`.
    pub fn globals(&self, f: FuncId) -> Arc<[ExprId]> {
        self.funcs[f.0 as usize].globals_in(self).exprs.clone()
    }

    pub(crate) fn operand_symbol(&self, f: FuncId, p: u32) -> SymbolId {
        let params = self.funcs[f.0 as usize].params();
        match params.get(p as usize) {
            Some(&s) => s,
            None => self.funcs[f.0 as usize].globals_in(self).symbols[p as usize - params.len()],
        }
    }

    pub(crate) fn call_operand(&self, o: OutputId, l: ArgList, p: u32) -> ExprId {
        self.site_operand(self.output(o).0, self.output_ctx[o.0 as usize], l, p)
    }

    pub(crate) fn site_operand(&self, f: FuncId, ctx: u32, l: ArgList, p: u32) -> ExprId {
        let n = self.funcs[f.0 as usize].params().len();
        if p as usize >= n {
            return self.globals_of(f)[p as usize - n];
        }
        let args = self.args(l);
        match ctx {
            NO_CONTEXT => args[p as usize],
            c => {
                let c = &self.contexts[c as usize];
                c.pick(p as usize, args, self.args(c.exprs))
            }
        }
    }

    pub(crate) fn globals_of(&self, f: FuncId) -> &[ExprId] {
        &self.funcs[f.0 as usize].globals_in(self).exprs
    }

    pub(crate) fn flow<V: Join>(
        &self,
        roots: &[ExprId],
        through: Through,
        leaf: impl Fn(&Node) -> V,
    ) -> Flow<V> {
        let cone = self.cone(roots, true);
        let mut vals: Vec<V> = Vec::with_capacity(cone.nodes.len());
        let mut reads_per_instance: HashMap<(FuncId, u32, ArgList), Arc<[Arc<[u32]>]>> =
            HashMap::default();
        let mut moving: Vec<u32> = Vec::new();
        for &e in cone.nodes.iter() {
            let val = |c: ExprId| &vals[cone.pos(c)];
            let node = *self.node(e);
            let mut output_of_site = |f: FuncId, ctx: u32, l: ArgList, k: u32| -> V {
                let operand = |p: u32| self.site_operand(f, ctx, l, p);
                let site = (f, ctx, l);
                let reads = reads_per_instance.entry(site).or_insert_with(|| {
                    moving.clear();
                    let n_ops = self.funcs[f.0 as usize].params().len() + self.globals_of(f).len();
                    moving.extend((0..n_ops as u32).filter(|&p| !val(operand(p)).is_bottom()));
                    self.reads(f, through, &moving)
                });
                let read = reads.get(k as usize).map_or(&[][..], |r| &r[..]);
                V::join_all(read.iter().map(|&p| val(operand(p))))
            };
            let v = match node {
                Node::Const(_) | Node::Symbol(_) => leaf(&node),
                Node::Call(o, l) => {
                    let (f, k) = self.output(o);
                    output_of_site(f, self.output_ctx[o.0 as usize], l, k)
                }
                Node::Scatter(s, t) => {
                    let terms: Vec<V> = (self.scatter_of(s).reads(t))
                        .map(|r| output_of_site(r.func, r.ctx, r.list, r.out))
                        .collect();
                    V::join_all(terms.iter())
                }
                _ => {
                    let ops = self.operands(e);
                    let skip = if through == Through::Carries {
                        non_diff_prefix(&node)
                    } else {
                        0
                    };
                    V::join_all(ops[skip..].iter().map(|&c| val(c)))
                }
            };
            vals.push(v);
        }
        Flow { cone, vals }
    }

    #[doc(hidden)]
    pub fn reads(&self, f: FuncId, through: Through, moving: &[u32]) -> Arc<[Arc<[u32]>]> {
        let func = &self.funcs[f.0 as usize];
        let outputs = func.outputs();
        let known = func.cached_reads(through, moving);
        let done = known.as_ref().map_or(0, |r| r.len());
        debug_assert!(
            done <= outputs.len(),
            "outputs are only appended, so the cached reads cover a prefix of them"
        );
        if let Some(all) = known.as_ref().filter(|r| r.len() == outputs.len()) {
            return all.clone();
        }
        let index: HashMap<SymbolId, u32> = moving
            .iter()
            .enumerate()
            .map(|(k, &p)| (self.operand_symbol(f, p), k as u32))
            .collect();
        let exprs: Vec<ExprId> = outputs[done..]
            .iter()
            .filter_map(|o| match *o {
                Output::Expr(e) => Some(e),
                _ => None,
            })
            .collect();
        let found = (!moving.is_empty() && !exprs.is_empty()).then(|| {
            self.flow(&exprs, through, |n| match *n {
                Node::Symbol(s) => index.get(&s).map_or(Set::bottom(), |&k| Set::one(k)),
                _ => Set::bottom(),
            })
        });
        let fresh = outputs[done..].iter().map(|o| match *o {
            Output::Zero => Arc::from([]),
            Output::Slot(_) => Arc::from(moving),
            Output::Expr(e) => found.as_ref().map_or(Arc::from([]), |fl| {
                let mut cols: Vec<u32> = fl.get(e).iter().map(|k| moving[k as usize]).collect();
                if !moving.is_sorted() {
                    cols.sort_unstable();
                }
                cols.into()
            }),
        });
        let r: Arc<[Arc<[u32]>]> = known
            .iter()
            .flat_map(|k| k.iter().cloned())
            .chain(fresh)
            .collect();
        func.cache_reads(through, moving, r.clone());
        r
    }
}
