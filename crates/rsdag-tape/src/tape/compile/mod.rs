//! The tape compiler: the reachable forest lowered to instructions, then
//! scheduled, then given slots.
//!
//! Five passes, each reading only what the ones before it produced:
//!
//! 1. `Forest::analyze` (`lower`): reachability, purity for the prolog split,
//!    use counts and the dispatch fusions (`MulAdd`, `Sub`, `Div`).
//! 2. `Forest::lower` (`lower`) + `Program::merge_calls` (`batch`): one
//!    [`Inst`] per node, or one per *kernel*: calls of one body at one call
//!    depth are batched into one call, row dots of one vector into a
//!    matrix-vector or matrix-matrix product, scatter entries into `Sums`, and
//!    composite sites at one call depth run by their [`Plan`] (`plan`).
//! 3. `Program::fuse_accumulators` (`fold`): a product kernel's output whose
//!    one consumer adds, subtracts or negates it is folded by the kernel.
//! 4. `Program::schedule` (`emit`): register-pressure list scheduling over the
//!    instructions, the prolog as a strict first phase.
//! 5. `Program::emit` (`emit`): lifetimes, slots (a kernel's outputs a block
//!    of consecutive slots), and the instruction stream.
//!
//! Passes 1 and 2 serve every tape over one set of roots: a [`Lowered`]
//! program is lowered once, and a tape of some of its roots is a view of it,
//! retaining reachable instructions and narrowing calls before passes 3 to 5.
//! A compiled tape can be lifted back into its program (`Tape::lift`), which
//! is how specialization is compiled.

mod batch;
mod emit;
mod fold;
mod lower;
mod plan;

use std::sync::Arc;

use rustc_hash::FxHashMap as HashMap;

use super::cache::Cache;
use super::calls::Operands;
use super::{Bundle, Op, Tape};
use rsdag_graph::field::Field;
use rsdag_graph::func::FuncId;
use rsdag_graph::graph::Graph;
use rsdag_graph::node::{ArgList, ExprId, SymbolId};

pub(crate) use plan::{Between, Plan};

type Site = (u32, ArgList);
const NO_FUNC: u32 = u32::MAX;
const NO_SITE: u32 = u32::MAX;

impl Tape {
    /// Compile a tape computing `roots`, where `inputs[k]` (passed to
    /// [`eval`](super::Program::eval)) is the value of symbol `input_syms[k]`.
    /// Symbols not listed evaluate to `NaN`.
    ///
    /// A hierarchy is compiled as it stands: a composite function (one whose
    /// body calls others) is lowered once into a template, its instructions
    /// over its operands, and a call of it appends the template with its
    /// operands in their place; no graph is rewritten per instance. The calls
    /// of a leaf function (a device model's body) from every instance then run
    /// as one batch, as in a flat graph. Differentiate and specialize on the
    /// hierarchy first: that work stays on its functions.
    ///
    /// `cache` keeps what the compilation makes of the graph's functions
    /// (their bodies, templates and plans) for the next compilation of the
    /// same graph, whose tapes then share the bodies; a cache serves one
    /// graph.
    pub fn compile<K: Field>(
        ctx: &Graph<K>,
        roots: &[ExprId],
        input_syms: &[SymbolId],
        cache: &Cache,
    ) -> Tape {
        Self::compile_inner(ctx, roots, input_syms, None, cache)
    }

    /// [`compile`](Self::compile) with a prolog split: `pure_inputs[k]` marks
    /// input `k` as solve-constant (a parameter), and every op depending only
    /// on such inputs is scheduled into a *prolog prefix* of the instruction
    /// stream. A Newton loop evaluates the prolog once per parameter binding
    /// ([`eval_prolog`](super::Program::eval_prolog)) and then only the
    /// remainder per iteration ([`eval_main`](super::Program::eval_main));
    /// values crossing the boundary are pinned so iteration-loop slot reuse
    /// cannot clobber them. Plain [`eval`](super::Program::eval) still runs
    /// the whole stream, so the split is invisible to callers that ignore it.
    pub fn compile_split<K: Field>(
        ctx: &Graph<K>,
        roots: &[ExprId],
        input_syms: &[SymbolId],
        pure_inputs: &[bool],
        cache: &Cache,
    ) -> Tape {
        Self::compile_inner(ctx, roots, input_syms, Some(pure_inputs), cache)
    }

    fn compile_inner<K: Field>(
        ctx: &Graph<K>,
        roots: &[ExprId],
        input_syms: &[SymbolId],
        pure_inputs: Option<&[bool]>,
        cache: &Cache,
    ) -> Tape {
        let _s = rsprobe::scope!("compile");
        let program = lower::lower(ctx, roots, input_syms, pure_inputs, cache);
        finish(program, pure_inputs, input_syms.len())
    }
}

fn finish(mut program: Program, pure_inputs: Option<&[bool]>, n_inputs: usize) -> Tape {
    {
        let _s = rsprobe::scope!("fuse");
        program.fuse_accumulators(pure_inputs);
    }
    let order = {
        let _s = rsprobe::scope!("schedule");
        program.schedule()
    };
    let split = pure_inputs.is_some();
    let mut tape = {
        let _s = rsprobe::scope!("emit");
        program.emit(&order, split)
    };
    tape.n_inputs = n_inputs;
    rsprobe::add!("ops", tape.ops.len());
    rsprobe::add!("slots", tape.n_work);
    rsprobe::add!("stages", tape.stages.len());
    rsprobe::add!("regions", tape.regions.len());
    let calls = tape.ops.iter().filter_map(|op| match *op {
        Op::Call { n_groups, .. } => Some(n_groups as usize),
        _ => None,
    });
    rsprobe::add!("instances", calls.sum::<usize>());
    rsprobe::add!(
        "bodies",
        tape.bundles.iter().filter(|b| b.body().is_some()).count()
    );
    tape
}

/// The program of a set of roots over one signature, lowered once (the
/// reachable forest analyzed, its kernels grouped, its templates expanded
/// and their calls merged): the tapes of a system that compute some of the
/// same roots (its residuals; with its Jacobian; with its charges) are views
/// of one program rather than compilations of their own. A view takes the
/// instructions its roots reach, its calls computing only the outputs it
/// reads, and is scheduled and given slots alone. It computes its roots
/// with the operations lowered for all of them: a quotient whose
/// reciprocal another root reads is a product, so a view and
/// [`Tape::compile`] of its roots alone may differ in the last bits.
pub struct Lowered {
    program: Program,
    roots: Vec<ExprId>,
    first_index_of_root: HashMap<ExprId, u32>,
    inputs: Vec<SymbolId>,
    pure_inputs: Option<Vec<bool>>,
}

impl Lowered {
    /// `roots` lowered over the inputs `input_syms`; with `pure_inputs`,
    /// every view split into a prolog as by [`Tape::compile_split`].
    pub fn new<K: Field>(
        ctx: &Graph<K>,
        roots: &[ExprId],
        input_syms: &[SymbolId],
        pure_inputs: Option<&[bool]>,
        cache: &Cache,
    ) -> Lowered {
        let _s = rsprobe::scope!("lowered");
        let program = lower::lower(ctx, roots, input_syms, pure_inputs, cache);
        let mut first_index_of_root: HashMap<ExprId, u32> = HashMap::default();
        for (k, &r) in roots.iter().enumerate() {
            first_index_of_root.entry(r).or_insert(k as u32);
        }
        Lowered {
            program,
            roots: roots.to_vec(),
            first_index_of_root,
            inputs: input_syms.to_vec(),
            pure_inputs: pure_inputs.map(<[bool]>::to_vec),
        }
    }

    /// The roots it was lowered for.
    pub fn roots(&self) -> &[ExprId] {
        &self.roots
    }

    /// Whether it was lowered over the inputs `input_syms`, split by
    /// `pure_inputs`.
    pub fn signature(&self, input_syms: &[SymbolId], pure_inputs: Option<&[bool]>) -> bool {
        self.inputs == input_syms && self.pure_inputs.as_deref() == pure_inputs
    }

    /// Whether a tape of `roots` over that signature is a view of it.
    pub fn serves(
        &self,
        roots: &[ExprId],
        input_syms: &[SymbolId],
        pure_inputs: Option<&[bool]>,
    ) -> bool {
        self.signature(input_syms, pure_inputs)
            && roots
                .iter()
                .all(|r| self.first_index_of_root.contains_key(r))
    }

    /// The tape computing `roots`, each one of the lowered roots.
    pub fn tape<K: Field>(&self, ctx: &Graph<K>, roots: &[ExprId], cache: &Cache) -> Tape {
        cache.check(ctx);
        let _s = rsprobe::scope!("view");
        let mut p = self.program.clone();
        p.roots = (roots.iter())
            .map(|r| {
                self.program.roots
                    [*self.first_index_of_root.get(r).expect("a lowered root") as usize]
            })
            .collect();
        let pure = self.pure_inputs.as_deref();
        {
            let _s = rsprobe::scope!("narrow");
            p.retain_reachable();
            while p.narrow_calls(ctx, pure, cache) {
                p.retain_reachable();
            }
        }
        finish(p, pure, self.inputs.len())
    }
}

#[derive(Clone)]
pub(in crate::tape) struct Inst {
    pub(in crate::tape) kind: Kind,
    // https://github.com/milanofthe/rsdag/issues/241
    pub(in crate::tape) ins: (u32, u32),
    pub(in crate::tape) n_out: u32,
    pub(in crate::tape) pure: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::tape) enum Ref {
    Value(u32, u32),
    Input(u32),
}

#[derive(Clone, Debug)]
pub(in crate::tape) enum Kind {
    Const(f64),
    Add,
    Mul,
    MulAdd,
    Sub,
    Div,
    Neg,
    Powi(i32),
    Unary(rsdag_graph::node::UnaryOp),
    Binary(rsdag_graph::node::BinOp),
    Cmp(rsdag_graph::node::CmpOp),
    Select,
    Reduce(rsdag_graph::node::ReduceOp),
    Dot(u32),
    Call {
        bundle: u32,
        func: u32,
        n_groups: u32,
        n_args: u32,
        reads: Option<Arc<[u32]>>,
        own: Arc<[u32]>,
        stateful: bool,
    },
    CallProlog {
        bundle: u32,
        n_groups: u32,
        n_pure: u32,
        own: Arc<[u32]>,
    },
    Gemv {
        m: u32,
        n: u32,
        acc: Option<Vec<u32>>,
    },
    Gemm {
        m: u32,
        k: u32,
        n: u32,
        acc: Option<Vec<u32>>,
    },
    Sums {
        starts: Arc<[u32]>,
    },
}

#[derive(Clone)]
pub(crate) struct Program {
    pub(in crate::tape) insts: Vec<Inst>,
    pub(in crate::tape) pool: Vec<Ref>,
    pub(in crate::tape) bundles: Vec<Bundle>,
    pub(in crate::tape) roots: Vec<Ref>,
    pub(in crate::tape) placeholder: Option<u32>,
    pub(in crate::tape) state: Option<(Vec<u32>, u32)>,
}

#[derive(Clone)]
struct Table<T> {
    n_groups: u32,
    own: Vec<u32>,
    operands: Vec<T>,
}

impl<T: Copy + PartialEq> Table<T> {
    fn of(n_groups: u32, n_in: u32, at: impl Fn(usize, usize) -> T) -> Self {
        let (own, operands) = Operands::split(n_groups as usize, n_in as usize, at);
        Table {
            n_groups,
            own,
            operands,
        }
    }

    fn columns(&self) -> Operands<'_, T> {
        Operands::of(&self.own, &self.operands, self.n_groups as usize)
    }

    fn select(&self, columns: &[u32]) -> Self {
        let all = self.columns();
        let is_own = |k: &u32| all.own.binary_search(&columns[*k as usize]).is_ok();
        let n = columns.len() as u32;
        let own: Vec<u32> = (0..n).filter(is_own).collect();
        let shared = (0..n).filter(|k| !is_own(k));
        let mut operands: Vec<T> = shared
            .map(|k| all.at(0, columns[k as usize] as usize))
            .collect();
        for g in 0..self.n_groups as usize {
            operands.extend(own.iter().map(|&k| all.at(g, columns[k as usize] as usize)));
        }
        Table {
            n_groups: self.n_groups,
            own,
            operands,
        }
    }

    fn map<U>(&self, f: impl Fn(T) -> U) -> Table<U> {
        Table {
            n_groups: self.n_groups,
            own: self.own.clone(),
            operands: self.operands.iter().map(|&r| f(r)).collect(),
        }
    }
}

impl Program {
    pub(in crate::tape) fn ins(&self, i: usize) -> &[Ref] {
        let (s, l) = self.insts[i].ins;
        &self.pool[s as usize..(s + l) as usize]
    }

    fn operands(&self, i: u32) -> Operands<'_, Ref> {
        let (own, n_groups, stateful) = match &self.insts[i as usize].kind {
            Kind::Call {
                own,
                n_groups,
                stateful,
                ..
            } => (own, *n_groups, *stateful),
            Kind::CallProlog { own, n_groups, .. } => (own, *n_groups, false),
            _ => unreachable!("the operands of a call"),
        };
        let ins = self.ins(i as usize);
        let listed = &ins[..ins.len() - usize::from(stateful)];
        Operands::of(own, listed, n_groups as usize)
    }

    fn prolog_of(&self, i: u32) -> u32 {
        match *self.ins(i as usize).last().expect("a state") {
            Ref::Value(p, 0) => p,
            _ => unreachable!("a stateful call's last operand is its state"),
        }
    }

    fn push(
        &mut self,
        kind: Kind,
        ins: impl IntoIterator<Item = Ref>,
        n_out: u32,
        pure: bool,
    ) -> u32 {
        let start = self.pool.len() as u32;
        self.pool.extend(ins);
        self.insts.push(Inst {
            kind,
            ins: (start, self.pool.len() as u32 - start),
            n_out,
            pure,
        });
        self.insts.len() as u32 - 1
    }

    fn compact(&mut self, dead: &[bool], resolve: impl Fn(Ref) -> Ref) {
        let live: Vec<u32> = (0..self.insts.len() as u32)
            .filter(|&i| !dead[i as usize])
            .collect();
        self.renumber(&live, resolve);
    }

    fn renumber(&mut self, order: &[u32], resolve: impl Fn(Ref) -> Ref) {
        let mut new_index = vec![u32::MAX; self.insts.len()];
        for (k, &i) in order.iter().enumerate() {
            new_index[i as usize] = k as u32;
        }
        let map = |r: Ref| -> Ref {
            match resolve(r) {
                Ref::Value(i, c) => Ref::Value(new_index[i as usize], c),
                r => r,
            }
        };
        let old_pool = std::mem::take(&mut self.pool);
        let mut old = std::mem::take(&mut self.insts);
        self.pool.reserve(old_pool.len());
        self.insts.reserve(order.len());
        for &i in order {
            let taken = Inst {
                kind: Kind::Add,
                ins: (0, 0),
                n_out: 0,
                pure: true,
            };
            let mut inst = std::mem::replace(&mut old[i as usize], taken);
            let (s, l) = inst.ins;
            let start = self.pool.len() as u32;
            self.pool.extend(
                old_pool[s as usize..(s + l) as usize]
                    .iter()
                    .map(|&r| map(r)),
            );
            inst.ins = (start, l);
            self.insts.push(inst);
        }
        for r in self.roots.iter_mut() {
            *r = map(*r);
        }
        self.placeholder = self
            .placeholder
            .map(|i| new_index[i as usize])
            .filter(|&i| i != u32::MAX);
        if let Some((at, _)) = &mut self.state {
            *at = order.iter().map(|&i| at[i as usize]).collect();
        }
    }

    // https://github.com/milanofthe/rsdag/issues/286
    fn operands_first(&self, dead: &[bool], resolve: impl Fn(Ref) -> Ref) -> Vec<u32> {
        let mut placed = dead.to_vec();
        let mut order: Vec<u32> = Vec::with_capacity(self.insts.len());
        let mut stack: Vec<(u32, u32)> = Vec::new();
        for i in 0..self.insts.len() as u32 {
            if placed[i as usize] {
                continue;
            }
            stack.push((i, 0));
            while let Some(&(j, next)) = stack.last() {
                match self.ins(j as usize).get(next as usize) {
                    Some(&r) => {
                        let top = stack.len() - 1;
                        stack[top].1 += 1;
                        if let Ref::Value(o, _) = resolve(r) {
                            if !placed[o as usize] {
                                stack.push((o, 0));
                            }
                        }
                    }
                    None => {
                        placed[j as usize] = true;
                        order.push(j);
                        stack.pop();
                    }
                }
            }
        }
        order
    }

    pub(in crate::tape) fn retain_reachable(&mut self) {
        let m = self.insts.len();
        let mut live = vec![false; m];
        let mut entries_read: Vec<Option<Vec<bool>>> = (self.insts.iter())
            .map(|inst| match inst.kind {
                Kind::Sums { .. } => Some(vec![false; inst.n_out as usize]),
                _ => None,
            })
            .collect();
        let mut newly_read: Vec<Ref> = self.roots.clone();
        if let Some((kept_state_start, _)) = &self.state {
            let placed_in_kept_state = |i: &u32| kept_state_start[*i as usize] != u32::MAX;
            let kept = (0..m as u32).filter(placed_in_kept_state);
            newly_read.extend(
                kept.flat_map(|i| (0..self.insts[i as usize].n_out).map(move |o| Ref::Value(i, o))),
            );
        }
        while let Some(r) = newly_read.pop() {
            let Ref::Value(i, o) = r else {
                continue;
            };
            let first_read = !std::mem::replace(&mut live[i as usize], true);
            let ins = self.ins(i as usize);
            match (&self.insts[i as usize].kind, &mut entries_read[i as usize]) {
                (Kind::Sums { starts }, Some(read)) => {
                    if !std::mem::replace(&mut read[o as usize], true) {
                        let terms = starts[o as usize] as usize..starts[o as usize + 1] as usize;
                        newly_read.extend_from_slice(&ins[terms]);
                    }
                }
                _ if first_read => newly_read.extend_from_slice(ins),
                _ => {}
            }
        }
        let mut entry_now: HashMap<u32, Vec<u32>> = HashMap::default();
        for i in 0..m {
            let Some(read) = entries_read[i]
                .as_ref()
                .filter(|r| live[i] && !r.iter().all(|&e| e))
            else {
                continue;
            };
            let Kind::Sums { starts } = &self.insts[i].kind else {
                unreachable!("only sums count the entries read")
            };
            let (mut terms, mut kept_starts, mut now) = (Vec::new(), vec![0u32], Vec::new());
            for (o, &is_read) in read.iter().enumerate() {
                now.push(kept_starts.len() as u32 - 1);
                if is_read {
                    let of_entry = starts[o] as usize..starts[o + 1] as usize;
                    terms.extend_from_slice(&self.ins(i)[of_entry]);
                    kept_starts.push(terms.len() as u32);
                }
            }
            let start = self.pool.len() as u32;
            self.pool.extend_from_slice(&terms);
            let inst = &mut self.insts[i];
            inst.ins = (start, terms.len() as u32);
            inst.n_out = kept_starts.len() as u32 - 1;
            inst.kind = Kind::Sums {
                starts: kept_starts.into(),
            };
            entry_now.insert(i as u32, now);
        }
        let dead: Vec<bool> = live.iter().map(|&l| !l).collect();
        self.compact(&dead, |r| match r {
            Ref::Value(i, o) => match entry_now.get(&i) {
                Some(now) => Ref::Value(i, now[o as usize]),
                None => r,
            },
            r => r,
        });
    }

    fn narrow_calls<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        pure_inputs: Option<&[bool]>,
        cache: &Cache,
    ) -> bool {
        let mut group_outputs_read: HashMap<u32, Vec<bool>> = HashMap::default();
        let mut between: HashMap<u32, Arc<Between>> = HashMap::default();
        {
            let known = cache.between.lock().unwrap();
            for (i, inst) in self.insts.iter().enumerate() {
                if let Kind::Call {
                    bundle,
                    func,
                    n_groups,
                    ..
                } = inst.kind
                {
                    let called = &self.bundles[bundle as usize];
                    let body = (known.get(&Bundle::address(called)))
                        .filter(|body| body.bundle.same(called));
                    if let Some(body) = body.filter(|_| func == NO_FUNC) {
                        between.insert(i as u32, body.clone());
                    }
                    if func != NO_FUNC || body.is_some() {
                        group_outputs_read
                            .insert(i as u32, vec![false; (inst.n_out / n_groups) as usize]);
                    }
                }
            }
        }
        if group_outputs_read.is_empty() {
            return false;
        }
        let m = self.insts.len();
        for &r in self.pool.iter().chain(&self.roots) {
            if let Ref::Value(j, o) = r {
                if let Some(u) = group_outputs_read.get_mut(&j) {
                    let w = u.len();
                    u[o as usize % w] = true;
                }
            }
        }
        let mut calls: Vec<(u32, Vec<bool>)> = group_outputs_read.into_iter().collect();
        calls.sort_unstable_by_key(|c| c.0);
        let mut dead = vec![false; m];
        let mut moved: HashMap<u32, (u32, u32, Vec<u32>)> = HashMap::default();
        let mut a_body_between_reads_less = false;
        for (i, used) in calls {
            if used.iter().all(|&u| u) {
                continue;
            }
            let Kind::Call {
                bundle,
                func,
                n_args,
                ..
            } = self.insts[i as usize].kind
            else {
                unreachable!()
            };
            let (new_bundle, new_func, select_inputs, slots, w_old) =
                if let Some(body) = between.get(&i) {
                    let narrowed = body.narrowed(&used);
                    a_body_between_reads_less |= narrowed.inputs.len() < n_args as usize;
                    (
                        narrowed.bundle.clone(),
                        NO_FUNC,
                        Some(narrowed.inputs.clone()),
                        narrowed.slots.clone(),
                        used.len() as u32,
                    )
                } else {
                    let old = self.bundles[bundle as usize].clone();
                    let Some(outs) = cache.slot_outputs(FuncId(func), &old) else {
                        continue;
                    };
                    let needed: Vec<u32> = (used.iter().zip(&outs))
                        .filter(|(&u, _)| u)
                        .map(|(_, &k)| k)
                        .collect();
                    let body = cache.body_exact(ctx, FuncId(func), &needed);
                    if body.bundle.same(&old) {
                        continue;
                    }
                    let slots: Vec<u32> = outs
                        .iter()
                        .map(|&k| {
                            body.slot_of
                                .get(k as usize)
                                .copied()
                                .flatten()
                                .unwrap_or(u32::MAX)
                        })
                        .collect();
                    (body.bundle, func, None, slots, outs.len() as u32)
                };
            let (whole_args, prolog) = self.whole_args(i);
            let unread = self.unread(&whole_args.operands);
            let args = match select_inputs {
                Some(inputs) => whole_args.select(&inputs).map(|r| r.unwrap_or(unread)),
                None => whole_args.map(|r| r.unwrap_or(unread)),
            };
            if let Some(p) = prolog {
                dead[p as usize] = true;
            }
            dead[i as usize] = true;
            let pure = self.insts[i as usize].pure;
            let at_bundle = self.bundle_index(&new_bundle);
            let at = self.call((at_bundle, new_func), &args, pure, pure_inputs);
            moved.insert(i, (at, w_old, slots));
        }
        if moved.is_empty() {
            return false;
        }
        dead.resize(self.insts.len(), false);
        let width = |at: u32| -> u32 {
            match self.insts[at as usize].kind {
                Kind::Call { n_groups, .. } => self.insts[at as usize].n_out / n_groups,
                _ => unreachable!(),
            }
        };
        let widths: HashMap<u32, u32> = moved.values().map(|&(at, _, _)| (at, width(at))).collect();
        self.compact(&dead, |r| match r {
            Ref::Value(i, o) => match moved.get(&i) {
                Some((at, w_old, slots)) => {
                    let (g, s) = (o / w_old, o % w_old);
                    let slot = slots[s as usize];
                    debug_assert!(slot != u32::MAX, "a read output the body carries");
                    Ref::Value(*at, g * widths[at] + slot)
                }
                None => r,
            },
            r => r,
        });
        a_body_between_reads_less
    }

    fn bundle_index(&mut self, b: &Bundle) -> u32 {
        match self.bundles.iter().position(|x| x.same(b)) {
            Some(k) => k as u32,
            None => {
                self.bundles.push(b.clone());
                self.bundles.len() as u32 - 1
            }
        }
    }

    fn unread(&mut self, args: &[Option<Ref>]) -> Ref {
        let (first, some_unread) = (args.iter().flatten().next(), args.contains(&None));
        match (first, some_unread) {
            (Some(&any), false) => any,
            _ => Ref::Value(self.push(Kind::Const(f64::NAN), [], 1, true), 0),
        }
    }

    fn is_pure(&self, r: Ref, pure_inputs: Option<&[bool]>) -> bool {
        match r {
            Ref::Value(j, _) => self.insts[j as usize].pure,
            Ref::Input(k) => pure_inputs.is_some_and(|m| m.get(k as usize) == Some(&true)),
        }
    }

    fn whole_args(&self, i: u32) -> (Table<Option<Ref>>, Option<u32>) {
        let Kind::Call {
            bundle,
            n_groups,
            n_args,
            ref reads,
            stateful,
            ..
        } = self.insts[i as usize].kind
        else {
            unreachable!("the arguments of a call")
        };
        let mask = self.bundles[bundle as usize].pure_args();
        let prolog = stateful.then(|| self.prolog_of(i));
        enum From {
            List(usize),
            Prolog(usize),
            NoPhaseReadsIt,
        }
        let mut from: Vec<From> = Vec::with_capacity(n_args as usize);
        let mut rank = 0;
        let mut at_read: Vec<Option<usize>> = vec![None; n_args as usize];
        if let Some(r) = reads {
            for (k, &q) in r.iter().enumerate() {
                at_read[q as usize] = Some(k);
            }
        }
        for p in 0..n_args as usize {
            let pure = mask.get(p) == Some(&true);
            from.push(match (reads, at_read[p]) {
                (None, _) => From::List(p),
                (Some(_), Some(k)) => From::List(k),
                (Some(_), None) if pure => From::Prolog(rank),
                (Some(_), None) => From::NoPhaseReadsIt,
            });
            rank += usize::from(pure);
        }
        let (main, pure) = (self.operands(i), prolog.map(|p| self.operands(p)));
        let whole_args = Table::of(n_groups, n_args, |g, p| match from[p] {
            From::List(k) => Some(main.at(g, k)),
            From::Prolog(k) => pure.map(|pure| pure.at(g, k)),
            From::NoPhaseReadsIt => None,
        });
        (whole_args, prolog)
    }
}
