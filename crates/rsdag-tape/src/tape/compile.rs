//! The tape compiler: the reachable forest lowered to instructions, then
//! scheduled, then given slots.
//!
//! Five passes, each reading only what the ones before it produced:
//!
//! 1. [`Forest::analyze`]: reachability, purity for the prolog split, use
//!    counts and the dispatch fusions (`MulAdd`, `Sub`, `Div`).
//! 2. [`Forest::lower`]: one [`Inst`] per node, or one per *kernel*: the
//!    calls of a function with distinct argument lists at one call depth
//!    are one batched call, the row dots of one vector one matrix-vector
//!    product, the components of one dense system one solve. A kernel is
//!    an instruction with several outputs; the nodes it stands for are its
//!    output values. Leaves are operands, never instructions: an input is
//!    read where it is used, a constant is an instruction of its own. The
//!    sites of a composite function at one call depth run by its [`Plan`]:
//!    its constants once, then its stages in order, each one instruction
//!    over all the sites. A stage is a call or a sum of the function's
//!    template, or the instructions between them at one call depth and
//!    purity as a body of their own ([`Between`]), called once per site. A
//!    single site of a composite function appends the template in place.
//! 3. [`Program::fuse_accumulators`]: a product kernel's output whose one
//!    consumer adds, subtracts or negates it is folded by the kernel.
//! 4. [`Program::schedule`]: register-pressure list scheduling over the
//!    instructions, the prolog as a strict first phase.
//! 5. [`Program::emit`]: lifetimes, slots (a kernel's outputs a block of
//!    consecutive slots), and the instruction stream.
//!
//! Passes 1 and 2 serve every tape over one set of roots: a [`Lowered`]
//! program is lowered once, and a tape of some of its roots is a view of
//! it, the instructions those roots reach, its sums the entries read and
//! its calls computing the outputs read ([`Program::retain_reachable`],
//! [`Program::narrow_calls`]), then passes 3 to 5 alone. A body between
//! the calls of a plan is kept as the program it was built from, so a view
//! that reads some of its outputs calls the body of those alone, which
//! reads fewer of the calls before it in turn.
//!
//! A compiled tape can be lifted back into its program ([`Tape::lift`]),
//! which is how a transform of a tape (a specialization) is compiled.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet, FxHasher};

use super::cache::{Body, Cache};
use super::calls::Operands;
use super::topo::Topo;
use super::Bundle;
use super::{input_index, Accum, Fold, Op, Region, Src, Tape, INPUT};
use rsdag_graph::field::Field;
use rsdag_graph::func::{FuncId, Output};
use rsdag_graph::graph::Graph;
use rsdag_graph::graph::NO_CONTEXT;
use rsdag_graph::node::{ArgList, ExprId, Node, SymbolId};

type Site = (u32, ArgList);
use crate::constants::{GEMV_MIN_ROWS, INLINE_MAX_OPS, PIECE_OPS, PLACE_MIN_RUN, REGION_MIN_OPS};
use rsdag_graph::constants::{SOLVE_BATCH_MAX_K, SOLVE_BATCH_MAX_N};

fn split_state(o: &[u32], stateful: bool) -> (&[u32], u32) {
    match (stateful, o.split_last()) {
        (true, Some((&state, args))) => (args, state),
        _ => (o, super::NO_STATE),
    }
}

fn through_folded_consumers(alias: &HashMap<u32, Ref>, mut r: Ref) -> Ref {
    while let Ref::Value(i, _) = r {
        match alias.get(&i) {
            Some(&to) => r = to,
            None => break,
        }
    }
    r
}

impl Tape {
    /// Compile a tape computing `roots`, where `inputs[k]` (passed to
    /// [`eval`](super::Program::eval)) is the value of symbol `input_syms[k]`. Symbols not
    /// listed evaluate to `NaN`.
    ///
    /// A hierarchy is compiled as it stands: a composite function (one
    /// whose body calls others) is lowered once into a template, its
    /// instructions over its operands, and a call of it appends the
    /// template with its operands in their place; no graph is rewritten
    /// per instance. The calls of a leaf function (a device model's body)
    /// from every instance then run as one batch, as in a flat graph.
    /// Differentiate and specialize on the hierarchy first: that work stays
    /// on its functions.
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
    /// ([`eval_prolog`](super::Program::eval_prolog)) and then only the remainder per
    /// iteration ([`eval_main`](super::Program::eval_main)); values crossing the boundary
    /// are pinned so iteration-loop slot reuse cannot clobber them. Plain
    /// [`eval`](super::Program::eval) still runs the whole stream, so the split is
    /// invisible to callers that ignore it.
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
        let program = lower(ctx, roots, input_syms, pure_inputs, cache);
        finish(program, pure_inputs, input_syms.len())
    }
}

fn lower<K: Field>(
    ctx: &Graph<K>,
    roots: &[ExprId],
    input_syms: &[SymbolId],
    pure_inputs: Option<&[bool]>,
    cache: &Cache,
) -> Program {
    cache.check(ctx);
    let forest = {
        let _s = rsprobe::scope!("analyze");
        Forest::analyze(ctx, roots, input_syms, pure_inputs)
    };
    rsprobe::add!("nodes", forest.base.len());
    let mut templates = Templates {
        cache,
        expanded_leaf_calls_apart: false,
    };
    let mut program = {
        let _s = rsprobe::scope!("lower");
        forest.lower(ctx, roots, &mut templates)
    };
    if templates.expanded_leaf_calls_apart {
        let _s = rsprobe::scope!("merge");
        program.merge_calls();
    }
    program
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
        let program = lower(ctx, roots, input_syms, pure_inputs, cache);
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

// https://github.com/milanofthe/rsdag/issues/241
#[derive(Default)]
struct Scratch {
    generation: u32,
    seen: Vec<u32>,
    pos: Vec<u32>,
    input_seen: Vec<u32>,
    input: Vec<u32>,
}

impl Scratch {
    fn take(n_nodes: usize, n_symbols: usize) -> Scratch {
        let mut t = rsdag_graph::scratch::Pooled::<Scratch>::take_uncleared().into_inner();
        t.generation = t.generation.wrapping_add(1);
        let generation_wrapped = t.generation == 0;
        if generation_wrapped {
            t.seen.fill(0);
            t.input_seen.fill(0);
            t.generation = 1;
        }
        if t.seen.len() < n_nodes {
            t.seen.resize(n_nodes, 0);
            t.pos.resize(n_nodes, u32::MAX);
        }
        if t.input_seen.len() < n_symbols {
            t.input_seen.resize(n_symbols, 0);
            t.input.resize(n_symbols, u32::MAX);
        }
        t
    }

    #[inline]
    fn mark(&mut self, e: ExprId) -> bool {
        let k = e.0 as usize;
        let fresh = self.seen[k] != self.generation;
        self.seen[k] = self.generation;
        fresh
    }

    fn set_input(&mut self, s: SymbolId, k: u32) {
        if let Some(slot) = self.input.get_mut(s.0 as usize) {
            *slot = k;
            self.input_seen[s.0 as usize] = self.generation;
        }
    }

    #[inline]
    fn input(&self, s: SymbolId) -> Option<u32> {
        let k = s.0 as usize;
        (self.input_seen.get(k) == Some(&self.generation)).then(|| self.input[k])
    }
}

impl Drop for Forest {
    fn drop(&mut self) {
        let t = std::mem::take(&mut self.tables);
        rsdag_graph::scratch::Pooled::give(t);
    }
}

struct Forest {
    base: Vec<ExprId>,
    tables: Scratch,
    pure: Vec<bool>,
    fused_into: Vec<Option<u32>>,
    pure_inputs: Option<Vec<bool>>,
    extended_call_operands: HashMap<(u32, Site), Vec<ExprId>>,
}

#[derive(Clone)]
pub(super) struct Inst {
    pub(super) kind: Kind,
    // https://github.com/milanofthe/rsdag/issues/241
    pub(super) ins: (u32, u32),
    pub(super) n_out: u32,
    pub(super) pure: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Ref {
    Value(u32, u32),
    Input(u32),
}

#[derive(Clone, Debug)]
pub(super) enum Kind {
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
    Solve {
        n: u32,
        k: u32,
        count: u32,
    },
    Sums {
        starts: Arc<[u32]>,
    },
}

pub(super) const NO_FUNC: u32 = u32::MAX;
const NO_SITE: u32 = u32::MAX;

#[derive(Clone)]
pub(crate) struct Program {
    pub(super) insts: Vec<Inst>,
    pub(super) pool: Vec<Ref>,
    pub(super) bundles: Vec<Bundle>,
    pub(super) roots: Vec<Ref>,
    pub(super) placeholder: Option<u32>,
    pub(super) state: Option<(Vec<u32>, u32)>,
}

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
    pub(super) fn ins(&self, i: usize) -> &[Ref] {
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

    fn fold_hints(&self, uses: &HashMap<(u32, u32), (u32, u32)>) -> Vec<(u32, u32)> {
        let mut hints: Vec<(u32, u32)> = Vec::new();
        for (&(k, c), &(count, j)) in uses {
            if count != 1 || j == u32::MAX {
                continue;
            }
            let this = Ref::Value(k, c);
            let ins = self.ins(j as usize);
            let other = match self.insts[j as usize].kind {
                Kind::Sub if ins[1] == this => ins[0],
                Kind::Add if ins[0] == this => ins[1],
                Kind::Add => ins[0],
                _ => continue,
            };
            if let Ref::Value(x, _) = other {
                let reads_kernel = |r: &Ref| matches!(*r, Ref::Value(y, _) if y == k);
                let is_or_reads_kernel_output =
                    x == k || self.ins(x as usize).iter().any(reads_kernel);
                if !is_or_reads_kernel_output {
                    hints.push((x, k));
                }
            }
        }
        hints.sort_unstable();
        hints.dedup();
        hints
    }

    fn fuse_accumulators(&mut self, pure_inputs: Option<&[bool]>) {
        let m = self.insts.len();
        let kernels: Vec<usize> = (0..m)
            .filter(|&i| {
                matches!(
                    self.insts[i].kind,
                    Kind::Gemv { acc: None, .. } | Kind::Gemm { acc: None, .. }
                )
            })
            .collect();
        if kernels.is_empty() {
            return;
        }
        let mut is_kernel: Vec<bool> = (self.insts.iter())
            .map(|inst| matches!(inst.kind, Kind::Gemv { .. } | Kind::Gemm { .. }))
            .collect();
        let mut uses: HashMap<(u32, u32), (u32, u32)> = HashMap::default();
        for j in 0..m {
            for r in self.ins(j) {
                if let Ref::Value(i, c) = *r {
                    if is_kernel[i as usize] {
                        let e = uses.entry((i, c)).or_insert((0, j as u32));
                        e.0 += 1;
                        e.1 = j as u32;
                    }
                }
            }
        }
        for r in &self.roots {
            if let Ref::Value(i, c) = *r {
                uses.entry((i, c)).or_insert((0, u32::MAX)).0 += 2;
            }
        }
        let input_pure =
            |k: u32| pure_inputs.is_some_and(|p| p.get(k as usize).copied().unwrap_or(true));
        let mut alias: HashMap<u32, Ref> = HashMap::default();
        let mut dead = vec![false; m];
        let mut topo: Option<Topo> = None;
        let mut unread_placeholder: Option<Ref> = None;
        for &k in &kernels {
            let n_out = self.insts[k].n_out;
            let kernel_pure = self.insts[k].pure;
            let mut codes: Vec<u32> = vec![Fold::PLAIN.0; n_out as usize];
            let placeholder = *unread_placeholder.get_or_insert_with(|| {
                self.insts.push(Inst {
                    kind: Kind::Const(f64::NAN),
                    ins: (self.pool.len() as u32, 0),
                    n_out: 1,
                    pure: true,
                });
                dead.push(false);
                is_kernel.push(false);
                self.placeholder = Some(self.insts.len() as u32 - 1);
                Ref::Value(self.insts.len() as u32 - 1, 0)
            });
            let mut accs: Vec<Ref> = vec![placeholder; n_out as usize];
            let mut fused_output_consumer: Vec<(u32, u32)> = Vec::new();
            let mut taken_accumulators: Vec<u32> = Vec::new();
            let mut read_as_self_accumulator = vec![false; n_out as usize];
            for c in 0..n_out {
                let Some(&(count, j)) = uses.get(&(k as u32, c)) else {
                    continue;
                };
                let single_live_consumer = count == 1 && !dead[j as usize];
                if !single_live_consumer || read_as_self_accumulator[c as usize] {
                    continue;
                }
                let this = Ref::Value(k as u32, c);
                let ins = self.ins(j as usize);
                let (code, acc) = match self.insts[j as usize].kind {
                    Kind::Sub if ins[1] == this => (Fold::SUB.0, ins[0]),
                    Kind::Neg => (Fold::NEG.0, placeholder),
                    Kind::Add => (Fold::ADD.0, if ins[0] == this { ins[1] } else { ins[0] }),
                    _ => continue,
                };
                let acc = through_folded_consumers(&alias, acc);
                let (code, acc) = match acc {
                    Ref::Value(i, c2) if i as usize == k && code != Fold::NEG.0 => {
                        let other_output_stays_plain =
                            c2 != c && codes[c2 as usize] == Fold::PLAIN.0;
                        if !other_output_stays_plain {
                            continue;
                        }
                        read_as_self_accumulator[c2 as usize] = true;
                        (code | Fold::SELF | (c2 << Fold::SELF_SHIFT), placeholder)
                    }
                    Ref::Value(i, _) if code != Fold::NEG.0 => {
                        if kernel_pure && !self.insts[i as usize].pure {
                            continue;
                        }
                        let lowering_order_puts_acc_first = (i as usize) < k;
                        let acc_independent_of_kernel = match topo.as_mut() {
                            Some(t) => t.read(self, k as u32, i),
                            None if lowering_order_puts_acc_first => true,
                            None => {
                                let hints = self.fold_hints(&uses);
                                topo.insert(Topo::new(
                                    self,
                                    &is_kernel,
                                    &hints,
                                    k as u32,
                                    &taken_accumulators,
                                ))
                                .read(self, k as u32, i)
                            }
                        };
                        if !acc_independent_of_kernel {
                            continue;
                        }
                        taken_accumulators.push(i);
                        (code, acc)
                    }
                    Ref::Input(i) if code != Fold::NEG.0 => {
                        if kernel_pure && !input_pure(i) {
                            continue;
                        }
                        (code, acc)
                    }
                    _ => (code, placeholder),
                };
                codes[c as usize] = code;
                accs[c as usize] = acc;
                fused_output_consumer.push((c, j));
            }
            if fused_output_consumer.is_empty() {
                continue;
            }
            let start = self.pool.len() as u32;
            let old: Vec<Ref> = self.ins(k).to_vec();
            let len = old.len() as u32 + n_out;
            self.pool.extend(old);
            self.pool.extend(accs);
            let inst = &mut self.insts[k];
            inst.ins = (start, len);
            match &mut inst.kind {
                Kind::Gemv { acc, .. } | Kind::Gemm { acc, .. } => *acc = Some(codes),
                _ => unreachable!(),
            }
            for (c, j) in fused_output_consumer {
                dead[j as usize] = true;
                alias.insert(j, Ref::Value(k as u32, c));
            }
        }
        if alias.is_empty() {
            return;
        }
        self.compact(&dead, |r| through_folded_consumers(&alias, r));
    }

    pub(super) fn compact(&mut self, dead: &[bool], resolve: impl Fn(Ref) -> Ref) {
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

    // https://github.com/milanofthe/rsdag/issues/241
    pub(super) fn merge_calls(&mut self) {
        #[derive(PartialEq, Eq, Hash)]
        struct Key {
            bundle: u32,
            n_args: u32,
            reads: Option<Vec<u32>>,
            stateful: bool,
            pure: bool,
            depth: u32,
        }
        let m = self.insts.len();
        let mut depth = vec![0u32; m];
        for i in 0..m {
            let d = self
                .ins(i)
                .iter()
                .filter_map(|r| match *r {
                    Ref::Value(j, _) => {
                        debug_assert!((j as usize) < i, "operands come before their reader");
                        Some(depth[j as usize])
                    }
                    Ref::Input(_) => None,
                })
                .max()
                .unwrap_or(0);
            depth[i] = d + u32::from(matches!(self.insts[i].kind, Kind::Call { .. }));
        }
        let mut index: HashMap<Key, usize> = HashMap::default();
        let mut groups: Vec<Vec<u32>> = Vec::new();
        for i in 0..m {
            if let Kind::Call {
                bundle,
                n_args,
                ref reads,
                stateful,
                ..
            } = self.insts[i].kind
            {
                let key = Key {
                    bundle,
                    n_args,
                    reads: reads.as_ref().map(|r| r.to_vec()),
                    stateful,
                    pure: self.insts[i].pure,
                    depth: depth[i],
                };
                let g = *index.entry(key).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[g].push(i as u32);
            }
        }
        let mut dead = vec![false; m];
        let mut moved: HashMap<u32, (u32, Vec<u32>, u32)> = HashMap::default();
        for members in groups.iter() {
            let first = &self.insts[members[0] as usize];
            let Kind::Call {
                bundle,
                func,
                n_args,
                ref reads,
                stateful,
                ..
            } = first.kind
            else {
                unreachable!()
            };
            let (reads, pure) = (reads.clone(), first.pure);
            let n_groups_of = |c: u32| match self.insts[c as usize].kind {
                Kind::Call { n_groups, .. } | Kind::CallProlog { n_groups, .. } => {
                    n_groups as usize
                }
                _ => unreachable!(),
            };
            let prolog_of = |c: u32| match *self.ins(c as usize).last().expect("a state") {
                Ref::Value(p, 0) => p,
                _ => unreachable!("a stateful call's last operand is its state"),
            };
            let inst: Vec<(u32, usize)> = (members.iter())
                .flat_map(|&c| (0..n_groups_of(c)).map(move |g| (c, g)))
                .collect();
            let row = |k: usize| {
                let (c, g) = inst[k];
                let pro = stateful.then(|| self.operands(prolog_of(c)).row(g));
                self.operands(c).row(g).chain(pro.into_iter().flatten())
            };
            let hash = |k: usize| {
                let mut h = FxHasher::default();
                row(k).for_each(|r| r.hash(&mut h));
                Some(h.finish())
            };
            let mut first_alike = vec![0usize; inst.len()];
            super::calls::find_rows(
                inst.len(),
                hash,
                |a, b| row(a).eq(row(b)),
                |k, r| first_alike[k] = r,
            );
            let one_call_of_distinct_instances =
                members.len() == 1 && first_alike.iter().enumerate().all(|(k, &r)| r == k);
            if one_call_of_distinct_instances {
                continue;
            }
            let mut kept: Vec<usize> = Vec::new();
            let mut at = vec![0u32; inst.len()];
            for k in 0..inst.len() {
                if first_alike[k] != k {
                    at[k] = at[first_alike[k]];
                    continue;
                }
                at[k] = kept.len() as u32;
                kept.push(k);
            }
            let n_groups = kept.len() as u32;
            let table = |of: &dyn Fn(u32) -> u32| {
                let n_in = self.operands(of(members[0])).n_in() as u32;
                Table::of(n_groups, n_in, |g, j| {
                    let (c, g_in_c) = inst[kept[g]];
                    self.operands(of(c)).at(g_in_c, j)
                })
            };
            let main = table(&|c| c);
            let prolog = stateful.then(|| table(&prolog_of));
            let mut ins = main.operands;
            let state_g = match stateful {
                true => self.bundles[bundle as usize].state_len() as u32,
                false => 0,
            };
            let mut out_g = 0u32;
            let mut from = 0;
            let mut maps = Vec::with_capacity(members.len());
            for &c in members {
                let ng = n_groups_of(c);
                out_g = self.insts[c as usize].n_out / ng as u32;
                if stateful {
                    dead[prolog_of(c) as usize] = true;
                }
                dead[c as usize] = true;
                maps.push((c, at[from..from + ng].to_vec()));
                from += ng;
            }
            if let Some(prolog) = prolog {
                let kind = Kind::CallProlog {
                    bundle,
                    n_groups,
                    n_pure: prolog.columns().n_in() as u32,
                    own: prolog.own.into(),
                };
                let p = self.push(
                    kind,
                    prolog.operands,
                    super::calls::state_block(n_groups, state_g),
                    true,
                );
                ins.push(Ref::Value(p, 0));
            }
            let kind = Kind::Call {
                bundle,
                func,
                n_groups,
                n_args,
                reads,
                own: main.own.into(),
                stateful,
            };
            let at = self.push(kind, ins, n_groups * out_g, pure);
            for (c, map) in maps {
                moved.insert(c, (at, map, out_g));
            }
        }
        dead.resize(self.insts.len(), false);
        let resolve = |r: Ref| match r {
            Ref::Value(i, o) => match moved.get(&i) {
                Some(&(at, ref map, w)) => Ref::Value(at, map[(o / w) as usize] * w + o % w),
                None => r,
            },
            r => r,
        };
        let order = self.operands_first(&dead, resolve);
        self.renumber(&order, resolve);
    }

    fn push(&mut self, kind: Kind, ins: Vec<Ref>, n_out: u32, pure: bool) -> u32 {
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

    pub(super) fn retain_reachable(&mut self) {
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

    pub(super) fn narrow_calls<K: Field>(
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
        for i in 0..m {
            for r in self.ins(i) {
                if let Ref::Value(j, o) = *r {
                    if let Some(u) = group_outputs_read.get_mut(&j) {
                        let w = u.len();
                        u[o as usize % w] = true;
                    }
                }
            }
        }
        for r in &self.roots {
            if let Ref::Value(j, o) = *r {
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
            if let Some(body) = between.get(&i) {
                let narrowed = body.narrowed(&used);
                let (whole_args, prolog) = self.whole_args(i);
                let unread = self.unread(&whole_args.operands);
                let args = (whole_args.select(&narrowed.inputs)).map(|r| r.unwrap_or(unread));
                a_body_between_reads_less |= narrowed.inputs.len() < n_args as usize;
                if let Some(p) = prolog {
                    dead[p as usize] = true;
                }
                dead[i as usize] = true;
                let pure = self.insts[i as usize].pure;
                let at_bundle = self.bundle_index(&narrowed.bundle);
                let at = self.call((at_bundle, NO_FUNC), &args, pure, pure_inputs);
                moved.insert(i, (at, used.len() as u32, narrowed.slots.clone()));
                continue;
            }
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
            let (whole_args, prolog) = self.whole_args(i);
            let unread = self.unread(&whole_args.operands);
            let whole_args = whole_args.map(|r| r.unwrap_or(unread));
            if let Some(p) = prolog {
                dead[p as usize] = true;
            }
            dead[i as usize] = true;
            let pure = self.insts[i as usize].pure;
            let at_bundle = self.bundle_index(&body.bundle);
            let at = self.call((at_bundle, func), &whole_args, pure, pure_inputs);
            let slots: Vec<u32> = (outs.iter())
                .map(|&k| {
                    body.slot_of
                        .get(k as usize)
                        .copied()
                        .flatten()
                        .unwrap_or(u32::MAX)
                })
                .collect();
            moved.insert(i, (at, outs.len() as u32, slots));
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
}

impl Program {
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
            _ => Ref::Value(self.push(Kind::Const(f64::NAN), Vec::new(), 1, true), 0),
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
        let prolog = stateful.then(|| match own_last(self, i) {
            Ref::Value(p, 0) => p,
            _ => unreachable!("a stateful call's last operand is its state"),
        });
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

    fn call(
        &mut self,
        (bundle, func): (u32, u32),
        args: &Table<Ref>,
        pure: bool,
        pure_inputs: Option<&[bool]>,
    ) -> u32 {
        let b = self.bundles[bundle as usize].clone();
        let (n_groups, all) = (args.n_groups, args.columns());
        let n_args = all.n_in() as u32;
        let mask = b.pure_args();
        let is_pure_where_asked = |(j, r): (u32, Ref)| {
            mask.get(j as usize) != Some(&true) || self.is_pure(r, pure_inputs)
        };
        let own_of = |g: usize| all.own.iter().copied().zip(all.own_row(g).iter().copied());
        let stateful = !pure
            && pure_inputs.is_some()
            && b.state_len() > 0
            && mask.iter().any(|&p| p)
            && mask.len() == n_args as usize
            && all.shared_columns().all(is_pure_where_asked)
            && (0..n_groups as usize).all(|g| own_of(g).all(is_pure_where_asked));
        // https://github.com/milanofthe/rsdag/issues/241
        let reads: Option<Arc<[u32]>> = stateful
            .then(|| b.main_reads())
            .flatten()
            .filter(|r| r.len() < n_args as usize)
            .map(Into::into);
        let main = match &reads {
            None => args.select(&(0..n_args).collect::<Vec<u32>>()),
            Some(r) => args.select(r),
        };
        let mut ins = main.operands;
        if stateful {
            let asked: Vec<u32> = (0..n_args).filter(|&j| mask[j as usize]).collect();
            let prolog = args.select(&asked);
            let kind = Kind::CallProlog {
                bundle,
                n_groups,
                n_pure: asked.len() as u32,
                own: prolog.own.into(),
            };
            let width = super::calls::state_block(n_groups, b.state_len() as u32);
            let prolog = self.push(kind, prolog.operands, width, true);
            ins.push(Ref::Value(prolog, 0));
        }
        let kind = Kind::Call {
            bundle,
            func,
            n_groups,
            n_args,
            reads,
            own: main.own.into(),
            stateful,
        };
        self.push(kind, ins, n_groups * b.n_outputs() as u32, pure)
    }
}

fn own_last(p: &Program, i: u32) -> Ref {
    *p.ins(i as usize).last().expect("an operand")
}

impl Tape {
    // https://github.com/milanofthe/rsdag/issues/241
    pub(super) fn lift(&self) -> Program {
        let m = self.ops.len();
        let mut op_holding_slot = vec![u32::MAX; self.n_work];
        let value = |k: u32, op_holding_slot: &[u32]| -> Ref {
            match input_index(k) {
                Some(j) => Ref::Input(j),
                None => {
                    let j = op_holding_slot[k as usize];
                    Ref::Value(j, k - self.dst[j as usize])
                }
            }
        };
        let placeholder_after_stream = Ref::Value(m as u32, 0);
        let mut uses_placeholder = false;
        let mut insts: Vec<Inst> = Vec::with_capacity(m + 1);
        let mut pool: Vec<Ref> = Vec::with_capacity(self.arg_pool.len() + 2 * m);
        for i in 0..m {
            let start = pool.len();
            self.for_each_operand(i, |k| pool.push(value(k, &op_holding_slot)));
            let width = self.width(i);
            let codes = |acc: Option<Accum>| acc.map(|a| self.pool(a.codes, width).to_vec());
            let kind = match self.ops[i] {
                Op::Const(v) => Kind::Const(v),
                Op::Add(..) => Kind::Add,
                Op::Mul(..) => Kind::Mul,
                Op::MulAdd(..) => Kind::MulAdd,
                Op::Sub(..) => Kind::Sub,
                Op::Div(..) => Kind::Div,
                Op::Neg(_) => Kind::Neg,
                Op::Powi(_, n) => Kind::Powi(n),
                Op::Unary(op, _) => Kind::Unary(op),
                Op::Binary(op, ..) => Kind::Binary(op),
                Op::Cmp(op, ..) => Kind::Cmp(op),
                Op::Select(..) => Kind::Select,
                Op::Reduce(op, ..) => Kind::Reduce(op),
                Op::Dot(_, n) => Kind::Dot(n),
                Op::Call {
                    bundle,
                    start,
                    n_groups,
                    n_args,
                    n_in,
                    reads,
                    state,
                    ..
                } => Kind::Call {
                    bundle,
                    func: NO_FUNC,
                    n_groups,
                    n_args,
                    reads: (reads != super::ALL_ARGS).then(|| self.pool(reads, n_in).into()),
                    own: self.operands(start, n_groups, n_in).own.into(),
                    stateful: state != super::NO_STATE,
                },
                Op::CallProlog {
                    bundle,
                    start,
                    n_groups,
                    n_pure,
                    ..
                } => Kind::CallProlog {
                    bundle,
                    n_groups,
                    n_pure,
                    own: self.operands(start, n_groups, n_pure).own.into(),
                },
                Op::Gemv {
                    m: rows, n, acc, ..
                } => Kind::Gemv {
                    m: rows,
                    n,
                    acc: codes(acc),
                },
                Op::Gemm {
                    m: rows, k, n, acc, ..
                } => Kind::Gemm {
                    m: rows,
                    k,
                    n,
                    acc: codes(acc),
                },
                Op::Solve { n, k, count, .. } => Kind::Solve { n, k, count },
                Op::Sums { counts, n, .. } => Kind::Sums {
                    starts: self.pool(counts, n + 1).into(),
                },
            };
            if let Op::Gemv { acc: Some(a), .. } | Op::Gemm { acc: Some(a), .. } = self.ops[i] {
                if a.c.is_none() {
                    pool.extend(std::iter::repeat_n(
                        placeholder_after_stream,
                        width as usize,
                    ));
                }
                let entries = pool.len() - width as usize;
                for (j, &code) in self.pool(a.codes, width).iter().enumerate() {
                    if !Fold(code).reads_operand() {
                        pool[entries + j] = placeholder_after_stream;
                        uses_placeholder = true;
                    }
                }
            }
            insts.push(Inst {
                kind,
                ins: (start as u32, (pool.len() - start) as u32),
                n_out: width,
                pure: i < self.prolog_ops,
            });
            let d = self.dst[i];
            op_holding_slot[d as usize..(d + width) as usize].fill(i as u32);
        }
        if uses_placeholder {
            insts.push(Inst {
                kind: Kind::Const(f64::NAN),
                ins: (pool.len() as u32, 0),
                n_out: 1,
                pure: true,
            });
        }
        Program {
            insts,
            pool,
            bundles: self.bundles.clone(),
            roots: self
                .outputs
                .iter()
                .map(|&k| value(k, &op_holding_slot))
                .collect(),
            placeholder: uses_placeholder.then_some(m as u32),
            state: None,
        }
    }
}

impl Forest {
    #[inline]
    fn pos(&self, e: ExprId) -> usize {
        self.tables.pos[e.0 as usize] as usize
    }

    #[inline]
    fn input(&self, s: SymbolId) -> Option<u32> {
        self.tables.input(s)
    }

    fn call_ops<'a, K: Field>(&'a self, ctx: &'a Graph<K>, f: u32, site: Site) -> &'a [ExprId] {
        match self.extended_call_operands.get(&(f, site)) {
            Some(ops) => ops,
            None => ctx.args(site.1),
        }
    }

    fn analyze<K: Field>(
        ctx: &Graph<K>,
        roots: &[ExprId],
        input_syms: &[SymbolId],
        pure_inputs: Option<&[bool]>,
    ) -> Forest {
        let mut t = Scratch::take(ctx.len(), ctx.n_symbols());
        for (k, &s) in input_syms.iter().enumerate() {
            t.set_input(s, k as u32);
        }
        let mut base: Vec<ExprId> = Vec::new();
        let mut stack = roots.to_vec();
        let mut walked: HashSet<Site> = HashSet::default();
        let mut ext: HashMap<(u32, Site), Vec<ExprId>> = HashMap::default();
        let mut funcs: HashSet<u32> = HashSet::default();
        while let Some(id) = stack.pop() {
            if !t.mark(id) {
                continue;
            }
            base.push(id);
            let mut walk_site = |f: FuncId, site: Site, stack: &mut Vec<ExprId>| {
                let globals = ctx.globals(f);
                if !globals.is_empty() || site.0 != NO_CONTEXT {
                    ext.entry((f.0, site)).or_insert_with(|| {
                        let mut ops = ctx.site_args(site.0, site.1).into_owned();
                        ops.extend_from_slice(&globals);
                        ops
                    });
                    if funcs.insert(f.0) {
                        stack.extend_from_slice(&globals);
                    }
                }
                if walked.insert(site) {
                    stack.extend_from_slice(&ctx.site_args(site.0, site.1));
                }
            };
            match *ctx.node(id) {
                Node::Call(o, l) => walk_site(ctx.output(o).0, (ctx.context_of(o), l), &mut stack),
                Node::Scatter(s, t) => {
                    for r in ctx.scatter_of(s).reads(t) {
                        walk_site(r.func, (r.ctx, r.list), &mut stack);
                    }
                }
                _ => stack.extend_from_slice(&ctx.operands(id)),
            }
        }
        let call_ops = |f: u32, site: Site| -> &[ExprId] {
            match ext.get(&(f, site)) {
                Some(ops) => ops,
                None => ctx.args(site.1),
            }
        };
        base.sort_unstable_by_key(|e| e.0);
        debug_assert!(
            base.iter()
                .all(|&e| ctx.operands(e).iter().all(|a| a.0 < e.0)),
            "ascending arena ids are a dependency order"
        );
        let m = base.len();
        for (i, id) in base.iter().enumerate() {
            t.pos[id.0 as usize] = i as u32;
        }
        let bpos = &t.pos;
        let bp = |e: ExprId| bpos[e.0 as usize] as usize;

        // https://github.com/milanofthe/rsdag/issues/241
        let mut pure = vec![false; m];
        if let Some(mask) = pure_inputs {
            let mut pure_list: HashMap<(u32, Site), bool> = HashMap::default();
            let mut site_pure = |f: u32, site: Site, pure: &[bool]| {
                *pure_list
                    .entry((f, site))
                    .or_insert_with(|| call_ops(f, site).iter().all(|a| pure[bp(*a)]))
            };
            for (i, id) in base.iter().enumerate() {
                pure[i] = match *ctx.node(*id) {
                    Node::Const(_) => true,
                    Node::Symbol(s) => match t.input(s) {
                        None => true,
                        Some(k) => mask.get(k as usize).copied().unwrap_or(false),
                    },
                    Node::Call(o, l) => {
                        site_pure(ctx.output(o).0 .0, (ctx.context_of(o), l), &pure)
                    }
                    Node::Scatter(s, t) => (ctx.scatter_of(s).reads(t))
                        .all(|r| site_pure(r.func.0, (r.ctx, r.list), &pure)),
                    _ => ctx.operands(*id).iter().all(|a| pure[bp(*a)]),
                };
            }
        }
        let mut is_root = vec![false; m];
        for r in roots {
            is_root[bp(*r)] = true;
        }
        let mut uses = vec![0u32; m];
        walked.clear();
        for id in &base {
            let mut use_site = |site: Site| {
                if walked.insert(site) {
                    for a in ctx.site_args(site.0, site.1).iter() {
                        uses[bp(*a)] += 1;
                    }
                }
            };
            match *ctx.node(*id) {
                Node::Call(o, l) => use_site((ctx.context_of(o), l)),
                Node::Scatter(s, t) => {
                    for r in ctx.scatter_of(s).reads(t) {
                        use_site((r.ctx, r.list));
                    }
                }
                _ => {
                    for a in ctx.operands(*id).iter() {
                        uses[bp(*a)] += 1;
                    }
                }
            }
        }
        // https://github.com/milanofthe/rsdag/issues/241
        let mut fused_into: Vec<Option<u32>> = vec![None; m];
        let single_use =
            |px: usize, fused: &[Option<u32>]| !is_root[px] && uses[px] == 1 && fused[px].is_none();
        for (i, id) in base.iter().enumerate() {
            let at = i as u32;
            match *ctx.node(*id) {
                Node::Mul(a, b) => {
                    // A reciprocal that the prolog computes once is read by
                    // a product in the main phase, not divided there anew.
                    let reciprocal = |x: ExprId, fused: &[Option<u32>]| {
                        matches!(*ctx.node(x), Node::Pow(_, n) if divisor_power(n).is_some())
                            && single_use(bp(x), fused)
                            && pure[bp(x)] == pure[i]
                    };
                    if reciprocal(b, &fused_into) {
                        fused_into[bp(b)] = Some(at);
                    } else if reciprocal(a, &fused_into) {
                        fused_into[bp(a)] = Some(at);
                    }
                }
                Node::Add(a, b) => {
                    let product_or_neg = |x: ExprId, fused: &[Option<u32>]| {
                        let px = bp(x);
                        single_use(px, fused)
                            && match *ctx.node(x) {
                                Node::Neg(_) => true,
                                Node::Mul(y, z) => {
                                    let p = Some(px as u32);
                                    fused[bp(y)] != p && fused[bp(z)] != p
                                }
                                _ => false,
                            }
                    };
                    if product_or_neg(a, &fused_into) {
                        fused_into[bp(a)] = Some(at);
                    } else if product_or_neg(b, &fused_into) {
                        fused_into[bp(b)] = Some(at);
                    }
                }
                _ => {}
            }
        }
        Forest {
            base,
            tables: t,
            pure,
            fused_into,
            pure_inputs: pure_inputs.map(<[bool]>::to_vec),
            extended_call_operands: ext,
        }
    }

    fn mask(&self, ops: &[ExprId]) -> Option<Vec<bool>> {
        (self.pure_inputs.as_ref()).map(|_| ops.iter().map(|&a| self.pure[self.pos(a)]).collect())
    }

    fn site_pure<K: Field>(&self, ctx: &Graph<K>, f: u32, site: Site) -> bool {
        (self.call_ops(ctx, f, site).iter()).all(|&a| self.pure[self.pos(a)])
    }

    fn lower<K: Field>(
        &self,
        ctx: &Graph<K>,
        roots: &[ExprId],
        templates: &mut Templates,
    ) -> Program {
        let calls = self.call_sets(ctx);
        let composite: HashSet<u32> = (calls.sites.iter())
            .map(|&(f, _)| f)
            .filter(|&f| ctx.func(FuncId(f)).composite_in(ctx))
            .collect();
        let inlined = small_leaves(ctx, &calls, &composite);
        let groups = self.groups(ctx, &calls, &composite, &inlined);
        let order = self.unit_order(ctx, roots, &calls, &groups);
        let m = self.base.len();
        let mut lw = Lowering {
            p: Program {
                insts: Vec::with_capacity(m),
                pool: Vec::with_capacity(2 * m),
                bundles: Vec::new(),
                roots: Vec::new(),
                placeholder: None,
                state: None,
            },
            value: vec![None; m],
            site: vec![SiteValue::Unset; calls.sites.len()],
            batches: Vec::new(),
            template_consts_by_bits: HashMap::default(),
        };
        let mut bodies = Bodies {
            cache: templates.cache,
            of: HashMap::default(),
            bundle_idx: HashMap::default(),
        };
        for unit in order {
            match unit {
                Unit::Node(i) => {
                    let materialized_in_its_consumer = self.fused_into[i].is_some();
                    if !materialized_in_its_consumer {
                        self.lower_node(ctx, &mut lw, i);
                    }
                }
                Unit::Group(g) => {
                    let (key, members) = &groups.groups[g];
                    let sites = &groups.sites[g];
                    match key {
                        GroupKey::Composite {
                            func,
                            mask,
                            output_set,
                            ..
                        } => {
                            let of = (*func, *output_set);
                            let plan =
                                templates.plan(ctx, of.0, &calls.sets[of.1 as usize], mask.clone());
                            self.lower_composites(
                                ctx,
                                &mut lw,
                                &mut bodies,
                                &calls,
                                of,
                                &plan,
                                sites,
                            )
                        }
                        _ => {
                            self.lower_group(ctx, &mut lw, &mut bodies, &calls, key, members, sites)
                        }
                    }
                }
                Unit::Site(sid) => {
                    let (f, site) = calls.sites[sid as usize];
                    let set = calls.set_of[sid as usize];
                    if !composite.contains(&f) && !inlined.contains(&f) {
                        self.lower_calls(ctx, &mut lw, &mut bodies, &calls, f, set, &[sid]);
                        continue;
                    }
                    let outs = &calls.sets[set as usize];
                    let ops = self.call_ops(ctx, f, site);
                    let args: Vec<Ref> = ops.iter().map(|&a| self.val(&lw, a)).collect();
                    let mask = self.mask(ops);
                    let t = templates.get(ctx, f, outs, mask);
                    let values = lw.expand(&mut bodies, &t, &args);
                    for &(mi, at) in &calls.members[sid as usize] {
                        lw.value[mi] = Some(values[at as usize]);
                    }
                    lw.site[sid as usize] = SiteValue::Outputs(values);
                }
            }
        }
        lw.p.roots = roots.iter().map(|&r| self.val(&lw, r)).collect();
        lw.p
    }

    fn val(&self, lw: &Lowering, e: ExprId) -> Ref {
        lw.value[self.pos(e)].expect("an operand precedes its consumer")
    }

    fn call_sets<K: Field>(&self, ctx: &Graph<K>) -> CallSets {
        let mut calls = CallSets {
            site_of_node: vec![NO_SITE; self.base.len()],
            ..Default::default()
        };
        let mut nodes: Vec<Vec<(usize, u32)>> = Vec::new();
        let mut parts: Vec<Vec<(rsdag_graph::node::ScatterId, u32)>> = Vec::new();
        let mut outs_of_part: HashMap<(rsdag_graph::node::ScatterId, u32), Vec<u32>> =
            HashMap::default();
        for (i, &id) in self.base.iter().enumerate() {
            match *ctx.node(id) {
                Node::Call(o, l) => {
                    let (f, out) = ctx.output(o);
                    let sid = calls.site_id(f.0, (ctx.context_of(o), l), &mut nodes, &mut parts);
                    nodes[sid as usize].push((i, out));
                    calls.site_of_node[i] = sid;
                }
                Node::Scatter(s, t) => {
                    let scatter = ctx.scatter_of(s);
                    let mut sid_of = calls.scatter_sites.remove(&s).unwrap_or_else(|| {
                        (scatter.parts.iter())
                            .map(|p| vec![NO_SITE; p.sites.len()])
                            .collect()
                    });
                    for r in scatter.reads(t) {
                        let sid = &mut sid_of[r.part as usize][r.site as usize];
                        if *sid == NO_SITE {
                            *sid = calls.site_id(r.func.0, (r.ctx, r.list), &mut nodes, &mut parts);
                            parts[*sid as usize].push((s, r.part));
                        }
                        outs_of_part.entry((s, r.part)).or_default().push(r.out);
                    }
                    calls.scatter_sites.insert(s, sid_of);
                }
                _ => {}
            }
        }
        for outs in outs_of_part.values_mut() {
            outs.sort_unstable();
            outs.dedup();
        }
        type Reads = (u32, Vec<u32>, Vec<(rsdag_graph::node::ScatterId, u32)>);
        let mut set_of_reads: HashMap<Reads, u32> = HashMap::default();
        let mut ids: HashMap<(u32, Vec<u32>), u32> = HashMap::default();
        for (sid, (mut of_nodes, of_parts)) in nodes.into_iter().zip(parts).enumerate() {
            let f = calls.sites[sid].0;
            of_nodes.sort_unstable_by_key(|&(i, out)| (out, i));
            let mut node_outs: Vec<u32> = of_nodes.iter().map(|&(_, out)| out).collect();
            node_outs.dedup();
            let sets = &mut calls.sets;
            let set = *(set_of_reads.entry((f, node_outs, of_parts))).or_insert_with_key(|key| {
                let mut outs = key.1.clone();
                for part in &key.2 {
                    outs.extend_from_slice(&outs_of_part[part]);
                }
                outs.sort_unstable();
                outs.dedup();
                *ids.entry((f, outs)).or_insert_with_key(|(_, outs)| {
                    sets.push(outs.clone());
                    sets.len() as u32 - 1
                })
            });
            let outs = &calls.sets[set as usize];
            let mut members: Vec<(usize, u32)> = (of_nodes.iter())
                .map(|&(i, out)| (i, outs.partition_point(|&o| o < out) as u32))
                .collect();
            members.sort_unstable();
            calls.set_of.push(set);
            calls.members.push(members);
        }
        calls
    }

    fn groups<K: Field>(
        &self,
        ctx: &Graph<K>,
        calls: &CallSets,
        composite: &HashSet<u32>,
        inlined: &HashSet<u32>,
    ) -> Groups {
        let base = &self.base;
        let m = base.len();
        let mut lists: HashMap<u32, Vec<u32>> = HashMap::default();
        for (sid, &(f, _)) in calls.sites.iter().enumerate() {
            lists.entry(f).or_default().push(sid as u32);
        }
        lists.retain(|&f, g| {
            if inlined.contains(&f) {
                return false;
            }
            let width = |&s: &u32| self.call_ops(ctx, f, calls.sites[s as usize].1).len();
            g.len() >= 2 && g.iter().all(|a| width(a) == width(&g[0]))
        });
        let batched = |sid: u32| lists.contains_key(&calls.sites[sid as usize].0);
        let mut rows_of: HashMap<Vec<ExprId>, Vec<usize>> = HashMap::default();
        for (i, &id) in base.iter().enumerate() {
            if let Node::Dot(l) = *ctx.node(id) {
                let (_, x) = ctx.dot_args(l);
                if !x.is_empty() {
                    rows_of.entry(x.to_vec()).or_default().push(i);
                }
            }
        }
        rows_of.retain(|_, rows| rows.len() >= GEMV_MIN_ROWS);
        let mut is_member = vec![false; m];
        for rows in rows_of.values() {
            for &r in rows {
                is_member[r] = true;
            }
        }
        for (i, &id) in base.iter().enumerate() {
            is_member[i] |= match *ctx.node(id) {
                Node::Call(..) => batched(calls.site_of_node[i]),
                Node::Solve(..) => true,
                _ => false,
            };
        }
        let mut depth = vec![0u32; m];
        let mut operand_depth_of_site = vec![u32::MAX; calls.sites.len()];
        let deepest = |depth: &[u32], ops: &[ExprId]| {
            ops.iter().map(|&a| depth[self.pos(a)]).max().unwrap_or(0)
        };
        let mut site_depth = |sid: u32, depth: &[u32]| -> u32 {
            let d = &mut operand_depth_of_site[sid as usize];
            if *d == u32::MAX {
                let (f, site) = calls.sites[sid as usize];
                *d = deepest(depth, self.call_ops(ctx, f, site));
            }
            *d + u32::from(batched(sid))
        };
        for (i, &id) in base.iter().enumerate() {
            depth[i] = match *ctx.node(id) {
                Node::Call(..) => site_depth(calls.site_of_node[i], &depth),
                Node::Scatter(s, t) => {
                    let sid_of = &calls.scatter_sites[&s];
                    (ctx.scatter_of(s).reads(t))
                        .map(|r| site_depth(sid_of[r.part as usize][r.site as usize], &depth))
                        .max()
                        .unwrap_or(0)
                }
                _ => deepest(&depth, &ctx.operands(id)) + u32::from(is_member[i]),
            };
        }
        let mut index: HashMap<GroupKey, usize> = HashMap::default();
        let mut groups: Vec<(GroupKey, Vec<usize>)> = Vec::new();
        let mut sites: Vec<Vec<u32>> = Vec::new();
        let mut batch_of_site: Vec<Option<usize>> = vec![None; calls.sites.len()];
        let mut group =
            |key: GroupKey, groups: &mut Vec<(GroupKey, Vec<usize>)>, sites: &mut Vec<Vec<u32>>| {
                *index.entry(key.clone()).or_insert_with(|| {
                    groups.push((key, Vec::new()));
                    sites.push(Vec::new());
                    groups.len() - 1
                })
            };
        let batch_key = |sid: u32| {
            let (f, site) = calls.sites[sid as usize];
            let depth = operand_depth(&operand_depth_of_site, sid) + 1;
            let output_set = calls.set_of[sid as usize];
            match composite.contains(&f) {
                true => GroupKey::Composite {
                    func: f,
                    depth,
                    mask: self.mask(self.call_ops(ctx, f, site)),
                    output_set,
                },
                false => GroupKey::Call {
                    func: f,
                    depth,
                    pure: self.site_pure(ctx, f, site),
                    output_set,
                },
            }
        };
        for (i, &id) in base.iter().enumerate() {
            let mut join_batch = |sid: u32,
                                  groups: &mut Vec<(GroupKey, Vec<usize>)>,
                                  sites: &mut Vec<Vec<u32>>|
             -> usize {
                let g = group(batch_key(sid), groups, sites);
                if batch_of_site[sid as usize].is_none() {
                    batch_of_site[sid as usize] = Some(g);
                    sites[g].push(sid);
                }
                g
            };
            let key = match *ctx.node(id) {
                Node::Call(..) if is_member[i] => {
                    let g = join_batch(calls.site_of_node[i], &mut groups, &mut sites);
                    groups[g].1.push(i);
                    continue;
                }
                Node::Scatter(s, t) => {
                    let sid_of = &calls.scatter_sites[&s];
                    for r in ctx.scatter_of(s).reads(t) {
                        let sid = sid_of[r.part as usize][r.site as usize];
                        if batched(sid) {
                            join_batch(sid, &mut groups, &mut sites);
                        }
                    }
                    GroupKey::Scatter {
                        id: s,
                        depth: depth[i],
                        pure: self.pure[i],
                    }
                }
                Node::Dot(l) if is_member[i] => GroupKey::Gemv {
                    vector: ctx.dot_args(l).1.to_vec(),
                    depth: depth[i],
                    pure: self.pure[i],
                },
                Node::Solve(l, _) => GroupKey::Solve(l, self.pure[i]),
                _ => continue,
            };
            let g = group(key, &mut groups, &mut sites);
            groups[g].1.push(i);
        }
        self.merge_gemm(ctx, &mut groups);
        self.merge_solves(ctx, &mut groups, &depth);
        self.merge_solve_batches(ctx, &mut groups, &depth);
        let mut kernel_of: Vec<Option<u32>> = vec![None; m];
        for (g, (key, members)) in groups.iter().enumerate() {
            let is_kernel = match key {
                GroupKey::Gemv { .. } => members.len() >= GEMV_MIN_ROWS,
                GroupKey::Call { .. } | GroupKey::Composite { .. } => sites[g].len() >= 2,
                GroupKey::Gemm { .. }
                | GroupKey::Solve(..)
                | GroupKey::SolveMany { .. }
                | GroupKey::SolveBatch(..)
                | GroupKey::Scatter { .. } => true,
            };
            if is_kernel {
                for &i in members {
                    kernel_of[i] = Some(g as u32);
                }
            } else {
                for &sid in &sites[g] {
                    batch_of_site[sid as usize] = None;
                }
            }
        }
        Groups {
            groups,
            sites,
            kernel_of,
            batch_of_site,
        }
    }

    // https://github.com/milanofthe/rsdag/issues/241
    fn merge_gemm<K: Field>(&self, ctx: &Graph<K>, groups: &mut [(GroupKey, Vec<usize>)]) {
        let row_of = |mi: usize| -> &[ExprId] {
            let Node::Dot(l) = *ctx.node(self.base[mi]) else {
                unreachable!()
            };
            ctx.dot_args(l).0
        };
        let row_hash = |mi: usize| -> u64 {
            use std::hash::{Hash, Hasher};
            let mut h = rustc_hash::FxHasher::default();
            row_of(mi).hash(&mut h);
            h.finish()
        };
        let mut by_row_fingerprint: HashMap<(Vec<u64>, u32, bool), Vec<usize>> = HashMap::default();
        for (g, (key, members)) in groups.iter().enumerate() {
            if let GroupKey::Gemv { depth: d, pure, .. } = key {
                if members.len() < GEMV_MIN_ROWS {
                    continue;
                }
                let mut hashes: Vec<u64> = members.iter().map(|&mi| row_hash(mi)).collect();
                hashes.sort_unstable();
                if hashes.windows(2).any(|w| w[0] == w[1]) {
                    continue;
                }
                by_row_fingerprint
                    .entry((hashes, *d, *pure))
                    .or_default()
                    .push(g);
            }
        }
        let mut merged: Vec<Vec<usize>> = by_row_fingerprint
            .into_values()
            .filter(|gs| gs.len() >= 2)
            .collect();
        merged.sort();
        let rows = |g: usize, groups: &[(GroupKey, Vec<usize>)]| -> Vec<Vec<ExprId>> {
            let mut r: Vec<Vec<ExprId>> =
                groups[g].1.iter().map(|&mi| row_of(mi).to_vec()).collect();
            r.sort();
            r
        };
        for gs in merged {
            let first = rows(gs[0], groups);
            let fingerprints_verified = gs[1..].iter().all(|&g| rows(g, groups) == first);
            if !fingerprints_verified {
                continue;
            }
            let xs: Vec<Vec<ExprId>> = gs
                .iter()
                .map(|&g| match &groups[g].0 {
                    GroupKey::Gemv { vector, .. } => vector.clone(),
                    _ => unreachable!(),
                })
                .collect();
            let members: Vec<usize> = gs
                .iter()
                .flat_map(|&g| std::mem::take(&mut groups[g].1))
                .collect();
            groups[gs[0]] = (
                GroupKey::Gemm {
                    sorted_rows: first,
                    vectors: xs,
                },
                members,
            );
        }
    }

    // https://github.com/milanofthe/rsdag/issues/241
    fn merge_solves<K: Field>(
        &self,
        ctx: &Graph<K>,
        groups: &mut [(GroupKey, Vec<usize>)],
        depth: &[u32],
    ) {
        let mut by_matrix: HashMap<(Vec<ExprId>, u32, bool), Vec<usize>> = HashMap::default();
        for (g, (key, members)) in groups.iter().enumerate() {
            if let GroupKey::Solve(l, pure) = key {
                let (n, all) = (Graph::<K>::solve_n(l.len()), ctx.args(*l));
                by_matrix
                    .entry((all[..n * n].to_vec(), depth[members[0]], *pure))
                    .or_default()
                    .push(g);
            }
        }
        let mut merged: Vec<(Vec<usize>, Vec<ExprId>)> = by_matrix
            .into_iter()
            .filter(|(_, gs)| gs.len() >= 2)
            .map(|((a, _, _), gs)| (gs, a))
            .collect();
        merged.sort();
        for (gs, a) in merged {
            debug_assert!(gs.windows(2).all(|w| w[0] < w[1]));
            let lists: Vec<ArgList> = gs
                .iter()
                .map(|&g| match &groups[g].0 {
                    GroupKey::Solve(l, _) => *l,
                    _ => unreachable!(),
                })
                .collect();
            let members: Vec<usize> = gs
                .iter()
                .flat_map(|&g| std::mem::take(&mut groups[g].1))
                .collect();
            groups[gs[0]] = (
                GroupKey::SolveMany {
                    matrix: a,
                    rhs_lists: lists,
                },
                members,
            );
        }
    }

    fn merge_solve_batches<K: Field>(
        &self,
        ctx: &Graph<K>,
        groups: &mut [(GroupKey, Vec<usize>)],
        depth: &[u32],
    ) {
        let system = |key: &GroupKey| -> Option<System> {
            match key {
                GroupKey::Solve(l, _) => {
                    let n = Graph::<K>::solve_n(l.len());
                    Some((ctx.args(*l)[..n * n].to_vec(), vec![*l]))
                }
                GroupKey::SolveMany {
                    matrix,
                    rhs_lists: lists,
                } => Some((matrix.clone(), lists.clone())),
                _ => None,
            }
        };
        let mut by_shape: HashMap<(usize, usize, u32, bool), Vec<usize>> = HashMap::default();
        for (g, (key, members)) in groups.iter().enumerate() {
            let (Some((a, lists)), Some(&first)) = (system(key), members.first()) else {
                continue;
            };
            let n_matrix_entries = a.len();
            if n_matrix_entries > SOLVE_BATCH_MAX_N * SOLVE_BATCH_MAX_N
                || lists.len() > SOLVE_BATCH_MAX_K
            {
                continue;
            }
            by_shape
                .entry((a.len(), lists.len(), depth[first], self.pure[first]))
                .or_default()
                .push(g);
        }
        let mut batches: Vec<Vec<usize>> =
            by_shape.into_values().filter(|gs| gs.len() >= 2).collect();
        batches.sort();
        for gs in batches {
            let systems: Vec<System> = gs.iter().filter_map(|&g| system(&groups[g].0)).collect();
            let members: Vec<usize> = gs
                .iter()
                .flat_map(|&g| std::mem::take(&mut groups[g].1))
                .collect();
            groups[gs[0]] = (GroupKey::SolveBatch(systems), members);
        }
    }

    fn unit_order<K: Field>(
        &self,
        ctx: &Graph<K>,
        roots: &[ExprId],
        calls: &CallSets,
        groups: &Groups,
    ) -> Vec<Unit> {
        let m = self.base.len();
        let n_groups = groups.groups.len();
        let n_units = m + n_groups + calls.sites.len();
        let unit = |u: usize| match u {
            i if i < m => Unit::Node(i),
            g if g < m + n_groups => Unit::Group(g - m),
            s => Unit::Site((s - m - n_groups) as u32),
        };
        let unit_of_site = |sid: u32| match groups.batch_of_site[sid as usize] {
            Some(g) => m + g,
            None => m + n_groups + sid as usize,
        };
        let unit_of = |i: usize| match (groups.kernel_of[i], calls.site_of_node[i]) {
            (Some(g), _) => m + g as usize,
            (None, NO_SITE) => i,
            (None, sid) => unit_of_site(sid),
        };
        // https://github.com/milanofthe/rsdag/issues/241
        let mut last_unit_listing: Vec<u32> = vec![u32::MAX; n_units];
        let mut deps_of_unit = |u: usize, deps: &mut Vec<usize>| {
            deps.clear();
            let mut dep = |d: usize| {
                if last_unit_listing[d] != u as u32 {
                    last_unit_listing[d] = u as u32;
                    deps.push(d);
                }
            };
            let of_site = |sid: u32, dep: &mut dyn FnMut(usize)| {
                let (f, site) = calls.sites[sid as usize];
                for &a in self.call_ops(ctx, f, site) {
                    dep(unit_of(self.pos(a)));
                }
            };
            let of_node = |i: usize, dep: &mut dyn FnMut(usize)| {
                for &a in ctx.operands(self.base[i]).iter() {
                    let pa = self.pos(a);
                    if self.fused_into[pa] == Some(i as u32) {
                        for &x in ctx.operands(a).iter() {
                            dep(unit_of(self.pos(x)));
                        }
                    } else {
                        dep(unit_of(pa));
                    }
                }
            };
            match unit(u) {
                Unit::Node(i) => of_node(i, &mut dep),
                Unit::Site(sid) => of_site(sid, &mut dep),
                Unit::Group(g) => match groups.groups[g].0 {
                    GroupKey::Call { .. } | GroupKey::Composite { .. } => {
                        for &sid in &groups.sites[g] {
                            of_site(sid, &mut dep);
                        }
                    }
                    GroupKey::Scatter { id, .. } => {
                        let sid_of = &calls.scatter_sites[&id];
                        for &mi in &groups.groups[g].1 {
                            let Node::Scatter(_, t) = *ctx.node(self.base[mi]) else {
                                unreachable!("the members of a scatter are its entries")
                            };
                            for r in ctx.scatter_of(id).reads(t) {
                                dep(unit_of_site(sid_of[r.part as usize][r.site as usize]));
                            }
                        }
                    }
                    _ => {
                        for &mi in &groups.groups[g].1 {
                            of_node(mi, &mut dep);
                        }
                    }
                },
            }
        };
        let mut deps: Vec<usize> = Vec::new();
        let mut done = vec![false; n_units];
        let mut order: Vec<Unit> = Vec::with_capacity(m);
        let mut stack: Vec<(usize, bool)> = roots
            .iter()
            .map(|r| (unit_of(self.pos(*r)), false))
            .collect();
        while let Some((u, expanded)) = stack.pop() {
            if done[u] {
                continue;
            }
            if expanded {
                done[u] = true;
                order.push(unit(u));
                continue;
            }
            stack.push((u, true));
            deps_of_unit(u, &mut deps);
            for &d in &deps {
                if !done[d] {
                    stack.push((d, false));
                }
            }
        }
        order
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_group<K: Field>(
        &self,
        ctx: &Graph<K>,
        lw: &mut Lowering,
        bodies: &mut Bodies,
        calls: &CallSets,
        key: &GroupKey,
        members: &[usize],
        sites: &[u32],
    ) {
        let base = &self.base;
        let pure = members.iter().all(|&mi| self.pure[mi]);
        debug_assert!(
            members.iter().all(|&mi| self.pure[mi] == pure),
            "a kernel of pure and impure members would pull pure work out of the prolog"
        );
        let val = |lw: &Lowering, e: ExprId| self.val(lw, e);
        match key {
            GroupKey::Call {
                func, output_set, ..
            } => self.lower_calls(ctx, lw, bodies, calls, *func, *output_set, sites),
            GroupKey::Scatter { id, .. } => {
                self.lower_scatter(ctx, lw, bodies, calls, *id, members)
            }
            GroupKey::Composite { .. } => unreachable!("composite sites lower by their plan"),
            GroupKey::Gemv { vector: x, .. } => {
                let mut ins: Vec<Ref> = Vec::new();
                for &mi in members {
                    let Node::Dot(l) = *ctx.node(base[mi]) else {
                        unreachable!()
                    };
                    ins.extend(ctx.dot_args(l).0.iter().map(|&a| val(lw, a)));
                }
                ins.extend(x.iter().map(|&a| val(lw, a)));
                let kind = Kind::Gemv {
                    m: members.len() as u32,
                    n: x.len() as u32,
                    acc: None,
                };
                let inst = lw.push(kind, ins, members.len() as u32, pure);
                for (r, &mi) in members.iter().enumerate() {
                    lw.value[mi] = Some(Ref::Value(inst, r as u32));
                }
            }
            GroupKey::Gemm {
                sorted_rows: rows,
                vectors: xs,
            } => {
                let (rm, k, cn) = (rows.len(), xs[0].len(), xs.len());
                let ins: Vec<Ref> = rows
                    .iter()
                    .chain(xs)
                    .flat_map(|r| r.iter().map(|&a| val(lw, a)))
                    .collect();
                fn index(set: &[Vec<ExprId>]) -> HashMap<&[ExprId], usize> {
                    set.iter()
                        .enumerate()
                        .map(|(i, r)| (r.as_slice(), i))
                        .collect()
                }
                let (row_index, col_index) = (index(rows), index(xs));
                let kind = Kind::Gemm {
                    m: rm as u32,
                    k: k as u32,
                    n: cn as u32,
                    acc: None,
                };
                let inst = lw.push(kind, ins, (rm * cn) as u32, pure);
                for &mi in members {
                    let Node::Dot(l) = *ctx.node(base[mi]) else {
                        unreachable!()
                    };
                    let (a, x) = ctx.dot_args(l);
                    let (r, c) = (row_index[a], col_index[x]);
                    lw.value[mi] = Some(Ref::Value(inst, (r * cn + c) as u32));
                }
            }
            GroupKey::SolveMany {
                matrix: a,
                rhs_lists: lists,
            } => {
                let n = (a.len() as f64).sqrt() as u32;
                let k = lists.len() as u32;
                let mut ins: Vec<Ref> = a.iter().map(|&e| val(lw, e)).collect();
                for &l in lists {
                    ins.extend(ctx.args(l)[(n * n) as usize..].iter().map(|&e| val(lw, e)));
                }
                let col_of: HashMap<ArgList, u32> = lists
                    .iter()
                    .enumerate()
                    .map(|(c, &l)| (l, c as u32))
                    .collect();
                let inst = lw.push(Kind::Solve { n, k, count: 1 }, ins, n * k, pure);
                for &mi in members {
                    let Node::Solve(l, c) = *ctx.node(base[mi]) else {
                        unreachable!()
                    };
                    lw.value[mi] = Some(Ref::Value(inst, col_of[&l] * n + c));
                }
            }
            GroupKey::SolveBatch(systems) => {
                let n = Graph::<K>::solve_n(ctx.args(systems[0].1[0]).len());
                let k = systems[0].1.len();
                let mut ins: Vec<Ref> = systems
                    .iter()
                    .flat_map(|(a, _)| a.iter().map(|&e| val(lw, e)))
                    .collect();
                let mut col_of: HashMap<ArgList, usize> = HashMap::default();
                for (l, &list) in systems.iter().flat_map(|(_, lists)| lists).enumerate() {
                    ins.extend(ctx.args(list)[n * n..].iter().map(|&e| val(lw, e)));
                    col_of.insert(list, l);
                }
                let count = systems.len();
                let kind = Kind::Solve {
                    n: n as u32,
                    k: k as u32,
                    count: count as u32,
                };
                let inst = lw.push(kind, ins, (count * n * k) as u32, pure);
                for &mi in members {
                    let Node::Solve(l, c) = *ctx.node(base[mi]) else {
                        unreachable!()
                    };
                    lw.value[mi] = Some(Ref::Value(inst, (col_of[&l] * n) as u32 + c));
                }
            }
            GroupKey::Solve(l, _) => {
                let all = ctx.args(*l);
                let n = Graph::<K>::solve_n(all.len()) as u32;
                let ins: Vec<Ref> = all.iter().map(|&a| val(lw, a)).collect();
                let inst = lw.push(Kind::Solve { n, k: 1, count: 1 }, ins, n, pure);
                for &mi in members {
                    let Node::Solve(_, c) = *ctx.node(base[mi]) else {
                        unreachable!()
                    };
                    lw.value[mi] = Some(Ref::Value(inst, c));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_calls<K: Field>(
        &self,
        ctx: &Graph<K>,
        lw: &mut Lowering,
        bodies: &mut Bodies,
        calls: &CallSets,
        f: u32,
        set: u32,
        sites: &[u32],
    ) {
        let (bundle, body) = bodies.get(ctx, &mut lw.p.bundles, f, set, &calls.sets);
        let b = body.bundle.clone();
        let n_out = b.n_outputs() as u32;
        let lists: Vec<Site> = (sites.iter())
            .map(|&sid| calls.sites[sid as usize].1)
            .collect();
        let args: Vec<&[ExprId]> = lists.iter().map(|&l| self.call_ops(ctx, f, l)).collect();
        let (n_groups, n_args) = (lists.len() as u32, args[0].len() as u32);
        let pure = lists.iter().all(|&l| self.site_pure(ctx, f, l));
        let whole_args = Table::of(n_groups, n_args, |g, j| self.val(lw, args[g][j]));
        let split = self.pure_inputs.as_deref();
        let inst = (lw.p).call((bundle, f), &whole_args, pure, split);
        let outs = &calls.sets[set as usize];
        let mut call_nodes: Vec<(usize, u32, u32)> = Vec::new();
        for (g, &sid) in sites.iter().enumerate() {
            let first = g as u32 * n_out;
            lw.site[sid as usize] = SiteValue::Block {
                inst,
                first,
                f,
                set,
            };
            let members = calls.members[sid as usize].iter();
            call_nodes.extend(members.map(|&(mi, at)| (mi, first, outs[at as usize])));
        }
        call_nodes.sort_unstable();
        for (mi, first, out) in call_nodes {
            lw.value[mi] = Some(match body.slot_of[out as usize] {
                Some(slot) => Ref::Value(inst, first + slot),
                None => lw.constant(0.0),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_composites<K: Field>(
        &self,
        ctx: &Graph<K>,
        lw: &mut Lowering,
        bodies: &mut Bodies,
        calls: &CallSets,
        (f, _): (u32, u32),
        plan: &Arc<Plan>,
        sites: &[u32],
    ) {
        let args: Vec<Ref> = (sites.iter())
            .flat_map(|&sid| self.call_ops(ctx, f, calls.sites[sid as usize].1))
            .map(|&a| self.val(lw, a))
            .collect();
        let split = self.pure_inputs.as_deref();
        let batch = lw.expand_plan(bodies, plan, args, sites.len() as u32, split);
        for (site, &sid) in sites.iter().enumerate() {
            let site = site as u32;
            lw.site[sid as usize] = SiteValue::Planned { batch, site };
            for &(mi, at) in &calls.members[sid as usize] {
                lw.value[mi] = Some(lw.planned_root(batch, site, at as usize));
            }
        }
    }

    fn lower_scatter<K: Field>(
        &self,
        ctx: &Graph<K>,
        lw: &mut Lowering,
        bodies: &Bodies,
        calls: &CallSets,
        id: rsdag_graph::node::ScatterId,
        members: &[usize],
    ) {
        let (scatter, sid_of) = (ctx.scatter_of(id), &calls.scatter_sites[&id]);
        let mut terms: Vec<Ref> = Vec::new();
        let mut starts: Vec<u32> = vec![0];
        let mut summed: Vec<usize> = Vec::new();
        for &mi in members {
            let Node::Scatter(_, t) = *ctx.node(self.base[mi]) else {
                unreachable!("the members of a scatter are its entries")
            };
            let at = terms.len();
            let mut inlined = true;
            for r in scatter.reads(t) {
                let sid = sid_of[r.part as usize][r.site as usize];
                inlined &= matches!(lw.site[sid as usize], SiteValue::Outputs(_));
                let carried = match &lw.site[sid as usize] {
                    SiteValue::Block {
                        inst,
                        first,
                        f,
                        set,
                    } => (bodies.of[&(*f, *set)].1.slot_of[r.out as usize])
                        .map(|slot| Ref::Value(*inst, first + slot)),
                    SiteValue::Outputs(values) => {
                        let outs = &calls.sets[calls.set_of[sid as usize] as usize];
                        Some(values[outs.partition_point(|&o| o < r.out)])
                    }
                    SiteValue::Planned { batch, site } => {
                        let outs = &calls.sets[calls.set_of[sid as usize] as usize];
                        let root = outs.partition_point(|&o| o < r.out);
                        Some(lw.planned_root(*batch, *site, root))
                    }
                    SiteValue::Unset => unreachable!("a site precedes the entries reading it"),
                };
                terms.extend(carried);
            }
            // https://github.com/milanofthe/rsdag/issues/279
            if inlined {
                let entry = terms.split_off(at);
                let pure = self.pure[mi];
                lw.value[mi] = Some(match entry.split_first() {
                    None => lw.constant(0.0),
                    Some((&first, rest)) => rest.iter().fold(first, |sum, &term| {
                        Ref::Value(lw.push(Kind::Add, vec![sum, term], 1, pure), 0)
                    }),
                });
                continue;
            }
            starts.push(terms.len() as u32);
            summed.push(mi);
        }
        if summed.is_empty() {
            return;
        }
        let pure = summed.iter().all(|&mi| self.pure[mi]);
        let kind = Kind::Sums {
            starts: starts.into(),
        };
        let inst = lw.push(kind, terms, summed.len() as u32, pure);
        for (j, &mi) in summed.iter().enumerate() {
            lw.value[mi] = Some(Ref::Value(inst, j as u32));
        }
    }

    fn lower_node<K: Field>(&self, ctx: &Graph<K>, lw: &mut Lowering, i: usize) {
        let val = |lw: &Lowering, e: ExprId| self.val(lw, e);
        let (kind, ins): (Kind, &[Ref]) = match *ctx.node(self.base[i]) {
            Node::Symbol(s) => {
                lw.value[i] = Some(match self.input(s) {
                    Some(k) => Ref::Input(k),
                    None => lw.constant(f64::NAN),
                });
                return;
            }
            Node::Const(c) => {
                lw.value[i] = Some(lw.constant(ctx.const_val(c).to_f64()));
                return;
            }
            Node::Add(a, b) => match self.fused_operand(i, a, b) {
                None => (Kind::Add, &[val(lw, a), val(lw, b)]),
                Some((f, other)) => match *ctx.node(f) {
                    Node::Mul(x, y) => (Kind::MulAdd, &[val(lw, x), val(lw, y), val(lw, other)]),
                    Node::Neg(x) => (Kind::Sub, &[val(lw, other), val(lw, x)]),
                    _ => unreachable!("only a Mul or a Neg fuses"),
                },
            },
            Node::Mul(a, b) => match self.fused_operand(i, a, b) {
                None => (Kind::Mul, &[val(lw, a), val(lw, b)]),
                Some((r, other)) => {
                    let Node::Pow(d, n) = *ctx.node(r) else {
                        unreachable!("only a reciprocal fuses into a product")
                    };
                    let divisor = match divisor_power(n) {
                        Some(1) => val(lw, d),
                        Some(k) => {
                            let pure = self.pure[self.pos(r)];
                            Ref::Value(lw.push(Kind::Powi(k), [val(lw, d)], 1, pure), 0)
                        }
                        None => unreachable!("a fused power is a reciprocal"),
                    };
                    (Kind::Div, &[val(lw, other), divisor])
                }
            },
            Node::Neg(a) => (Kind::Neg, &[val(lw, a)]),
            Node::Pow(a, n) => (Kind::Powi(n as i32), &[val(lw, a)]),
            Node::Unary(op, a) => (Kind::Unary(op), &[val(lw, a)]),
            Node::Binary(op, a, b) => (Kind::Binary(op), &[val(lw, a), val(lw, b)]),
            Node::Cmp(op, a, b) => (Kind::Cmp(op), &[val(lw, a), val(lw, b)]),
            Node::Select(c, t, e) => (Kind::Select, &[val(lw, c), val(lw, t), val(lw, e)]),
            Node::Reduce(op, l) => {
                let ins: Vec<Ref> = ctx.args(l).iter().map(|&a| val(lw, a)).collect();
                return self.push_node(lw, i, Kind::Reduce(op), ins);
            }
            Node::Dot(l) => {
                let ins: Vec<Ref> = ctx.args(l).iter().map(|&a| val(lw, a)).collect();
                return self.push_node(lw, i, Kind::Dot(l.len() as u32 / 2), ins);
            }
            Node::Call(..) | Node::Solve(..) | Node::Scatter(..) => {
                unreachable!("calls, solves and scatters lower as groups")
            }
        };
        self.push_node(lw, i, kind, ins.iter().copied());
    }

    fn push_node(
        &self,
        lw: &mut Lowering,
        i: usize,
        kind: Kind,
        ins: impl IntoIterator<Item = Ref>,
    ) {
        let inst = lw.push(kind, ins, 1, self.pure[i]);
        lw.value[i] = Some(Ref::Value(inst, 0));
    }

    fn fused_operand(&self, i: usize, a: ExprId, b: ExprId) -> Option<(ExprId, ExprId)> {
        let fused = |x: ExprId| self.fused_into[self.pos(x)] == Some(i as u32);
        match (fused(a), fused(b)) {
            (true, _) => Some((a, b)),
            (_, true) => Some((b, a)),
            _ => None,
        }
    }
}

fn divisor_power(n: i64) -> Option<i32> {
    match n < 0 {
        true => i32::try_from(n.unsigned_abs()).ok(),
        false => None,
    }
}

// https://github.com/milanofthe/rsdag/issues/279
fn small_leaves<K: Field>(
    ctx: &Graph<K>,
    calls: &CallSets,
    composite: &HashSet<u32>,
) -> HashSet<u32> {
    let candidates: HashSet<u32> = (calls.sites.iter())
        .map(|&(f, _)| f)
        .filter(|f| !composite.contains(f))
        .collect();
    (candidates.into_iter())
        .filter(|&f| body_ops_at_most(ctx, FuncId(f), INLINE_MAX_OPS))
        .collect()
}

fn body_ops_at_most<K: Field>(ctx: &Graph<K>, f: FuncId, limit: usize) -> bool {
    let func = ctx.func(f);
    if func.extern_body().is_some() {
        return false;
    }
    let mut stack: Vec<ExprId> = (func.outputs().iter().zip(func.output_roles()))
        .filter_map(|(o, r)| match (*o, r) {
            (_, rsdag_graph::OutputRole::Derivative { .. }) => None,
            (Output::Expr(e), _) => Some(e),
            _ => None,
        })
        .collect();
    let mut seen: HashSet<ExprId> = HashSet::default();
    let mut ops = 0;
    while let Some(e) = stack.pop() {
        if !seen.insert(e) || matches!(ctx.node(e), Node::Symbol(_) | Node::Const(_)) {
            continue;
        }
        ops += 1;
        if ops > limit {
            return false;
        }
        stack.extend(ctx.operands(e).iter().copied());
    }
    true
}

#[derive(Default)]
struct CallSets {
    id_of: HashMap<(u32, Site), u32>,
    sites: Vec<(u32, Site)>,
    set_of: Vec<u32>,
    sets: Vec<Vec<u32>>,
    members: Vec<Vec<(usize, u32)>>,
    site_of_node: Vec<u32>,
    scatter_sites: HashMap<rsdag_graph::node::ScatterId, Vec<Vec<u32>>>,
}

impl CallSets {
    fn site_id<A, B>(
        &mut self,
        f: u32,
        site: Site,
        a: &mut Vec<Vec<A>>,
        b: &mut Vec<Vec<B>>,
    ) -> u32 {
        *self.id_of.entry((f, site)).or_insert_with(|| {
            self.sites.push((f, site));
            a.push(Vec::new());
            b.push(Vec::new());
            self.sites.len() as u32 - 1
        })
    }
}

fn operand_depth(of_site: &[u32], sid: u32) -> u32 {
    of_site[sid as usize]
}

#[derive(Clone, Copy)]
enum Unit {
    Node(usize),
    Group(usize),
    Site(u32),
}

#[derive(Clone)]
enum SiteValue {
    Unset,
    Block {
        inst: u32,
        first: u32,
        f: u32,
        set: u32,
    },
    Outputs(Vec<Ref>),
    Planned {
        batch: u32,
        site: u32,
    },
}

// https://github.com/milanofthe/rsdag/issues/241
#[derive(PartialEq, Eq, Hash, Clone)]
enum GroupKey {
    Call {
        func: u32,
        depth: u32,
        pure: bool,
        output_set: u32,
    },
    Gemv {
        vector: Vec<ExprId>,
        depth: u32,
        pure: bool,
    },
    Gemm {
        sorted_rows: Vec<Vec<ExprId>>,
        vectors: Vec<Vec<ExprId>>,
    },
    Solve(ArgList, bool),
    Composite {
        func: u32,
        depth: u32,
        mask: Option<Vec<bool>>,
        output_set: u32,
    },
    Scatter {
        id: rsdag_graph::node::ScatterId,
        depth: u32,
        pure: bool,
    },
    SolveMany {
        matrix: Vec<ExprId>,
        rhs_lists: Vec<ArgList>,
    },
    SolveBatch(Vec<System>),
}

type System = (Vec<ExprId>, Vec<ArgList>);

struct Groups {
    groups: Vec<(GroupKey, Vec<usize>)>,
    sites: Vec<Vec<u32>>,
    kernel_of: Vec<Option<u32>>,
    batch_of_site: Vec<Option<usize>>,
}

struct Lowering {
    p: Program,
    value: Vec<Option<Ref>>,
    site: Vec<SiteValue>,
    batches: Vec<Batch>,
    template_consts_by_bits: HashMap<u64, Ref>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PlanRef {
    Input(u32),
    Const(u32),
    Out(u32, u32),
}

enum StageKind {
    Call {
        bundle: Bundle,
        func: u32,
        groups: u32,
        n_args: u32,
    },
    Sums {
        starts: Arc<[u32]>,
    },
}

struct Stage {
    kind: StageKind,
    ins: Vec<PlanRef>,
    width: u32,
    pure: bool,
}

pub(crate) struct Plan {
    consts: Vec<f64>,
    stages: Vec<Stage>,
    roots: Vec<PlanRef>,
    n_inputs: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Role {
    Const(u32),
    Prolog,
    Stage,
    Between,
}

impl Plan {
    fn of(
        t: &Program,
        pure_inputs: Option<&[bool]>,
        n_inputs: usize,
        between: &std::sync::Mutex<HashMap<usize, Arc<Between>>>,
    ) -> Plan {
        let m = t.insts.len();
        let mut consts = vec![f64::NAN];
        let unread = PlanRef::Const(0);
        let role: Vec<Role> = (t.insts.iter())
            .map(|inst| match inst.kind {
                Kind::Const(v) => {
                    consts.push(v);
                    Role::Const(consts.len() as u32 - 1)
                }
                Kind::CallProlog { .. } => Role::Prolog,
                Kind::Call { .. } | Kind::Sums { .. } => Role::Stage,
                _ => Role::Between,
            })
            .collect();
        let mut depth = vec![0u32; m];
        for i in 0..m {
            let below = (t.ins(i).iter())
                .filter_map(|r| match *r {
                    Ref::Value(j, _) => {
                        debug_assert!((j as usize) < i, "operands come before their reader");
                        Some(depth[j as usize])
                    }
                    Ref::Input(_) => None,
                })
                .max()
                .unwrap_or(0);
            depth[i] = below + u32::from(role[i] == Role::Stage);
        }
        let body_of = |i: usize| (depth[i], !t.insts[i].pure);
        let mut read_from_outside: HashSet<(u32, u32)> = HashSet::default();
        for i in 0..m {
            for r in t.ins(i) {
                if let Ref::Value(j, o) = *r {
                    let j = j as usize;
                    let same_body = role[i] == Role::Between && body_of(i) == body_of(j);
                    if role[j] == Role::Between && !same_body {
                        read_from_outside.insert((j as u32, o));
                    }
                }
            }
        }
        for r in &t.roots {
            if let Ref::Value(j, o) = *r {
                if role[j as usize] == Role::Between {
                    read_from_outside.insert((j, o));
                }
            }
        }
        let mut stage_of = vec![u32::MAX; m];
        let mut slot_of: HashMap<(u32, u32), u32> = HashMap::default();
        let plan_ref = |r: Ref, stage_of: &[u32], slot_of: &HashMap<(u32, u32), u32>| match r {
            Ref::Input(k) => PlanRef::Input(k),
            Ref::Value(j, o) => match role[j as usize] {
                Role::Const(c) => PlanRef::Const(c),
                Role::Stage => PlanRef::Out(stage_of[j as usize], o),
                Role::Between => PlanRef::Out(stage_of[j as usize], slot_of[&(j, o)]),
                Role::Prolog => unreachable!("only its call reads a prolog"),
            },
        };
        let mut stages: Vec<Stage> = Vec::new();
        let deepest = depth.iter().copied().max().unwrap_or(0);
        for d in 0..=deepest {
            for impure in [false, true] {
                let members: Vec<usize> = (0..m)
                    .filter(|&i| role[i] == Role::Between && body_of(i) == (d, impure))
                    .collect();
                let mut body = Program {
                    insts: Vec::new(),
                    pool: Vec::new(),
                    bundles: Vec::new(),
                    roots: Vec::new(),
                    placeholder: None,
                    state: None,
                };
                let mut local: HashMap<u32, u32> = HashMap::default();
                let mut input_of: HashMap<Ref, u32> = HashMap::default();
                let (mut inputs, mut pure_in): (Vec<PlanRef>, Vec<bool>) = (Vec::new(), Vec::new());
                for &i in &members {
                    let mut ins = Vec::with_capacity(t.ins(i).len());
                    for &r in t.ins(i) {
                        ins.push(match r {
                            Ref::Value(j, o) if local.contains_key(&j) => Ref::Value(local[&j], o),
                            Ref::Value(j, _) if matches!(role[j as usize], Role::Const(_)) => {
                                let copy = body.push(
                                    t.insts[j as usize].kind.clone(),
                                    Vec::new(),
                                    1,
                                    true,
                                );
                                local.insert(j, copy);
                                Ref::Value(copy, 0)
                            }
                            r => {
                                let k = *input_of.entry(r).or_insert_with(|| {
                                    inputs.push(plan_ref(r, &stage_of, &slot_of));
                                    pure_in.push(t.is_pure(r, pure_inputs));
                                    inputs.len() as u32 - 1
                                });
                                Ref::Input(k)
                            }
                        });
                    }
                    let inst = &t.insts[i];
                    let at = body.push(inst.kind.clone(), ins, inst.n_out, inst.pure);
                    local.insert(i as u32, at);
                }
                let stage = stages.len() as u32;
                for &i in &members {
                    for o in 0..t.insts[i].n_out {
                        if read_from_outside.contains(&(i as u32, o)) {
                            slot_of.insert((i as u32, o), body.roots.len() as u32);
                            body.roots.push(Ref::Value(local[&(i as u32)], o));
                        }
                    }
                }
                if body.roots.is_empty() {
                    continue;
                }
                for &i in &members {
                    stage_of[i] = stage;
                }
                let width = body.roots.len();
                let split = pure_inputs.is_some();
                let bundle = Between::bundle(body.clone(), &pure_in, split);
                let whole = Arc::new(Between {
                    body,
                    pure_in,
                    split,
                    narrowed: Default::default(),
                    bundle: bundle.clone(),
                });
                between
                    .lock()
                    .unwrap()
                    .insert(Bundle::address(&bundle), whole);
                stages.push(Stage {
                    kind: StageKind::Call {
                        bundle,
                        func: NO_FUNC,
                        groups: 1,
                        n_args: inputs.len() as u32,
                    },
                    ins: inputs,
                    width: width as u32,
                    pure: !impure,
                });
            }
            for i in (0..m).filter(|&i| role[i] == Role::Stage && depth[i] == d + 1) {
                let inst = &t.insts[i];
                let (kind, ins) = match inst.kind {
                    Kind::Call {
                        bundle,
                        func,
                        n_groups,
                        n_args,
                        ..
                    } => {
                        let kind = StageKind::Call {
                            bundle: t.bundles[bundle as usize].clone(),
                            func,
                            groups: n_groups,
                            n_args,
                        };
                        let args = t.whole_args(i as u32).0;
                        let args = args.columns();
                        let rows = (0..n_groups as usize).flat_map(|g| args.row(g));
                        (kind, rows.collect::<Vec<Option<Ref>>>())
                    }
                    Kind::Sums { ref starts } => {
                        let starts = starts.clone();
                        let terms = t.ins(i).iter().copied().map(Some).collect();
                        (StageKind::Sums { starts }, terms)
                    }
                    _ => unreachable!("a stage is a call or a sum"),
                };
                stage_of[i] = stages.len() as u32;
                stages.push(Stage {
                    kind,
                    ins: (ins.into_iter())
                        .map(|r| r.map_or(unread, |r| plan_ref(r, &stage_of, &slot_of)))
                        .collect(),
                    width: inst.n_out,
                    pure: inst.pure,
                });
            }
        }
        let mut roots: Vec<PlanRef> = (t.roots.iter())
            .map(|&r| plan_ref(r, &stage_of, &slot_of))
            .collect();
        let mut read: Vec<Option<u32>> = vec![None; consts.len()];
        let mut consts_read: Vec<f64> = Vec::new();
        let values = stages.iter_mut().flat_map(|s| s.ins.iter_mut());
        for r in values.chain(roots.iter_mut()) {
            if let PlanRef::Const(c) = r {
                *c = *read[*c as usize].get_or_insert_with(|| {
                    consts_read.push(consts[*c as usize]);
                    consts_read.len() as u32 - 1
                });
            }
        }
        Plan {
            consts: consts_read,
            roots,
            stages,
            n_inputs,
        }
    }
}

pub(crate) struct Between {
    body: Program,
    pure_in: Vec<bool>,
    split: bool,
    narrowed: std::sync::Mutex<HashMap<Vec<bool>, Arc<Narrowed>>>,
    bundle: Bundle,
}

struct Narrowed {
    bundle: Bundle,
    inputs: Vec<u32>,
    slots: Vec<u32>,
}

impl Between {
    fn bundle(body: Program, pure_in: &[bool], split: bool) -> Bundle {
        let (n_out, n_in) = (body.roots.len(), pure_in.len());
        let split = split && pure_in.iter().any(|&p| p);
        let tape = finish(body, split.then_some(pure_in), n_in);
        let pure_args = match split {
            true => pure_in.to_vec(),
            false => Vec::new(),
        };
        super::cache::body_bundle(tape, n_out, pure_args)
    }

    fn narrowed(&self, read: &[bool]) -> Arc<Narrowed> {
        if let Some(n) = self.narrowed.lock().unwrap().get(read) {
            return n.clone();
        }
        let mut body = self.body.clone();
        let mut slots = vec![u32::MAX; read.len()];
        let mut kept = Vec::new();
        for (o, &root) in self.body.roots.iter().enumerate() {
            if read[o] {
                slots[o] = kept.len() as u32;
                kept.push(root);
            }
        }
        body.roots = kept;
        body.retain_reachable();
        let mut input_read = vec![false; self.pure_in.len()];
        for r in body.pool.iter().chain(&body.roots) {
            if let Ref::Input(k) = *r {
                input_read[k as usize] = true;
            }
        }
        let inputs: Vec<u32> = (0..input_read.len() as u32)
            .filter(|&k| input_read[k as usize])
            .collect();
        let mut now = vec![u32::MAX; input_read.len()];
        for (rank, &k) in inputs.iter().enumerate() {
            now[k as usize] = rank as u32;
        }
        for r in body.pool.iter_mut().chain(body.roots.iter_mut()) {
            if let Ref::Input(k) = r {
                *k = now[*k as usize];
            }
        }
        let pure_in: Vec<bool> = inputs.iter().map(|&k| self.pure_in[k as usize]).collect();
        let narrowed = Arc::new(Narrowed {
            bundle: Between::bundle(body, &pure_in, self.split),
            inputs,
            slots,
        });
        let mut cache = self.narrowed.lock().unwrap();
        cache.insert(read.to_vec(), narrowed.clone());
        narrowed
    }
}

struct Batch {
    plan: Arc<Plan>,
    insts: Vec<u32>,
    consts: Vec<Ref>,
    args: Vec<Ref>,
}

impl Lowering {
    fn push(
        &mut self,
        kind: Kind,
        ins: impl IntoIterator<Item = Ref>,
        n_out: u32,
        pure: bool,
    ) -> u32 {
        let start = self.p.pool.len() as u32;
        self.p.pool.extend(ins);
        self.p.insts.push(Inst {
            kind,
            ins: (start, self.p.pool.len() as u32 - start),
            n_out,
            pure,
        });
        self.p.insts.len() as u32 - 1
    }

    fn constant(&mut self, v: f64) -> Ref {
        Ref::Value(self.push(Kind::Const(v), [], 1, true), 0)
    }

    fn shared_const(&mut self, v: f64) -> Ref {
        *self
            .template_consts_by_bits
            .entry(v.to_bits())
            .or_insert_with(|| {
                let start = self.p.pool.len() as u32;
                self.p.insts.push(Inst {
                    kind: Kind::Const(v),
                    ins: (start, 0),
                    n_out: 1,
                    pure: true,
                });
                Ref::Value(self.p.insts.len() as u32 - 1, 0)
            })
    }

    fn planned(&self, batch: u32, site: u32, r: PlanRef) -> Ref {
        let b = &self.batches[batch as usize];
        match r {
            PlanRef::Input(k) => b.args[site as usize * b.plan.n_inputs + k as usize],
            PlanRef::Const(c) => b.consts[c as usize],
            PlanRef::Out(s, o) => {
                let width = b.plan.stages[s as usize].width;
                Ref::Value(b.insts[s as usize], site * width + o)
            }
        }
    }

    fn planned_root(&self, batch: u32, site: u32, root: usize) -> Ref {
        self.planned(batch, site, self.batches[batch as usize].plan.roots[root])
    }

    fn expand_plan(
        &mut self,
        bodies: &mut Bodies,
        plan: &Arc<Plan>,
        args: Vec<Ref>,
        n_sites: u32,
        pure_inputs: Option<&[bool]>,
    ) -> u32 {
        let consts = plan.consts.iter().map(|&v| self.shared_const(v)).collect();
        let batch = self.batches.len() as u32;
        self.batches.push(Batch {
            plan: plan.clone(),
            insts: Vec::with_capacity(plan.stages.len()),
            consts,
            args,
        });
        for stage in &plan.stages {
            let inst = match &stage.kind {
                StageKind::Sums { starts } => {
                    let terms_of_a_site = starts[starts.len() - 1];
                    let of_every_site: Vec<u32> = std::iter::once(0)
                        .chain((0..n_sites).flat_map(|site| {
                            starts[1..]
                                .iter()
                                .map(move |&end| site * terms_of_a_site + end)
                        }))
                        .collect();
                    let kind = Kind::Sums {
                        starts: of_every_site.into(),
                    };
                    let terms: Vec<Ref> = (0..n_sites)
                        .flat_map(|site| stage.ins.iter().map(move |&r| (site, r)))
                        .map(|(site, r)| self.planned(batch, site, r))
                        .collect();
                    self.push(kind, terms, n_sites * stage.width, stage.pure)
                }
                StageKind::Call {
                    bundle,
                    func,
                    groups,
                    n_args,
                } => {
                    let b = bodies.intern(&mut self.p.bundles, bundle);
                    let (groups, n) = (*groups as usize, *n_args as usize);
                    let args = Table::of(n_sites * groups as u32, *n_args, |g, j| {
                        let r = stage.ins[(g % groups) * n + j];
                        self.planned(batch, (g / groups) as u32, r)
                    });
                    (self.p).call((b, *func), &args, stage.pure, pure_inputs)
                }
            };
            self.batches[batch as usize].insts.push(inst);
        }
        batch
    }

    fn expand(&mut self, bodies: &mut Bodies, t: &Program, args: &[Ref]) -> Vec<Ref> {
        let bundles: Vec<u32> = t
            .bundles
            .iter()
            .map(|b| bodies.intern(&mut self.p.bundles, b))
            .collect();
        let mut shared_const: Vec<Option<Ref>> = vec![None; t.insts.len()];
        for (i, inst) in t.insts.iter().enumerate() {
            if let Kind::Const(v) = inst.kind {
                shared_const[i] = Some(self.shared_const(v));
            }
        }
        let base = self.p.insts.len() as u32;
        let mut next = base;
        let mut index = vec![0u32; t.insts.len()];
        for (i, slot) in shared_const.iter().enumerate() {
            if slot.is_none() {
                index[i] = next;
                next += 1;
            }
        }
        let map = |r: Ref| match r {
            Ref::Input(k) => args[k as usize],
            Ref::Value(i, o) => {
                shared_const[i as usize].unwrap_or(Ref::Value(index[i as usize], o))
            }
        };
        for (i, inst) in t.insts.iter().enumerate() {
            if shared_const[i].is_some() {
                continue;
            }
            let mut kind = inst.kind.clone();
            if let Kind::Call { bundle, .. } | Kind::CallProlog { bundle, .. } = &mut kind {
                *bundle = bundles[*bundle as usize];
            }
            let ins = t.ins(i).iter().map(|&r| map(r));
            self.push(kind, ins, inst.n_out, inst.pure);
        }
        t.roots.iter().map(|&r| map(r)).collect()
    }
}

struct Templates<'c> {
    cache: &'c Cache,
    expanded_leaf_calls_apart: bool,
}

impl Templates<'_> {
    fn get<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        f: u32,
        outs: &[u32],
        mask: Option<Vec<bool>>,
    ) -> Arc<Program> {
        self.expanded_leaf_calls_apart = true;
        let key = (f, outs.to_vec(), mask);
        // https://github.com/milanofthe/rsdag/issues/241
        let cached = self.cache.templates.lock().unwrap().get(&key).cloned();
        if let Some(t) = cached {
            return t;
        }
        let func = ctx.func(FuncId(f));
        let mut syms: Vec<SymbolId> = func.params().to_vec();
        syms.extend_from_slice(&func.globals_in(ctx).symbols);
        let exprs: Vec<ExprId> = outs
            .iter()
            .filter_map(|&k| match func.outputs()[k as usize] {
                Output::Expr(e) => Some(e),
                _ => None,
            })
            .collect();
        let forest = Forest::analyze(ctx, &exprs, &syms, key.2.as_deref());
        let mut p = forest.lower(ctx, &exprs, self);
        drop(forest);
        let mut roots = std::mem::take(&mut p.roots).into_iter();
        let mut lw = Lowering {
            p,
            value: Vec::new(),
            site: Vec::new(),
            batches: Vec::new(),
            template_consts_by_bits: HashMap::default(),
        };
        let all: Vec<Ref> = outs
            .iter()
            .map(|&k| match func.outputs()[k as usize] {
                Output::Expr(_) => roots.next().expect("one per expression"),
                _ => lw.constant(0.0),
            })
            .collect();
        lw.p.roots = all;
        let t = Arc::new(lw.p);
        self.cache.templates.lock().unwrap().insert(key, t.clone());
        t
    }
}

impl Templates<'_> {
    fn plan<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        f: u32,
        outs: &[u32],
        mask: Option<Vec<bool>>,
    ) -> Arc<Plan> {
        let key = (f, outs.to_vec(), mask);
        let cached = self.cache.plans.lock().unwrap().get(&key).cloned();
        if let Some(plan) = cached {
            self.expanded_leaf_calls_apart = true;
            return plan;
        }
        let t = self.get(ctx, f, outs, key.2.clone());
        let func = ctx.func(FuncId(f));
        let n_inputs = func.params().len() + func.globals_in(ctx).symbols.len();
        let plan = Arc::new(Plan::of(
            &t,
            key.2.as_deref(),
            n_inputs,
            &self.cache.between,
        ));
        self.cache.plans.lock().unwrap().insert(key, plan.clone());
        plan
    }
}

struct Bodies<'c> {
    cache: &'c Cache,
    of: HashMap<(u32, u32), (u32, Body)>,
    bundle_idx: HashMap<usize, u32>,
}

impl Bodies<'_> {
    fn intern(&mut self, bundles: &mut Vec<Bundle>, bundle: &Bundle) -> u32 {
        let ptr = bundle.address();
        *self.bundle_idx.entry(ptr).or_insert_with(|| {
            bundles.push(bundle.clone());
            bundles.len() as u32 - 1
        })
    }

    fn get<K: Field>(
        &mut self,
        ctx: &Graph<K>,
        bundles: &mut Vec<Bundle>,
        f: u32,
        set: u32,
        sets: &[Vec<u32>],
    ) -> (u32, &Body) {
        let (bundle_idx, cache) = (&mut self.bundle_idx, self.cache);
        let (b, body) = self.of.entry((f, set)).or_insert_with(|| {
            let body = cache.body_for(ctx, FuncId(f), &sets[set as usize]);
            let ptr = body.bundle.address();
            let b = *bundle_idx.entry(ptr).or_insert_with(|| {
                bundles.push(body.bundle.clone());
                bundles.len() as u32 - 1
            });
            (b, body)
        });
        (*b, body)
    }
}

impl Program {
    // https://github.com/milanofthe/rsdag/issues/241
    pub(super) fn schedule(&self) -> Vec<u32> {
        let m = self.insts.len();
        let held_by_kept_state =
            |i: usize| self.state.as_ref().is_some_and(|(at, _)| at[i] != u32::MAX);
        let constant: Vec<bool> = (0..m)
            .map(|i| matches!(self.insts[i].kind, Kind::Const(_)) && !held_by_kept_state(i))
            .collect();
        let pure_of: Vec<bool> = self.insts.iter().map(|inst| inst.pure).collect();
        let is_const = |i: usize| constant[i];
        let placed_before_first_consumer = is_const;
        let mut stamp: Vec<u32> = vec![u32::MAX; m];
        let mut dep_start: Vec<u32> = Vec::with_capacity(m + 1);
        let mut dep_list: Vec<u32> = Vec::with_capacity(self.pool.len());
        dep_start.push(0);
        for i in 0..m {
            for r in self.ins(i) {
                if let Ref::Value(j, _) = *r {
                    if stamp[j as usize] != i as u32 {
                        stamp[j as usize] = i as u32;
                        dep_list.push(j);
                    }
                }
            }
            dep_start.push(dep_list.len() as u32);
        }
        let deps = |i: usize| &dep_list[dep_start[i] as usize..dep_start[i + 1] as usize];
        let mut user_count = vec![0u32; m];
        let mut pending = vec![0u32; m];
        for i in 0..m {
            pending[i] = (deps(i).iter())
                .filter(|&&x| !placed_before_first_consumer(x as usize))
                .count() as u32;
            for &x in deps(i) {
                user_count[x as usize] += 1;
            }
        }
        let mut user_start = vec![0u32; m + 1];
        for i in 0..m {
            user_start[i + 1] = user_start[i] + user_count[i];
        }
        let mut users = vec![0u32; user_start[m] as usize];
        let mut fill = user_start.clone();
        for i in 0..m {
            for &x in deps(i) {
                users[fill[x as usize] as usize] = i as u32;
                fill[x as usize] += 1;
            }
        }
        let mut remaining = user_count.clone();
        let kills_of = |i: usize, remaining: &[u32]| -> u32 {
            deps(i)
                .iter()
                .filter(|&&d| remaining[d as usize] == 1)
                .count() as u32
        };
        let mut ready = Ready::default();
        for i in (0..m).rev() {
            if !is_const(i) && pending[i] == 0 {
                ready.push(pure_of[i], kills_of(i, &remaining), i as u32);
            }
        }
        let mut order: Vec<u32> = Vec::with_capacity(m);
        let mut placed = vec![false; m];
        let mut last: Option<usize> = None;
        while let Some((pure, kills, iu)) = ready.pop() {
            let mut i = iu as usize;
            if let (Some(lo), Some(iu2)) = (last, ready.peek_same(pure, kills)) {
                let i2 = iu2 as usize;
                // https://github.com/milanofthe/rsdag/issues/241
                let overlaps_independent_chain =
                    deps(i).contains(&(lo as u32)) && !deps(i2).contains(&(lo as u32));
                if overlaps_independent_chain {
                    ready.swap_top(pure, kills, iu);
                    i = i2;
                }
            }
            last = Some(i);
            for &d in deps(i) {
                let d = d as usize;
                if placed_before_first_consumer(d) && !placed[d] {
                    placed[d] = true;
                    order.push(d as u32);
                }
            }
            placed[i] = true;
            order.push(i as u32);
            for &d in deps(i) {
                remaining[d as usize] -= 1;
            }
            for k in user_start[i]..user_start[i + 1] {
                let u = users[k as usize] as usize;
                pending[u] -= 1;
                if pending[u] == 0 {
                    ready.push(pure_of[u], kills_of(u, &remaining), u as u32);
                }
            }
        }
        for i in 0..m {
            if !placed[i] {
                debug_assert!(is_const(i), "the list scheduler placed every instruction");
                order.push(i as u32);
            }
        }
        debug_assert_eq!(order.len(), m);
        debug_assert!(
            (order.iter())
                .filter(|&&i| !is_const(i as usize))
                .map(|&i| self.insts[i as usize].pure)
                .collect::<Vec<bool>>()
                .windows(2)
                .all(|w| w[0] || !w[1]),
            "every pure instruction precedes every impure one"
        );
        order
    }

    fn regions(&self, order: &[u32], prolog_ops: usize) -> (Vec<u32>, Vec<Region>) {
        use rsdag_graph::node::ReduceOp;
        let plain_of: Vec<bool> = (self.insts.iter())
            .map(|inst| match inst.kind {
                Kind::Call { .. }
                | Kind::CallProlog { .. }
                | Kind::Gemv { .. }
                | Kind::Gemm { .. }
                | Kind::Solve { .. }
                | Kind::Sums { .. }
                | Kind::Reduce(ReduceOp::Min | ReduceOp::Max) => false,
                _ => inst.n_out == 1,
            })
            .collect();
        let const_of: Vec<bool> = (self.insts.iter())
            .map(|inst| matches!(inst.kind, Kind::Const(_)))
            .collect();
        let plain = |i: u32| plain_of[i as usize];
        let is_const = |i: u32| const_of[i as usize];
        let mut out = Vec::with_capacity(order.len());
        let mut regions = Vec::new();
        let mut position_in_run = vec![u32::MAX; self.insts.len()];
        let mut parent: Vec<u32> = Vec::new();
        fn root(parent: &mut [u32], mut a: u32) -> u32 {
            while parent[a as usize] != a {
                parent[a as usize] = parent[parent[a as usize] as usize];
                a = parent[a as usize];
            }
            a
        }
        let mut k = 0;
        while k < order.len() {
            let end = if k < prolog_ops {
                prolog_ops
            } else {
                order.len()
            };
            let mut e = k;
            while e < end && plain(order[e]) {
                e += 1;
            }
            if e == k {
                out.push(order[k]);
                k += 1;
                continue;
            }
            let run = &order[k..e];
            k = e;
            let work = run.iter().filter(|&&i| !is_const(i)).count();
            if work < REGION_MIN_OPS {
                out.extend_from_slice(run);
                continue;
            }
            parent.clear();
            parent.extend(0..run.len() as u32);
            for (p, &i) in run.iter().enumerate() {
                position_in_run[i as usize] = p as u32;
            }
            for (p, &i) in run.iter().enumerate() {
                if is_const(i) {
                    continue;
                }
                for r in self.ins(i as usize) {
                    if let Ref::Value(j, _) = *r {
                        let q = position_in_run[j as usize];
                        if q != u32::MAX && !is_const(j) {
                            let (a, b) = (root(&mut parent, p as u32), root(&mut parent, q));
                            let first_op_stays_root = a.min(b);
                            parent[a.max(b) as usize] = first_op_stays_root;
                        }
                    }
                }
            }
            let mut members: Vec<Vec<u32>> = Vec::new();
            let mut part = vec![u32::MAX; run.len()];
            let at = out.len();
            for (p, &i) in run.iter().enumerate() {
                position_in_run[i as usize] = u32::MAX;
                if is_const(i) {
                    out.push(i);
                    continue;
                }
                let r = root(&mut parent, p as u32) as usize;
                if part[r] == u32::MAX {
                    part[r] = members.len() as u32;
                    members.push(Vec::new());
                }
                members[part[r] as usize].push(i);
            }
            let mut starts = Vec::new();
            let mut size = PIECE_OPS;
            for m in &members {
                if size >= PIECE_OPS {
                    starts.push(out.len() as u32);
                    size = 0;
                }
                out.extend_from_slice(m);
                size += m.len();
            }
            let pieces_run_alongside = starts.len() >= 2;
            if pieces_run_alongside {
                regions.push(Region {
                    starts,
                    hi: out.len() as u32,
                });
            } else {
                out.truncate(at);
                out.extend_from_slice(run);
            }
        }
        debug_assert_eq!(out.len(), order.len());
        (out, regions)
    }

    pub(super) fn emit(&self, order: &[u32], split: bool) -> Tape {
        let m = self.insts.len();
        let prolog_ops = if split {
            order
                .iter()
                .position(|&i| !self.insts[i as usize].pure)
                .unwrap_or(m)
        } else {
            0
        };
        let (order, regions) = self.regions(order, prolog_ops);
        let order = &order[..];
        let mut pos = vec![0u32; m];
        for (k, &i) in order.iter().enumerate() {
            pos[i as usize] = k as u32;
        }
        debug_assert!(
            order.iter().enumerate().all(|(k, &i)| {
                self.ins(i as usize).iter().all(|r| match *r {
                    Ref::Value(j, _) => (pos[j as usize] as usize) < k,
                    Ref::Input(_) => true,
                })
            }),
            "the regions keep a topological order"
        );
        let mut last = vec![0u32; m];
        let mut pinned = vec![false; m];
        for i in 0..m {
            for r in self.ins(i) {
                if let Ref::Value(j, _) = *r {
                    last[j as usize] = last[j as usize].max(pos[i]);
                }
            }
        }
        for r in &self.roots {
            if let Ref::Value(j, _) = *r {
                pinned[j as usize] = true;
                last[j as usize] = u32::MAX;
            }
        }
        if split {
            for i in 0..m {
                if (pos[i] as usize) < prolog_ops
                    && last[i] as usize >= prolog_ops
                    && self.placeholder != Some(i as u32)
                {
                    pinned[i] = true;
                    last[i] = u32::MAX;
                }
            }
        }
        let mut state_base = vec![u32::MAX; m];
        let state_block_start: u32 = 0;
        let mut next: u32 = state_block_start;
        match &self.state {
            Some((at, len)) => {
                for i in 0..m {
                    if at[i] != u32::MAX {
                        assert!(
                            (pos[i] as usize) < prolog_ops,
                            "a kept state value is the prolog's"
                        );
                        (state_base[i], pinned[i], last[i]) = (at[i], true, u32::MAX);
                    } else {
                        assert!(
                            !(pinned[i] && (pos[i] as usize) < prolog_ops && split),
                            "the main phase reads a value the kept state does not hold"
                        );
                    }
                }
                next = *len;
            }
            None => {
                for &i in &order[..prolog_ops] {
                    if pinned[i as usize] {
                        state_base[i as usize] = next;
                        next += self.insts[i as usize].n_out;
                    }
                }
            }
        }
        let state_len = next as usize;
        debug_assert!(
            (state_base.iter()).all(|&s| s == u32::MAX || s < state_len as u32),
            "the state is one block at the start of the work array"
        );
        let mut reserved_in_kernel_run = vec![u32::MAX; m];
        for &i in order {
            let inst = &self.insts[i as usize];
            let runs: Vec<usize> = match inst.kind {
                Kind::Gemv {
                    m: rows,
                    n,
                    ref acc,
                } => {
                    let mut r = vec![(rows * n) as usize, n as usize];
                    if acc.is_some() {
                        r.push(rows as usize);
                    }
                    r
                }
                Kind::Gemm {
                    m: rows,
                    k,
                    n,
                    ref acc,
                } => {
                    let mut r = vec![(rows * k) as usize, (n * k) as usize];
                    if acc.is_some() {
                        r.push((rows * n) as usize);
                    }
                    r
                }
                Kind::Solve { n, k, count } => {
                    vec![(count * n * n) as usize, (count * n * k) as usize]
                }
                _ => continue,
            };
            let ins = self.ins(i as usize);
            let mut at = 0usize;
            for len in runs {
                let operand = &ins[at..at + len];
                at += len;
                let mut s = 0usize;
                while s < operand.len() {
                    let placeable = |r: &Ref| match *r {
                        Ref::Value(j, 0) => {
                            self.insts[j as usize].n_out == 1
                                && reserved_in_kernel_run[j as usize] == u32::MAX
                                && state_base[j as usize] == u32::MAX
                        }
                        _ => false,
                    };
                    if !placeable(&operand[s]) {
                        s += 1;
                        continue;
                    }
                    let mut e = s;
                    while e < operand.len() && placeable(&operand[e]) {
                        e += 1;
                    }
                    if e - s >= PLACE_MIN_RUN {
                        for r in &operand[s..e] {
                            if let Ref::Value(j, _) = *r {
                                reserved_in_kernel_run[j as usize] = next;
                                next += 1;
                            }
                        }
                    }
                    s = e;
                }
            }
        }
        let mut piece_of = vec![u32::MAX; m];
        for (p, k) in regions
            .iter()
            .flat_map(|r| (0..r.starts.len()).map(move |p| r.piece(p)))
            .enumerate()
            .flat_map(|(p, ks)| ks.map(move |k| (p, k)))
        {
            piece_of[order[k] as usize] = p as u32;
        }
        let (mut piece, mut freed_for_this_piece_only, mut freed_for_after_the_region) =
            (u32::MAX, Vec::<u32>::new(), Vec::<u32>::new());
        let mut base = vec![u32::MAX; m];
        let mut free: Vec<u32> = Vec::new();
        let mut ops: Vec<Op> = Vec::with_capacity(m);
        let mut dst: Vec<u32> = Vec::with_capacity(m);
        let mut arg_pool: Vec<u32> = Vec::new();
        let mut max_args = 0usize;
        let mut n_selects = 0usize;
        let slot_of = |r: Ref, base: &[u32]| -> u32 {
            match r {
                Ref::Value(j, k) => base[j as usize] + k,
                Ref::Input(k) => k | INPUT,
            }
        };
        let mut operand_slots_before_freeing: Vec<u32> = Vec::new();
        let mut dying: Vec<u32> = Vec::new();
        let n_out_of: Vec<u32> = self.insts.iter().map(|inst| inst.n_out).collect();
        for (k, &i) in order.iter().enumerate() {
            let inst = &self.insts[i as usize];
            if piece_of[i as usize] != piece {
                piece = piece_of[i as usize];
                freed_for_after_the_region.append(&mut freed_for_this_piece_only);
                if piece == u32::MAX {
                    free.append(&mut freed_for_after_the_region);
                }
            }
            let ins = self.ins(i as usize);
            operand_slots_before_freeing.clear();
            operand_slots_before_freeing.extend(ins.iter().map(|&r| slot_of(r, &base)));
            dying.clear();
            dying.extend(ins.iter().filter_map(|r| match *r {
                Ref::Value(j, _)
                    if last[j as usize] == k as u32
                        && !pinned[j as usize]
                        && reserved_in_kernel_run[j as usize] == u32::MAX =>
                {
                    Some(j)
                }
                _ => None,
            }));
            dying.sort_unstable();
            dying.dedup();
            for &j in &dying {
                let slots = base[j as usize]..base[j as usize] + n_out_of[j as usize];
                match piece {
                    u32::MAX => free.extend(slots),
                    p if piece_of[j as usize] == p => freed_for_this_piece_only.extend(slots),
                    _ => freed_for_after_the_region.extend(slots),
                }
            }
            let d = if state_base[i as usize] != u32::MAX {
                state_base[i as usize]
            } else if inst.n_out == 1 && reserved_in_kernel_run[i as usize] != u32::MAX {
                reserved_in_kernel_run[i as usize]
            } else if inst.n_out == 1 {
                (freed_for_this_piece_only.pop())
                    .or_else(|| free.pop())
                    .unwrap_or_else(|| {
                        let s = next;
                        next += 1;
                        s
                    })
            } else {
                let s = next;
                next += inst.n_out;
                s
            };
            base[i as usize] = d;
            let gather = |arg_pool: &mut Vec<u32>, max_args: &mut usize, ops: &[u32]| -> u32 {
                let start = arg_pool.len() as u32;
                arg_pool.extend_from_slice(ops);
                *max_args = (*max_args).max(ops.len());
                start
            };
            let columns = |arg_pool: &mut Vec<u32>, own: &[u32], operands: &[u32]| -> u32 {
                let start = arg_pool.len() as u32;
                arg_pool.push(own.len() as u32);
                arg_pool.extend_from_slice(own);
                arg_pool.extend_from_slice(operands);
                start
            };
            let dense = |arg_pool: &mut Vec<u32>, max_args: &mut usize, ops: &[u32]| -> Src {
                let consecutive_from =
                    |k0: u32| ops.iter().enumerate().all(|(j, &k)| k == k0 + j as u32);
                match ops.first() {
                    Some(&k0) if consecutive_from(k0) && input_index(k0).is_some() => {
                        Src::Inputs(k0 & !INPUT)
                    }
                    Some(&k0) if consecutive_from(k0) => Src::Slots(k0),
                    _ => Src::Pool(gather(arg_pool, max_args, ops)),
                }
            };
            let o = &operand_slots_before_freeing;
            let op = match inst.kind {
                Kind::Const(v) => Op::Const(v),
                Kind::Add => Op::Add(o[0], o[1]),
                Kind::Mul => Op::Mul(o[0], o[1]),
                Kind::MulAdd => Op::MulAdd(o[0], o[1], o[2]),
                Kind::Sub => Op::Sub(o[0], o[1]),
                Kind::Div => Op::Div(o[0], o[1]),
                Kind::Neg => Op::Neg(o[0]),
                Kind::Powi(n) => Op::Powi(o[0], n),
                Kind::Unary(op) => Op::Unary(op, o[0]),
                Kind::Binary(op) => Op::Binary(op, o[0], o[1]),
                Kind::Cmp(op) => Op::Cmp(op, o[0], o[1]),
                Kind::Select => {
                    n_selects += 1;
                    Op::Select(o[0], o[1], o[2])
                }
                Kind::Reduce(op) => {
                    let start = gather(&mut arg_pool, &mut max_args, o);
                    Op::Reduce(op, start, o.len() as u32)
                }
                Kind::Dot(n) => {
                    let start = gather(&mut arg_pool, &mut max_args, o);
                    Op::Dot(start, n)
                }
                Kind::Call {
                    bundle,
                    n_groups,
                    n_args,
                    ref reads,
                    ref own,
                    stateful,
                    ..
                } => {
                    let (args, state) = split_state(o, stateful);
                    let start = columns(&mut arg_pool, own, args);
                    let (n_in, reads) = match reads {
                        None => (n_args, super::ALL_ARGS),
                        Some(r) => {
                            let at = arg_pool.len() as u32;
                            arg_pool.extend_from_slice(r);
                            (r.len() as u32, at)
                        }
                    };
                    Op::Call {
                        bundle,
                        start,
                        n_groups,
                        n_args,
                        n_in,
                        reads,
                        n_out: inst.n_out / n_groups,
                        state,
                    }
                }
                Kind::CallProlog {
                    bundle,
                    n_groups,
                    n_pure,
                    ref own,
                } => {
                    let start = columns(&mut arg_pool, own, o);
                    Op::CallProlog {
                        bundle,
                        start,
                        n_groups,
                        n_pure,
                    }
                }
                Kind::Gemv {
                    m: rows,
                    n,
                    ref acc,
                } => {
                    let (a, rest) = o.split_at((rows * n) as usize);
                    let (x, c) = rest.split_at(n as usize);
                    let a = dense(&mut arg_pool, &mut max_args, a);
                    let x = dense(&mut arg_pool, &mut max_args, x);
                    let acc = acc.as_ref().map(|codes| {
                        let reads = codes.iter().any(|&code| Fold(code).reads_operand());
                        let c = reads.then(|| dense(&mut arg_pool, &mut max_args, c));
                        let start = arg_pool.len() as u32;
                        arg_pool.extend_from_slice(codes);
                        super::Accum { c, codes: start }
                    });
                    // https://github.com/milanofthe/rsdag/issues/241
                    let scratch_holds_every_operand = (rows * n + n + rows) as usize;
                    max_args = max_args.max(scratch_holds_every_operand);
                    Op::Gemv {
                        a,
                        x,
                        m: rows,
                        n,
                        acc,
                    }
                }
                Kind::Gemm {
                    m: rows,
                    k,
                    n,
                    ref acc,
                } => {
                    let (a, rest) = o.split_at((rows * k) as usize);
                    let (b, c) = rest.split_at((n * k) as usize);
                    let a = dense(&mut arg_pool, &mut max_args, a);
                    let b = dense(&mut arg_pool, &mut max_args, b);
                    let acc = acc.as_ref().map(|codes| {
                        let reads = codes.iter().any(|&code| Fold(code).reads_operand());
                        let c = reads.then(|| dense(&mut arg_pool, &mut max_args, c));
                        let start = arg_pool.len() as u32;
                        arg_pool.extend_from_slice(codes);
                        super::Accum { c, codes: start }
                    });
                    max_args = max_args.max((rows * k + n * k + rows * n) as usize);
                    Op::Gemm {
                        a,
                        b,
                        m: rows,
                        k,
                        n,
                        acc,
                    }
                }
                Kind::Solve { n, k, count } => {
                    let (a, b) = o.split_at((count * n * n) as usize);
                    let a = dense(&mut arg_pool, &mut max_args, a);
                    let b = dense(&mut arg_pool, &mut max_args, b);
                    max_args = max_args.max((count * (n * n + n * k)) as usize);
                    Op::Solve { a, b, n, k, count }
                }
                Kind::Sums { ref starts } => {
                    let start = arg_pool.len() as u32;
                    arg_pool.extend_from_slice(o);
                    let counts = arg_pool.len() as u32;
                    arg_pool.extend_from_slice(starts);
                    Op::Sums {
                        start,
                        counts,
                        n: inst.n_out,
                    }
                }
            };
            ops.push(op);
            dst.push(d);
        }
        let outputs: Vec<u32> = self.roots.iter().map(|&r| slot_of(r, &base)).collect();
        let solves = ops.iter().map(|op| match *op {
            Op::Solve { n, k, .. } => {
                rsdag_graph::semantics::solve_scratch_len(n as usize, k as usize)
            }
            _ => 0,
        });
        let lent_to_one_borrower_at_a_time = self
            .bundles
            .iter()
            .map(|b| b.work_len())
            .chain(solves)
            .max()
            .unwrap_or(0);
        let stages = super::plan_stages(&ops, &dst, &arg_pool, &self.bundles, prolog_ops);
        Tape {
            interp: super::Interp::new(&ops, &dst, &arg_pool, &outputs, next as usize, prolog_ops),
            stages,
            regions,
            lent: lent_to_one_borrower_at_a_time,
            ops,
            dst,
            n_selects,
            arg_pool,
            outputs,
            n_work: next as usize,
            max_args,
            bundles: self.bundles.clone(),
            prolog_ops,
            state_len,
            n_inputs: 0,
        }
    }
}

// https://github.com/milanofthe/rsdag/issues/241
#[derive(Default)]
struct Ready {
    buckets: [Vec<Vec<u32>>; 2],
    empty_above: [usize; 2],
    len: usize,
}

impl Ready {
    fn push(&mut self, pure: bool, kills: u32, i: u32) {
        let (p, k) = (pure as usize, kills as usize);
        let level = &mut self.buckets[p];
        if level.len() <= k {
            level.resize_with(k + 1, Vec::new);
        }
        level[k].push(i);
        self.empty_above[p] = self.empty_above[p].max(k);
        self.len += 1;
    }

    fn best(&mut self) -> Option<(usize, usize)> {
        if self.len == 0 {
            return None;
        }
        for p in [1, 0] {
            let level = &self.buckets[p];
            let hi = &mut self.empty_above[p];
            while *hi > 0 && level.get(*hi).is_none_or(Vec::is_empty) {
                *hi -= 1;
            }
            if level.get(*hi).is_some_and(|b| !b.is_empty()) {
                return Some((p, *hi));
            }
        }
        None
    }

    fn pop(&mut self) -> Option<(bool, u32, u32)> {
        let (p, k) = self.best()?;
        let i = self.buckets[p][k].pop()?;
        self.len -= 1;
        Some((p == 1, k as u32, i))
    }

    fn peek_same(&self, pure: bool, kills: u32) -> Option<u32> {
        self.buckets[pure as usize]
            .get(kills as usize)?
            .last()
            .copied()
    }

    fn swap_top(&mut self, pure: bool, kills: u32, i: u32) {
        let b = &mut self.buckets[pure as usize][kills as usize];
        let top = b.len() - 1;
        b[top] = i;
    }
}
