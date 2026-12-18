//! The native backend: the op stream emitted straight to machine code.
//!
//! The tape already knows what a code generator needs: it is straight-line
//! code over a work array of slots, with every value's lifetime computed.
//! So this backend does the least a compiler can do: for each op, operands
//! come from a small register cache or a load from the work array, one
//! instruction computes, and the result stays in the cache. It is written
//! to its slot in the work array only when it has to be: on eviction, at a
//! host call (which clobbers the caller-saved part of the cache) and at the
//! chunk's end, and then only if some later op still reads it, which the
//! liveness knows. A value that dies inside the chunk never touches
//! memory; nothing is ever spilled anywhere but where the interpreter keeps
//! it anyway. Compile time is linear in the op count, and the chunks are
//! emitted in parallel (`rspool::background`) into one executable
//! mapping.
//!
//! A large program is executed once per evaluation, straight through, so
//! its cost is instruction fetch: the bytes per op. That is why nothing is
//! stored that need not be, why the frequent host routines sit in
//! callee-saved registers, and why the AArch64 side addresses the work
//! array through a moving window.
//!
//! Everything that is not one instruction goes to a host routine: the
//! transcendentals, `Min`/`Max` reductions, bundle calls and dense kernels,
//! the last three with their operands gathered into a scratch area at the
//! end of the work array, so no chunk ever touches the stack beyond its own
//! frame. The code reads the tape's ops, slots and call plan as they are;
//! the one lowering of its own is a small product kernel, emitted as the
//! dots of its entries.
//! Hardware FMA is emitted for `MulAdd` and `Dot` when the target provides
//! it, so native results may differ from the unfused interpreter in the last
//! bits while preserving domain guards, NaN/Inf semantics, and deterministic
//! repeatability. Every transcendental runs through the same reference
//! algorithm or host function. Under `RSDAG_SSE2=1` on x86-64, native code
//! stays non-FMA and bit-exact against the interpreter.

use rsdag_graph::node::{BinOp, CmpOp, ReduceOp, UnaryOp};
use rsdag_graph::ExternBundle;
use rsdag_tape::tape::calls::{Call, Contiguous, Operands, Phase};
use rsdag_tape::tape::{input_index, read, Accum, Fold, Op, Operand, Src, INPUT};
use rsdag_tape::{spread_pure, Bundle, Instances, Program, RuntimeBundle, Tape};
use rustc_hash::FxHashMap;
use std::sync::Arc;

use crate::constants::{
    CODE_ALIGN_BYTES, FLOAT_REG_NUMBERS, HOST_GATHER_MIN_ARGS, KERNEL_OPERANDS_A_XB_ACCUMULATOR,
    LANE_HOST_CALL_VALUES, MAX_LANES,
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::constants::{FORCED_LANES_SCALAR_COST, LANE_HOST_CALL_COST_OPS, LANE_MOVE_COST_OPS};
use crate::host;
use crate::ops::{inline_product, minmax_inline, powi_inline, routine, Liveness, Trig};
use rsdag_graph::constants::FOLD_LANES;

type Bundles = StableArray<Bundle>;

const F64_BYTES: usize = std::mem::size_of::<f64>();

static NATIVE_REGION_OP_RATE: rspool::Rate =
    rspool::Rate::new(rsdag_tape::constants::NATIVE_NS_PER_OP);
use crate::isa::{Arg, Arith, Base, IArg, Isa, Round};
use crate::{Batch, JitError, Lanes, Options};

#[cfg(target_arch = "aarch64")]
type Arch = crate::aarch64::A64<1>;
#[cfg(target_arch = "x86_64")]
type Arch = crate::x86_64::X64<1>;

type ChunkFn = unsafe extern "C" fn(*mut f64, *const f64, *const Layout, *mut f64);

#[repr(C)]
struct BatchCtx {
    work: *mut f64,
    inputs: *const f64,
    layout: *const Layout,
    output: *mut f64,
    count: usize,
    in_stride_bytes: usize,
    out_stride_bytes: usize,
}

const _: () = {
    let w = std::mem::size_of::<usize>();
    assert!(std::mem::offset_of!(BatchCtx, work) == 0);
    assert!(std::mem::offset_of!(BatchCtx, inputs) == w);
    assert!(std::mem::offset_of!(BatchCtx, layout) == std::mem::offset_of!(BatchCtx, inputs) + w);
    assert!(std::mem::offset_of!(BatchCtx, output) == std::mem::offset_of!(BatchCtx, layout) + w);
    assert!(std::mem::offset_of!(BatchCtx, count) == std::mem::offset_of!(BatchCtx, output) + w);
    assert!(
        std::mem::offset_of!(BatchCtx, in_stride_bytes)
            == std::mem::offset_of!(BatchCtx, count) + w
    );
    assert!(
        std::mem::offset_of!(BatchCtx, out_stride_bytes)
            == std::mem::offset_of!(BatchCtx, in_stride_bytes) + w
    );
};

type BatchFn = unsafe extern "C" fn(*const BatchCtx);

/// A tape compiled to native code. Evaluation mirrors [`Tape`]: a
/// caller-owned work buffer, inputs padded with NaN, and the prolog/main
/// split of a specialized tape.
pub struct NativeTape {
    _code_the_chunks_point_into: Mapping,
    chunks: Vec<(ChunkFn, bool)>,
    batch_whole: Option<(BatchFn, bool)>,
    prolog_chunks: usize,
    _descs_the_code_points_to: Vec<Descs>,
    bundles: Bundles,
    _tables_the_code_points_to: Vec<StableArray<u32>>,
    outputs: Vec<u32>,
    deferred: Vec<std::ops::Range<usize>>,
    n_out: usize,
    layout: Box<Layout>,
    n_ops: usize,
    state_len: usize,
    lanes: usize,
    regions: Vec<ChunkRegion>,
    many_widest: usize,
    many_source: Option<(std::sync::Mutex<Option<Tape>>, Options)>,
    many_lanes: std::sync::OnceLock<LaneSet>,
}

struct ChunkRegion {
    starts: Vec<usize>,
    hi: usize,
    ops: usize,
}

fn lane_gather_len<I: Isa>(op: &Op) -> usize {
    let l = I::LANES;
    match *op {
        _ if minmax_inline::<I>(op) => 0,
        Op::Reduce(ReduceOp::Min | ReduceOp::Max, _, n) => (n as usize).max(1) * l,
        _ if routine::<I>(op).is_some() => LANE_HOST_CALL_VALUES * l,
        _ => 0,
    }
}

struct NativeBody {
    tape: NativeTape,
    lanes: LaneSet,
    pure: Vec<bool>,
    rank_among_pure: Vec<Option<usize>>,
    batch: Batch,
    rate: rspool::Rate,
}

impl NativeBody {
    fn run_groups(
        &self,
        work: &mut Vec<f64>,
        args: &[f64],
        n_args: usize,
        out: &mut [f64],
        groups: std::ops::Range<usize>,
    ) {
        work.resize(self.tape.layout.total, 0.0);
        self.run_groups_into(work, args, n_args, out, groups);
    }

    // https://github.com/milanofthe/rsdag/issues/240
    fn run_groups_into(
        &self,
        work: &mut [f64],
        args: &[f64],
        n_args: usize,
        out: &mut [f64],
        groups: std::ops::Range<usize>,
    ) {
        if groups.is_empty() {
            return;
        }
        let n_out = self.tape.n_out;
        if let Some((batch_fn, has_host_call)) = self.tape.batch_whole {
            if n_args >= self.tape.layout.n_inputs {
                self.tape.run_batch_whole(
                    batch_fn,
                    has_host_call,
                    &args[groups.start * n_args..groups.end * n_args],
                    n_args,
                    work,
                    &mut out[groups.start * n_out..groups.end * n_out],
                    groups.len(),
                );
                return;
            }
        }
        for g in groups {
            let ins = &args[g * n_args..(g + 1) * n_args];
            self.tape.run(
                0..self.tape.chunks.len(),
                ins,
                work,
                Some(&mut out[g * n_out..(g + 1) * n_out]),
            );
        }
    }

    fn for_tail(&self, at: &Instances, k0: usize, mut run: impl FnMut(usize, usize, &mut [f64])) {
        if k0 >= at.len() {
            return;
        }
        rsdag_graph::scratch::with_len(self.work_len(), 0.0, |w| {
            for k in k0..at.len() {
                let g = at.at(k);
                run(g, at.row(g), w);
            }
        });
    }

    fn call_batch_serial(&self, args: &[f64], n_groups: usize, n_args: usize, out: &mut [f64]) {
        let at = Instances::first(n_groups, n_args, 0);
        let g0 = self.lanes.run_lanes_first(Phase::Whole, n_groups, |lc, r| {
            self.lanes.run_lanes(
                lc,
                Phase::Whole,
                args,
                &at,
                r,
                self.tape.state_len,
                self.tape.n_out,
                &self.pure,
                &self.rank_among_pure,
                None,
                None,
                Some(&mut *out),
            )
        });
        rsdag_graph::scratch::with::<Vec<f64>, _>(|work| {
            self.run_groups(work, args, n_args, out, g0..n_groups)
        });
    }
}

fn chunked(
    tape: &Tape,
    ops: std::ops::Range<usize>,
    chunk_ops: usize,
    cuts: &[usize],
) -> Vec<std::ops::Range<usize>> {
    debug_assert!(cuts.is_sorted());
    let mut out = Vec::new();
    let mut start = ops.start;
    let mut cut = cuts.iter().copied().filter(|&c| c > ops.start).peekable();
    for k in ops.clone() {
        let inside = stage_of(tape, k).is_some_and(|st| k + 1 < st.hi as usize);
        while cut.peek().is_some_and(|&c| c <= k) {
            cut.next();
        }
        let before_cut = cut.peek() == Some(&(k + 1));
        if (k + 1 - start >= chunk_ops.max(1) || before_cut) && !inside {
            out.push(start..k + 1);
            start = k + 1;
        }
    }
    if start < ops.end {
        out.push(start..ops.end);
    }
    out
}

fn stage_of(tape: &Tape, i: usize) -> Option<&rsdag_tape::tape::Stage> {
    let stages = tape.stages();
    stages
        .get(stages.partition_point(|st| st.hi as usize <= i))
        .filter(|st| st.lo as usize <= i)
}

fn compute_gather_areas(tape: &Tape) -> (FxHashMap<usize, std::ops::Range<usize>>, usize) {
    let mut areas = FxHashMap::default();
    let mut max_end = tape.gather_len();
    let mut stage_at = 0usize;
    let mut active_stage: Option<usize> = None;
    for (i, op) in tape.ops().iter().enumerate() {
        if !matches!(op, Op::Call { .. } | Op::CallProlog { .. }) {
            continue;
        }
        let stage_lo = stage_of(tape, i).map(|st| st.lo as usize);
        if stage_lo != active_stage {
            active_stage = stage_lo;
            stage_at = 0;
        }
        let c = tape.call(i);
        if c.contiguous.is_some() || c.n_groups * c.operands.n_in() >= HOST_GATHER_MIN_ARGS {
            continue;
        }
        let width = c.n_groups * c.n_args;
        let start = if stage_lo.is_some() {
            let s = stage_at;
            stage_at += width;
            s
        } else {
            0
        };
        let end = start + width;
        max_end = max_end.max(end);
        areas.insert(i, start..end);
    }
    (areas, max_end)
}

const PHASES: usize = Phase::Whole as usize + 1;

struct LaneCode {
    tape: NativeTape,
    block_cost_per_phase: [usize; PHASES],
    inputs_moved_per_phase: [Vec<u32>; PHASES],
}

impl LaneCode {
    fn pays(&self, phase: usize, scalar_instance_cost: usize) -> bool {
        self.block_cost_per_phase[phase] < self.tape.lanes * scalar_instance_cost
    }
}

fn can_run_in_lanes(tape: &Tape) -> bool {
    !tape.ops().iter().any(|op| {
        matches!(op, Op::Call { .. } | Op::CallProlog { .. })
            || (matches!(op, Op::Gemv { .. } | Op::Gemm { .. } | Op::Sums { .. })
                && !inline_product(op))
    })
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn lane_profile<A: Isa>(tape: &Tape) -> [(usize, usize); 2] {
    let split = tape.prolog_len();
    let lanes = A::LANES;
    let mut phase_ops_and_host_calls = [(0usize, 0usize); 2];
    for (k, op) in tape.ops().iter().enumerate() {
        let p = &mut phase_ops_and_host_calls[usize::from(k >= split)];
        let lane_host_call = lanes > 1 && matches!(op, Op::Unary(UnaryOp::Exp | UnaryOp::Ln, _));
        p.0 += if lane_host_call {
            1 + LANE_HOST_CALL_COST_OPS
        } else {
            1
        };
        p.1 += usize::from(routine::<A>(op).is_some() && !lane_host_call);
    }
    phase_ops_and_host_calls
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn lane_costs_from(
    lanes: usize,
    phase_ops_and_host_calls: [(usize, usize); 2],
    read_counts: [usize; 2],
    n_state: usize,
    n_out: usize,
) -> ([usize; PHASES], [usize; PHASES]) {
    let [(o0, h0), (o1, h1)] = phase_ops_and_host_calls;
    let [r0, r1] = read_counts;
    let phases = [
        (o0, h0, r0 + n_state),
        (o1, h1, r1 + n_state + n_out),
        (o0 + o1, h0 + h1, r0 + r1 + n_out),
    ];
    let block = phases.map(|(ops, host, moved)| {
        ops - host + lanes * (host * (1 + LANE_HOST_CALL_COST_OPS) + moved * LANE_MOVE_COST_OPS)
    });
    (block, phases.map(|(ops, _, _)| ops))
}

struct LaneSet {
    lanes_widest_first: Vec<LaneCode>,
    scalar_cost_per_phase: [usize; PHASES],
}

impl LaneSet {
    fn empty() -> Self {
        LaneSet {
            lanes_widest_first: Vec::new(),
            scalar_cost_per_phase: [0; PHASES],
        }
    }

    fn widest_paying(tape: &Tape, opts: &Options, n_out: usize, whole_only: bool) -> usize {
        if opts.lanes == Lanes::Never || !can_run_in_lanes(tape) {
            return 1;
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let (n, split, sl) = (tape.n_ops(), tape.prolog_len(), tape.state_len());
            let read_counts = [tape.reads(0..split).len(), tape.reads(split..n).len()];
            let check = |w: usize, prof: [(usize, usize); 2]| -> bool {
                let (block, one) = lane_costs_from(w, prof, read_counts, sl, n_out);
                let scalar = if opts.lanes == Lanes::Auto {
                    one
                } else {
                    [FORCED_LANES_SCALAR_COST; PHASES]
                };
                if whole_only {
                    block[Phase::Whole as usize] < w * scalar[Phase::Whole as usize]
                } else {
                    (0..PHASES).any(|k| block[k] < w * scalar[k])
                }
            };
            #[cfg(target_arch = "x86_64")]
            {
                use crate::x86_64::X64;
                if crate::x86_64::features().avx2
                    && check(MAX_LANES, lane_profile::<X64<MAX_LANES>>(tape))
                {
                    return MAX_LANES;
                }
                if check(2, lane_profile::<X64<2>>(tape)) {
                    return 2;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                use crate::aarch64::A64;
                if check(2, lane_profile::<A64<2>>(tape)) {
                    return 2;
                }
            }
        }
        let _ = (tape, opts, n_out, whole_only);
        1
    }

    fn compile(tape: &Tape, opts: &Options, n_out: usize, whole_only: bool) -> Self {
        if opts.lanes == Lanes::Never || !can_run_in_lanes(tape) {
            return LaneSet::empty();
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (tape, opts, n_out, whole_only);
            LaneSet::empty()
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let mut scalar = [FORCED_LANES_SCALAR_COST; PHASES];
            let mut lanes_widest_first: Vec<LaneCode> = Vec::new();
            let (n, split, sl) = (tape.n_ops(), tape.prolog_len(), tape.state_len());
            let reads0 = tape.reads(0..split);
            let reads1 = tape.reads(split..n);
            let read_counts = [reads0.len(), reads1.len()];
            let mut whole = [reads0.as_slice(), reads1.as_slice()].concat();
            whole.sort_unstable();
            whole.dedup();
            let lane_opts = Options {
                chunk_ops: opts.chunk_ops,
                ..Options::default()
            };
            let mut try_width =
                |w: usize,
                 prof: [(usize, usize); 2],
                 build: fn(&Tape, &Options) -> Result<NativeTape, JitError>| {
                    let (block, one) = lane_costs_from(w, prof, read_counts, sl, n_out);
                    if opts.lanes == Lanes::Auto {
                        scalar = one;
                    }
                    let pays = if whole_only {
                        block[Phase::Whole as usize] < w * scalar[Phase::Whole as usize]
                    } else {
                        (0..PHASES).any(|k| block[k] < w * scalar[k])
                    };
                    if pays {
                        if let Ok(lt) = build(tape, &lane_opts) {
                            lanes_widest_first.push(LaneCode {
                                tape: lt,
                                block_cost_per_phase: block,
                                inputs_moved_per_phase: [
                                    reads0.clone(),
                                    reads1.clone(),
                                    whole.clone(),
                                ],
                            });
                        }
                    }
                };
            #[cfg(target_arch = "x86_64")]
            {
                use crate::x86_64::X64;
                if crate::x86_64::features().avx2 {
                    try_width(MAX_LANES, lane_profile::<X64<MAX_LANES>>(tape), |t, o| {
                        NativeTape::compile_isa::<X64<MAX_LANES>>(t, o, &[], 0, false)
                    });
                }
                try_width(2, lane_profile::<X64<2>>(tape), |t, o| {
                    NativeTape::compile_isa::<X64<2>>(t, o, &[], 0, false)
                });
            }
            #[cfg(target_arch = "aarch64")]
            {
                use crate::aarch64::A64;
                try_width(2, lane_profile::<A64<2>>(tape), |t, o| {
                    NativeTape::compile_isa::<A64<2>>(t, o, &[], 0, false)
                });
            }
            debug_assert!(lanes_widest_first
                .windows(2)
                .all(|w| w[0].tape.lanes > w[1].tape.lanes));
            LaneSet {
                lanes_widest_first,
                scalar_cost_per_phase: scalar,
            }
        }
    }

    fn widest(&self) -> usize {
        self.lanes_widest_first
            .first()
            .map_or(1, |lc| lc.tape.lanes)
    }

    fn run_lanes_first(
        &self,
        phase: Phase,
        n: usize,
        mut run: impl FnMut(&LaneCode, std::ops::Range<usize>),
    ) -> usize {
        let (k, one) = (phase as usize, self.scalar_cost_per_phase[phase as usize]);
        let pays = |lc: &&LaneCode| lc.pays(k, one);
        let Some(widest) = self.lanes_widest_first.iter().find(pays) else {
            return 0;
        };
        let full = n / widest.tape.lanes * widest.tape.lanes;
        if full > 0 {
            run(widest, 0..full);
        }
        let rest = n - full;
        let mut best = [(0usize, None::<usize>); MAX_LANES];
        for m in 1..=rest {
            best[m] = (best[m - 1].0 + one, None);
            for (i, lc) in self
                .lanes_widest_first
                .iter()
                .enumerate()
                .filter(|(_, lc)| pays(lc))
            {
                let c = best[m.saturating_sub(lc.tape.lanes)].0 + lc.block_cost_per_phase[k];
                if c < best[m].0 {
                    best[m] = (c, Some(i));
                }
            }
        }
        let (mut g, mut m) = (full, rest);
        while m > 0 {
            match best[m].1 {
                Some(i) => {
                    let w = self.lanes_widest_first[i].tape.lanes.min(m);
                    run(&self.lanes_widest_first[i], g..g + w);
                    g += w;
                    m -= w;
                }
                None => m -= 1,
            }
        }
        g
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lanes(
        &self,
        lc: &LaneCode,
        phase: Phase,
        args: &[f64],
        at: &Instances,
        block: std::ops::Range<usize>,
        sl: usize,
        n_out: usize,
        pure: &[bool],
        rank_among_pure: &[Option<usize>],
        states: Option<&[f64]>,
        mut states_out: Option<&mut [f64]>,
        mut out: Option<&mut [f64]>,
    ) {
        let lt = &lc.tape;
        let l = lt.lanes;
        let (n_args, stride) = (at.n_args, at.stride);
        let n_in = lt.layout.n_inputs.max(n_args).max(pure.len());
        let moved = &lc.inputs_moved_per_phase[phase as usize];
        let range = match phase {
            Phase::Prolog => 0..lt.prolog_chunks,
            Phase::Main => lt.prolog_chunks..lt.chunks.len(),
            Phase::Whole => 0..lt.chunks.len(),
        };
        rsdag_graph::scratch::with_len(lt.layout.total, 0.0, |work: &mut [f64]| {
            rsdag_graph::scratch::with_len(n_in * l, f64::NAN, |ins: &mut [f64]| {
                let end = block.end;
                // https://github.com/milanofthe/rsdag/issues/240
                let mut state_rows_in_lanes: Option<[usize; MAX_LANES]> = None;
                for c in block.step_by(l) {
                    let mut rows = [usize::MAX; MAX_LANES];
                    for (lane, r) in rows.iter_mut().enumerate().take(l) {
                        *r = at.row(at.at((c + lane).min(end - 1)));
                    }
                    let fresh = phase != Phase::Main || state_rows_in_lanes != Some(rows);
                    if fresh {
                        state_rows_in_lanes = (phase == Phase::Main).then_some(rows);
                    }
                    for lane in 0..l {
                        let g = at.at((c + lane).min(end - 1));
                        let a = &args[g * n_args..(g + 1) * n_args];
                        for &k in moved {
                            let k = k as usize;
                            ins[k * l + lane] = if phase == Phase::Prolog {
                                rank_among_pure
                                    .get(k)
                                    .copied()
                                    .flatten()
                                    .map_or(f64::NAN, |r| a[r])
                            } else {
                                a.get(k).copied().unwrap_or(f64::NAN)
                            };
                        }
                        if let Some(st) = states.filter(|_| fresh) {
                            let row = &st[at.row(g) * stride..][..sl];
                            for (s, &v) in row.iter().enumerate() {
                                work[s * l + lane] = v;
                            }
                        }
                    }
                    lt.run(range.clone(), ins, work, None);
                    for lane in 0..l.min(end - c) {
                        let g = at.at(c + lane);
                        if let Some(st) = states_out.as_deref_mut() {
                            let row = &mut st[at.row(g) * stride..][..sl];
                            for (s, v) in row.iter_mut().enumerate() {
                                *v = work[s * l + lane];
                            }
                        }
                        if let Some(o) = out.as_deref_mut() {
                            let a = &args[g * n_args..(g + 1) * n_args];
                            for (k, &slot) in lt.outputs[..n_out].iter().enumerate() {
                                o[g * n_out + k] = match input_index(slot) {
                                    Some(_) => read(a, work, slot),
                                    None => work[slot as usize * l + lane],
                                };
                            }
                        }
                    }
                }
            })
        });
    }
}

impl ExternBundle for NativeBody {
    fn n_outputs(&self) -> usize {
        self.tape.n_out
    }
    fn work_len(&self) -> usize {
        self.tape.layout.total + self.pure.len()
    }
    fn call_into(&self, args: &[f64], work: &mut [f64], out: &mut [f64]) {
        let w = &mut work[..self.tape.layout.total];
        self.run_groups_into(w, args, args.len(), out, 0..1);
    }
}

impl RuntimeBundle for NativeBody {
    fn rate(&self) -> &rspool::Rate {
        &self.rate
    }
    fn batch_lanes(&self) -> usize {
        self.lanes.widest()
    }
    fn state_len(&self) -> usize {
        self.tape.state_len
    }
    fn pure_args(&self) -> &[bool] {
        &self.pure
    }
    fn prolog_into(&self, pure: &[f64], work: &mut [f64], state: &mut [f64]) {
        let (w, a) = work.split_at_mut(self.tape.layout.total);
        let a = &mut a[..self.pure.len()];
        spread_pure(&self.pure, pure, a);
        self.tape.run(0..self.tape.prolog_chunks, a, w, None);
        let sl = self.tape.state_len;
        state[..sl].copy_from_slice(&w[..sl]);
    }
    fn main_into(&self, args: &[f64], state: &[f64], work: &mut [f64], out: &mut [f64]) {
        let w = &mut work[..self.tape.layout.total];
        let sl = self.tape.state_len;
        w[..sl].copy_from_slice(&state[..sl]);
        self.tape.run(
            self.tape.prolog_chunks..self.tape.chunks.len(),
            args,
            w,
            Some(&mut out[..self.tape.n_out]),
        );
    }
    fn prolog_batch(&self, pure: &[f64], states: &mut [f64], at: &Instances) {
        let k0 = self
            .lanes
            .run_lanes_first(Phase::Prolog, at.len(), |lc, r| {
                self.lanes.run_lanes(
                    lc,
                    Phase::Prolog,
                    pure,
                    at,
                    r,
                    self.tape.state_len,
                    self.tape.n_out,
                    &self.pure,
                    &self.rank_among_pure,
                    None,
                    Some(&mut *states),
                    None,
                )
            });
        let (na, sl, st) = (at.n_args, self.tape.state_len, at.stride);
        self.for_tail(at, k0, |g, r, w| {
            let p = &pure[g * na..(g + 1) * na];
            self.prolog_into(p, w, &mut states[r * st..r * st + sl]);
        });
    }
    fn main_batch(&self, args: &[f64], states: &[f64], out: &mut [f64], at: &Instances) {
        let k0 = self.lanes.run_lanes_first(Phase::Main, at.len(), |lc, r| {
            self.lanes.run_lanes(
                lc,
                Phase::Main,
                args,
                at,
                r,
                self.tape.state_len,
                self.tape.n_out,
                &self.pure,
                &self.rank_among_pure,
                Some(states),
                None,
                Some(&mut *out),
            )
        });
        let (na, sl, st, no) = (at.n_args, self.tape.state_len, at.stride, self.tape.n_out);
        self.for_tail(at, k0, |g, r, w| {
            let a = &args[g * na..(g + 1) * na];
            let s = &states[r * st..r * st + sl];
            self.main_into(a, s, w, &mut out[g * no..(g + 1) * no]);
        });
    }
    fn call_batch(&self, args: &[f64], n_groups: usize, n_args: usize, out: &mut [f64]) {
        if self.batch == Batch::Serial {
            self.call_batch_serial(args, n_groups, n_args, out);
            return;
        }
        let work = match self.batch {
            Batch::Always => rspool::Work::ns(f64::INFINITY),
            _ => rspool::Work::of((n_groups * self.tape.n_ops) as f64, &self.rate),
        };
        if self.tape.n_out == 0 {
            self.call_batch_serial(args, n_groups, n_args, out);
            return;
        }
        rspool::chunks_mut(out, self.tape.n_out, work, |g0, dst| {
            let count = dst.len() / self.tape.n_out;
            let ins = &args[g0 * n_args..(g0 + count) * n_args];
            self.call_batch_serial(ins, count, n_args, dst);
        });
    }
}

fn native_body(
    body: &Tape,
    pure: &[bool],
    no: usize,
    opts: &Options,
) -> Result<Arc<dyn RuntimeBundle>, JitError> {
    let _s = rsprobe::scope!("body");
    let lanes = LaneSet::compile(body, opts, no, false);
    rsprobe::add!("lane forms", lanes.lanes_widest_first.len());
    Ok(Arc::new(NativeBody {
        tape: NativeTape::compile_isa::<Arch>(body, opts, &[], no, false)?,
        lanes,
        pure: pure.to_vec(),
        rank_among_pure: pure
            .iter()
            .scan(0, |next, &p| {
                *next += usize::from(p);
                Some(p.then(|| *next - 1))
            })
            .collect(),
        batch: opts.batch,
        rate: rspool::Rate::new(rsdag_tape::constants::NATIVE_NS_PER_OP),
    }))
}

// https://github.com/milanofthe/rsdag/issues/246
fn options_key(opts: &Options) -> u64 {
    let batch = match opts.batch {
        Batch::Serial => 0,
        Batch::Parallel => 1,
        Batch::Always => 2,
    };
    let lanes = match opts.lanes {
        Lanes::Auto => 0,
        Lanes::Always => 1,
        Lanes::Never => 2,
    };
    let fields_and_widths = [
        (u64::from(opts.background), 1),
        (lanes, 2),
        (batch, 2),
        (u64::from(opts.chunk_ops), u32::BITS),
    ];
    (fields_and_widths.into_iter()).fold(0, |key, (field, bits)| {
        debug_assert!(field >> bits == 0);
        (key << bits) | field
    })
}

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub(crate) gather_start: usize,
    pub(crate) scratch_start: usize,
    pub(crate) scratch_len: usize,
    total: usize,
    pub(crate) n_inputs: usize,
}

struct StableArray<T> {
    ptr: std::ptr::NonNull<T>,
    len: usize,
    cap: usize,
}

// SAFETY: `StableArray<T>` has sole ownership of its allocation during emission
// and is immutable while `NativeTape` is shared across threads.
unsafe impl<T: Send> Send for StableArray<T> {}
unsafe impl<T: Sync> Sync for StableArray<T> {}

impl<T> StableArray<T> {
    fn with_capacity(cap: usize) -> Self {
        if cap == 0 || std::mem::size_of::<T>() == 0 {
            return StableArray {
                ptr: std::ptr::NonNull::dangling(),
                len: 0,
                cap,
            };
        }
        let layout = std::alloc::Layout::array::<T>(cap).expect("descriptor array layout");
        // SAFETY: `cap > 0` and `size_of::<T>() > 0`, so `layout.size() > 0`.
        let raw = unsafe { std::alloc::alloc(layout) };
        let ptr = std::ptr::NonNull::new(raw.cast::<T>())
            .unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        StableArray { ptr, len: 0, cap }
    }

    fn push_and_addr(&mut self, value: T) -> (usize, *const T) {
        assert!(self.len < self.cap, "descriptors counted before emission");
        let idx = self.len;
        // SAFETY: `idx < self.cap` lies within the allocation and is written
        // through the raw base pointer without creating an `&mut [T]` over
        // earlier elements whose addresses are already baked into code.
        let slot = unsafe { self.ptr.as_ptr().add(idx) };
        unsafe { slot.write(value) };
        self.len += 1;
        (idx, slot as *const T)
    }

    fn from_vec(src: Vec<T>) -> Self {
        let mut arr = Self::with_capacity(src.len());
        for value in src {
            arr.push_and_addr(value);
        }
        arr
    }

    fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: elements `0..self.len` are initialized and immutable while shared.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    fn addr_of(&self, idx: usize) -> *const T {
        assert!(idx < self.len, "descriptor index out of bounds");
        // SAFETY: `idx < self.len <= self.cap` lies within the allocation.
        unsafe { self.ptr.as_ptr().add(idx) as *const T }
    }
}

impl<T: Copy> StableArray<T> {
    fn from_slice(src: &[T]) -> Self {
        let mut arr = Self::with_capacity(src.len());
        if !src.is_empty() {
            // SAFETY: `arr.ptr` has capacity for `src.len()` elements and does
            // not overlap `src`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), arr.ptr.as_ptr(), src.len());
            }
            arr.len = src.len();
        }
        arr
    }
}

impl<T> Drop for StableArray<T> {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: elements `0..self.len` are initialized and owned by `self`.
            unsafe {
                std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                    self.ptr.as_ptr(),
                    self.len,
                ));
            }
        }
        if self.cap > 0 && std::mem::size_of::<T>() > 0 {
            let layout = std::alloc::Layout::array::<T>(self.cap).expect("descriptor array layout");
            // SAFETY: `self.ptr` was allocated with `layout` in `with_capacity`.
            unsafe { std::alloc::dealloc(self.ptr.as_ptr().cast(), layout) };
        }
    }
}

struct Emitted {
    bytes: Vec<u8>,
    batch_off: Option<usize>,
    has_host_call: bool,
    calls: StableArray<Call<'static>>,
    kernels: StableArray<host::KernelDesc>,
    sums: StableArray<host::SumsDesc>,
    tables: Vec<StableArray<u32>>,
}

type Descs = (
    StableArray<Call<'static>>,
    StableArray<host::KernelDesc>,
    StableArray<host::SumsDesc>,
);

// SAFETY: the mapping is immutable after `Mapping::new`, so calling the
// code from any thread is sound.
unsafe impl Send for Mapping {}
// SAFETY: as for `Send`, nothing writes the mapping after `Mapping::new`.
unsafe impl Sync for Mapping {}

impl NativeTape {
    pub fn compile(tape: &Tape) -> Result<NativeTape, JitError> {
        Self::compile_opts(tape, &Options::default(), &[])
    }

    /// Compile with `opts` and keep the slots in `live` available in the
    /// work array. For example, a consumer can read a specialized tape's
    /// [`prolog_guards`](rsdag_tape::SpecializedTape::prolog_guards) after
    /// [`eval_prolog_into`](rsdag_tape::Program::eval_prolog_into).
    /// The generated code can write other results directly to `out` without
    /// leaving a copy in the work array.
    pub fn compile_opts(tape: &Tape, opts: &Options, live: &[u32]) -> Result<NativeTape, JitError> {
        Self::compile_isa::<Arch>(tape, opts, live, tape.outputs().len(), true)
    }

    fn compile_isa<A: Isa>(
        tape: &Tape,
        opts: &Options,
        live: &[u32],
        n_out: usize,
        support_many_lanes: bool,
    ) -> Result<NativeTape, JitError> {
        let _s = rsprobe::scope!("native");
        let chunk_ops = opts.chunk_ops as usize;
        if !cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
            return Err(JitError::Unsupported);
        }
        let (n, split) = (tape.n_ops(), tape.prolog_len());
        let ops = tape.ops();
        let lanes = A::LANES;
        if lanes > 1 && !can_run_in_lanes(tape) {
            return Err(JitError::Unsupported);
        }
        let o = *opts;
        let key = options_key(opts);
        let backend = rsdag_tape::BodyBackend {
            compile: Some(Arc::new(move |t: &Tape, pure: &[bool], n_out: usize| {
                native_body(t, pure, n_out, &o).ok()
            })),
            key,
            submit: opts
                .background
                .then(|| -> rsdag_tape::Submit { Arc::new(crate::submit) }),
            variants: None,
        };
        let bundles: Result<Vec<Bundle>, JitError> = {
            let _s = rsprobe::scope!("bundles");
            tape.bundles()
                .iter()
                .map(|b| {
                    let body = match b {
                        Bundle::Extern(_) | Bundle::Compiled(_) => return Ok(b.clone()),
                        Bundle::Body(body) => body,
                    };
                    let make = || -> Result<Arc<dyn RuntimeBundle>, JitError> {
                        if let Some(v) = body.with_backend(&backend) {
                            return Ok(v as Arc<dyn RuntimeBundle>);
                        }
                        native_body(body.body(), body.pure_args(), body.n_outputs(), opts)
                    };
                    body.backend_cache()
                        .get_or_try_insert(key, make)
                        .map(Bundle::Compiled)
                })
                .collect()
        };
        let bundles = StableArray::from_vec(bundles?);
        let reads = [tape.reads(0..split), tape.reads(split..n)];
        let n_inputs = (reads.iter().flatten().copied())
            .chain(tape.outputs().iter().filter_map(|&o| input_index(o)))
            .map(|i| i as usize + 1)
            .max()
            .unwrap_or(0);
        let (gather_areas, gather_len) = match lanes {
            1 => compute_gather_areas(tape),
            _ => (
                FxHashMap::default(),
                ops.iter().map(lane_gather_len::<A>).max().unwrap_or(0),
            ),
        };
        let n_work = tape.n_slots();
        assert!(lanes == 1 || n_out == 0);
        let (mut liveness, deferred) = Liveness::new(tape, live, n_out);
        let scratch_len = (bundles.as_slice().iter().map(|b| b.work_len()))
            .chain([tape.lent()])
            .max()
            .unwrap_or(0);
        let mut layout = Box::new(Layout {
            gather_start: n_work * lanes,
            scratch_start: n_work * lanes + gather_len,
            scratch_len,
            total: (n_work * lanes + gather_len + scratch_len).max(1),
            n_inputs,
        });
        let mut cuts: Vec<usize> = (tape.regions().iter())
            .flat_map(|r| r.starts.iter().chain([&r.hi]))
            .map(|&k| k as usize)
            .collect();
        cuts.sort_unstable();
        if lanes == 1 {
            liveness.pair_trig(tape, &cuts, &mut layout.total);
        }
        let pro = chunked(tape, 0..split, chunk_ops, &cuts);
        let prolog_chunks = pro.len();
        let jobs: Vec<std::ops::Range<usize>> = pro
            .into_iter()
            .chain(chunked(tape, split..n, chunk_ops, &cuts))
            .collect();
        debug_assert!(jobs.iter().all(|r| r.end <= split || r.start >= split));
        let chunk_at =
            |k: u32| (jobs.binary_search_by_key(&(k as usize), |r| r.start)).unwrap_or(jobs.len());
        // https://github.com/milanofthe/rsdag/issues/240
        let serial = lanes > 1;
        let regions: Vec<ChunkRegion> = (tape.regions().iter())
            .filter(|_| !serial)
            .map(|r| ChunkRegion {
                starts: r.starts.iter().map(|&k| chunk_at(k)).collect(),
                hi: chunk_at(r.hi),
                ops: r.ops() as usize,
            })
            .collect();
        let emit_batch_whole = lanes == 1
            && jobs.len() == 1
            && prolog_chunks == 0
            && regions.is_empty()
            && deferred.is_empty();
        let emitted: Result<Vec<Emitted>, JitError> = {
            let _s = rsprobe::scope!("emit");
            let node = rsprobe::current();
            rspool::background::map(jobs.len(), |k| {
                let _node = node.enter();
                emit_chunk::<A>(
                    tape,
                    jobs[k].clone(),
                    &layout,
                    &liveness,
                    &bundles,
                    &gather_areas,
                    emit_batch_whole,
                )
            })
            .into_iter()
            .collect()
        };
        let emitted = emitted?;
        // https://github.com/milanofthe/rsdag/issues/240
        let size = emitted
            .iter()
            .map(|e| e.bytes.len() + CODE_ALIGN_BYTES - 1)
            .sum();
        let mut bytes: Vec<u8> = Vec::with_capacity(size);
        let mut offsets = Vec::with_capacity(emitted.len());
        let mut descs = Vec::with_capacity(emitted.len());
        let mut tables = Vec::new();
        let mut batch_entry: Option<(usize, bool)> = None;
        for e in emitted {
            bytes.resize(bytes.len().next_multiple_of(CODE_ALIGN_BYTES), 0);
            let chunk_start = bytes.len();
            offsets.push((chunk_start, e.has_host_call));
            if let Some(rel) = e.batch_off {
                batch_entry = Some((chunk_start + rel, e.has_host_call));
            }
            bytes.extend_from_slice(&e.bytes);
            descs.push((e.calls, e.kernels, e.sums));
            tables.extend(e.tables);
        }
        rsprobe::add!("ops", n);
        rsprobe::add!("chunks", offsets.len());
        rsprobe::add!("code bytes", bytes.len());
        let code = {
            let _s = rsprobe::scope!("map");
            Mapping::new(&bytes)?
        };
        let chunks = offsets
            .iter()
            .map(|&(o, has_host_call)| {
                // SAFETY: each offset is the entry of a function emitted for
                // the `ChunkFn` convention, inside the mapping, which the
                // tape keeps.
                let f = unsafe { std::mem::transmute::<*mut u8, ChunkFn>(code.ptr.add(o)) };
                (f, has_host_call)
            })
            .collect();
        let batch_whole = batch_entry.map(|(o, has_host_call)| {
            // SAFETY: `o` is the entry of the `BatchFn` emitted inside `code`.
            let f = unsafe { std::mem::transmute::<*mut u8, BatchFn>(code.ptr.add(o)) };
            (f, has_host_call)
        });
        let many_widest = if support_many_lanes && lanes == 1 {
            LaneSet::widest_paying(tape, opts, n_out, true)
        } else {
            1
        };
        let many_source =
            (many_widest > 1).then(|| (std::sync::Mutex::new(Some(tape.clone())), *opts));
        Ok(NativeTape {
            _code_the_chunks_point_into: code,
            chunks,
            batch_whole,
            _descs_the_code_points_to: descs,
            prolog_chunks,
            bundles,
            _tables_the_code_points_to: tables,
            outputs: tape.outputs().to_vec(),
            deferred,
            n_out,
            layout,
            n_ops: n,
            state_len: tape.state_len(),
            lanes,
            regions,
            many_widest,
            many_source,
            many_lanes: std::sync::OnceLock::new(),
        })
    }

    fn padded<R>(&self, inputs: &[f64], f: impl FnOnce(&[f64]) -> R) -> R {
        match inputs.len() < self.layout.n_inputs {
            true => rsdag_graph::scratch::with(|buf: &mut Vec<f64>| {
                buf.clear();
                buf.extend_from_slice(inputs);
                buf.resize(self.layout.n_inputs, f64::NAN);
                f(buf)
            }),
            false => f(inputs),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_whole(
        &self,
        batch_fn: BatchFn,
        has_host_call: bool,
        inputs: &[f64],
        stride: usize,
        work: &mut [f64],
        out: &mut [f64],
        count: usize,
    ) {
        debug_assert!(count > 0);
        assert!(
            work.len() >= self.layout.total
                && stride >= self.layout.n_inputs
                && inputs.len() >= count * stride
                && out.len() >= count * self.n_out,
            "buffers not prepared by this tape"
        );
        let ctx = BatchCtx {
            work: work.as_mut_ptr(),
            inputs: inputs.as_ptr(),
            layout: &*self.layout as *const Layout,
            output: out.as_mut_ptr(),
            count,
            in_stride_bytes: stride * F64_BYTES,
            out_stride_bytes: self.n_out * F64_BYTES,
        };
        // SAFETY: all buffer bounds are validated above, `self` owns the code
        // and descriptor tables, and `count > 0`.
        unsafe { batch_fn(&ctx) };
        if has_host_call {
            host::resume_panic();
        }
    }

    fn run(
        &self,
        range: std::ops::Range<usize>,
        inputs: &[f64],
        work: &mut [f64],
        mut out: Option<&mut [f64]>,
    ) {
        let output_addr = match out.as_deref_mut() {
            Some(buf) => {
                assert_eq!(buf.len(), self.n_out, "output buffer of the wrong size");
                buf.as_mut_ptr() as usize
            }
            None => {
                assert!(self.n_out == 0 || range.end <= self.prolog_chunks);
                0
            }
        };
        assert!(
            work.len() >= self.layout.total && inputs.len() >= self.layout.n_inputs * self.lanes,
            "buffers not prepared by this tape"
        );
        let (wp, ip, lp) = (
            work.as_mut_ptr(),
            inputs.as_ptr(),
            &*self.layout as *const Layout,
        );
        let (work_addr_sendable, inputs_addr_sendable, layout_addr_sendable) =
            (wp as usize, ip as usize, lp as usize);
        let chunk = |c: usize| {
            let (w, i, l) = (
                work_addr_sendable as *mut f64,
                inputs_addr_sendable as *const f64,
                layout_addr_sendable as *const Layout,
            );
            let (f, has_host_call) = self.chunks[c];
            // SAFETY: the buffers were checked above, the code and the
            // tables it addresses live as long as `self`; a region's pieces
            // write disjoint slots. Each output store belongs to one main
            // op, and only main chunks with a checked buffer emit stores.
            unsafe { f(w, i, l, output_addr as *mut f64) };
            if has_host_call {
                host::resume_panic();
            }
        };
        let mut next = self.regions.partition_point(|r| r.starts[0] < range.start);
        let mut c = range.start;
        while c < range.end {
            if let Some(r) = self.regions.get(next).filter(|r| r.starts[0] == c) {
                next += 1;
                if r.hi <= range.end {
                    let _s = rsprobe::scope!(TRACE, "region");
                    let piece = |k: usize| {
                        let end = r.starts.get(k + 1).copied().unwrap_or(r.hi);
                        (r.starts[k]..end).for_each(chunk);
                    };
                    rspool::Work::of(r.ops as f64, &NATIVE_REGION_OP_RATE)
                        .run(r.starts.len(), &piece);
                    c = r.hi;
                    continue;
                }
            }
            chunk(c);
            c += 1;
        }
        if let Some(out) = out {
            for span in &self.deferred {
                rsdag_tape::tape::write_outputs(
                    &self.outputs[span.clone()],
                    inputs,
                    work,
                    &mut out[span.clone()],
                );
            }
        }
    }

    /// The bundles the calls call, by index, each as this backend runs it;
    /// mirrors [`Tape::bundles`].
    pub fn bundles(&self) -> &[Bundle] {
        self.bundles.as_slice()
    }

    fn eval_range(
        &self,
        range: std::ops::Range<usize>,
        inputs: &[f64],
        work: &mut [f64],
        out: Option<&mut [f64]>,
    ) {
        self.padded(inputs, |inputs| self.run(range, inputs, work, out))
    }
}

enum FoldedOp {
    Mem(Base, usize),
    Const(f64),
}

struct Emitter<'a, I: Isa> {
    isa: I,
    tape: &'a Tape,
    bundles: &'a Bundles,
    gather_areas: &'a FxHashMap<usize, std::ops::Range<usize>>,
    layout: Layout,
    live: &'a Liveness,
    pos: u32,
    chunk_end: u32,
    next_host_call: u32,
    slot_of_cache: Vec<Option<u32>>,
    dirty: Vec<bool>,
    death: Vec<u32>,
    cache_of_slot: FxHashMap<u32, usize>,
    const_of_slot: FxHashMap<u32, f64>,
    cache_of_reg: [u8; FLOAT_REG_NUMBERS],
    pinned: Vec<bool>,
    reads_left_in_op: FxHashMap<u32, u32>,
    calls: StableArray<Call<'static>>,
    kernels: StableArray<host::KernelDesc>,
    sums: StableArray<host::SumsDesc>,
    tables: Vec<StableArray<u32>>,
}

impl<'a, I: Isa> Emitter<'a, I> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tape: &'a Tape,
        bundles: &'a Bundles,
        gather_areas: &'a FxHashMap<usize, std::ops::Range<usize>>,
        layout: Layout,
        live: &'a Liveness,
        hot: &[*const ()],
        chunk_end: u32,
        n_calls: usize,
        n_kernels: usize,
        n_sums: usize,
    ) -> Emitter<'a, I> {
        let mut index = [0u8; FLOAT_REG_NUMBERS];
        for (i, &r) in I::CACHE.iter().enumerate() {
            index[r as usize] = i as u8;
        }
        Emitter {
            isa: I::new(hot),
            tape,
            bundles,
            gather_areas,
            layout,
            live,
            pos: 0,
            chunk_end,
            next_host_call: u32::MAX,
            slot_of_cache: vec![None; I::CACHE.len()],
            dirty: vec![false; I::CACHE.len()],
            death: vec![0; I::CACHE.len()],
            cache_of_slot: Default::default(),
            const_of_slot: Default::default(),
            cache_of_reg: index,
            pinned: vec![false; I::CACHE.len()],
            reads_left_in_op: FxHashMap::default(),
            calls: StableArray::with_capacity(n_calls),
            kernels: StableArray::with_capacity(n_kernels),
            sums: StableArray::with_capacity(n_sums),
            tables: Vec::new(),
        }
    }

    fn drop_index(&mut self, i: usize) {
        if let Some(s) = self.slot_of_cache[i].take() {
            let read_by_current_op_or_later = self.death[i] >= self.pos;
            if self.dirty[i] && read_by_current_op_or_later {
                self.isa.store(I::CACHE[i], Base::Work, Self::slot_off(s));
            }
            self.dirty[i] = false;
            self.cache_of_slot.remove(&s);
        }
    }
    fn flush(&mut self) {
        for i in 0..I::CACHE.len() {
            self.drop_index(i);
        }
    }
    fn fresh(&mut self) -> u8 {
        self.fresh_in(I::SAVED..I::CACHE.len())
    }
    fn fresh_for(&mut self, slot: u32) -> u8 {
        self.fresh_until(self.live.death(slot, self.pos, true))
    }
    // https://github.com/milanofthe/rsdag/issues/240
    fn fresh_until(&mut self, death: u32) -> u8 {
        let host_call_before_death = I::SAVED > 0 && self.next_host_call <= death;
        if host_call_before_death {
            self.fresh_in(0..I::SAVED)
        } else {
            self.fresh_in(I::SAVED..I::CACHE.len())
        }
    }
    fn fresh_in(&mut self, pool: std::ops::Range<usize>) -> u8 {
        let n = I::CACHE.len();
        let other = if pool.start == 0 {
            I::SAVED..n
        } else {
            0..I::SAVED
        };
        let take = |e: &mut Self, i: usize| {
            e.drop_index(i);
            e.pinned[i] = true;
            I::CACHE[i]
        };
        for i in pool.clone().chain(other) {
            let free = match self.slot_of_cache[i] {
                None => true,
                Some(s) => {
                    let input_reloads_from_inputs = input_index(s).is_some();
                    input_reloads_from_inputs || self.death[i] < self.pos
                }
            };
            if !self.pinned[i] && free {
                return take(self, i);
            }
        }
        let belady_victim = |e: &Self, r: std::ops::Range<usize>| {
            r.filter(|&i| !e.pinned[i]).max_by_key(|&i| {
                let next = e.slot_of_cache[i].map_or(u32::MAX, |s| e.live.next_read(s, e.pos));
                let clean_saves_a_store = !e.dirty[i];
                (next, clean_saves_a_store)
            })
        };
        match belady_victim(self, pool).or_else(|| belady_victim(self, 0..n)) {
            Some(i) => take(self, i),
            None => unreachable!("an op pins fewer than {n} registers"),
        }
    }
    fn pin(&mut self, r: u8) {
        self.pinned[self.cache_of_reg[r as usize] as usize] = true;
    }
    fn release_except(&mut self, keep: &[u8]) {
        self.pinned.iter_mut().for_each(|p| *p = false);
        keep.iter().for_each(|&r| self.pin(r));
    }
    fn slot_off(s: u32) -> usize {
        s as usize * F64_BYTES * I::LANES
    }
    fn get(&mut self, slot: u32) -> u8 {
        let r = match (self.cache_of_slot.get(&slot), input_index(slot)) {
            (Some(&i), _) => {
                self.pinned[i] = true;
                I::CACHE[i]
            }
            (None, Some(k)) => {
                let r = self.fresh();
                self.isa.load(r, Base::Inputs, Self::slot_off(k));
                self.bind(r, slot, 0);
                r
            }
            (None, None) => {
                let death = self.live.death(slot, self.pos, false);
                let r = self.fresh_until(death);
                if let Some(&v) = self.const_of_slot.get(&slot) {
                    self.isa.fconst(r, v);
                } else {
                    self.isa.load(r, Base::Work, Self::slot_off(slot));
                }
                self.bind(r, slot, death);
                r
            }
        };
        self.read_one(slot);
        r
    }
    fn read_one(&mut self, slot: u32) {
        if self.reads_left_in_op.is_empty() {
            return;
        }
        if let Some(n) = self.reads_left_in_op.get_mut(&slot) {
            *n -= 1;
            if *n == 0 {
                self.reads_left_in_op.remove(&slot);
                if let Some(i) = self.cache_of_slot.remove(&slot) {
                    self.slot_of_cache[i] = None;
                    self.dirty[i] = false;
                }
            }
        }
    }
    fn invalidate(&mut self, dst: u32, n: u32) {
        for s in dst..dst + n {
            self.const_of_slot.remove(&s);
            if let Some(i) = self.cache_of_slot.remove(&s) {
                self.slot_of_cache[i] = None;
                self.dirty[i] = false;
            }
        }
    }
    fn bind(&mut self, r: u8, slot: u32, death: u32) {
        if let Some(i) = self.cache_of_slot.remove(&slot) {
            self.slot_of_cache[i] = None;
            self.dirty[i] = false;
        }
        let i = self.cache_of_reg[r as usize] as usize;
        self.drop_index(i);
        self.slot_of_cache[i] = Some(slot);
        self.death[i] = death;
        self.cache_of_slot.insert(slot, i);
    }
    fn put(&mut self, slot: u32, r: u8) {
        self.const_of_slot.remove(&slot);
        for &k in self.live.stores(self.pos) {
            self.isa.store(r, Base::Output, Self::slot_off(k));
        }
        let death = self.live.death(slot, self.pos, true);
        self.bind(r, slot, death);
        self.dirty[self.cache_of_reg[r as usize] as usize] = true;
    }
    fn fconst(&mut self, v: f64) -> u8 {
        let r = self.fresh();
        self.isa.fconst(r, v);
        r
    }
    fn call(&mut self, addr: *const (), args: &[Arg]) {
        for i in I::SAVED..I::CACHE.len() {
            self.drop_index(i);
        }
        self.isa.call(addr, args);
    }
    fn call_into(&mut self, dst: u32, addr: *const (), args: &[Arg]) {
        debug_assert_eq!(I::LANES, 1, "lane code calls batched host routines");
        self.call(addr, args);
        let r = self.fresh_for(dst);
        self.isa.mov(r, I::RESULT);
        self.put(dst, r);
    }
    fn call_lanes_in_place(&mut self, dst: u32, addr: *const (), fargs: &[u8], iargs: &[IArg]) {
        let l = I::LANES;
        let base = self.layout.gather_start * F64_BYTES;
        for (j, &r) in fargs.iter().enumerate() {
            self.isa.store(r, Base::Work, base + j * l * F64_BYTES);
        }
        self.release_except(&[]);
        let mut args = Vec::with_capacity(iargs.len() + 2);
        args.extend(iargs.iter().copied().map(Arg::I));
        args.push(Arg::I(IArg::WorkAddr(base)));
        args.push(Arg::I(IArg::Imm(l as u64)));
        self.call(addr, &args);
        self.release_except(&[]);
        let r = self.fresh_for(dst);
        self.isa.load(r, Base::Work, base);
        self.put(dst, r);
    }
    fn gather(&mut self, slots: &[u32]) -> usize {
        self.gather_at(slots, None, 0)
    }
    fn gather_at(&mut self, slots: &[u32], places: Option<&[u32]>, at: usize) -> usize {
        debug_assert_eq!(I::LANES, 1, "lane code gathers lane by lane");
        let base = (self.layout.gather_start + at) * F64_BYTES;
        for (k, &s) in slots.iter().enumerate() {
            let r = self.get(s);
            let to = places.map_or(k, |p| p[k] as usize);
            self.isa.store(r, Base::Work, base + to * F64_BYTES);
            self.release_except(&[]);
        }
        base
    }

    fn materialize_slot(&mut self, s: u32) {
        let was_const = self.const_of_slot.remove(&s);
        if let Some(&i) = self.cache_of_slot.get(&s) {
            if self.dirty[i] || was_const.is_some() {
                self.isa.store(I::CACHE[i], Base::Work, Self::slot_off(s));
                self.dirty[i] = false;
            }
        } else if let Some(v) = was_const {
            let r = self.fconst(v);
            self.isa.store(r, Base::Work, Self::slot_off(s));
            self.release_except(&[]);
        }
    }

    fn publish(&mut self, slots: &[u32]) {
        for &s in slots {
            if input_index(s).is_none() {
                self.materialize_slot(s);
            }
        }
    }

    fn dense_arg(&mut self, o: Operand, len: u32, at: &mut usize) -> host::Place {
        let (base, off) = match o {
            Operand::Inputs(k) => (host::Place::INPUTS, k as usize * F64_BYTES),
            Operand::Run(s) => {
                for slot in s..s + len {
                    self.materialize_slot(slot);
                    if let Some(&i) = self.cache_of_slot.get(&slot) {
                        self.drop_index(i);
                    }
                }
                (host::Place::WORK, s as usize * F64_BYTES)
            }
            Operand::Slots(v) => {
                let p = self.gather_at(v, None, *at);
                *at += v.len();
                (host::Place::WORK, p)
            }
        };
        host::Place {
            base,
            byte_offset: off as u64,
        }
    }

    fn keep(&mut self, v: &[u32]) -> &'static [u32] {
        let t = StableArray::from_slice(v);
        // SAFETY: the array goes with the code (`NativeTape::_tables`), its
        // contents never move, and `StableArray` owns via `NonNull` so moving
        // the handle does not retag the allocation.
        let r = unsafe { std::slice::from_raw_parts(t.ptr.as_ptr(), t.len) };
        self.tables.push(t);
        r
    }

    fn op(&mut self, i: usize) {
        self.op_inner(i);
        self.release_except(&[]);
    }

    fn op_inner(&mut self, i: usize) {
        let t = self.tape;
        let (op, dst) = (t.ops()[i], t.dst(i));
        match op {
            Op::Const(v) => {
                let death = self.live.death(dst, self.pos, true);
                let stores = self.live.stores(self.pos);
                let chunk_local = death < self.chunk_end;
                if chunk_local && stores.is_empty() {
                    self.invalidate(dst, 1);
                    self.const_of_slot.insert(dst, v);
                } else {
                    let r = self.fconst(v);
                    for &k in stores {
                        self.isa.store(r, Base::Output, Self::slot_off(k));
                    }
                    self.bind(r, dst, death);
                    if chunk_local {
                        self.const_of_slot.insert(dst, v);
                    } else {
                        self.const_of_slot.remove(&dst);
                        self.dirty[self.cache_of_reg[r as usize] as usize] = true;
                    }
                }
            }
            Op::Add(a, b) => self.bin2(Arith::Add, dst, a, b),
            Op::Sub(a, b) => self.bin2(Arith::Sub, dst, a, b),
            Op::Div(a, b) => self.bin2(Arith::Div, dst, a, b),
            Op::Mul(a, b) => self.bin2(Arith::Mul, dst, a, b),
            Op::MulAdd(a, b, c) => self.mul_add(dst, a, b, c),
            Op::Neg(a) => self.neg(dst, a),
            Op::Powi(a, n) => match (n, powi_inline(n)) {
                (-1, _) => {
                    let x = self.get(a);
                    let one = self.fconst(1.0);
                    let r = self.fresh_for(dst);
                    self.isa.arith(Arith::Div, r, one, x);
                    self.put(dst, r);
                }
                (2, _) => self.bin2(Arith::Mul, dst, a, a),
                (_, Some(magnitude)) => {
                    let mut base = self.get(a);
                    let low = magnitude.trailing_zeros();
                    for _ in 0..low {
                        let r = self.fresh();
                        self.isa.arith(Arith::Mul, r, base, base);
                        base = r;
                        self.release_except(&[base]);
                    }
                    let mut acc = base;
                    let mut e = magnitude.get() >> low;
                    loop {
                        e >>= 1;
                        if e > 0 {
                            let r = self.fresh();
                            self.isa.arith(Arith::Mul, r, base, base);
                            base = r;
                        }
                        self.release_except(&[base, acc]);
                        if e == 0 {
                            break;
                        }
                        if e & 1 == 1 {
                            let r = self.fresh();
                            self.isa.arith(Arith::Mul, r, acc, base);
                            acc = r;
                        }
                    }
                    let p = acc;
                    let r = self.fresh_for(dst);
                    if n < 0 {
                        let one = self.fconst(1.0);
                        self.isa.arith(Arith::Div, r, one, p);
                    } else {
                        self.isa.mov(r, p);
                    }
                    self.put(dst, r);
                }
                (_, None) => {
                    let x = self.get(a);
                    let exp = IArg::Imm(n as i64 as u64);
                    if I::LANES > 1 {
                        self.call_lanes_in_place(
                            dst,
                            host::h_powi_lanes as *const (),
                            &[x],
                            &[exp],
                        );
                    } else {
                        self.call_into(dst, host::h_powi as *const (), &[Arg::F(x), Arg::I(exp)]);
                    }
                }
            },
            Op::Unary(uop, a) => self.unary(dst, uop, a),
            Op::Binary(bop, a, b) => {
                let (x, y) = (self.get(a), self.get(b));
                let code = IArg::Imm(BinOp::code(bop) as u64);
                if I::LANES > 1 {
                    self.call_lanes_in_place(
                        dst,
                        host::h_binary_lanes as *const (),
                        &[x, y],
                        &[code],
                    );
                } else {
                    self.call_into(
                        dst,
                        host::h_binary as *const (),
                        &[Arg::I(code), Arg::F(x), Arg::F(y)],
                    );
                }
            }
            Op::Cmp(cop, a, b) => {
                let (x, y) = (self.get(a), self.get(b));
                let r = self.fresh_for(dst);
                self.isa.cmp_flag(cop, x, y, r);
                self.put(dst, r);
            }
            Op::Select(c, a, b) => {
                let (cv, tv, ev) = (self.get(c), self.get(a), self.get(b));
                let r = self.fresh_for(dst);
                self.isa.select_nz(cv, tv, ev, r);
                self.put(dst, r);
            }
            Op::Reduce(rop, start, len) => {
                let inline = minmax_inline::<I>(&op);
                self.reduce(dst, rop, t.pool(start, len), inline)
            }
            Op::Dot(start, len) => {
                let r = self.fold(
                    Arith::Add,
                    0.0,
                    t.pool(start, len),
                    Some(t.pool(start + len, len)),
                );
                self.put(dst, r);
            }
            Op::Call { bundle, .. } | Op::CallProlog { bundle, .. } => self.call_op(i, bundle),
            Op::Gemv { a, x, m, n, acc } if inline_product(&op) => {
                self.product(dst, a, x, (m, n, 1), acc)
            }
            Op::Gemm { a, b, m, k, n, acc } if inline_product(&op) => {
                self.product(dst, a, b, (m, k, n), acc)
            }
            Op::Gemv { a, x, m, n, acc } => self.kernel(
                i,
                host::KernelDesc::GEMV,
                (m, 0, n),
                &[(a, m * n), (x, n)],
                acc,
            ),
            Op::Gemm { a, b, m, k, n, acc } => self.kernel(
                i,
                host::KernelDesc::GEMM,
                (m, k, n),
                &[(a, m * k), (b, n * k)],
                acc,
            ),
            Op::Sums { start, counts, n } => {
                let counts = t.pool(counts, n + 1);
                let terms = t.pool(start, counts[n as usize]);
                self.publish(terms);
                let desc = host::SumsDesc {
                    terms: self.keep(terms),
                    counts: self.keep(counts),
                    dst: dst as u64,
                };
                let (_, ptr) = self.sums.push_and_addr(desc);
                let ptr = ptr as u64;
                let args = [
                    Arg::I(IArg::Layout),
                    Arg::I(IArg::Imm(ptr)),
                    Arg::I(IArg::WorkAddr(0)),
                    Arg::I(IArg::InputAddr(0)),
                ];
                self.call(host::h_sums as *const (), &args);
                self.invalidate(dst, n);
            }
        }
    }

    fn reduce(&mut self, dst: u32, rop: ReduceOp, args: &[u32], inline: bool) {
        match rop {
            ReduceOp::Sum => {
                let r = self.fold(Arith::Add, 0.0, args, None);
                self.put(dst, r);
            }
            ReduceOp::Product => {
                let r = self.fold(Arith::Mul, 1.0, args, None);
                self.put(dst, r);
            }
            ReduceOp::Min | ReduceOp::Max if inline => {
                let first = self.get(args[0]);
                let mut acc = self.fresh();
                self.isa.mov(acc, first);
                for &k in &args[1..] {
                    let t = self.get(k);
                    let r = self.fresh();
                    self.isa.minmax(rop, r, acc, t);
                    acc = r;
                    self.release_except(&[acc]);
                }
                self.put(dst, acc);
            }
            ReduceOp::Min | ReduceOp::Max if I::LANES > 1 => {
                let (l, m) = (I::LANES, args.len());
                let base = self.layout.gather_start * F64_BYTES;
                for (j, &a) in args.iter().enumerate() {
                    let r = self.get(a);
                    self.isa.store(r, Base::Work, base + j * l * F64_BYTES);
                    self.release_except(&[]);
                }
                let call_args = [
                    Arg::I(IArg::Imm(host::reduce_code(rop))),
                    Arg::I(IArg::WorkAddr(base)),
                    Arg::I(IArg::Imm(m as u64)),
                    Arg::I(IArg::Imm(l as u64)),
                ];
                self.call(host::h_reduce_lanes as *const (), &call_args);
                self.release_except(&[]);
                let r = self.fresh_for(dst);
                self.isa.load(r, Base::Work, base);
                self.put(dst, r);
            }
            ReduceOp::Min | ReduceOp::Max => {
                let at = self.gather(args);
                let args = [
                    Arg::I(IArg::Imm(host::reduce_code(rop))),
                    Arg::I(IArg::WorkAddr(at)),
                    Arg::I(IArg::Imm(args.len() as u64)),
                ];
                self.call_into(dst, host::h_reduce as *const (), &args);
            }
        }
    }

    fn call_op(&mut self, i: usize, bundle: u32) {
        let t = self.tape;
        let c = t.call(i);
        let o = c.operands;
        let area = self.gather_areas.get(&i).cloned();
        match &area {
            None => {
                self.publish(o.shared);
                self.publish(o.rows);
            }
            Some(area) => {
                let place = |j: usize| c.places.map_or(j as u32, |p| p[j]);
                let operands: Vec<u32> = (0..c.n_groups).flat_map(|g| o.row(g)).collect();
                let arg_index_of_operand: Vec<u32> = (0..c.n_groups)
                    .flat_map(|g| (0..o.n_in()).map(move |j| (g * c.n_args) as u32 + place(j)))
                    .collect();
                self.gather_at(&operands, Some(&arg_index_of_operand), area.start);
            }
        }
        let contiguous = area.map(|a| Contiguous::Gather(a.start)).or(c.contiguous);
        let host_gathers_from_table = contiguous.is_none();
        // SAFETY: the bundles go with the code (`NativeTape::bundles`), and
        // `StableArray` owns via `NonNull` so moving `NativeTape` does not
        // retag the allocation.
        let b: &'static Bundle = unsafe { &*self.bundles.addr_of(bundle as usize) };
        let table = |e: &mut Self, v: &[u32]| -> &'static [u32] {
            match host_gathers_from_table {
                true => e.keep(v),
                false => &[],
            }
        };
        let call = Call {
            bundle: b,
            phase: c.phase,
            n_groups: c.n_groups,
            n_args: c.n_args,
            n_out: c.n_out,
            operands: Operands {
                own: self.keep(o.own),
                shared: table(self, o.shared),
                rows: table(self, o.rows),
            },
            contiguous,
            places: c
                .places
                .filter(|_| host_gathers_from_table)
                .map(|p| self.keep(p)),
            out: c.out,
            state: c.state,
            ops: c.ops,
        };
        let (d, ptr) = self.calls.push_and_addr(call);
        let (work, inputs) = (Arg::I(IArg::WorkAddr(0)), Arg::I(IArg::InputAddr(0)));
        match stage_of(t, i) {
            None => {
                let args = [
                    Arg::I(IArg::Layout),
                    Arg::I(IArg::Imm(ptr as u64)),
                    work,
                    inputs,
                ];
                self.call(host::h_call as *const (), &args);
                self.invalidate(t.dst(i), t.width(i));
            }
            Some(st) if i + 1 < st.hi as usize => {}
            Some(st) => {
                let n = (st.hi - st.lo) as usize;
                let first = Arg::I(IArg::Imm(self.calls.addr_of(d + 1 - n) as u64));
                let args = [
                    Arg::I(IArg::Layout),
                    first,
                    Arg::I(IArg::Imm(n as u64)),
                    work,
                    inputs,
                ];
                self.call(host::h_stage as *const (), &args);
                for j in st.lo as usize..st.hi as usize {
                    self.invalidate(t.dst(j), t.width(j));
                }
            }
        }
    }

    fn kernel(
        &mut self,
        i: usize,
        kind: u64,
        (m, k, n): (u32, u32, u32),
        srcs: &[(Src, u32)],
        acc: Option<Accum>,
    ) {
        let t = self.tape;
        let (dst, width) = (t.dst(i), t.width(i));
        let c = acc.and_then(|f| f.c).map(|c| (c, width));
        let mut at = 0usize;
        let mut operands = [host::Place::NONE; KERNEL_OPERANDS_A_XB_ACCUMULATOR];
        for (p, &(src, len)) in operands.iter_mut().zip(srcs.iter().chain(&c)) {
            *p = self.dense_arg(t.operand(src, len), len, &mut at);
        }
        let codes = acc.map_or(0, |f| self.keep(t.pool(f.codes, width)).as_ptr() as u64);
        let desc = host::KernelDesc {
            kind,
            m: m as u64,
            k: k as u64,
            n: n as u64,
            operands_a_xb_accumulator: operands,
            fold_codes_addr_or_zero: codes,
            out_byte_offset: dst as u64 * F64_BYTES as u64,
        };
        let (_, ptr) = self.kernels.push_and_addr(desc);
        let ptr = ptr as u64;
        let args = [
            Arg::I(IArg::Imm(ptr)),
            Arg::I(IArg::WorkAddr(0)),
            Arg::I(IArg::InputAddr(0)),
        ];
        self.call(host::h_kernel as *const (), &args);
        self.invalidate(dst, width);
    }

    fn product(
        &mut self,
        dst: u32,
        a: Src,
        b: Src,
        (m, k, n): (u32, u32, u32),
        acc: Option<Accum>,
    ) {
        let t = self.tape;
        let width = m * n;
        let (a, b) = (t.operand(a, m * k), t.operand(b, n * k));
        let c = acc.and_then(|f| f.c).map(|c| t.operand(c, width));
        let codes = acc.map_or(&[][..], |f| t.pool(f.codes, width));
        let elem = |o: Operand, e: u32| match o {
            Operand::Inputs(i) => (i + e) | INPUT,
            Operand::Run(s) => s + e,
            Operand::Slots(v) => v[e as usize],
        };
        let mut reads: Vec<(u32, u32)> = (0..m * k).map(|e| (elem(a, e), n)).collect();
        reads.extend((0..n * k).map(|e| (elem(b, e), m)));
        if let Some(c) = c {
            let folds = codes.iter().enumerate();
            reads.extend(
                folds
                    .filter(|(_, &f)| Fold(f).reads_operand())
                    .map(|(e, _)| (elem(c, e as u32), 1)),
            );
        }
        for (s, n) in reads {
            if input_index(s).is_none() && self.live.death(s, self.pos, false) == self.pos {
                *self.reads_left_in_op.entry(s).or_default() += n;
            }
        }
        for e in 0..width {
            let (i, j) = (e / n, e % n);
            let row: Vec<u32> = (0..k).map(|l| elem(a, i * k + l)).collect();
            let col: Vec<u32> = (0..k).map(|l| elem(b, j * k + l)).collect();
            let r = self.fold(Arith::Add, 0.0, &row, Some(&col));
            self.put(dst + e, r);
            self.release_except(&[]);
        }
        for (e, &code) in codes.iter().enumerate() {
            let (f, d) = (Fold(code), dst + e as u32);
            let c = if f.is_self() {
                dst + f.self_index() as u32
            } else {
                c.map_or(d, |c| elem(c, e as u32))
            };
            match code & Fold::KIND {
                0 => {}
                1 => self.bin2(Arith::Sub, d, c, d),
                2 => self.bin2(Arith::Add, d, c, d),
                _ => self.neg(d, d),
            }
            self.release_except(&[]);
        }
        debug_assert!(
            self.reads_left_in_op.is_empty(),
            "every read of a product counted"
        );
    }

    fn neg(&mut self, dst: u32, a: u32) {
        let x = self.get(a);
        let r = self.fresh_for(dst);
        self.isa.neg(r, x);
        self.put(dst, r);
    }

    fn folded_operand(&self, slot: u32) -> Option<FoldedOp> {
        if self.cache_of_slot.contains_key(&slot) {
            return None;
        }
        if let Some(k) = input_index(slot) {
            return (self.isa.mem_operands() && I::LANES == 1)
                .then(|| FoldedOp::Mem(Base::Inputs, Self::slot_off(k)));
        }
        if self.live.death(slot, self.pos, false) != self.pos {
            return None;
        }
        if let Some(&v) = self.const_of_slot.get(&slot) {
            return self.isa.const_operands().then_some(FoldedOp::Const(v));
        }
        self.isa
            .mem_operands()
            .then(|| FoldedOp::Mem(Base::Work, Self::slot_off(slot)))
    }

    fn reuse_or_fresh(&mut self, dst: u32, candidates: &[(u32, u8)]) -> u8 {
        let dst_death = self.live.death(dst, self.pos, true);
        let needs_saved = I::SAVED > 0 && self.next_host_call <= dst_death;
        for &(slot, reg) in candidates {
            if input_index(slot).is_some()
                || self.live.death(slot, self.pos, false) != self.pos
                || self.reads_left_in_op.contains_key(&slot)
            {
                continue;
            }
            let i = self.cache_of_reg[reg as usize] as usize;
            if self.slot_of_cache[i] != Some(slot) || (needs_saved && i >= I::SAVED) {
                continue;
            }
            self.slot_of_cache[i] = None;
            self.dirty[i] = false;
            self.cache_of_slot.remove(&slot);
            self.pinned[i] = true;
            return reg;
        }
        self.fresh_until(dst_death)
    }

    fn fmadd_with_slot(&mut self, d: u8, x: u8, y: u8, slot: u32, slot_is_addend: bool) {
        match (self.folded_operand(slot), slot_is_addend) {
            (Some(FoldedOp::Mem(base, off)), true) => {
                self.isa.fmadd_add_mem(d, x, y, base, off);
                self.read_one(slot);
            }
            (Some(FoldedOp::Const(v)), true) => {
                self.isa.fmadd_add_const(d, x, y, v);
                self.read_one(slot);
            }
            (Some(FoldedOp::Mem(base, off)), false) => {
                self.isa.fmadd_mem(d, x, base, off, y);
                self.read_one(slot);
            }
            (Some(FoldedOp::Const(v)), false) => {
                self.isa.fmadd_const(d, x, v, y);
                self.read_one(slot);
            }
            (None, true) => {
                let z = self.get(slot);
                self.isa.fmadd(d, x, y, z);
            }
            (None, false) => {
                let b = self.get(slot);
                self.isa.fmadd(d, x, b, y);
            }
        }
    }

    fn mul_add(&mut self, dst: u32, a: u32, b: u32, c: u32) {
        if !self.isa.has_fma() {
            let (a, b) = if self.folded_operand(a).is_some() && self.folded_operand(b).is_none() {
                (b, a)
            } else {
                (a, b)
            };
            let x = self.get(a);
            let r = self.fresh_for(dst);
            self.arith_rm(Arith::Mul, r, x, b);
            if c == a {
                self.release_except(&[r, x]);
            } else {
                self.release_except(&[r]);
            }
            self.arith_rm(Arith::Add, r, r, c);
            self.put(dst, r);
            return;
        }
        let fold_c = c != a && c != b && self.folded_operand(c).is_some();
        let r = if fold_c {
            let (x, y) = (self.get(a), self.get(b));
            let r = self.reuse_or_fresh(dst, &[(a, x), (b, y)]);
            self.fmadd_with_slot(r, x, y, c, true);
            r
        } else {
            let (a, b) = if self.folded_operand(a).is_some() && self.folded_operand(b).is_none() {
                (b, a)
            } else {
                (a, b)
            };
            let fold_b = b != a && b != c && self.folded_operand(b).is_some();
            if fold_b {
                let (x, z) = (self.get(a), self.get(c));
                let r = self.reuse_or_fresh(dst, &[(c, z), (a, x)]);
                self.fmadd_with_slot(r, x, z, b, false);
                r
            } else {
                let (x, y, z) = (self.get(a), self.get(b), self.get(c));
                let r = self.reuse_or_fresh(dst, &[(c, z), (a, x), (b, y)]);
                self.isa.fmadd(r, x, y, z);
                r
            }
        };
        self.put(dst, r);
    }

    fn bin2(&mut self, op: Arith, dst: u32, a: u32, b: u32) {
        let (a, b) = if matches!(op, Arith::Add | Arith::Mul)
            && self.folded_operand(a).is_some()
            && self.folded_operand(b).is_none()
        {
            (b, a)
        } else {
            (a, b)
        };
        let x = self.get(a);
        let r = self.fresh_for(dst);
        self.arith_rm(op, r, x, b);
        self.put(dst, r);
    }

    fn arith_rm(&mut self, op: Arith, d: u8, a: u8, slot: u32) {
        match self.folded_operand(slot) {
            Some(FoldedOp::Mem(base, off)) => {
                self.isa.arith_mem(op, d, a, base, off);
                self.read_one(slot);
            }
            Some(FoldedOp::Const(v)) => {
                self.isa.arith_const(op, d, a, v);
                self.read_one(slot);
            }
            None => {
                let b = self.get(slot);
                self.isa.arith(op, d, a, b);
            }
        }
    }

    fn unary(&mut self, dst: u32, uop: UnaryOp, a: u32) {
        if matches!(uop, UnaryOp::Sin | UnaryOp::Cos) {
            match self.live.trig.get(&self.pos).copied() {
                Some(Trig::Pair(at)) => {
                    let x = self.get(a);
                    self.call_into(
                        dst,
                        host::paired_addr(uop),
                        &[Arg::F(x), Arg::I(IArg::WorkAddr(at * F64_BYTES))],
                    );
                    return;
                }
                Some(Trig::Saved(at)) => {
                    let r = self.fresh_for(dst);
                    self.isa.load(r, Base::Work, at * F64_BYTES);
                    self.put(dst, r);
                    return;
                }
                None => {}
            }
        }
        let x = self.get(a);
        let inline = match uop {
            UnaryOp::Sqrt => {
                let r = self.fresh_for(dst);
                let zero = self.fconst(0.0);
                let s = self.fresh();
                self.isa.sqrt(s, x);
                self.isa.cmp_select(CmpOp::Le, x, zero, zero, s, r);
                Some(r)
            }
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Trunc if I::round_inline() => {
                let mode = match uop {
                    UnaryOp::Floor => Round::Floor,
                    UnaryOp::Ceil => Round::Ceil,
                    _ => Round::Trunc,
                };
                let r = self.fresh_for(dst);
                self.isa.round(mode, r, x);
                Some(r)
            }
            UnaryOp::Abs => {
                let r = self.fresh_for(dst);
                self.isa.abs(r, x);
                Some(r)
            }
            UnaryOp::Exp | UnaryOp::Ln => {
                let r = self.fresh_for(dst);
                let t = std::array::from_fn(|_| self.fresh());
                self.isa.exp_ln(uop == UnaryOp::Ln, r, x, t);
                Some(r)
            }
            UnaryOp::Sign => {
                let r = self.fresh_for(dst);
                let zero = self.fconst(0.0);
                let one = self.fconst(1.0);
                let minus = self.fconst(-1.0);
                let t = self.fresh();
                self.isa.cmp_select(CmpOp::Lt, x, zero, minus, x, t);
                self.isa.cmp_select(CmpOp::Gt, x, zero, one, t, r);
                Some(r)
            }
            _ => None,
        };
        match inline {
            Some(r) => self.put(dst, r),
            None if I::LANES > 1 => {
                self.call_lanes_in_place(
                    dst,
                    host::h_unary_lanes as *const (),
                    &[x],
                    &[IArg::Imm(uop.code() as u64)],
                );
            }
            None => {
                let (addr, code) = host::unary_addr(uop);
                let args: Vec<Arg> = code
                    .into_iter()
                    .map(|c| Arg::I(IArg::Imm(c as u64)))
                    .chain([Arg::F(x)])
                    .collect();
                self.call_into(dst, addr, &args);
            }
        }
    }

    fn init_term(&mut self, op: Arith, a: &[u32], b: Option<&[u32]>, k: usize) -> u8 {
        match b {
            None => {
                let x = self.get(a[k]);
                let acc = self.fresh();
                self.isa.mov(acc, x);
                acc
            }
            Some(bb) => {
                let (ak, bk) = if self.folded_operand(a[k]).is_some()
                    && self.folded_operand(bb[k]).is_none()
                {
                    (bb[k], a[k])
                } else {
                    (a[k], bb[k])
                };
                let x = self.get(ak);
                let acc = self.fresh();
                self.arith_rm(Arith::Mul, acc, x, bk);
                let _ = op;
                acc
            }
        }
    }

    // https://github.com/milanofthe/rsdag/issues/240
    fn fold(&mut self, op: Arith, ident: f64, a: &[u32], b: Option<&[u32]>) -> u8 {
        let n = a.len();
        let ch = n / FOLD_LANES;
        if self.isa.has_fma() && n > 0 {
            if ch == 0 {
                let s = self.init_term(op, a, b, 0);
                self.release_except(&[s]);
                for k in 1..n {
                    self.term(op, s, a, b, k);
                    self.release_except(&[s]);
                }
                return s;
            }
            let mut acc = [0u8; FOLD_LANES];
            for k in 0..FOLD_LANES {
                acc[k] = self.init_term(op, a, b, k);
                self.release_except(&acc[..=k]);
            }
            for c in 1..ch {
                for (k, &ak) in acc.iter().enumerate() {
                    self.term(op, ak, a, b, FOLD_LANES * c + k);
                    self.release_except(&acc);
                }
            }
            for k in ch * FOLD_LANES..n {
                let lane = k - ch * FOLD_LANES;
                self.term(op, acc[lane], a, b, k);
                self.release_except(&acc);
            }
            let [a0, a1, a2, a3] = acc;
            self.isa.arith(op, a0, a0, a1);
            self.isa.arith(op, a2, a2, a3);
            self.isa.arith(op, a0, a0, a2);
            self.release_except(&[a0]);
            return a0;
        }
        let s = if ch == 0 {
            self.fconst(ident)
        } else {
            let acc: [u8; FOLD_LANES] = std::array::from_fn(|_| self.fconst(ident));
            for c in 0..ch {
                for (k, &ak) in acc.iter().enumerate() {
                    self.term(op, ak, a, b, FOLD_LANES * c + k);
                    self.release_except(&acc);
                }
            }
            let [a0, a1, a2, a3] = acc;
            self.isa.arith(op, a0, a0, a1);
            self.isa.arith(op, a2, a2, a3);
            self.isa.arith(op, a0, a0, a2);
            self.release_except(&[a0]);
            a0
        };
        for k in ch * FOLD_LANES..n {
            self.term(op, s, a, b, k);
            self.release_except(&[s]);
        }
        s
    }

    fn term(&mut self, op: Arith, acc: u8, a: &[u32], b: Option<&[u32]>, k: usize) {
        match b {
            None => self.arith_rm(op, acc, acc, a[k]),
            Some(bb) => {
                let (ak, bk) = if self.folded_operand(a[k]).is_some()
                    && self.folded_operand(bb[k]).is_none()
                {
                    (bb[k], a[k])
                } else {
                    (a[k], bb[k])
                };
                if self.isa.has_fma() && op == Arith::Add {
                    let x = self.get(ak);
                    self.fmadd_with_slot(acc, x, acc, bk, false);
                    return;
                }
                let x = self.get(ak);
                let p = self.fresh();
                self.arith_rm(Arith::Mul, p, x, bk);
                self.isa.arith(op, acc, acc, p);
            }
        }
    }
}

fn hot_routines_most_frequent_first(calls: impl Iterator<Item = *const ()>) -> Vec<*const ()> {
    const MIN_CALLS_WORTH_A_PROLOGUE_LOAD: usize = 2;
    let mut count: Vec<(*const (), usize)> = Vec::new();
    for h in calls {
        match count.iter_mut().find(|(a, _)| *a == h) {
            Some(c) => c.1 += 1,
            None => count.push((h, 1)),
        }
    }
    count.retain(|&(_, n)| n >= MIN_CALLS_WORTH_A_PROLOGUE_LOAD);
    count.sort_by_key(|a| std::cmp::Reverse(a.1));
    count.into_iter().map(|(a, _)| a).collect()
}

fn emit_chunk<A: Isa>(
    tape: &Tape,
    range: std::ops::Range<usize>,
    layout: &Layout,
    live: &Liveness,
    bundles: &Bundles,
    gather_areas: &FxHashMap<usize, std::ops::Range<usize>>,
    with_batch: bool,
) -> Result<Emitted, JitError> {
    let ops = &tape.ops()[range.clone()];
    let call = |k: usize| {
        if let Op::Unary(u @ (UnaryOp::Sin | UnaryOp::Cos), _) = ops[k] {
            match live.trig.get(&((range.start + k) as u32)) {
                Some(Trig::Pair(_)) => return Some(host::paired_addr(u)),
                Some(Trig::Saved(_)) => return None,
                None => {}
            }
        }
        routine::<A>(&ops[k])
    };
    let hot = hot_routines_most_frequent_first((0..ops.len()).filter_map(call));
    let mut next_host_call_at_or_after = vec![u32::MAX; ops.len() + 1];
    for k in (0..ops.len()).rev() {
        next_host_call_at_or_after[k] = match call(k) {
            Some(_) => (range.start + k) as u32,
            None => next_host_call_at_or_after[k + 1],
        };
    }
    let has_host_call = next_host_call_at_or_after[0] != u32::MAX;
    let count = |f: fn(&Op) -> bool| ops.iter().filter(|op| f(op)).count();
    let n_calls = count(|op| matches!(op, Op::Call { .. } | Op::CallProlog { .. }));
    let n_kernels =
        count(|op| matches!(op, Op::Gemv { .. } | Op::Gemm { .. }) && !inline_product(op));
    let n_sums = count(|op| matches!(op, Op::Sums { .. }));
    let mut e: Emitter<A> = Emitter::new(
        tape,
        bundles,
        gather_areas,
        *layout,
        live,
        &hot,
        range.end as u32,
        n_calls,
        n_kernels,
        n_sums,
    );
    for (k, i) in range.clone().enumerate() {
        e.pos = i as u32;
        e.next_host_call = next_host_call_at_or_after[k];
        e.op(i);
    }
    // https://github.com/milanofthe/rsdag/issues/240
    e.pos = range.end as u32;
    e.flush();
    let Emitter {
        isa,
        calls,
        kernels,
        sums,
        tables,
        ..
    } = e;
    let (bytes, batch_off) = isa.finish(with_batch)?;
    Ok(Emitted {
        calls,
        kernels,
        sums,
        tables,
        bytes,
        batch_off,
        has_host_call,
    })
}

struct Mapping {
    ptr: *mut u8,
    #[cfg(unix)]
    len: usize,
}

#[cfg(unix)]
impl Mapping {
    fn new(bytes: &[u8]) -> Result<Mapping, JitError> {
        let len = bytes.len().max(1);
        unsafe {
            // W^X per thread under `MAP_JIT`: https://developer.apple.com/documentation/apple-silicon/porting-just-in-time-compilers-to-apple-silicon
            #[cfg(target_os = "macos")]
            let (flags, prot) = (
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            );
            #[cfg(not(target_os = "macos"))]
            let (flags, prot) = (
                libc::MAP_PRIVATE | libc::MAP_ANON,
                libc::PROT_READ | libc::PROT_WRITE,
            );
            let ptr = libc::mmap(std::ptr::null_mut(), len, prot, flags, -1, 0);
            if ptr == libc::MAP_FAILED {
                return Err(JitError::Codegen("mmap of executable memory failed".into()));
            }
            let ptr = ptr as *mut u8;
            let map = Mapping { ptr, len };
            #[cfg(target_os = "macos")]
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            #[cfg(target_os = "macos")]
            {
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(ptr as *mut libc::c_void, bytes.len());
            }
            #[cfg(not(target_os = "macos"))]
            {
                let rx = libc::PROT_READ | libc::PROT_EXEC;
                if libc::mprotect(ptr as *mut libc::c_void, len, rx) != 0 {
                    return Err(JitError::Codegen(
                        "mprotect of the code to read and execute failed".into(),
                    ));
                }
                __clear_cache(
                    ptr as *mut libc::c_char,
                    ptr.add(bytes.len()) as *mut libc::c_char,
                );
            }
            Ok(map)
        }
    }
}

#[cfg(unix)]
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

#[cfg(target_os = "macos")]
extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut libc::c_void, len: libc::size_t);
}
#[cfg(all(unix, not(target_os = "macos")))]
extern "C" {
    fn __clear_cache(start: *mut libc::c_char, end: *mut libc::c_char);
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    fn VirtualFree(addr: *mut u8, size: usize, kind: u32) -> i32;
    fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
    fn GetCurrentProcess() -> isize;
    fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
}

#[cfg(windows)]
impl Mapping {
    fn new(bytes: &[u8]) -> Result<Mapping, JitError> {
        const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_EXECUTE_READ: u32 = 0x20;
        let len = bytes.len().max(1);
        unsafe {
            let ptr = VirtualAlloc(
                std::ptr::null_mut(),
                len,
                MEM_COMMIT_RESERVE,
                PAGE_READWRITE,
            );
            if ptr.is_null() {
                return Err(JitError::Codegen(
                    "VirtualAlloc of executable memory failed".into(),
                ));
            }
            let map = Mapping { ptr };
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            let mut old = 0u32;
            if VirtualProtect(ptr, len, PAGE_EXECUTE_READ, &mut old) == 0 {
                return Err(JitError::Codegen(
                    "VirtualProtect of the code to read and execute failed".into(),
                ));
            }
            FlushInstructionCache(GetCurrentProcess(), ptr, bytes.len());
            Ok(map)
        }
    }
}

#[cfg(windows)]
impl Drop for Mapping {
    fn drop(&mut self) {
        const MEM_RELEASE: u32 = 0x8000;
        unsafe {
            VirtualFree(self.ptr, 0, MEM_RELEASE);
        }
    }
}

impl rsdag_tape::Program for NativeTape {
    fn n_inputs(&self) -> usize {
        self.layout.n_inputs
    }
    fn work_len(&self) -> usize {
        self.layout.total
    }
    fn out_len(&self) -> usize {
        self.n_out
    }
    fn state_len(&self) -> usize {
        self.state_len
    }
    fn eval_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        let _s = rsprobe::scope!(DEBUG, "eval");
        self.eval_range(0..self.chunks.len(), inputs, work, Some(out));
    }
    fn eval_prolog_into(&self, inputs: &[f64], work: &mut [f64]) {
        let _s = rsprobe::scope!(DEBUG, "prolog");
        self.eval_range(0..self.prolog_chunks, inputs, work, None);
    }
    fn eval_main_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        let _s = rsprobe::scope!(DEBUG, "main");
        self.eval_range(
            self.prolog_chunks..self.chunks.len(),
            inputs,
            work,
            Some(out),
        );
    }
    fn cost(&self) -> rspool::Work<'_> {
        rspool::Work::of(self.n_ops as f64, &NATIVE_REGION_OP_RATE)
    }
    fn widest_block(&self) -> usize {
        self.many_widest
    }
    fn eval_many_chunk(&self, inputs: &[f64], stride: usize, work: &mut [f64], out: &mut [f64]) {
        if stride == 0 || self.n_out == 0 {
            return;
        }
        let n = inputs.len() / stride;
        assert_eq!(
            out.len() / self.n_out,
            n,
            "one output vector per input vector"
        );
        if n == 0 {
            return;
        }
        let mut g0 = 0;
        if n >= 2 && self.many_widest > 1 {
            let lanes = self.many_lanes.get_or_init(|| match &self.many_source {
                Some((src, opts)) => match src.lock().unwrap().take() {
                    Some(tape) => LaneSet::compile(&tape, opts, self.n_out, true),
                    None => LaneSet::empty(),
                },
                None => LaneSet::empty(),
            });
            let at = Instances::first(n, stride, 0);
            g0 = lanes.run_lanes_first(Phase::Whole, n, |lc, r| {
                lanes.run_lanes(
                    lc,
                    Phase::Whole,
                    inputs,
                    &at,
                    r,
                    self.state_len,
                    self.n_out,
                    &[],
                    &[],
                    None,
                    None,
                    Some(&mut *out),
                )
            });
        }
        let rem = n - g0;
        if rem == 0 {
            return;
        }
        if let Some((batch_fn, has_host_call)) = self.batch_whole {
            if stride >= self.layout.n_inputs {
                self.run_batch_whole(
                    batch_fn,
                    has_host_call,
                    &inputs[g0 * stride..n * stride],
                    stride,
                    work,
                    &mut out[g0 * self.n_out..n * self.n_out],
                    rem,
                );
                return;
            }
        }
        for g in g0..n {
            self.eval_into(
                &inputs[g * stride..(g + 1) * stride],
                work,
                &mut out[g * self.n_out..(g + 1) * self.n_out],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use crate::x86_64::X64;
    use rsdag_graph::constants::EXP_UNDERFLOW;
    use rsdag_graph::semantics::{exp_guarded, ln_guarded, EXP_LIMIT, LN_FLOOR};
    use rsdag_graph::{Graph, Node, F64};

    const N: usize = 64;

    fn tape_exp_and_ln_of_each_input() -> Tape {
        let mut g: Graph<F64> = Graph::new();
        let (mut roots, mut syms) = (Vec::new(), Vec::new());
        for k in 0..N {
            let x = g.sym(&format!("x{k}"));
            let Node::Symbol(s) = *g.node(x) else {
                unreachable!()
            };
            roots.extend([g.exp(x), g.ln(x)]);
            syms.push(s);
        }
        Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new())
    }

    fn edge_values_and_random_bits() -> Vec<f64> {
        let mut v = vec![
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            EXP_UNDERFLOW,
            EXP_UNDERFLOW.next_up(),
            EXP_UNDERFLOW.next_down(),
            -EXP_LIMIT,
            (-EXP_LIMIT).next_up(),
            (-EXP_LIMIT).next_down(),
            EXP_LIMIT,
            EXP_LIMIT.next_up(),
            EXP_LIMIT.next_down(),
            LN_FLOOR,
            LN_FLOOR.next_up(),
            1.0,
            1.0f64.next_up(),
            1.0f64.next_down(),
        ];
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for k in 0..600_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            v.push(match k % 3 {
                0 => -800.0 + 900.0 * u,
                1 => f64::from_bits(s),
                _ => 0.5 + 1.5 * u,
            });
        }
        v
    }

    fn check<A: Isa>() {
        let t = tape_exp_and_ln_of_each_input();
        let code = NativeTape::compile_isa::<A>(&t, &Options::default(), &[], 0, false)
            .expect("native code");
        let l = A::LANES;
        let mut work = vec![0.0; code.layout.total];
        let mut ins = vec![0.0; N * l];
        for block in edge_values_and_random_bits().chunks(N * l) {
            ins[..block.len()].copy_from_slice(block);
            code.run(0..code.chunks.len(), &ins, &mut work, None);
            for (i, &x) in block.iter().enumerate() {
                let (k, j) = (i / l, i % l);
                for (o, name, want) in [
                    (2 * k, "exp", exp_guarded(x)),
                    (2 * k + 1, "ln", ln_guarded(x)),
                ] {
                    let got = work[code.outputs[o] as usize * l + j];
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{l} lanes: {name}({x:e}) = {got:e}, the reference {want:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn options_that_differ_in_any_field_have_different_keys() {
        let mut keys = std::collections::HashSet::new();
        for chunk_ops in [0, 1, crate::CHUNK_OPS, 1 << 29, 1 << 30, 1 << 31, u32::MAX] {
            for batch in [Batch::Serial, Batch::Parallel, Batch::Always] {
                for lanes in [Lanes::Auto, Lanes::Always, Lanes::Never] {
                    for background in [false, true] {
                        let opts = Options {
                            chunk_ops,
                            batch,
                            lanes,
                            background,
                        };
                        assert!(keys.insert(options_key(&opts)), "{opts:?}");
                    }
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn lane_code_stays_in_its_work_array() {
        #[cfg(target_arch = "x86_64")]
        type TwoLanes = X64<2>;
        #[cfg(target_arch = "aarch64")]
        type TwoLanes = crate::aarch64::A64<2>;

        let mut g: Graph<F64> = Graph::new();
        let x = g.sym("x");
        let Node::Symbol(s) = *g.node(x) else {
            unreachable!()
        };
        let roots = [g.floor(x)];
        let t = Tape::compile(&g, &roots, &[s], &rsdag_tape::Cache::new());
        let code = NativeTape::compile_isa::<TwoLanes>(&t, &Options::default(), &[], 0, false)
            .expect("lanes");
        let total = code.layout.total;
        let mark = f64::from_bits(0x7FF8_0000_DEAD_BEEF);
        let mut work = vec![mark; total + 8];
        code.run(0..code.chunks.len(), &[2.5, -1.5], &mut work, None);
        let o = code.outputs[0] as usize * 2;
        assert_eq!(work[o..o + 2], [2.0, -2.0]);
        assert!(
            work[total..].iter().all(|v| v.to_bits() == mark.to_bits()),
            "lane code wrote past its work array of {total}"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp_and_ln_inline_are_the_reference_bit_for_bit() {
        check::<X64<1>>();
        check::<X64<2>>();
        if crate::x86_64::features().avx2 {
            check::<X64<4>>();
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn exp_and_ln_inline_are_the_reference_bit_for_bit() {
        check::<crate::aarch64::A64<1>>();
        check::<crate::aarch64::A64<2>>();
    }
}
