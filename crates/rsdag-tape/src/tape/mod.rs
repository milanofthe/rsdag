//! Compiled flat evaluator (tape) for fast, repeated numeric evaluation.
//!
//! A [`Tape`] is the reachable sub-DAG of a set of root expressions, lowered
//! to a flat instruction list over compact slots. Symbols become positional
//! inputs, read where they are used (an operand with the input tag names an
//! input directly, no copy into a slot), and the work buffer is caller-owned
//! and reused, so a Newton loop over a large circuit neither re-hashes
//! symbols nor reallocates a scratch each step.
//!
//! An instruction writes one slot, or, for a kernel (a bundle call, a batch
//! of calls, a matrix-vector product), a block of consecutive
//! slots starting at its `dst`. Every value is a slot; there is no second
//! storage.
//!
//! # What a backend must reproduce
//!
//! - **The domain guards.** [`rsdag_graph::semantics::unary_f64`] is the reference
//!   for every unary op, including the `exp` cap at
//!   [`rsdag_graph::semantics::EXP_LIMIT`] and the `ln` floor at
//!   [`rsdag_graph::semantics::LN_FLOOR`]; a backend that calls its own `exp`
//!   diverges from the arena where the guards bite.
//! - **The special functions.** [`rsdag_graph::semantics::digamma`],
//!   [`rsdag_graph::semantics::trigamma`] and [`rsdag_graph::semantics::rand_uniform`]
//!   are defined there, not taken from a platform library.
//! - **The fold orders.** [`rsdag_graph::semantics::reduce_slice`] and
//!   [`rsdag_graph::semantics::dot_slice`] fold with four accumulators merged as
//!   `(a0 + a1) + (a2 + a3)`, then the tail in order; a kernel is those
//!   folds row by row.
//! - **Hardware FMA.** [`Op::MulAdd`] and [`Op::Dot`] contract a multiply-add
//!   into a single rounding whenever [`rsdag_graph::semantics::fused`] holds,
//!   in both the interpreter and native backends, so `Adaptive` transitions
//!   between interpreter and native code remain bit-identical while preserving
//!   domain guards and NaN/Inf behavior.
//! - **The sums of a scatter.** [`Op::Sums`] adds the terms of an entry
//!   from the left, one after the other ([`sums`]), as the `Add` nodes of
//!   the entry's expansion do.

use rsdag_graph::node::{BinOp, CmpOp, ReduceOp, UnaryOp};

/// The tag bit of an operand that names an input rather than a slot.
pub const INPUT: u32 = 1 << 31;

/// The `state` of a call that keeps none: the bundle runs whole.
pub const NO_STATE: u32 = u32::MAX;

/// [`Op::Call::reads`] of a call whose operands are its arguments in order.
pub const ALL_ARGS: u32 = u32::MAX;

/// The input index of a tagged operand.
#[inline]
pub fn input_index(k: u32) -> Option<u32> {
    (k & INPUT != 0).then_some(k & !INPUT)
}

/// One instruction. Operands are slots, or inputs when tagged with
/// [`INPUT`]; every instruction writes its `dst` slot, a kernel the block
/// of slots from `dst` on.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    Const(f64),
    Add(u32, u32),
    Mul(u32, u32),
    /// `a*b + c` as one instruction, emitted by `compile` when an `Add`
    /// consumes a single-use `Mul` in the same phase. Both the interpreter and
    /// native backends contract it into one rounding when
    /// [`rsdag_graph::semantics::fused`] holds and round separately otherwise.
    MulAdd(u32, u32, u32),
    /// `a - b`, from an `Add` consuming a single-use `Neg`.
    Sub(u32, u32),
    /// `a / b`, rounded once, from a `Mul` consuming a single-use power
    /// `b^-k` of its own phase (`b` the power `b^k`). A power that
    /// something else reads, or that the prolog computes for a product in
    /// the main phase, stays a value of its own and the product a `Mul`.
    Div(u32, u32),
    Neg(u32),
    Powi(u32, i32),
    Unary(UnaryOp, u32),
    Binary(BinOp, u32, u32),
    Cmp(CmpOp, u32, u32),
    Select(u32, u32, u32),
    /// Reduction over `arg_pool[start .. start+len]`.
    Reduce(ReduceOp, u32, u32),
    /// Inner product of `arg_pool[start .. start+len]` and the `len` that
    /// follow.
    Dot(u32, u32),
    /// `bundles[b]` on `n_groups` argument groups of `n_args`, group `g`'s
    /// `n_out` outputs to `dst + g*n_out ..`; with a `state` slot (not
    /// [`NO_STATE`]), the bundle's main phase over group `g`'s instance
    /// state at `state + g*state_len`. The operands are `n_in` per group,
    /// in columns at `arg_pool[start ..]` (see [`Tape::operands`]): the
    /// arguments in order, or with `reads` (not [`ALL_ARGS`]) the ones at
    /// the positions `arg_pool[reads .. reads+n_in]`, the only ones a main
    /// phase reads (see [`Tape::main_reads`]); the others are left unset.
    /// The arguments are gathered a block of instances at a time (see
    /// [`calls`]).
    Call {
        bundle: u32,
        start: u32,
        n_groups: u32,
        n_args: u32,
        n_in: u32,
        reads: u32,
        n_out: u32,
        state: u32,
    },
    /// The prolog of `bundles[b]` for `n_groups` instances, their pure
    /// arguments in columns at `arg_pool[start ..]`, `n_pure` per group
    /// (see [`Tape::operands`]): instance `g`'s state to
    /// `dst + g*state_len ..`. The instances can differ in the arguments
    /// at the own columns only, so only these decide which instances share
    /// a state row (see [`calls::share_rows`]).
    CallProlog {
        bundle: u32,
        start: u32,
        n_groups: u32,
        n_pure: u32,
    },
    /// A matrix-vector product: `m` rows of `n` in `a` against `x`, the rows
    /// to `dst .. dst+m`, each row the fold of `Dot`; with `acc`, each row
    /// folded per [`Fold`] with its accumulator entry.
    Gemv {
        a: Src,
        x: Src,
        m: u32,
        n: u32,
        acc: Option<Accum>,
    },
    /// A matrix-matrix product: `m` rows of `k` in `a` against `n` rows of
    /// `k` in `b` (the right factor by columns), entry `(i, j)` to
    /// `dst + i*n + j`, each entry the fold of `Dot`; with `acc`, each
    /// entry folded per [`Fold`] with its accumulator entry.
    Gemm {
        a: Src,
        b: Src,
        m: u32,
        k: u32,
        n: u32,
        acc: Option<Accum>,
    },
    /// The entries of a scatter: `n` sums to `dst .. dst+n`, entry `j` its
    /// operands `arg_pool[start + c[j] .. start + c[j+1]]` added from the
    /// left, where `c` is `arg_pool[counts .. counts+n+1]`; an entry
    /// without operands is zero (see [`sums`]).
    Sums {
        start: u32,
        counts: u32,
        n: u32,
    },
}

/// A product kernel's folds: the fold code per entry from `codes` in the
/// arg pool, and the accumulator operand when any code reads one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accum {
    pub c: Option<Src>,
    pub codes: u32,
}

/// Where a kernel's dense operand lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    /// Consecutive inputs from index `k`, read in place.
    Inputs(u32),
    /// Operands listed in the arg pool from `start`, gathered.
    Pool(u32),
    /// Consecutive work slots from `s`, read in place.
    Slots(u32),
}

/// A dense operand as a backend sees it.
#[derive(Clone, Copy, Debug)]
pub enum Operand<'a> {
    /// Consecutive inputs from `k`.
    Inputs(u32),
    /// Consecutive work slots from `s`.
    Run(u32),
    /// Slots to gather.
    Slots(&'a [u32]),
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Code {
    Const,
    Add,
    Mul,
    MulAdd,
    Sub,
    Div,
    Neg,
    Square,
    Recip,
    Powi,
    Exp,
    Ln,
    Sqrt,
    Abs,
    Sin,
    Cos,
    Tanh,
    Floor,
    Ceil,
    Trunc,
    Sign,
    UnaryCold,
    Binary,
    CmpGt,
    CmpGe,
    CmpLt,
    CmpLe,
    CmpEq,
    CmpNe,
    Select,
    Min2,
    Max2,
    Sum3,
    Prod3,
    ReduceSum,
    ReduceProduct,
    ReduceMin,
    ReduceMax,
    Dot,
    Kernel,
}

#[derive(Clone, Copy, Debug)]
struct Ins {
    code: Code,
    sub: u8,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

const _: () = assert!(std::mem::size_of::<Ins>() <= crate::constants::INS_MAX_BYTES);
const _: () = assert!(std::mem::size_of::<Ins>() < std::mem::size_of::<Op>());
const _: () = assert!(rsdag_graph::node::UNARY_OPS.len() <= u8::MAX as usize);
const _: () = assert!(rsdag_graph::node::BINARY_OPS.len() <= u8::MAX as usize);

#[cold]
#[inline(never)]
fn eval_unary_cold(code: u8, x: f64) -> f64 {
    rsdag_graph::semantics::unary_f64(UnaryOp::from_code(u32::from(code)), x)
}

#[cold]
#[inline(never)]
fn eval_binary_cold(code: u8, x: f64, y: f64) -> f64 {
    rsdag_graph::semantics::binary_f64(BinOp::from_code(u32::from(code)), x, y)
}

#[inline(never)]
fn eval_exp_scalar(x: f64) -> f64 {
    rsdag_graph::semantics::exp_guarded(x)
}

#[inline(never)]
fn eval_ln_scalar(x: f64) -> f64 {
    rsdag_graph::semantics::ln_guarded(x)
}

#[inline(always)]
unsafe fn lane_ptr<const B: usize>(slots: *mut f64, inputs: *const f64, k: u32) -> *const [f64; B] {
    let base = if (k as i32) < 0 {
        inputs
    } else {
        slots as *const f64
    };
    let idx = (k & !INPUT) as usize;
    unsafe { base.add(idx * B).cast() }
}

#[inline(always)]
unsafe fn eval_gathered_lanes<const B: usize, L: LiveLanes>(
    ks: &[u32],
    slots: *mut f64,
    inputs: *const f64,
    scratch: *mut f64,
    live: L,
    mut f: impl FnMut(&[f64]) -> f64,
) -> [f64; B] {
    live_lanes::<B, L>(live, |l| {
        for (idx, &k) in ks.iter().enumerate() {
            unsafe { *scratch.add(idx) = (*lane_ptr::<B>(slots, inputs, k))[l] };
        }
        f(unsafe { std::slice::from_raw_parts(scratch, ks.len()) })
    })
}

#[inline(always)]
unsafe fn eval_reduce_lanes<const B: usize, L: LiveLanes>(
    op: ReduceOp,
    ks: &[u32],
    slots: *mut f64,
    inputs: *const f64,
    scratch: *mut f64,
    live: L,
) -> [f64; B] {
    unsafe {
        eval_gathered_lanes::<B, L>(ks, slots, inputs, scratch, live, |vals| {
            rsdag_graph::semantics::reduce_slice(op, vals)
        })
    }
}

#[inline(always)]
unsafe fn eval_dot_lanes<const B: usize, L: LiveLanes>(
    ks: &[u32],
    n: usize,
    slots: *mut f64,
    inputs: *const f64,
    scratch: *mut f64,
    live: L,
) -> [f64; B] {
    unsafe {
        eval_gathered_lanes::<B, L>(ks, slots, inputs, scratch, live, |vals| {
            let (a, b) = vals.split_at(n);
            rsdag_graph::semantics::dot_slice(a, b)
        })
    }
}

#[cold]
#[inline(never)]
fn eval_powi_lanes<const B: usize>(mut base: [f64; B], n: i32) -> [f64; B] {
    let mut e = n.unsigned_abs();
    let mut acc: Option<[f64; B]> = None;
    while e > 0 {
        if e & 1 == 1 {
            acc = Some(match acc {
                None => base,
                Some(a) => std::array::from_fn(|l| a[l] * base[l]),
            });
        }
        e >>= 1;
        if e > 0 {
            base = std::array::from_fn(|l| base[l] * base[l]);
        }
    }
    let r = acc.unwrap_or([1.0; B]);
    if n < 0 {
        std::array::from_fn(|l| 1.0 / r[l])
    } else {
        r
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Interp {
    ins: Vec<Ins>,
    inputs_read_len: usize,
    has_kernel: bool,
    main_reads: Vec<u32>,
}

impl Interp {
    pub(crate) fn new(
        ops: &[Op],
        dst: &[u32],
        pool: &[u32],
        outputs: &[u32],
        n_work: usize,
        prolog_ops: usize,
    ) -> Self {
        let (mut inputs_read_len, mut main_reads) = (0usize, Vec::new());
        let checking_main_phase = std::cell::Cell::new(true);
        let mut check_in_bounds = |k: u32| match input_index(k) {
            Some(i) => {
                inputs_read_len = inputs_read_len.max(i as usize + 1);
                if checking_main_phase.get() {
                    main_reads.push(i);
                }
            }
            None => assert!((k as usize) < n_work, "operand past the slots"),
        };
        outputs.iter().for_each(|&k| check_in_bounds(k));
        let mut has_kernel = false;
        let ins = ops
            .iter()
            .zip(dst)
            .enumerate()
            .map(|(i, (op, &d))| {
                checking_main_phase.set(i >= prolog_ops);
                let ins = |code, sub, a, b, c| Ins {
                    code,
                    sub,
                    a,
                    b,
                    c,
                    d,
                };
                let x = match *op {
                    Op::Const(v) => {
                        let bits = v.to_bits();
                        ins(Code::Const, 0, bits as u32, (bits >> u32::BITS) as u32, 0)
                    }
                    Op::Add(a, b) => ins(Code::Add, 0, a, b, 0),
                    Op::Mul(a, b) => ins(Code::Mul, 0, a, b, 0),
                    Op::MulAdd(a, b, c) => ins(Code::MulAdd, 0, a, b, c),
                    Op::Sub(a, b) => ins(Code::Sub, 0, a, b, 0),
                    Op::Div(a, b) => ins(Code::Div, 0, a, b, 0),
                    Op::Neg(a) => ins(Code::Neg, 0, a, 0, 0),
                    Op::Powi(a, 2) => ins(Code::Square, 0, a, 0, 0),
                    Op::Powi(a, -1) => ins(Code::Recip, 0, a, 0, 0),
                    Op::Powi(a, n) => ins(Code::Powi, 0, a, n as u32, 0),
                    Op::Unary(u, a) => {
                        let (code, sub) = match u {
                            UnaryOp::Exp => (Code::Exp, 0),
                            UnaryOp::Ln => (Code::Ln, 0),
                            UnaryOp::Sqrt => (Code::Sqrt, 0),
                            UnaryOp::Abs => (Code::Abs, 0),
                            UnaryOp::Sin => (Code::Sin, 0),
                            UnaryOp::Cos => (Code::Cos, 0),
                            UnaryOp::Tanh => (Code::Tanh, 0),
                            UnaryOp::Floor => (Code::Floor, 0),
                            UnaryOp::Ceil => (Code::Ceil, 0),
                            UnaryOp::Trunc => (Code::Trunc, 0),
                            UnaryOp::Sign => (Code::Sign, 0),
                            other => (Code::UnaryCold, other.code() as u8),
                        };
                        ins(code, sub, a, 0, 0)
                    }
                    Op::Binary(f, a, b) => ins(Code::Binary, f.code() as u8, a, b, 0),
                    Op::Cmp(f, a, b) => {
                        let code = match f {
                            CmpOp::Gt => Code::CmpGt,
                            CmpOp::Ge => Code::CmpGe,
                            CmpOp::Lt => Code::CmpLt,
                            CmpOp::Le => Code::CmpLe,
                            CmpOp::Eq => Code::CmpEq,
                            CmpOp::Ne => Code::CmpNe,
                        };
                        ins(code, 0, a, b, 0)
                    }
                    Op::Select(c, t, e) => ins(Code::Select, 0, c, t, e),
                    Op::Reduce(ReduceOp::Min, s, 2) => {
                        let pair = &pool[s as usize..s as usize + 2];
                        ins(Code::Min2, 0, pair[0], pair[1], 0)
                    }
                    Op::Reduce(ReduceOp::Max, s, 2) => {
                        let pair = &pool[s as usize..s as usize + 2];
                        ins(Code::Max2, 0, pair[0], pair[1], 0)
                    }
                    Op::Reduce(ReduceOp::Sum, s, crate::constants::TRIPLE_ARITY) => {
                        let tri =
                            &pool[s as usize..s as usize + crate::constants::TRIPLE_ARITY as usize];
                        ins(Code::Sum3, 0, tri[0], tri[1], tri[2])
                    }
                    Op::Reduce(ReduceOp::Product, s, crate::constants::TRIPLE_ARITY) => {
                        let tri =
                            &pool[s as usize..s as usize + crate::constants::TRIPLE_ARITY as usize];
                        ins(Code::Prod3, 0, tri[0], tri[1], tri[2])
                    }
                    Op::Reduce(r, s, l) => {
                        let code = match r {
                            ReduceOp::Sum => Code::ReduceSum,
                            ReduceOp::Product => Code::ReduceProduct,
                            ReduceOp::Min => Code::ReduceMin,
                            ReduceOp::Max => Code::ReduceMax,
                        };
                        ins(code, 0, s, l, 0)
                    }
                    Op::Dot(s, l) => ins(Code::Dot, 0, s, l, 0),
                    _ => {
                        has_kernel = true;
                        return ins(Code::Kernel, 0, 0, 0, 0);
                    }
                };
                assert!((d as usize) < n_work, "destination past the slots");
                match x.code {
                    Code::Const | Code::Kernel => {}
                    Code::ReduceSum | Code::ReduceProduct | Code::ReduceMin | Code::ReduceMax => {
                        pool[x.a as usize..(x.a + x.b) as usize]
                            .iter()
                            .copied()
                            .for_each(&mut check_in_bounds);
                    }
                    Code::Dot => {
                        pool[x.a as usize..(x.a + 2 * x.b) as usize]
                            .iter()
                            .copied()
                            .for_each(&mut check_in_bounds);
                    }
                    Code::Neg
                    | Code::Square
                    | Code::Recip
                    | Code::Powi
                    | Code::Exp
                    | Code::Ln
                    | Code::Sqrt
                    | Code::Abs
                    | Code::Sin
                    | Code::Cos
                    | Code::Tanh
                    | Code::Floor
                    | Code::Ceil
                    | Code::Trunc
                    | Code::Sign
                    | Code::UnaryCold => check_in_bounds(x.a),
                    Code::MulAdd | Code::Select | Code::Sum3 | Code::Prod3 => {
                        [x.a, x.b, x.c].into_iter().for_each(&mut check_in_bounds);
                    }
                    Code::Add
                    | Code::Mul
                    | Code::Sub
                    | Code::Div
                    | Code::Binary
                    | Code::CmpGt
                    | Code::CmpGe
                    | Code::CmpLt
                    | Code::CmpLe
                    | Code::CmpEq
                    | Code::CmpNe
                    | Code::Min2
                    | Code::Max2 => {
                        [x.a, x.b].into_iter().for_each(&mut check_in_bounds);
                    }
                }
                x
            })
            .collect();
        main_reads.sort_unstable();
        main_reads.dedup();
        main_reads.shrink_to_fit();
        Interp {
            ins,
            inputs_read_len,
            has_kernel,
            main_reads,
        }
    }
}

trait LiveLanes: Copy {
    const ALL: bool;
    fn count(self) -> usize;
}

#[derive(Clone, Copy)]
struct AllLanes;

impl LiveLanes for AllLanes {
    const ALL: bool = true;
    fn count(self) -> usize {
        unreachable!("all lanes are live")
    }
}

#[derive(Clone, Copy)]
struct FirstLanes(usize);

impl LiveLanes for FirstLanes {
    const ALL: bool = false;
    fn count(self) -> usize {
        self.0
    }
}

#[inline(always)]
fn live_lanes<const B: usize, L: LiveLanes>(
    live: L,
    mut lane: impl FnMut(usize) -> f64,
) -> [f64; B] {
    match L::ALL {
        true => std::array::from_fn(lane),
        false => {
            let mut v = [0.0; B];
            for (l, x) in v.iter_mut().enumerate().take(live.count()) {
                *x = lane(l);
            }
            v
        }
    }
}

pub(crate) struct Lane<'a> {
    slots: &'a mut [f64],
    inputs: &'a mut [f64],
    l: usize,
    b: usize,
}

impl Lane<'_> {
    fn set_slot(&mut self, k: usize, v: f64) {
        self.slots[k * self.b + self.l] = v;
    }
    fn set_input(&mut self, i: usize, v: f64) {
        self.inputs[i * self.b + self.l] = v;
    }
    fn slot(&self, k: usize) -> f64 {
        self.slots[k * self.b + self.l]
    }
    fn get(&self, k: u32) -> f64 {
        match input_index(k) {
            Some(i) => self.inputs[i as usize * self.b + self.l],
            None => self.slot(k as usize),
        }
    }
}

pub mod body;
pub(crate) mod cache;
pub mod calls;
pub(crate) mod compile;
mod specialize;
mod topo;

pub use body::{
    spread_pure, BackendCache, BodyBackend, BodyCompiler, Bundle, Instances, Rows, RuntimeBundle,
    Submit, TapeBody,
};
pub use cache::Cache;
use calls::Shared;
pub use compile::Lowered;
pub use rsdag_graph::semantics::Fold;
pub use specialize::{Guards, ParamSelects, SpecializedTape};

/// Consecutive calls of a tape that read nothing another of them writes:
/// every instance of every call in it is a piece of work of its own, run
/// together on the installed pool ([`rspool`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    /// The calls are ops `lo..hi`.
    pub lo: u32,
    pub hi: u32,
    /// Instances over all its calls.
    pub instances: u32,
    /// Ops it carries: per call, its instances times its body's ops.
    pub ops: u64,
}

/// Consecutive ops of a tape without a call, a dense kernel or a gather
/// (a min or max), in pieces that read nothing another piece writes and
/// write no slot another one reads or writes: each piece runs on its own,
/// in order, and the pieces together on the installed pool
/// ([`rspool`]), as the stages run their calls. What a program
/// assembles from its calls' results (the sums of a circuit's Jacobian
/// entries, its rows) comes in many small parts no other part reads, and
/// runs so alongside.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    /// Piece `k` is ops `starts[k]..starts[k + 1]`, the last one up to
    /// `hi`.
    pub starts: Vec<u32>,
    pub hi: u32,
}

impl Region {
    /// The first op.
    pub fn lo(&self) -> u32 {
        self.starts[0]
    }

    /// Its ops.
    pub fn ops(&self) -> u64 {
        u64::from(self.hi - self.lo())
    }

    /// The ops of piece `k`.
    pub fn piece(&self, k: usize) -> std::ops::Range<usize> {
        let end = self.starts.get(k + 1).copied().unwrap_or(self.hi);
        self.starts[k] as usize..end as usize
    }
}

use crate::constants::{OPAQUE_OPS, OPS_PER_MAC};

/// Ops one instance of `call` runs in its bundle's body: the prolog for a
/// prolog, the main phase for a call over a state, all of it for a call
/// without one. An ordered bundle without a body counts 1 op, and any other
/// bundle without a body counts 1000 ops.
pub fn call_ops(bundle: &Bundle, call: &Op) -> u64 {
    let Some(t) = bundle.body().map(TapeBody::body) else {
        return if bundle.ordered() { 1 } else { OPAQUE_OPS };
    };
    let ops = match *call {
        Op::CallProlog { .. } => t.effective_prolog_ops(),
        Op::Call { state, .. } if state != NO_STATE => t.effective_main_ops(),
        _ => t.effective_ops(),
    };
    (ops as u64).max(1)
}

pub(in crate::tape) fn effective_ops_slice(
    ops: &[Op],
    arg_pool: &[u32],
    bundles: &[Bundle],
) -> usize {
    let mut total = 0usize;
    for op in ops {
        let cost = match *op {
            Op::Call {
                bundle, n_groups, ..
            }
            | Op::CallProlog {
                bundle, n_groups, ..
            } => {
                let per =
                    usize::try_from(call_ops(&bundles[bundle as usize], op)).unwrap_or(usize::MAX);
                (n_groups as usize).saturating_mul(per)
            }
            Op::Gemv { m, n, .. } => OPS_PER_MAC
                .saturating_mul(m as usize)
                .saturating_mul(n as usize),
            Op::Gemm { m, k, n, .. } => OPS_PER_MAC
                .saturating_mul(m as usize)
                .saturating_mul(k as usize)
                .saturating_mul(n as usize),
            Op::Dot(_, len) => OPS_PER_MAC.saturating_mul(len as usize),
            Op::Reduce(_, _, len) => len as usize,
            Op::Sums { counts, n, .. } => {
                let n = n as usize;
                let terms = arg_pool[counts as usize + n] as usize;
                terms.max(n)
            }
            _ => 1,
        };
        total = total.saturating_add(cost);
    }
    total
}

/// The operands of a call of `n_groups` instances of `n_in` operands, as
/// the pool holds them from `start`: the number of own columns, the own
/// columns, the shared operands and the rows (see [`calls::Operands`]).
pub fn operands(pool: &[u32], start: u32, n_groups: u32, n_in: u32) -> calls::Operands<'_> {
    let (at, n_own) = (start as usize + 1, pool[start as usize] as usize);
    let (own, rest) = pool[at..].split_at(n_own);
    let n_operands = n_in as usize - n_own + n_groups as usize * n_own;
    calls::Operands::of(own, &rest[..n_operands], n_groups as usize)
}

struct CallFootprint {
    slot_ranges_read: Vec<(u32, u32)>,
    slot_range_written: (u32, u32),
    instances: u32,
    ops: u64,
}

fn has_overlap(intervals: &std::collections::BTreeMap<u32, u32>, a: u32, b: u32) -> bool {
    a < b
        && intervals
            .range(..b)
            .next_back()
            .is_some_and(|(_, &hi)| hi > a)
}

fn insert_interval(intervals: &mut std::collections::BTreeMap<u32, u32>, mut a: u32, mut b: u32) {
    if a >= b {
        return;
    }
    if let Some((&lo, &hi)) = intervals.range(..=a).next_back() {
        if hi >= a {
            a = lo;
            b = b.max(hi);
            intervals.remove(&lo);
        }
    }
    while let Some((&lo, &hi)) = intervals.range(a..=b).next() {
        b = b.max(hi);
        intervals.remove(&lo);
    }
    intervals.insert(a, b);
}

fn compute_call_contiguous(ops: &[Op], pool: &[u32]) -> Vec<(u32, calls::Contiguous)> {
    let mut out = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let found = match *op {
            Op::Call {
                start,
                n_groups,
                n_args,
                n_in,
                reads,
                ..
            } if reads == ALL_ARGS => operands(pool, start, n_groups, n_in).contiguous(
                n_groups as usize,
                n_args as usize,
                None,
            ),
            Op::CallProlog {
                start,
                n_groups,
                n_pure,
                ..
            } => operands(pool, start, n_groups, n_pure).contiguous(
                n_groups as usize,
                n_pure as usize,
                None,
            ),
            _ => None,
        };
        if let Some(c) = found {
            out.push((i as u32, c));
        }
    }
    out
}

fn plan_stages(
    ops: &[Op],
    dst: &[u32],
    pool: &[u32],
    bundles: &[Bundle],
    prolog_ops: usize,
) -> Vec<Stage> {
    use std::collections::BTreeMap;
    let call = |i: usize| -> Option<CallFootprint> {
        let d = dst[i];
        let slots = |start: u32, n_groups: u32, n_in: u32| {
            let o = operands(pool, start, n_groups, n_in);
            (o.shared.iter().chain(o.rows))
                .filter(|&&k| input_index(k).is_none())
                .map(|&k| (k, k + 1))
                .collect::<Vec<_>>()
        };
        let (bundle, reads, width, ng) = match ops[i] {
            Op::Call {
                bundle,
                start,
                n_groups,
                n_in,
                n_out,
                state,
                ..
            } => {
                let mut r = slots(start, n_groups, n_in);
                if state != NO_STATE {
                    let sl = bundles[bundle as usize].state_len() as u32;
                    r.push((state, state + calls::state_block(n_groups, sl)));
                }
                (bundle, r, n_groups * n_out, n_groups)
            }
            Op::CallProlog {
                bundle,
                start,
                n_groups,
                n_pure,
                ..
            } => {
                let sl = bundles[bundle as usize].state_len() as u32;
                (
                    bundle,
                    slots(start, n_groups, n_pure),
                    calls::state_block(n_groups, sl),
                    n_groups,
                )
            }
            _ => return None,
        };
        if bundles[bundle as usize].ordered() {
            return None;
        }
        let per = call_ops(&bundles[bundle as usize], &ops[i]);
        Some(CallFootprint {
            slot_ranges_read: reads,
            slot_range_written: (d, d + width),
            instances: ng,
            ops: ng as u64 * per,
        })
    };
    let mut stages = Vec::new();
    let mut i = 0;
    while i < ops.len() {
        let Some(first) = call(i) else {
            i += 1;
            continue;
        };
        let phase_end = if i < prolog_ops {
            prolog_ops
        } else {
            ops.len()
        };
        let mut reads: BTreeMap<u32, u32> = BTreeMap::new();
        let mut writes: BTreeMap<u32, u32> = BTreeMap::new();
        for &(a, b) in &first.slot_ranges_read {
            insert_interval(&mut reads, a, b);
        }
        insert_interval(
            &mut writes,
            first.slot_range_written.0,
            first.slot_range_written.1,
        );
        let (mut instances, mut work) = (first.instances, first.ops);
        let mut hi = i + 1;
        while hi < phase_end {
            let Some(CallFootprint {
                slot_ranges_read: r,
                slot_range_written: w,
                instances: ng,
                ops: o,
            }) = call(hi)
            else {
                break;
            };
            let clash = r.iter().any(|&(a, b)| has_overlap(&writes, a, b))
                || has_overlap(&writes, w.0, w.1)
                || has_overlap(&reads, w.0, w.1);
            if clash {
                break;
            }
            for &(a, b) in &r {
                insert_interval(&mut reads, a, b);
            }
            insert_interval(&mut writes, w.0, w.1);
            instances += ng;
            work += o;
            hi += 1;
        }
        if instances >= 2 {
            stages.push(Stage {
                lo: i as u32,
                hi: hi as u32,
                instances,
                ops: work,
            });
        }
        i = hi;
    }
    stages
}

/// Build a compressed sparse row (CSR) table over `0..len` from two passes
/// of `each`, which invokes its callback with `(row, value)` pairs.
/// Returns `(values, row_start)` with `row_start.len() == len + 1`.
pub fn csr(len: usize, each: impl Fn(&mut dyn FnMut(u32, u32))) -> (Vec<u32>, Vec<u32>) {
    let mut start = vec![0u32; len + 1];
    each(&mut |row, _| start[row as usize + 1] += 1);
    for r in 0..len {
        start[r + 1] += start[r];
    }
    let mut fill = start.clone();
    let mut values = vec![0u32; start[len] as usize];
    each(&mut |row, val| {
        values[fill[row as usize] as usize] = val;
        fill[row as usize] += 1;
    });
    (values, start)
}

/// A compiled evaluator for a set of expression roots.
#[derive(Clone)]
pub struct Tape {
    ops: Vec<Op>,
    interp: Interp,
    n_selects: usize,
    arg_pool: Vec<u32>,
    outputs: Vec<u32>,
    n_work: usize,
    max_args: usize,
    lent: usize,
    bundles: Vec<Bundle>,
    prolog_ops: usize,
    state_len: usize,
    n_inputs: usize,
    stages: Vec<Stage>,
    regions: Vec<Region>,
    call_contiguous: Vec<(u32, calls::Contiguous)>,
    effective_prolog_ops: usize,
    effective_main_ops: usize,
}

/// A compiled program as a solver drives it, whichever backend runs it:
/// buffers the caller owns and sizes from [`work_len`](Self::work_len) and
/// [`out_len`](Self::out_len), the prolog/main split, and the state layout
/// of [`state_len`](Self::state_len), so a prolog one backend ran serves
/// another's main phase. [`Tape`] implements it, and so does the native
/// code. Nothing is allocated and nothing returned: `out` may point
/// anywhere (a factorization's value array, a right-hand side, a numpy
/// array). An input past the end of `inputs` reads as `NaN`.
pub trait Program: Send + Sync {
    /// Inputs the program reads.
    fn n_inputs(&self) -> usize;
    /// The length `work` has at least: the slots, then the gather area and
    /// the scratch lent to called bodies.
    fn work_len(&self) -> usize;
    /// Number of outputs, the length `out` has.
    fn out_len(&self) -> usize;
    /// The values the prolog leaves for the main phase are
    /// `work[..state_len]`: everything a later main phase needs of a prolog
    /// run, so an instance's prolog result is saved and restored as this
    /// prefix. The layout is the tape's, shared by every backend; `0`
    /// without a split.
    fn state_len(&self) -> usize;
    /// Everything, prolog and main.
    fn eval_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]);
    /// The parameter-pure prolog, into `work`: once per parameter binding,
    /// then the main phase per iteration over the same buffer.
    fn eval_prolog_into(&self, inputs: &[f64], work: &mut [f64]);
    /// The main phase over a `work` whose state a prolog left.
    fn eval_main_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]);
    /// What one [`eval_into`](Program::eval_into) costs: the program's ops
    /// at its backend's rate, what a section of evaluations is worth on a
    /// lent pool ([`eval_many`](Self::eval_many)).
    fn cost(&self) -> rspool::Work<'_>;
    /// The most instances [`eval_many_into`](Self::eval_many_into) runs
    /// side by side in one block: one where the instances run one after
    /// the other. A range of [`eval_many`](Self::eval_many) holds up to as
    /// many.
    fn widest_block(&self) -> usize {
        1
    }
    /// [`eval_into`](Program::eval_into) over `Vec`s: `work` grown to
    /// [`work_len`](Self::work_len) (never shrunk or cleared, so a state a
    /// prolog left stays) and `out` sized to [`out_len`](Self::out_len).
    /// The convenience where an allocation on the first call does not
    /// matter; [`eval_prolog`](Self::eval_prolog) and
    /// [`eval_main`](Self::eval_main) are the phases so.
    fn eval(&self, inputs: &[f64], work: &mut Vec<f64>, out: &mut Vec<f64>) {
        grow_work_and_size_out(self.work_len(), work, Some((self.out_len(), &mut *out)));
        self.eval_into(inputs, work, out);
    }
    /// [`eval_prolog_into`](Program::eval_prolog_into) over a `Vec` (see
    /// [`eval`](Self::eval)).
    fn eval_prolog(&self, inputs: &[f64], work: &mut Vec<f64>) {
        grow_work_and_size_out(self.work_len(), work, None);
        self.eval_prolog_into(inputs, work);
    }
    /// [`eval_main_into`](Program::eval_main_into) over `Vec`s (see
    /// [`eval`](Self::eval)).
    fn eval_main(&self, inputs: &[f64], work: &mut Vec<f64>, out: &mut Vec<f64>) {
        grow_work_and_size_out(self.work_len(), work, Some((self.out_len(), &mut *out)));
        self.eval_main_into(inputs, work, out);
    }
    /// Serial or SIMD-block evaluation of one chunk of instances over `work`,
    /// called by [`eval_many_into`](Self::eval_many_into) and
    /// [`eval_many`](Self::eval_many).
    fn eval_many_chunk(&self, inputs: &[f64], stride: usize, work: &mut [f64], out: &mut [f64]) {
        one_after_another(self, inputs, stride, work, out)
    }
    /// Instances of `stride` inputs back to back, their outputs back to back
    /// into caller-owned `out`, each instance's as
    /// [`eval_into`](Program::eval_into) computes them, bit for bit (a `NaN`
    /// up to its sign and payload). An instance's inputs past `stride` read
    /// as `NaN`. Runs on the lent pool when one is installed and the batch
    /// is worth splitting (each thread over its own scratch), and serially
    /// over `work` otherwise. Once the threads' buffers have their size,
    /// nothing is allocated.
    fn eval_many_into(&self, inputs: &[f64], stride: usize, work: &mut [f64], out: &mut [f64]) {
        eval_many_dispatch(self, inputs, stride, Some(work), out)
    }
    /// [`eval_many_into`](Self::eval_many_into) of the `inputs.len() /
    /// stride` instances, resizing `out` to their outputs.
    fn eval_many(&self, inputs: &[f64], stride: usize, out: &mut Vec<f64>) {
        let n = inputs.len().checked_div(stride).unwrap_or(0);
        let n_out = self.out_len();
        out.resize(n * n_out, 0.0);
        eval_many_dispatch(self, inputs, stride, None, out);
    }
}

fn eval_many_dispatch<P: Program + ?Sized>(
    p: &P,
    inputs: &[f64],
    stride: usize,
    work: Option<&mut [f64]>,
    out: &mut [f64],
) {
    let n_out = p.out_len();
    let n = instance_count(inputs, stride, n_out, out);
    if n == 0 {
        return;
    }
    let out = &mut out[..n * n_out];
    let cost = rspool::Work::ns(n as f64 * p.cost().time());
    let width = cost.width(n);
    if width <= 1 {
        match work {
            Some(w) => p.eval_many_chunk(inputs, stride, w, out),
            None => rsdag_graph::scratch::with_len(p.work_len(), 0.0, |w| {
                p.eval_many_chunk(inputs, stride, w, out)
            }),
        }
        return;
    }
    let group = match p.widest_block() {
        0 | 1 => 1,
        block => n.div_ceil(width).min(block),
    };
    rspool::chunks_mut(out, group * n_out, cost, |g, dst| {
        let first = g * group;
        let ins = &inputs[first * stride..(first + dst.len() / n_out) * stride];
        rsdag_graph::scratch::with_len(p.work_len(), 0.0, |w| {
            p.eval_many_chunk(ins, stride, w, dst)
        });
    });
}

fn instance_count(inputs: &[f64], stride: usize, n_out: usize, out: &[f64]) -> usize {
    if stride == 0 || n_out == 0 {
        return 0;
    }
    let n = inputs.len() / stride;
    assert_eq!(out.len() / n_out, n, "one output vector per input vector");
    n
}

// https://github.com/milanofthe/rsdag/issues/241
#[inline(never)]
fn one_after_another<P: Program + ?Sized>(
    p: &P,
    inputs: &[f64],
    stride: usize,
    work: &mut [f64],
    out: &mut [f64],
) {
    let n_out = p.out_len();
    if instance_count(inputs, stride, n_out, out) == 0 {
        return;
    }
    for (ins, dst) in inputs.chunks_exact(stride).zip(out.chunks_exact_mut(n_out)) {
        p.eval_into(ins, work, dst);
    }
}

pub(crate) fn grow_work_and_size_out(
    work_len: usize,
    work: &mut Vec<f64>,
    out: Option<(usize, &mut Vec<f64>)>,
) {
    if work.len() < work_len {
        work.resize(work_len, 0.0);
    }
    if let Some((n, out)) = out {
        out.resize(n, 0.0);
    }
}

impl Program for Tape {
    fn n_inputs(&self) -> usize {
        self.n_inputs
    }
    fn work_len(&self) -> usize {
        self.n_work + self.max_args + self.lent
    }
    fn out_len(&self) -> usize {
        self.outputs.len()
    }
    fn state_len(&self) -> usize {
        self.state_len
    }
    fn eval_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        let _s = rsprobe::scope!(DEBUG, "eval");
        self.run_with(0, inputs, work, out, &mut NoTrace)
    }
    fn eval_prolog_into(&self, inputs: &[f64], work: &mut [f64]) {
        let _s = rsprobe::scope!(DEBUG, "prolog");
        assert!(work.len() >= self.work_len(), "work buffer too short");
        self.run_range(inputs, work, 0, self.prolog_ops, &mut NoTrace);
    }
    fn eval_main_into(&self, inputs: &[f64], work: &mut [f64], out: &mut [f64]) {
        let _s = rsprobe::scope!(DEBUG, "main");
        self.eval_main_with(inputs, work, out, &mut NoTrace)
    }
    fn cost(&self) -> rspool::Work<'_> {
        rspool::Work::of(self.effective_ops() as f64, &INTERPRETED_OP_RATE)
    }
    fn widest_block(&self) -> usize {
        // https://github.com/milanofthe/rsdag/issues/241
        let values_moved_per_instance = self.interp.inputs_read_len + self.out_len();
        match self.n_ops() > values_moved_per_instance {
            true => self.batch_lanes(),
            false => 1,
        }
    }
    fn eval_many_chunk(&self, inputs: &[f64], stride: usize, work: &mut [f64], out: &mut [f64]) {
        let n_out = self.out_len();
        match instance_count(inputs, stride, n_out, out) {
            n if n > 1 && self.widest_block() > 1 => {
                let at = Instances::first(n, stride, 0);
                self.outputs_batch::<true>(0..self.ops.len(), inputs, None, out, n_out, &at)
            }
            _ => one_after_another(self, inputs, stride, work, out),
        }
    }
}

/// Observer of `Select` decisions during evaluation: [`NoTrace`] costs
/// nothing, a `Vec<u8>` records one byte per `Select` in op order (`1` =
/// then-arm taken), the trace [`Tape::specialize`] takes.
pub trait TraceSink {
    /// Whether it records anything: a trace is in op order, so a program
    /// observed so runs its regions' pieces one after the other.
    const RECORDS: bool = true;
    fn select(&mut self, taken: bool);
}

pub struct NoTrace;
impl TraceSink for NoTrace {
    const RECORDS: bool = false;
    #[inline(always)]
    fn select(&mut self, _taken: bool) {}
}

impl TraceSink for Vec<u8> {
    #[inline(always)]
    fn select(&mut self, taken: bool) {
        self.push(taken as u8);
    }
}

impl Tape {
    /// Number of work slots an evaluation writes (without the gather area).
    pub fn n_slots(&self) -> usize {
        self.n_work
    }

    /// Number of outputs (= number of roots).
    pub fn n_outputs(&self) -> usize {
        self.outputs.len()
    }

    /// Human-readable instruction listing (diagnostics): one line per op
    /// with its destination slot, the prolog boundary marked; an operand
    /// `i7` is input 7.
    pub fn dump(&self) -> String {
        let name = |k: u32| match input_index(k) {
            Some(i) => format!("i{i}"),
            None => format!("s{k}"),
        };
        let list = |start: u32, len: u32| -> String {
            let names: Vec<String> = self.pool(start, len).iter().map(|&k| name(k)).collect();
            names.join(", ")
        };
        let table = |start: u32, n_groups: u32, n_in: u32| -> String {
            let o = self.operands(start, n_groups, n_in);
            let rows = (0..n_groups as usize).flat_map(|g| o.row(g));
            rows.map(name).collect::<Vec<String>>().join(", ")
        };
        let src = |s: Src, len: u32| match s {
            Src::Inputs(k) => format!("i{k}..i{}", k + len),
            Src::Pool(start) => format!("[{}]", list(start, len)),
            Src::Slots(s) => format!("s{s}..s{}", s + len),
        };
        let mut out = String::new();
        for (i, op) in self.ops.iter().enumerate() {
            if i == self.prolog_ops && self.prolog_ops > 0 {
                out.push_str("---- main ----\n");
            }
            let text = match *op {
                Op::Const(v) => format!("Const({v})"),
                Op::Add(a, b) => format!("Add({}, {})", name(a), name(b)),
                Op::Mul(a, b) => format!("Mul({}, {})", name(a), name(b)),
                Op::MulAdd(a, b, c) => format!("MulAdd({}, {}, {})", name(a), name(b), name(c)),
                Op::Sub(a, b) => format!("Sub({}, {})", name(a), name(b)),
                Op::Div(a, b) => format!("Div({}, {})", name(a), name(b)),
                Op::Neg(a) => format!("Neg({})", name(a)),
                Op::Powi(a, n) => format!("Powi({}, {n})", name(a)),
                Op::Unary(op, a) => format!("Unary({op:?}, {})", name(a)),
                Op::Binary(op, a, b) => format!("Binary({op:?}, {}, {})", name(a), name(b)),
                Op::Cmp(op, a, b) => format!("Cmp({op:?}, {}, {})", name(a), name(b)),
                Op::Select(c, t, e) => format!("Select({}, {}, {})", name(c), name(t), name(e)),
                Op::Reduce(op, s, l) => format!("Reduce({op:?}, [{}])", list(s, l)),
                Op::Dot(s, l) => format!("Dot([{}], [{}])", list(s, l), list(s + l, l)),
                Op::Call {
                    bundle,
                    start,
                    n_groups: 1,
                    n_in,
                    n_out,
                    state,
                    ..
                } => format!(
                    "Call(b{bundle}, [{}]{}) -> {n_out}",
                    table(start, 1, n_in),
                    state_text(state)
                ),
                Op::Call {
                    bundle,
                    start,
                    n_groups,
                    n_in,
                    n_out,
                    state,
                    ..
                } => format!(
                    "CallBatch(b{bundle}, {n_groups} x [{}]{}) -> {n_groups} x {n_out}",
                    table(start, n_groups, n_in),
                    state_text(state)
                ),
                Op::CallProlog {
                    bundle,
                    start,
                    n_groups,
                    n_pure,
                    ..
                } => format!(
                    "CallProlog(b{bundle}, {n_groups} x [{}], own {:?}) -> {n_groups} x {}",
                    table(start, n_groups, n_pure),
                    self.operands(start, n_groups, n_pure).own,
                    self.bundles[bundle as usize].state_len()
                ),
                Op::Gemv { a, x, m, n, acc } => {
                    format!(
                        "Gemv({m}x{n} {}, {}){} -> {m}",
                        src(a, m * n),
                        src(x, n),
                        acc_text(&self.arg_pool, acc, m)
                    )
                }
                Op::Gemm { a, b, m, k, n, acc } => {
                    format!(
                        "Gemm({m}x{k} {}, {n}x{k} {}){} -> {}",
                        src(a, m * k),
                        src(b, n * k),
                        acc_text(&self.arg_pool, acc, m * n),
                        m * n
                    )
                }
                Op::Sums { start, counts, n } => {
                    let c = self.pool(counts, n + 1);
                    let entries: Vec<String> = (c.windows(2))
                        .map(|w| format!("[{}]", list(start + w[0], w[1] - w[0])))
                        .collect();
                    format!("Sums({}) -> {n}", entries.join(", "))
                }
            };
            out.push_str(&format!("{i:5}: s{} <- {text}\n", self.dst(i)));
        }
        let outs: Vec<String> = self.outputs.iter().map(|&k| name(k)).collect();
        out.push_str(&format!("outputs [{}]\n", outs.join(", ")));
        out
    }

    /// Number of `Select` ops in the tape (the length of a choice trace).
    pub fn n_selects(&self) -> usize {
        self.n_selects
    }

    /// [`eval_into`](Program::eval_into) with every `Select` decision
    /// reported to `sink`; a `Vec<u8>` sink is the choice trace
    /// [`specialize`](Self::specialize) takes (the caller clears it first).
    pub fn eval_with_into<S: TraceSink>(
        &self,
        inputs: &[f64],
        work: &mut [f64],
        out: &mut [f64],
        sink: &mut S,
    ) {
        self.run_with(0, inputs, work, out, sink)
    }

    /// [`eval`](Program::eval) with every `Select` decision reported to
    /// `sink`; a `Vec<u8>` sink is the choice trace
    /// [`specialize`](Self::specialize) takes (the caller clears it first).
    pub fn eval_with<S: TraceSink>(
        &self,
        inputs: &[f64],
        work: &mut Vec<f64>,
        out: &mut Vec<f64>,
        sink: &mut S,
    ) {
        grow_work_and_size_out(self.work_len(), work, Some((self.out_len(), &mut *out)));
        self.eval_with_into(inputs, work, out, sink)
    }

    /// [`eval_main_into`](Program::eval_main_into), each `Select` of the
    /// main phase reporting its choice to `sink` in stream order: the trace
    /// [`specialize_main`](Self::specialize_main) shortens against.
    pub fn eval_main_with<S: TraceSink>(
        &self,
        inputs: &[f64],
        work: &mut [f64],
        out: &mut [f64],
        sink: &mut S,
    ) {
        self.run_with(self.prolog_ops, inputs, work, out, sink)
    }

    fn run_with<S: TraceSink>(
        &self,
        first_op: usize,
        inputs: &[f64],
        work: &mut [f64],
        out: &mut [f64],
        sink: &mut S,
    ) {
        assert!(work.len() >= self.work_len(), "work buffer too short");
        assert_eq!(out.len(), self.out_len(), "output buffer of the wrong size");
        self.run_range(inputs, work, first_op, self.ops.len(), sink);
        write_outputs(&self.outputs, inputs, work, out);
    }

    /// Instruction count of the parameter-pure prolog (0 when compiled without
    /// [`compile_split`](Self::compile_split)).
    pub fn prolog_len(&self) -> usize {
        self.prolog_ops
    }

    #[cold]
    #[inline(never)]
    fn run_missing_inputs<S: TraceSink>(
        &self,
        inputs: &[f64],
        work: &mut [f64],
        lo: usize,
        hi: usize,
        sink: &mut S,
    ) {
        let inputs_read_len = self.interp.inputs_read_len;
        rsdag_graph::scratch::with(|all: &mut Vec<f64>| {
            all.clear();
            all.extend_from_slice(inputs);
            all.resize(inputs_read_len, f64::NAN);
            self.run_range(all, work, lo, hi, sink)
        });
    }

    fn run_range<S: TraceSink>(
        &self,
        inputs: &[f64],
        work: &mut [f64],
        lo: usize,
        hi: usize,
        sink: &mut S,
    ) {
        debug_assert!(work.len() >= self.work_len());
        if inputs.len() < self.interp.inputs_read_len {
            return self.run_missing_inputs(inputs, work, lo, hi, sink);
        }
        let (work, scratch) = work.split_at_mut(self.n_work);
        if !self.interp.has_kernel && self.regions.is_empty() && self.stages.is_empty() {
            // SAFETY: `work` holds the slots, the inputs reach `inputs_read_len`,
            // and the tape contains no kernels, regions, or stages.
            unsafe {
                self.lanes::<S, 1, AllLanes>(
                    lo..hi,
                    work.as_mut_ptr(),
                    inputs.as_ptr(),
                    scratch,
                    sink,
                    AllLanes,
                );
            }
            return;
        }
        self.run_structured(inputs, work, scratch, lo, hi, sink);
    }

    #[inline(never)]
    fn run_structured<S: TraceSink>(
        &self,
        inputs: &[f64],
        work: &mut [f64],
        scratch: &mut [f64],
        lo: usize,
        hi: usize,
        sink: &mut S,
    ) {
        let mut next = self.stages.partition_point(|st| (st.lo as usize) < lo);
        let mut next_region = self.regions.partition_point(|r| (r.lo() as usize) < lo);
        let mut i = lo;
        while i < hi {
            if let Some(r) = self
                .regions
                .get(next_region)
                .filter(|r| r.lo() as usize == i)
            {
                next_region += 1;
                if !S::RECORDS && r.hi as usize <= hi {
                    self.run_region(r, inputs, work);
                    i = r.hi as usize;
                    continue;
                }
            }
            if let Some(st) = self.stages.get(next).filter(|st| st.lo as usize == i) {
                next += 1;
                if st.hi as usize <= hi {
                    self.run_stage(st, inputs, work, scratch);
                    i = st.hi as usize;
                    continue;
                }
            }
            if !matches!(self.interp.ins[i].code, Code::Kernel) {
                let next_region_or_stage = (self.regions.get(next_region).map(|r| r.lo() as usize))
                    .into_iter()
                    .chain(self.stages.get(next).map(|st| st.lo as usize))
                    .fold(hi, usize::min);
                // SAFETY: `work` holds the slots, the inputs reach `inputs_read_len`.
                i = unsafe {
                    let (p, ins) = (work.as_mut_ptr(), inputs.as_ptr());
                    self.lanes::<S, 1, AllLanes>(
                        i..next_region_or_stage,
                        p,
                        ins,
                        scratch,
                        sink,
                        AllLanes,
                    )
                };
                continue;
            }
            self.run_kernel(i, inputs, work, scratch);
            i += 1;
        }
    }

    #[inline(never)]
    fn run_region(&self, r: &Region, inputs: &[f64], work: &mut [f64]) {
        let _s = rsprobe::scope!(TRACE, "region");
        let slots = Shared::new(work);
        let piece = |k: usize| {
            rsdag_graph::scratch::with_len(self.max_args, 0.0, |s| {
                let ops = r.piece(k);
                // SAFETY: a region's pieces hold no kernel and
                // write slots no other piece reads or writes
                // (`emit`); the inputs reach `inputs_read_len`.
                unsafe {
                    let (p, ins) = (slots.ptr(), inputs.as_ptr());
                    self.lanes::<NoTrace, 1, AllLanes>(ops, p, ins, s, &mut NoTrace, AllLanes)
                };
            })
        };
        rspool::Work::of(r.ops() as f64, &INTERPRETED_OP_RATE).run(r.starts.len(), &piece);
    }

    #[inline(never)]
    fn run_stage(&self, st: &Stage, inputs: &[f64], work: &mut [f64], scratch: &mut [f64]) {
        let _s = rsprobe::scope!(TRACE, "stage");
        let (slots, gather) = (
            Shared::new(work),
            Shared::new(&mut scratch[..self.max_args]),
        );
        let (lo, n) = (st.lo as usize, (st.hi - st.lo) as usize);
        let call = |k| self.call(lo + k);
        // SAFETY: `plan_stages` admits a call to a stage only if
        // it reads no slot another call of the stage writes and
        // writes no slot another one reads or writes.
        unsafe { calls::run_stage(n, call, slots, gather, inputs) };
    }

    #[inline(never)]
    fn run_kernel(&self, i: usize, inputs: &[f64], work: &mut [f64], scratch: &mut [f64]) {
        let d = self.dst(i) as usize;
        match self.ops[i] {
            Op::Call { .. } | Op::CallProlog { .. } => {
                let c = self.call(i);
                let (gather, lent) = scratch.split_at_mut(self.max_args);
                let (slots, gather) = (Shared::new(work), Shared::new(gather));
                // SAFETY: one call at a time, over its own regions.
                unsafe { calls::run_call(&c, slots, gather, inputs, 0..c.n_groups, lent) };
            }
            Op::Gemv { a, x, m, n, acc } => {
                self.run_product(inputs, work, scratch, d, a, x, (m, None, n), acc);
            }
            Op::Gemm { a, b, m, k, n, acc } => {
                self.run_product(inputs, work, scratch, d, a, b, (m, Some(k), n), acc);
            }
            Op::Sums { start, counts, n } => {
                let counts = self.pool(counts, n + 1);
                let terms = self.pool(start, counts[n as usize]);
                // SAFETY: the entries are fresh slots, apart from every
                // slot a term reads.
                unsafe { sums(terms, counts, d, Shared::new(work), inputs) };
            }
            _ => unreachable!("not a kernel"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn run_product(
        &self,
        inputs: &[f64],
        work: &mut [f64],
        scratch: &mut [f64],
        d: usize,
        a: Src,
        b: Src,
        (m, k, n): (u32, Option<u32>, u32),
        acc: Option<Accum>,
    ) {
        let (m, n) = (m as usize, n as usize);
        let (a_len, b_len, out_len) = match k {
            None => (m * n, n, m),
            Some(k) => (m * k as usize, n * k as usize, m * n),
        };
        let mut at = 0usize;
        let pool = &self.arg_pool;
        let ra = place_operand(inputs, work, scratch, pool, a, a_len, &mut at);
        let rb = place_operand(inputs, work, scratch, pool, b, b_len, &mut at);
        let rc = acc.map(|f| {
            let c =
                f.c.map(|c| place_operand(inputs, work, scratch, pool, c, out_len, &mut at));
            (c, f.codes)
        });
        let base = work.as_mut_ptr();
        let av: &[f64] = dense_slice(inputs, base, scratch, ra, a_len);
        let bv: &[f64] = dense_slice(inputs, base, scratch, rb, b_len);
        let reads = [
            Some((ra, a_len)),
            Some((rb, b_len)),
            rc.and_then(|(c, _)| c.map(|c| (c, out_len))),
        ];
        let out = unsafe { out_block(base, work.len(), d, out_len, &reads) };
        match (k, rc) {
            (None, None) => rsdag_graph::semantics::gemv(av, bv, m, n, out),
            (None, Some((rc, codes))) => {
                let cv = rc.map(|rc| dense_slice(inputs, base, scratch, rc, out_len));
                let codes = &self.arg_pool[codes as usize..codes as usize + out_len];
                rsdag_graph::semantics::gemv_fold(av, bv, m, n, cv, codes, out);
            }
            (Some(k), None) => rsdag_graph::semantics::gemm(av, bv, m, k as usize, n, out),
            (Some(k), Some((rc, codes))) => {
                let cv = rc.map(|rc| dense_slice(inputs, base, scratch, rc, out_len));
                let codes = &self.arg_pool[codes as usize..codes as usize + out_len];
                rsdag_graph::semantics::gemm_fold(av, bv, m, k as usize, n, cv, codes, out);
            }
        }
    }

    // https://github.com/milanofthe/rsdag/issues/241
    // SAFETY: the caller ensures that `slots` holds `n_slots() * B` values and
    // `inputs` `inputs_read_len * B`, that nothing else accesses the slots the
    // ops write while this runs, and that nothing writes those they read.
    unsafe fn lanes<S: TraceSink, const B: usize, L: LiveLanes>(
        &self,
        ops: std::ops::Range<usize>,
        slots: *mut f64,
        inputs: *const f64,
        scratch: &mut [f64],
        sink: &mut S,
        live: L,
    ) -> usize {
        #[cfg(target_arch = "x86_64")]
        if rsdag_graph::semantics::fused() {
            #[target_feature(enable = "fma")]
            unsafe fn run_fma<S: TraceSink, const B: usize, L: LiveLanes>(
                tape: &Tape,
                ops: std::ops::Range<usize>,
                slots: *mut f64,
                inputs: *const f64,
                scratch: &mut [f64],
                sink: &mut S,
                live: L,
            ) -> usize {
                // SAFETY: caller upholds `lanes` contract and CPU has FMA.
                unsafe { tape.lanes_impl::<S, B, L, true>(ops, slots, inputs, scratch, sink, live) }
            }
            // SAFETY: caller upholds `lanes` contract and `semantics::fused()` verified FMA.
            return unsafe { run_fma::<S, B, L>(self, ops, slots, inputs, scratch, sink, live) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: caller upholds `lanes` contract and AArch64 has hardware FMA.
            unsafe { self.lanes_impl::<S, B, L, true>(ops, slots, inputs, scratch, sink, live) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        // SAFETY: caller upholds `lanes` contract.
        unsafe {
            self.lanes_impl::<S, B, L, false>(ops, slots, inputs, scratch, sink, live)
        }
    }

    #[inline(always)]
    unsafe fn lanes_impl<S: TraceSink, const B: usize, L: LiveLanes, const FMA: bool>(
        &self,
        ops: std::ops::Range<usize>,
        slots: *mut f64,
        inputs: *const f64,
        scratch: &mut [f64],
        sink: &mut S,
        live: L,
    ) -> usize {
        use rsdag_graph::semantics::{exp_guarded, ln_guarded};
        use std::array::from_fn;
        assert!(scratch.len() >= self.max_args, "scratch buffer too short");
        // SAFETY: `Interp::new` checked every operand against the slots and
        // `inputs_read_len`.
        let get = |k: u32| unsafe { *lane_ptr::<B>(slots, inputs, k) };
        let list = |start: u32, len: u32| unsafe {
            self.arg_pool
                .get_unchecked(start as usize..(start + len) as usize)
        };
        let flag = |cond: bool| if cond { 1.0 } else { 0.0 };
        let scratch_ptr = scratch.as_mut_ptr();
        let (start, end) = (ops.start, ops.end);
        for x in &self.interp.ins[start..end] {
            let v: [f64; B] = match x.code {
                Code::Kernel => {
                    return unsafe { (x as *const Ins).offset_from(self.interp.ins.as_ptr()) }
                        as usize;
                }
                Code::Const => {
                    let bits = u64::from(x.a) | (u64::from(x.b) << u32::BITS);
                    [f64::from_bits(bits); B]
                }
                Code::Add => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| a[l] + b[l])
                }
                Code::Mul => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| a[l] * b[l])
                }
                Code::MulAdd => {
                    let (a, b, c) = (get(x.a), get(x.b), get(x.c));
                    let mut out = [0.0; B];
                    let mut l = 0;
                    while l < B {
                        out[l] = if FMA {
                            a[l].mul_add(b[l], c[l])
                        } else {
                            a[l] * b[l] + c[l]
                        };
                        l += 1;
                    }
                    out
                }
                Code::Sub => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| a[l] - b[l])
                }
                Code::Div => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| a[l] / b[l])
                }
                Code::Neg => get(x.a).map(|a| -a),
                Code::Square => {
                    let a = get(x.a);
                    from_fn(|l| a[l] * a[l])
                }
                Code::Recip => get(x.a).map(|a| 1.0 / a),
                Code::Powi => eval_powi_lanes(get(x.a), x.b as i32),
                // https://github.com/milanofthe/rsdag/issues/241
                Code::Exp => {
                    if B == 1 {
                        get(x.a).map(eval_exp_scalar)
                    } else {
                        get(x.a).map(exp_guarded)
                    }
                }
                Code::Ln => {
                    if B == 1 {
                        get(x.a).map(eval_ln_scalar)
                    } else {
                        get(x.a).map(ln_guarded)
                    }
                }
                Code::Sqrt => get(x.a).map(|a| if a <= 0.0 { 0.0 } else { a.sqrt() }),
                Code::Abs => get(x.a).map(f64::abs),
                Code::Sin => {
                    let a = get(x.a);
                    live_lanes::<B, L>(live, |l| a[l].sin())
                }
                Code::Cos => {
                    let a = get(x.a);
                    live_lanes::<B, L>(live, |l| a[l].cos())
                }
                Code::Tanh => {
                    let a = get(x.a);
                    live_lanes::<B, L>(live, |l| a[l].tanh())
                }
                Code::Floor => get(x.a).map(f64::floor),
                Code::Ceil => get(x.a).map(f64::ceil),
                Code::Trunc => get(x.a).map(f64::trunc),
                Code::Sign => get(x.a).map(|a| {
                    if a > 0.0 {
                        1.0
                    } else if a < 0.0 {
                        -1.0
                    } else {
                        a
                    }
                }),
                Code::UnaryCold => {
                    let a = get(x.a);
                    let code = x.sub;
                    live_lanes::<B, L>(live, |l| eval_unary_cold(code, a[l]))
                }
                Code::Binary => {
                    let (a, b) = (get(x.a), get(x.b));
                    let code = x.sub;
                    live_lanes::<B, L>(live, |l| eval_binary_cold(code, a[l], b[l]))
                }
                Code::CmpGt => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| flag(a[l] > b[l]))
                }
                Code::CmpGe => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| flag(a[l] >= b[l]))
                }
                Code::CmpLt => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| flag(a[l] < b[l]))
                }
                Code::CmpLe => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| flag(a[l] <= b[l]))
                }
                Code::CmpEq => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| flag(a[l] == b[l]))
                }
                Code::CmpNe => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| flag(a[l] != b[l]))
                }
                Code::Select => {
                    let (c, t, e) = (get(x.a), get(x.b), get(x.c));
                    from_fn(|l| {
                        let taken = c[l] != 0.0;
                        sink.select(taken);
                        if taken {
                            t[l]
                        } else {
                            e[l]
                        }
                    })
                }
                Code::Min2 => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| a[l].min(b[l]))
                }
                Code::Max2 => {
                    let (a, b) = (get(x.a), get(x.b));
                    from_fn(|l| a[l].max(b[l]))
                }
                Code::Sum3 => {
                    let (a, b, c) = (get(x.a), get(x.b), get(x.c));
                    from_fn(|l| ((0.0 + a[l]) + b[l]) + c[l])
                }
                Code::Prod3 => {
                    let (a, b, c) = (get(x.a), get(x.b), get(x.c));
                    from_fn(|l| ((1.0 * a[l]) * b[l]) * c[l])
                }
                Code::ReduceSum => unsafe {
                    eval_reduce_lanes::<B, L>(
                        ReduceOp::Sum,
                        list(x.a, x.b),
                        slots,
                        inputs,
                        scratch_ptr,
                        live,
                    )
                },
                Code::ReduceProduct => unsafe {
                    eval_reduce_lanes::<B, L>(
                        ReduceOp::Product,
                        list(x.a, x.b),
                        slots,
                        inputs,
                        scratch_ptr,
                        live,
                    )
                },
                Code::ReduceMin => unsafe {
                    eval_reduce_lanes::<B, L>(
                        ReduceOp::Min,
                        list(x.a, x.b),
                        slots,
                        inputs,
                        scratch_ptr,
                        live,
                    )
                },
                Code::ReduceMax => unsafe {
                    eval_reduce_lanes::<B, L>(
                        ReduceOp::Max,
                        list(x.a, x.b),
                        slots,
                        inputs,
                        scratch_ptr,
                        live,
                    )
                },
                Code::Dot => unsafe {
                    eval_dot_lanes::<B, L>(
                        list(x.a, 2 * x.b),
                        x.b as usize,
                        slots,
                        inputs,
                        scratch_ptr,
                        live,
                    )
                },
            };
            unsafe { *slots.add(x.d as usize * B).cast::<[f64; B]>() = v };
        }
        end
    }

    /// The whole tape for the instances `at`, their arguments in `args`,
    /// their first `n_out` outputs into `out`: each instance's as
    /// [`eval_into`](Program::eval_into) computes them, bit for bit, in blocks
    /// of instances side by side.
    pub fn eval_batch(&self, args: &[f64], out: &mut [f64], n_out: usize, at: &Instances) {
        if self.widest_block() <= 1 && n_out == self.out_len() {
            let na = at.n_args;
            rsdag_graph::scratch::with_len(self.work_len(), 0.0, |work| {
                for g in at.iter() {
                    self.eval_into(
                        &args[g * na..(g + 1) * na],
                        work,
                        &mut out[g * n_out..(g + 1) * n_out],
                    );
                }
            });
            return;
        }
        self.outputs_batch::<false>(0..self.ops.len(), args, None, out, n_out, at);
    }

    /// The prolog for the instances `at`, their pure arguments in `pure`
    /// (`at.n_args` each, the inputs `flags` marks in order, the others
    /// `NaN`), each instance's state into its row of `states`: what
    /// [`eval_prolog_into`](Program::eval_prolog_into) leaves in
    /// `work[..state_len]`, bit for bit.
    pub fn prolog_batch(&self, flags: &[bool], pure: &[f64], states: &mut [f64], at: &Instances) {
        let (na, sl, st) = (at.n_args, self.state_len, at.stride);
        let fill = |k: usize, lane: &mut Lane| {
            let mut p = &pure[at.at(k) * na..(at.at(k) + 1) * na];
            for i in 0..lane.inputs.len() / lane.b {
                let v = match (flags.get(i), p.split_first()) {
                    (Some(true), Some((&v, rest))) => {
                        p = rest;
                        v
                    }
                    _ => f64::NAN,
                };
                lane.set_input(i, v);
            }
        };
        self.instances::<false>(at.len(), 0..self.prolog_ops, fill, |k, lane| {
            let r = at.row(at.at(k));
            for j in 0..sl {
                states[r * st + j] = lane.slot(j);
            }
        });
    }

    /// The main phase for the instances `at` over their states, their rows
    /// of `states` as a prolog left them, their arguments in `args`, their
    /// first `n_out` outputs into `out`: each instance's as
    /// [`eval_main_into`](Program::eval_main_into) computes them, bit for
    /// bit.
    pub fn main_batch(
        &self,
        args: &[f64],
        states: &[f64],
        out: &mut [f64],
        n_out: usize,
        at: &Instances,
    ) {
        let ops = self.prolog_ops..self.ops.len();
        self.outputs_batch::<false>(ops, args, Some(states), out, n_out, at);
    }

    fn outputs_batch<const BOUND: bool>(
        &self,
        ops: std::ops::Range<usize>,
        args: &[f64],
        states: Option<&[f64]>,
        out: &mut [f64],
        n_out: usize,
        at: &Instances,
    ) {
        let (na, sl, st) = (at.n_args, self.state_len, at.stride);
        let fill_only_main_reads = states.is_some() && !self.interp.has_kernel;
        let fill = |k: usize, lane: &mut Lane| {
            let g = at.at(k);
            if let Some(states) = states {
                let r = at.row(g);
                for j in 0..sl {
                    lane.set_slot(j, states[r * st + j]);
                }
            }
            let a = &args[g * na..(g + 1) * na];
            let arg = |i: usize| a.get(i).copied().unwrap_or(f64::NAN);
            match fill_only_main_reads {
                true => (self.interp.main_reads.iter())
                    .for_each(|&i| lane.set_input(i as usize, arg(i as usize))),
                false => (0..lane.inputs.len() / lane.b).for_each(|i| lane.set_input(i, arg(i))),
            }
        };
        self.instances::<BOUND>(at.len(), ops, fill, |k, lane| {
            let g = at.at(k);
            for (j, &o) in self.outputs[..n_out].iter().enumerate() {
                out[g * n_out + j] = lane.get(o);
            }
        });
    }

    /// The instances a batch runs side by side in one pass of its widest
    /// block: one where the tape has a call or a dense kernel (a `Gemv`,
    /// `Gemm` or `Sums`), whose instances
    /// [`eval_many_into`](Program::eval_many_into) then runs one after the
    /// other.
    pub fn batch_lanes(&self) -> usize {
        match self.interp.has_kernel {
            true => 1,
            false => crate::constants::LANES_WIDE,
        }
    }

    // https://github.com/milanofthe/rsdag/issues/241
    fn instances<const BOUND: bool>(
        &self,
        n: usize,
        ops: std::ops::Range<usize>,
        fill: impl Fn(usize, &mut Lane),
        mut drain: impl FnMut(usize, &Lane),
    ) {
        use crate::constants::{LANES_MID, LANES_NARROW, LANES_PAIR, LANES_WIDE};
        if n == 0 {
            return;
        }
        let widest = if self.interp.has_kernel {
            1
        } else if n > LANES_MID {
            LANES_WIDE
        } else if n > LANES_NARROW {
            LANES_MID
        } else if n > LANES_PAIR {
            LANES_NARROW
        } else if n > 1 {
            LANES_PAIR
        } else {
            1
        };
        let single_len = self.work_len() + self.n_inputs.max(self.interp.inputs_read_len);
        let buf_len = match widest {
            1 => single_len,
            b => ((self.n_work + self.interp.inputs_read_len) * b + self.max_args).max(single_len),
        };
        rsdag_graph::scratch::with_len(buf_len, 0.0, |buf| {
            let mut k = 0;
            while k < n {
                let (r, f, d) = (ops.clone(), &fill, &mut drain);
                k += match n - k {
                    _ if self.interp.has_kernel => self.block::<1, BOUND>(buf, k, 1, r, f, d),
                    left if left > LANES_MID => {
                        self.block::<LANES_WIDE, BOUND>(buf, k, left.min(LANES_WIDE), r, f, d)
                    }
                    left if left > LANES_NARROW => {
                        self.block::<LANES_MID, BOUND>(buf, k, left, r, f, d)
                    }
                    left if left > LANES_PAIR => {
                        self.block::<LANES_NARROW, BOUND>(buf, k, left, r, f, d)
                    }
                    left if left > 1 => self.block::<LANES_PAIR, BOUND>(buf, k, left, r, f, d),
                    _ => self.block::<1, BOUND>(buf, k, 1, r, f, d),
                };
            }
        });
    }

    #[inline(never)]
    fn spread_last_lane<const B: usize>(live: usize, inputs: &mut [f64]) {
        for row in inputs.as_chunks_mut::<B>().0 {
            let last = row[live - 1];
            *row = std::array::from_fn(|l| if l < live { row[l] } else { last });
        }
    }

    fn block<const B: usize, const BOUND: bool>(
        &self,
        buf: &mut [f64],
        k0: usize,
        live: usize,
        ops: std::ops::Range<usize>,
        fill: &impl Fn(usize, &mut Lane),
        drain: &mut impl FnMut(usize, &Lane),
    ) -> usize {
        // https://github.com/milanofthe/rsdag/issues/241
        let (n_slots, n_inputs) = match B {
            1 => (
                self.work_len(),
                self.n_inputs.max(self.interp.inputs_read_len),
            ),
            _ => (
                self.n_work * B + self.max_args,
                self.interp.inputs_read_len * B,
            ),
        };
        let (slots, inputs) = buf[..n_slots + n_inputs].split_at_mut(n_slots);
        let bounded = BOUND && live < B;
        for l in 0..if bounded { live } else { B } {
            let mut lane = Lane {
                slots,
                inputs,
                l,
                b: B,
            };
            let instance_or_last_for_spare_lane = l.min(live - 1);
            fill(k0 + instance_or_last_for_spare_lane, &mut lane);
        }
        if bounded {
            Self::spread_last_lane::<B>(live, inputs);
        }
        if B == 1 {
            self.run_range(inputs, slots, ops.start, ops.end, &mut NoTrace);
        } else {
            let (slots, scratch) = slots.split_at_mut(self.n_work * B);
            // SAFETY: the buffers hold `B` lanes of the slots and of
            // the inputs up to `inputs_read_len`; the tape has no kernel.
            unsafe {
                let (p, i) = (slots.as_mut_ptr(), inputs.as_ptr());
                match bounded {
                    false => self.lanes::<NoTrace, B, AllLanes>(
                        ops,
                        p,
                        i,
                        scratch,
                        &mut NoTrace,
                        AllLanes,
                    ),
                    true => self.lanes::<NoTrace, B, FirstLanes>(
                        ops,
                        p,
                        i,
                        scratch,
                        &mut NoTrace,
                        FirstLanes(live),
                    ),
                }
            };
        }
        for l in 0..live {
            drain(
                k0 + l,
                &Lane {
                    slots,
                    inputs,
                    l,
                    b: B,
                },
            );
        }
        live
    }

    /// Op `i`, a call, as [`calls::run_call`] runs it.
    pub fn call(&self, i: usize) -> calls::Call<'_> {
        let op = &self.ops[i];
        let (bundle, start, n_groups, n_args, n_in, places, n_out, state, phase) = match *op {
            Op::Call {
                bundle,
                start,
                n_groups,
                n_args,
                n_in,
                reads,
                n_out,
                state,
            } => {
                let places = (reads != ALL_ARGS).then(|| self.pool(reads, n_in));
                let phase = match state {
                    NO_STATE => calls::Phase::Whole,
                    _ => calls::Phase::Main,
                };
                (
                    bundle, start, n_groups, n_args, n_in, places, n_out, state, phase,
                )
            }
            Op::CallProlog {
                bundle,
                start,
                n_groups,
                n_pure,
            } => {
                let sl = self.bundles[bundle as usize].state_len() as u32;
                (
                    bundle,
                    start,
                    n_groups,
                    n_pure,
                    n_pure,
                    None,
                    sl,
                    0,
                    calls::Phase::Prolog,
                )
            }
            _ => panic!("op {i} is not a call"),
        };
        let b = &self.bundles[bundle as usize];
        let contiguous = self
            .call_contiguous
            .binary_search_by_key(&(i as u32), |&(op, _)| op)
            .ok()
            .map(|k| self.call_contiguous[k].1);
        calls::Call {
            bundle: b,
            phase,
            n_groups: n_groups as usize,
            n_args: n_args as usize,
            n_out: n_out as usize,
            operands: self.operands(start, n_groups, n_in),
            contiguous,
            places,
            out: self.dst(i) as usize,
            state: state as usize,
            ops: n_groups as u64 * call_ops(b, op),
        }
    }

    /// Output operands, one per root: a slot, or an input when tagged.
    pub fn outputs(&self) -> &[u32] {
        &self.outputs
    }

    /// The instruction stream, for a backend that lowers it (the native
    /// code, a printer, a code generator): op `i` writes from slot
    /// [`dst`](Self::dst)`(i)`, its lists are windows of [`pool`](Self::pool)
    /// and its bundle an index into [`bundles`](Self::bundles). A slot is
    /// never reused while a value it holds is still needed, so the current
    /// occupant of a slot is the value an operand means. The first
    /// [`prolog_len`](Self::prolog_len) ops are the prolog.
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// The destination slot of op `i` (the first of a kernel's block).
    pub fn dst(&self, i: usize) -> u32 {
        self.interp.ins[i].d
    }

    /// The inputs the ops `ops` read, ascending. Marked by index, so linear
    /// in the operands: a program's calls list an input per instance and
    /// argument.
    pub fn reads(&self, ops: std::ops::Range<usize>) -> Vec<u32> {
        let mut read = vec![false; self.n_inputs];
        for i in ops {
            self.for_each_operand(i, |k| {
                if let Some(j) = input_index(k) {
                    let j = j as usize;
                    if j >= read.len() {
                        read.resize(j + 1, false);
                    }
                    read[j] = true;
                }
            });
        }
        (0..read.len() as u32)
            .filter(|&j| read[j as usize])
            .collect()
    }

    /// The inputs the main phase reads, ascending: what a call of this
    /// tape as a body needs per evaluation once its prolog ran.
    pub fn main_reads(&self) -> Vec<u32> {
        let mut r = self.reads(self.prolog_ops..self.ops.len());
        r.extend(self.outputs.iter().filter_map(|&o| input_index(o)));
        r.sort_unstable();
        r.dedup();
        r
    }

    /// The widest gather any op needs: the gather area of the work buffer,
    /// after the slots.
    pub fn gather_len(&self) -> usize {
        self.max_args
    }

    /// The scratch lent to a called bundle, after the
    /// gather area.
    pub fn lent(&self) -> usize {
        self.lent
    }

    /// The operand list `start .. start + len` of the pool.
    pub fn pool(&self, start: u32, len: u32) -> &[u32] {
        &self.arg_pool[start as usize..(start + len) as usize]
    }

    /// The operands of a call of `n_groups` instances of `n_in` operands
    /// that the pool holds from `start` (see [`operands`]).
    pub fn operands(&self, start: u32, n_groups: u32, n_in: u32) -> calls::Operands<'_> {
        operands(&self.arg_pool, start, n_groups, n_in)
    }

    /// The bundles the calls call, by index.
    pub fn bundles(&self) -> &[Bundle] {
        &self.bundles
    }

    /// The bodies' [`forms_epoch`](TapeBody::forms_epoch) together:
    /// when it moved since a prolog, running the prolog again may give a
    /// faster state (a function body's variant landed in the background).
    pub fn forms_epoch(&self) -> u64 {
        (self.bundles.iter().filter_map(Bundle::body))
            .fold(0, |e, b| e.wrapping_add(b.forms_epoch()))
    }

    /// Run the tapes the bodies carry of their own as `backend` says (see
    /// [`TapeBody::with_backend`]). A program calls leaf bodies only
    /// (a composite function is compiled into it as a template), so this
    /// reaches every body it runs.
    pub fn with_backend(&mut self, backend: &BodyBackend) {
        for b in &mut self.bundles {
            if let Some(nb) = b.body().and_then(|body| body.with_backend(backend)) {
                *b = Bundle::Body(nb);
            }
        }
    }

    /// A kernel's dense operand of `len` values.
    pub fn operand(&self, src: Src, len: u32) -> Operand<'_> {
        match src {
            Src::Inputs(k) => Operand::Inputs(k),
            Src::Pool(start) => Operand::Slots(self.pool(start, len)),
            Src::Slots(s) => Operand::Run(s),
        }
    }

    /// Every operand op `i` reads, in read order: slots, or inputs tagged
    /// with [`INPUT`] (a kernel's run of inputs one by one), and last the
    /// state block of a call that keeps one, by its first slot.
    pub fn for_each_operand(&self, i: usize, mut f: impl FnMut(u32)) {
        let f = &mut f as &mut dyn FnMut(u32);
        let dense = |src: Src, len: u32, f: &mut dyn FnMut(u32)| match src {
            Src::Inputs(k) => (k..k + len).for_each(|j| f(j | INPUT)),
            Src::Pool(start) => self.pool(start, len).iter().for_each(|&k| f(k)),
            Src::Slots(s) => (s..s + len).for_each(f),
        };
        let acc = |acc: Option<Accum>, len: u32, f: &mut dyn FnMut(u32)| {
            if let Some(Accum { c: Some(c), .. }) = acc {
                dense(c, len, f);
            }
        };
        match self.ops[i] {
            Op::Const(_) => {}
            Op::Neg(a) | Op::Powi(a, _) | Op::Unary(_, a) => f(a),
            Op::Add(a, b)
            | Op::Mul(a, b)
            | Op::Sub(a, b)
            | Op::Div(a, b)
            | Op::Cmp(_, a, b)
            | Op::Binary(_, a, b) => {
                f(a);
                f(b);
            }
            Op::MulAdd(a, b, c) | Op::Select(a, b, c) => {
                f(a);
                f(b);
                f(c);
            }
            Op::Reduce(_, start, len) => dense(Src::Pool(start), len, f),
            Op::Dot(start, len) => dense(Src::Pool(start), 2 * len, f),
            Op::Call {
                start,
                n_groups,
                n_in,
                state,
                ..
            } => {
                let o = self.operands(start, n_groups, n_in);
                o.shared.iter().chain(o.rows).for_each(|&k| f(k));
                if state != NO_STATE {
                    f(state);
                }
            }
            Op::CallProlog {
                start,
                n_groups,
                n_pure,
                ..
            } => {
                let o = self.operands(start, n_groups, n_pure);
                o.shared.iter().chain(o.rows).for_each(|&k| f(k));
            }
            Op::Gemv { a, x, m, n, acc: c } => {
                dense(a, m * n, f);
                dense(x, n, f);
                acc(c, m, f);
            }
            Op::Gemm {
                a,
                b,
                m,
                k,
                n,
                acc: c,
            } => {
                dense(a, m * k, f);
                dense(b, n * k, f);
                acc(c, m * n, f);
            }
            Op::Sums { start, counts, n } => {
                dense(Src::Pool(start), self.arg_pool[(counts + n) as usize], f)
            }
        }
    }

    /// How many slots op `i` writes from its destination.
    pub fn width(&self, i: usize) -> u32 {
        match self.ops[i] {
            Op::Call {
                n_groups, n_out, ..
            } => n_groups * n_out,
            Op::CallProlog {
                bundle, n_groups, ..
            } => calls::state_block(n_groups, self.bundles[bundle as usize].state_len() as u32),
            Op::Gemv { m, .. } => m,
            Op::Gemm { m, n, .. } => m * n,
            Op::Sums { n, .. } => n,
            _ => 1,
        }
    }

    /// Number of instructions (diagnostics; compare against a
    /// [`SpecializedTape::n_ops`] for the shrink factor).
    pub fn n_ops(&self) -> usize {
        self.ops.len()
    }

    /// Effective scalar op count of the entire tape, expanding calls into
    /// their bodies and dense kernels into their scalar work.
    pub fn effective_ops(&self) -> usize {
        self.effective_prolog_ops
            .saturating_add(self.effective_main_ops)
    }

    /// Effective scalar op count of the parameter-pure prolog.
    pub fn effective_prolog_ops(&self) -> usize {
        self.effective_prolog_ops
    }

    /// Effective scalar op count of the main phase.
    pub fn effective_main_ops(&self) -> usize {
        self.effective_main_ops
    }

    /// Effective scalar op count of `ops[range]`.
    pub fn effective_ops_in(&self, range: std::ops::Range<usize>) -> usize {
        if range == (0..self.ops.len()) {
            return self.effective_ops();
        }
        if range == (0..self.prolog_ops) {
            return self.effective_prolog_ops;
        }
        if range == (self.prolog_ops..self.ops.len()) {
            return self.effective_main_ops;
        }
        effective_ops_slice(&self.ops[range], &self.arg_pool, &self.bundles)
    }

    /// Whether a single evaluation can use a lent pool for calls, kernels,
    /// independent regions or gathering the outputs. A batch can always
    /// distribute independent inputs over the pool.
    pub fn may_use_pool(&self) -> bool {
        self.interp.has_kernel || !self.regions.is_empty() || self.n_outputs() > OUTPUT_BLOCK
    }

    /// Its stages of independent calls, in op order (see [`Stage`]).
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// Its regions of independent pieces, in op order (see [`Region`]).
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }
}

use crate::constants::OUTPUT_BLOCK;

static INTERPRETED_OP_RATE: rspool::Rate =
    rspool::Rate::new(crate::constants::INTERPRETED_NS_PER_OP);
static OUTPUT_GATHER_RATE: rspool::Rate = rspool::Rate::new(crate::constants::OUTPUT_NS_PER_VALUE);

/// The program's outputs, the operands `outputs` (slots of `work`, or
/// tagged inputs), into `out`: in blocks on the installed pool
/// ([`rspool`]) when there are enough of them (a circuit's
/// Jacobian entries, gathered from all over the slots), one after the other
/// otherwise. Native code uses this for outputs that remain in memory.
#[inline]
pub fn write_outputs(outputs: &[u32], inputs: &[f64], work: &[f64], out: &mut [f64]) {
    let n = outputs.len().min(out.len());
    if n <= OUTPUT_BLOCK {
        for (o, &k) in out[..n].iter_mut().zip(&outputs[..n]) {
            *o = read(inputs, work, k);
        }
        return;
    }
    write_outputs_parallel(&outputs[..n], inputs, work, &mut out[..n]);
}

#[inline(never)]
fn write_outputs_parallel(outputs: &[u32], inputs: &[f64], work: &[f64], out: &mut [f64]) {
    let n = outputs.len();
    let pieces = n.div_ceil(OUTPUT_BLOCK);
    let dst = Shared::new(out);
    let piece = |p: usize| {
        let (lo, hi) = (p * OUTPUT_BLOCK, ((p + 1) * OUTPUT_BLOCK).min(n));
        // SAFETY: the pieces write disjoint outputs.
        let slice = unsafe { dst.slice_mut(lo, hi - lo) };
        for (o, &k) in slice.iter_mut().zip(&outputs[lo..hi]) {
            *o = read(inputs, work, k);
        }
    };
    rspool::Work::of(n as f64, &OUTPUT_GATHER_RATE).run(pieces, &piece);
}

/// The sums of an [`Op::Sums`] into the slots from `dst` on: entry `j` adds
/// the operands `terms[counts[j] .. counts[j+1]]` from the left, one after
/// the other, and is zero where it has none. In blocks of entries on the
/// installed pool ([`rspool`]) when there are enough of them; an
/// entry is the same sum either way. Every backend computes the entries so.
///
/// # Safety
/// `slots` holds the program's slots, and nothing else writes the entries
/// or what the terms read while this runs.
pub unsafe fn sums(terms: &[u32], counts: &[u32], dst: usize, slots: Shared, inputs: &[f64]) {
    let n = counts.len().saturating_sub(1);
    assert!(dst + n <= slots.len(), "sums destination past the slots");
    let value = |k: u32| match input_index(k) {
        Some(i) => inputs.get(i as usize).copied().unwrap_or(f64::NAN),
        None => unsafe { slots.get(k as usize) },
    };
    let block = |entries: std::ops::Range<usize>| {
        for j in entries {
            let mut ks = terms[counts[j] as usize..counts[j + 1] as usize].iter();
            let first = ks.next().map_or(0.0, |&k| value(k));
            let sum = ks.fold(first, |sum, &k| sum + value(k));
            unsafe { slots.set(dst + j, sum) };
        }
    };
    let pieces = n.div_ceil(OUTPUT_BLOCK);
    if pieces <= 1 {
        return block(0..n);
    }
    let piece = |p: usize| block(p * OUTPUT_BLOCK..((p + 1) * OUTPUT_BLOCK).min(n));
    rspool::Work::of(terms.len() as f64, &OUTPUT_GATHER_RATE).run(pieces, &piece);
}

/// The value of an operand: a slot, or an input when tagged (a missing
/// input is `NaN`).
#[inline]
pub fn read(inputs: &[f64], work: &[f64], k: u32) -> f64 {
    match input_index(k) {
        Some(i) => inputs.get(i as usize).copied().unwrap_or(f64::NAN),
        None => work[k as usize],
    }
}

#[derive(Clone, Copy)]
enum Dense {
    Inputs(usize),
    Scratch(usize),
    Work(usize),
}

fn dense_slice<'a>(
    inputs: &'a [f64],
    work: *mut f64,
    scratch: &'a [f64],
    d: Dense,
    len: usize,
) -> &'a [f64] {
    match d {
        Dense::Inputs(k) => &inputs[k..k + len],
        Dense::Scratch(s) => &scratch[s..s + len],
        // SAFETY: `s .. s + len` lies within the work array (the tape's
        // slots) and no kernel writes it while it is read. `work` is the base
        // pointer that `out_block` derives the kernel's output block from too:
        // a run read in place is disjoint from that block (the allocator gives
        // a kernel a fresh block, and `out_block` asserts it), and both come
        // from one pointer, so neither borrow invalidates the other.
        Dense::Work(s) => unsafe { std::slice::from_raw_parts(work.add(s), len) },
    }
}

// SAFETY: the caller ensures that `work` points to `work_len` initialized
// values that nothing else borrows for the returned lifetime except the
// in-place reads `reads`, which this asserts to lie outside the block.
unsafe fn out_block<'a>(
    work: *mut f64,
    work_len: usize,
    d: usize,
    len: usize,
    reads: &[Option<(Dense, usize)>],
) -> &'a mut [f64] {
    assert!(
        d + len <= work_len,
        "kernel output block past the work array"
    );
    for &(r, rlen) in reads.iter().flatten() {
        if let Dense::Work(s) = r {
            assert!(
                s + rlen <= d || d + len <= s,
                "kernel reads its own output block"
            );
        }
    }
    std::slice::from_raw_parts_mut(work.add(d), len)
}

fn place_operand(
    inputs: &[f64],
    work: &[f64],
    scratch: &mut [f64],
    pool: &[u32],
    src: Src,
    len: usize,
    at: &mut usize,
) -> Dense {
    match src {
        Src::Inputs(k) if inputs.len() >= k as usize + len => Dense::Inputs(k as usize),
        Src::Inputs(k) => {
            for j in 0..len {
                scratch[*at + j] = inputs.get(k as usize + j).copied().unwrap_or(f64::NAN);
            }
            *at += len;
            Dense::Scratch(*at - len)
        }
        Src::Slots(s) => Dense::Work(s as usize),
        Src::Pool(start) => {
            let run = &pool[start as usize..start as usize + len];
            for j in 0..len {
                scratch[*at + j] = read(inputs, work, run[j]);
            }
            *at += len;
            Dense::Scratch(*at - len)
        }
    }
}

fn state_text(state: u32) -> String {
    if state == NO_STATE {
        String::new()
    } else {
        format!(", state @{state}")
    }
}

fn acc_text(pool: &[u32], acc: Option<Accum>, len: u32) -> String {
    match acc {
        None => String::new(),
        Some(Accum { c, codes }) => {
            let codes = &pool[codes as usize..(codes + len) as usize];
            let text: Vec<String> = codes
                .iter()
                .map(|&code| {
                    let f = Fold(code);
                    let op = match code & Fold::KIND {
                        0 => "=",
                        1 => "-",
                        2 => "+",
                        _ => "neg",
                    };
                    if f.is_self() {
                        format!("{op}#{}", f.self_index())
                    } else {
                        op.to_string()
                    }
                })
                .collect();
            format!(
                " acc {} [{}]",
                match c {
                    Some(Src::Inputs(k)) => format!("i{k}..i{}", k + len),
                    Some(Src::Pool(start)) => format!("pool{start}[{len}]"),
                    Some(Src::Slots(s)) => format!("s{s}..s{}", s + len),
                    None => "-".to_string(),
                },
                text.join(",")
            )
        }
    }
}
