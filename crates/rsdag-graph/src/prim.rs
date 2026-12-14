//! The primitives that the ops of the native back end are written over,
//! and the ops that are more than one primitive, each written once.
//!
//! An op is a function over [`Prims`]. Evaluated with [`Eval`] it is the
//! reference arithmetic; recorded with [`Record`] it is a [`Seq`] of
//! [`Step`]s, which an emitter replays in the instructions of its target
//! and width. Every value is 64 bits wide and read either as an `f64` (`F`)
//! or as an integer (`I`).

use crate::constants::{
    EXP_AT_LIMIT, EXP_INV_LN2_N, EXP_LIMIT, EXP_LN2_HI_N, EXP_LN2_LO_N, EXP_POLY, EXP_TABLE,
    EXP_TABLE_BITS, EXP_UNDERFLOW, F64_FRAC_BITS, LN_AT_FLOOR, LN_FLOOR, LN_LN2_HI, LN_LN2_LO,
    LN_OFF, LN_POLY, LN_TABLE, LN_TABLE_BITS, MAGIC,
};
use crate::node::CmpOp;
use crate::semantics::{cmp_bool, MulAdd, EXP_SHIFT, EXP_UNBIAS, LN_EXP_MASK, LN_SHIFT};
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IOp {
    Add,
    Sub,
    And,
    Xor,
}

/// A table of rows of 64-bit values that an op reads by an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    Exp,
    Ln,
}

impl Table {
    pub const fn cols(self) -> usize {
        match self {
            Table::Exp => 2,
            Table::Ln => 4,
        }
    }
    pub fn addr(self) -> *const u8 {
        match self {
            Table::Exp => EXP_TABLE.as_ptr().cast(),
            Table::Ln => LN_TABLE.as_ptr().cast(),
        }
    }
    #[inline(always)]
    pub fn bits(self, row: usize, col: usize) -> u64 {
        match self {
            Table::Exp => EXP_TABLE[2 * row + col],
            Table::Ln => LN_TABLE[row][col].to_bits(),
        }
    }
}

/// The primitive operations. `fma` is the machine's multiply-add, rounded
/// once or twice as [`MulAdd`] says; every other operation is exact or one
/// IEEE rounding.
pub trait Prims {
    type F: Copy;
    type I: Copy;
    fn k(&self, v: f64) -> Self::F;
    fn ki(&self, bits: u64) -> Self::I;
    fn f(&self, op: FOp, a: Self::F, b: Self::F) -> Self::F;
    fn fma(&self, a: Self::F, b: Self::F, c: Self::F) -> Self::F;
    fn i(&self, op: IOp, a: Self::I, b: Self::I) -> Self::I;
    fn shl(&self, a: Self::I, n: u32) -> Self::I;
    /// `(a >> lsb) & (2^width - 1)`.
    fn field(&self, a: Self::I, lsb: u32, width: u32) -> Self::I;
    /// `((a as i64) >> n) as f64`, exact for `n >= 12`.
    fn sar_f64(&self, a: Self::I, n: u32) -> Self::F;
    fn bits(&self, a: Self::F) -> Self::I;
    fn float(&self, a: Self::I) -> Self::F;
    /// The row `row` of `t`, its `C` values as `f64`.
    fn rows<const C: usize>(&self, t: Table, row: Self::I) -> [Self::F; C];
    /// `(a op b) ? t : e`, every comparison with a NaN false except `Ne`.
    fn sel(&self, op: CmpOp, a: Self::F, b: Self::F, t: Self::F, e: Self::F) -> Self::F;
}

/// The reference: each primitive as the Rust expression it stands for.
pub struct Eval<M>(std::marker::PhantomData<M>);

impl<M> Eval<M> {
    #[inline(always)]
    pub const fn new() -> Self {
        Eval(std::marker::PhantomData)
    }
}

impl<M> Default for Eval<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: MulAdd> Prims for Eval<M> {
    type F = f64;
    type I = u64;
    #[inline(always)]
    fn k(&self, v: f64) -> f64 {
        v
    }
    #[inline(always)]
    fn ki(&self, bits: u64) -> u64 {
        bits
    }
    #[inline(always)]
    fn f(&self, op: FOp, a: f64, b: f64) -> f64 {
        match op {
            FOp::Add => a + b,
            FOp::Sub => a - b,
            FOp::Mul => a * b,
            FOp::Div => a / b,
        }
    }
    #[inline(always)]
    fn fma(&self, a: f64, b: f64, c: f64) -> f64 {
        M::mul_add(a, b, c)
    }
    #[inline(always)]
    fn i(&self, op: IOp, a: u64, b: u64) -> u64 {
        match op {
            IOp::Add => a.wrapping_add(b),
            IOp::Sub => a.wrapping_sub(b),
            IOp::And => a & b,
            IOp::Xor => a ^ b,
        }
    }
    #[inline(always)]
    fn shl(&self, a: u64, n: u32) -> u64 {
        a << n
    }
    #[inline(always)]
    fn field(&self, a: u64, lsb: u32, width: u32) -> u64 {
        (a >> lsb) & (u64::MAX >> (u64::BITS - width))
    }
    #[inline(always)]
    fn sar_f64(&self, a: u64, n: u32) -> f64 {
        ((a as i64) >> n) as f64
    }
    #[inline(always)]
    fn bits(&self, a: f64) -> u64 {
        a.to_bits()
    }
    #[inline(always)]
    fn float(&self, a: u64) -> f64 {
        f64::from_bits(a)
    }
    #[inline(always)]
    fn rows<const C: usize>(&self, t: Table, row: u64) -> [f64; C] {
        std::array::from_fn(|c| f64::from_bits(t.bits(row as usize, c)))
    }
    #[inline(always)]
    fn sel(&self, op: CmpOp, a: f64, b: f64, t: f64, e: f64) -> f64 {
        if cmp_bool(op, a, b) {
            t
        } else {
            e
        }
    }
}

/// One recorded primitive. Each step defines one value, the value of its
/// index; operands are indices of earlier steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    Arg(u8),
    K(f64),
    KI(u64),
    F(FOp, u16, u16),
    Fma(u16, u16, u16),
    I(IOp, u16, u16),
    Shl(u16, u32),
    Field(u16, u32, u32),
    SarF64(u16, u32),
    Bits(u16),
    Float(u16),
    /// Column `col` of the row `row` of a table; the columns of one row
    /// are consecutive steps.
    Row(Table, u16, u8),
    Sel(CmpOp, u16, u16, u16, u16),
}

impl Step {
    pub fn is_int(&self) -> bool {
        matches!(
            self,
            Step::KI(_) | Step::I(..) | Step::Shl(..) | Step::Field(..) | Step::Bits(_)
        )
    }
    pub fn operands(&self) -> impl Iterator<Item = u16> {
        let (v, n): ([u16; 4], usize) = match *self {
            Step::Arg(_) | Step::K(_) | Step::KI(_) => ([0; 4], 0),
            Step::F(_, a, b) | Step::I(_, a, b) => ([a, b, 0, 0], 2),
            Step::Fma(a, b, c) => ([a, b, c, 0], 3),
            Step::Shl(a, _)
            | Step::Field(a, ..)
            | Step::SarF64(a, _)
            | Step::Bits(a)
            | Step::Float(a)
            | Step::Row(_, a, _) => ([a, 0, 0, 0], 1),
            Step::Sel(_, a, b, t, e) => ([a, b, t, e], 4),
        };
        v.into_iter().take(n)
    }
}

/// A recorded op: its steps, the value it returns, and for every value the
/// index of the last step that reads it.
#[derive(Debug)]
pub struct Seq {
    pub steps: Vec<Step>,
    pub out: u16,
    pub last_use: Vec<u16>,
}

/// The recorder: each primitive appends its step.
#[derive(Default)]
pub struct Record(RefCell<Vec<Step>>);

impl Record {
    fn push(&self, s: Step) -> u16 {
        let mut v = self.0.borrow_mut();
        v.push(s);
        u16::try_from(v.len() - 1).expect("a sequence of fewer than 2^16 steps")
    }
    pub fn arg(&self, k: u8) -> u16 {
        self.push(Step::Arg(k))
    }
    pub fn finish(self, out: u16) -> Seq {
        let steps = self.0.into_inner();
        let mut last_use: Vec<u16> = (0..steps.len() as u16).collect();
        for (i, s) in steps.iter().enumerate() {
            for a in s.operands() {
                last_use[a as usize] = i as u16;
            }
        }
        last_use[out as usize] = u16::MAX;
        Seq {
            steps,
            out,
            last_use,
        }
    }
}

impl Prims for Record {
    type F = u16;
    type I = u16;
    fn k(&self, v: f64) -> u16 {
        self.push(Step::K(v))
    }
    fn ki(&self, bits: u64) -> u16 {
        self.push(Step::KI(bits))
    }
    fn f(&self, op: FOp, a: u16, b: u16) -> u16 {
        self.push(Step::F(op, a, b))
    }
    fn fma(&self, a: u16, b: u16, c: u16) -> u16 {
        self.push(Step::Fma(a, b, c))
    }
    fn i(&self, op: IOp, a: u16, b: u16) -> u16 {
        self.push(Step::I(op, a, b))
    }
    fn shl(&self, a: u16, n: u32) -> u16 {
        self.push(Step::Shl(a, n))
    }
    fn field(&self, a: u16, lsb: u32, width: u32) -> u16 {
        self.push(Step::Field(a, lsb, width))
    }
    fn sar_f64(&self, a: u16, n: u32) -> u16 {
        self.push(Step::SarF64(a, n))
    }
    fn bits(&self, a: u16) -> u16 {
        self.push(Step::Bits(a))
    }
    fn float(&self, a: u16) -> u16 {
        self.push(Step::Float(a))
    }
    fn rows<const C: usize>(&self, t: Table, row: u16) -> [u16; C] {
        debug_assert_eq!(t.cols(), C);
        std::array::from_fn(|c| self.push(Step::Row(t, row, c as u8)))
    }
    fn sel(&self, op: CmpOp, a: u16, b: u16, t: u16, e: u16) -> u16 {
        self.push(Step::Sel(op, a, b, t, e))
    }
}

/// `exp(x)` for `x <= EXP_LIMIT` (and NaN): `x = k ln 2 / N + r`,
/// `exp(x) = 2^(k / N) exp(r)`. Zero below the subnormals.
#[inline(always)]
pub fn exp_core<P: Prims>(p: &P, x: P::F) -> P::F {
    use FOp::*;
    let t = p.fma(x, p.k(EXP_INV_LN2_N), p.k(MAGIC));
    let kd = p.f(Sub, t, p.k(MAGIC));
    let r = p.fma(kd, p.k(-EXP_LN2_HI_N), x);
    let r = p.fma(kd, p.k(-EXP_LN2_LO_N), r);
    let ki = p.bits(t);
    let [tail, scale] = p.rows(Table::Exp, p.field(ki, 0, EXP_TABLE_BITS));
    let scale = p.float(p.i(IOp::Add, p.bits(scale), p.shl(ki, EXP_SHIFT)));
    let [c2, c3, c4, c5] = EXP_POLY;
    let r2 = p.f(Mul, r, r);
    let p23 = p.fma(r, p.k(c3), p.k(c2));
    let p45 = p.fma(r, p.k(c5), p.k(c4));
    let q = p.fma(r2, p23, p.f(Add, tail, r));
    let q = p.fma(p.f(Mul, r2, r2), p45, q);
    let v = p.f(Mul, p.fma(scale, q, scale), p.k(EXP_UNBIAS));
    let v = p.sel(CmpOp::Lt, x, p.k(EXP_UNDERFLOW), p.k(0.0), v);
    p.sel(CmpOp::Eq, x, x, v, x)
}

/// The guarded exponential: linear above `EXP_LIMIT`.
#[inline(always)]
pub fn exp<P: Prims>(p: &P, x: P::F) -> P::F {
    use FOp::*;
    let v = exp_core(p, x);
    let above = p.f(Sub, x, p.k(EXP_LIMIT));
    let tail = p.f(Mul, p.f(Add, above, p.k(1.0)), p.k(EXP_AT_LIMIT));
    p.sel(CmpOp::Gt, x, p.k(EXP_LIMIT), tail, v)
}

/// `ln(x)` for normal `x > 0` (and `+inf`, NaN): `x = 2^k z`, `log x = k ln
/// 2 + logc + log1p(r)` with `r = (z - c) invc`.
#[inline(always)]
pub fn ln_core<P: Prims>(p: &P, x: P::F) -> P::F {
    use FOp::*;
    let ix = p.bits(x);
    let tmp = p.i(IOp::Sub, ix, p.ki(LN_OFF));
    let row = p.field(tmp, LN_SHIFT, LN_TABLE_BITS);
    let kd = p.sar_f64(tmp, F64_FRAC_BITS);
    let z = p.float(p.i(IOp::Sub, ix, p.i(IOp::And, tmp, p.ki(LN_EXP_MASK))));
    let [invc, c, logc_hi, logc_lo] = p.rows(Table::Ln, row);
    let r = p.f(Mul, p.f(Sub, z, c), invc);
    let w = p.fma(kd, p.k(LN_LN2_HI), logc_hi);
    let hi = p.f(Add, w, r);
    let lo = p.f(Add, p.f(Sub, w, hi), r);
    let lo = p.f(Add, lo, p.fma(kd, p.k(LN_LN2_LO), logc_lo));
    let a = LN_POLY;
    let r2 = p.f(Mul, r, r);
    let q01 = p.fma(r, p.k(a[1]), p.k(a[0]));
    let q23 = p.fma(r, p.k(a[3]), p.k(a[2]));
    let q03 = p.fma(r2, q23, q01);
    let q45 = p.fma(r, p.k(a[5]), p.k(a[4]));
    let q46 = p.fma(r2, p.k(a[6]), q45);
    let q = p.fma(p.f(Mul, r2, r2), q46, q03);
    let t = p.fma(r2, p.k(-0.5), lo);
    let t = p.fma(p.f(Mul, r2, r), q, t);
    let v = p.f(Add, t, hi);
    p.sel(CmpOp::Lt, x, p.k(f64::INFINITY), v, x)
}

/// The guarded logarithm: `ln(LN_FLOOR)` at or below `LN_FLOOR`.
#[inline(always)]
pub fn ln<P: Prims>(p: &P, x: P::F) -> P::F {
    let v = ln_core(p, x);
    p.sel(CmpOp::Le, x, p.k(LN_FLOOR), p.k(LN_AT_FLOOR), v)
}

/// `(a op b) ? 1 : 0`, the tape's comparison.
#[inline(always)]
pub fn cmp<P: Prims>(p: &P, op: CmpOp, a: P::F, b: P::F) -> P::F {
    p.sel(op, a, b, p.k(1.0), p.k(0.0))
}

/// `c != 0 ? t : e`, the tape's select (a NaN condition selects `t`).
#[inline(always)]
pub fn select<P: Prims>(p: &P, c: P::F, t: P::F, e: P::F) -> P::F {
    p.sel(CmpOp::Ne, c, p.k(0.0), t, e)
}

/// The sign: `1`, `-1`, or `x` itself for a zero or a NaN.
#[inline(always)]
pub fn sign<P: Prims>(p: &P, x: P::F) -> P::F {
    let neg = p.sel(CmpOp::Lt, x, p.k(0.0), p.k(-1.0), x);
    p.sel(CmpOp::Gt, x, p.k(0.0), p.k(1.0), neg)
}

fn record(n_args: u8, f: impl FnOnce(&Record, &[u16]) -> u16) -> Seq {
    let r = Record::default();
    let args: Vec<u16> = (0..n_args).map(|k| r.arg(k)).collect();
    let out = f(&r, &args);
    r.finish(out)
}

macro_rules! recorded {
    ($name:ident, $n:expr, |$p:ident, $a:ident| $body:expr) => {
        pub fn $name() -> &'static Seq {
            static S: std::sync::OnceLock<Seq> = std::sync::OnceLock::new();
            S.get_or_init(|| record($n, |$p, $a| $body))
        }
    };
}
recorded!(exp_seq, 1, |p, a| exp(p, a[0]));
recorded!(ln_seq, 1, |p, a| ln(p, a[0]));
recorded!(select_seq, 3, |p, a| select(p, a[0], a[1], a[2]));
recorded!(sign_seq, 1, |p, a| sign(p, a[0]));

pub fn cmp_seq(op: CmpOp) -> &'static Seq {
    static S: std::sync::OnceLock<[Seq; 6]> = std::sync::OnceLock::new();
    let all = S.get_or_init(|| {
        [CmpOp::Gt, CmpOp::Ge, CmpOp::Lt, CmpOp::Le, CmpOp::Eq, CmpOp::Ne]
            .map(|op| record(2, |p, a| cmp(p, op, a[0], a[1])))
    });
    &all[op as usize]
}
