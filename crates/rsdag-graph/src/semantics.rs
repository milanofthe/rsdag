//! The reference semantics: what every op computes, in one place.
//!
//! Constant folding, the tape interpreter and the native backend's host
//! routines all take their arithmetic from here, so a value cannot depend on which of them
//! computed it. That covers the domain guards (the `exp` cap at
//! [`EXP_LIMIT`], the `ln` floor at [`LN_FLOOR`], the `sqrt` clamp), the
//! special functions, which are defined here rather than taken from a
//! platform library, and the fold orders of reductions and dot products. A
//! backend that reproduces these bit for bit reproduces every program.

use crate::constants::{
    DIGAMMA_COEFFS, EXP_INV_LN2_N, EXP_LN2_HI_N, EXP_LN2_LO_N, EXP_POLY, EXP_SCALE_BIAS, EXP_TABLE,
    EXP_TABLE_BITS, EXP_UNDERFLOW, F64_EXP_BIAS, F64_FRAC_BITS, LN_LN2_HI, LN_LN2_LO, LN_OFF,
    LN_POLY, LN_TABLE, LN_TABLE_BITS, MAGIC, POLYGAMMA_SHIFT, TRIGAMMA_COEFFS,
};
use crate::node::{BinOp, CmpOp, Elementary, ReduceOp, UnaryOp};

pub use crate::constants::FOLD_LANES;

/// The reduction of a slice: four accumulators ([`FOLD_LANES`]), merged
/// as `(a0 + a1) + (a2 + a3)`, then the tail in order. The one fold order
/// every evaluator uses, so results agree to the bit; for fewer than four
/// operands the accumulators start at the identity and the result is the
/// sequential fold's exactly.
pub fn reduce_slice(op: ReduceOp, xs: &[f64]) -> f64 {
    match op {
        ReduceOp::Sum => fold_lanes(xs, 0.0, |a, x| a + x),
        ReduceOp::Product => fold_lanes(xs, 1.0, |a, x| a * x),
        ReduceOp::Min => fold_first(xs, f64::INFINITY, f64::min),
        ReduceOp::Max => fold_first(xs, f64::NEG_INFINITY, f64::max),
    }
}

#[inline(always)]
fn fold_lanes(xs: &[f64], id: f64, f: impl Fn(f64, f64) -> f64) -> f64 {
    let mut a = [id; FOLD_LANES];
    let ch = xs.len() / FOLD_LANES;
    for c in 0..ch {
        for l in 0..FOLD_LANES {
            a[l] = f(a[l], xs[FOLD_LANES * c + l]);
        }
    }
    let acc = f(f(a[0], a[1]), f(a[2], a[3]));
    (xs[ch * FOLD_LANES..].iter()).fold(acc, |acc, &x| f(acc, x))
}

#[inline(always)]
fn fold_first(xs: &[f64], empty: f64, f: impl Fn(f64, f64) -> f64) -> f64 {
    match xs.split_first() {
        None => empty,
        Some((&x, rest)) => rest.iter().fold(x, |acc, &x| f(acc, x)),
    }
}

/// Canonical evaluation of an [`Elementary`] at `args` (as many as its
/// arity).
pub fn elementary_f64(f: Elementary, args: &[f64]) -> f64 {
    debug_assert_eq!(
        args.len(),
        f.arity(),
        "{} takes {} arguments",
        f.name(),
        f.arity()
    );
    match f {
        Elementary::Unary(op) => unary_f64(op, args[0]),
        Elementary::Binary(op) => binary_f64(op, args[0], args[1]),
        Elementary::Min => reduce_slice(ReduceOp::Min, &args[..2]),
        Elementary::Max => reduce_slice(ReduceOp::Max, &args[..2]),
    }
}

/// Canonical evaluation of a [`BinOp`], the one reference for every backend.
pub fn binary_f64(op: BinOp, x: f64, y: f64) -> f64 {
    match op {
        BinOp::Powf => libm::pow(x, y),
        BinOp::Mod => libm::fmod(x, y),
        BinOp::FloorDiv => divmod(x, y).0,
        BinOp::FloorMod => divmod(x, y).1,
        BinOp::Atan2 => libm::atan2(x, y),
        BinOp::Hypot => libm::hypot(x, y),
        BinOp::RandStream => rand_stream(x, y),
    }
}

fn divmod(x: f64, y: f64) -> (f64, f64) {
    let mut r = libm::fmod(x, y);
    let mut q = (x - r) / y;
    if r == 0.0 {
        r = 0.0_f64.copysign(y);
    } else if r.is_sign_negative() != y.is_sign_negative() {
        r += y;
        q -= 1.0;
    }
    let floor = q.floor();
    let quotient = if q == 0.0 {
        0.0_f64.copysign(x / y)
    } else if q - floor > 0.5 {
        floor + 1.0
    } else {
        floor
    };
    (quotient, r)
}

/// Digamma `psi(x)`: the recurrence `psi(x) = psi(x + 1) - 1 / x` up to
/// [`POLYGAMMA_SHIFT`], then the asymptotic expansion with the coefficients
/// [`DIGAMMA_COEFFS`]; for `x <= 0` the reflection
/// `psi(x) = psi(1 - x) - pi / tan(pi x)`, where `tan(pi x)` is evaluated as
/// `tan(pi (x - round(x)))`. The difference `x - round(x)` is exact, so the
/// argument of `tan` carries one rounding relative to itself and the term
/// keeps its relative accuracy near the poles and for large `|x|`.
pub fn digamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        return digamma(1.0 - x) - std::f64::consts::PI / libm::tan(pi_x_reduced(x));
    }
    let (mut x, mut result) = (x, 0.0);
    while x < POLYGAMMA_SHIFT {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result + libm::log(x) - 0.5 * inv - inv2 * horner(&DIGAMMA_COEFFS, inv2)
}

/// Trigamma `psi'(x)`: the recurrence `psi'(x) = psi'(x + 1) + 1 / x^2` up
/// to [`POLYGAMMA_SHIFT`], then the asymptotic expansion with the
/// coefficients [`TRIGAMMA_COEFFS`]; for `x <= 0` the reflection
/// `psi'(x) = pi^2 / sin^2(pi x) - psi'(1 - x)`, with `sin(pi x)` evaluated
/// at the exactly reduced argument as in [`digamma`].
pub fn trigamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return if x.is_nan() { x } else { 0.0 };
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::INFINITY;
        }
        let s = libm::sin(pi_x_reduced(x));
        let pi2 = std::f64::consts::PI * std::f64::consts::PI;
        return pi2 / (s * s) - trigamma(1.0 - x);
    }
    let (mut x, mut result) = (x, 0.0);
    while x < POLYGAMMA_SHIFT {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result + inv + 0.5 * inv2 + inv * inv2 * horner(&TRIGAMMA_COEFFS, inv2)
}

fn pi_x_reduced(x: f64) -> f64 {
    std::f64::consts::PI * (x - x.round())
}

fn horner(coeffs: &[f64], t: f64) -> f64 {
    coeffs.iter().rev().fold(0.0, |p, &c| p * t + c)
}

// https://prng.di.unimi.it/splitmix64.c
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(z: u64) -> f64 {
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Counter-based uniform noise in `[0, 1)` from the bits of `key`
/// (splitmix64 finalizer; the top 53 bits become the mantissa).
pub fn rand_uniform(key: f64) -> f64 {
    unit(splitmix64(key.to_bits()))
}

/// Counter-based uniform noise in `[0, 1)` of stream `key` at `counter`:
/// the stream's own key (the mixed bits of `key`) combined with the
/// counter's bits, mixed again. Distinct pairs draw independently.
pub fn rand_stream(key: f64, counter: f64) -> f64 {
    let k = splitmix64(key.to_bits());
    unit(splitmix64(
        k ^ counter.to_bits().wrapping_mul(0xD1B5_4A32_D192_ED03),
    ))
}

pub use crate::constants::{EXP_AT_LIMIT, EXP_LIMIT, LN_AT_FLOOR, LN_FLOOR};
#[cfg(target_arch = "x86_64")]
pub use crate::simd::sse2_baseline;

/// Whether a multiply-add rounds once on this machine: where the CPU has a
/// fused multiply-add (x86-64 with AVX and FMA, unless `RSDAG_SSE2` is set;
/// AArch64 always). Every evaluator decides by this, so on one machine they
/// agree to the bit; across machines a result may differ in its last bits.
pub fn fused() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            !sse2_baseline()
                && std::is_x86_feature_detected!("avx")
                && std::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// `a b + c`, rounded once ([`Fused`]) or twice ([`Split`]): the one
/// primitive the exponential and the logarithm are written over, so the
/// machine's [`fused`] decides their rounding and every backend follows.
pub trait MulAdd {
    fn mul_add(a: f64, b: f64, c: f64) -> f64;
}

/// The fused multiply-add.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub struct Fused;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl MulAdd for Fused {
    #[inline(always)]
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }
}

/// A product and a sum, each rounded.
pub struct Split;
impl MulAdd for Split {
    #[inline(always)]
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

/// The exponential's and the logarithm's constants and steps, for a backend
/// that computes them in its own instructions (it must take the same
/// steps).
pub mod exp_ln {
    pub use super::{
        emit_exp_ln, exp_core, exp_with, ln_core, ln_with, ExpLnArg, ExpLnBackend, ExpLnGuard,
        ExpLnOp,
    };
    pub use super::{EXP_INDEX_MASK, EXP_SHIFT, EXP_UNBIAS, LN_EXP_MASK, LN_INDEX_MASK, LN_SHIFT};
    pub use crate::constants::{
        EXP_AT_LIMIT, EXP_INV_LN2_N, EXP_LIMIT, EXP_LN2_HI_N, EXP_LN2_LO_N, EXP_POLY,
        EXP_SCALE_BIAS, EXP_TABLE, EXP_TABLE_BITS, EXP_UNDERFLOW, F64_EXP_BIAS, F64_FRAC_BITS,
        LN_AT_FLOOR, LN_FLOOR, LN_LN2_HI, LN_LN2_LO, LN_OFF, LN_POLY, LN_TABLE, LN_TABLE_BITS,
        MAGIC,
    };
}

/// `exp`'s table index: the low bits of `k`.
pub const EXP_INDEX_MASK: u64 = (1 << EXP_TABLE_BITS) - 1;
/// The shift that takes `k` to `k / N` in the exponent field.
pub const EXP_SHIFT: u32 = F64_FRAC_BITS - EXP_TABLE_BITS;
/// `2^-EXP_SCALE_BIAS`.
pub const EXP_UNBIAS: f64 =
    f64::from_bits(((F64_EXP_BIAS - EXP_SCALE_BIAS) as u64) << F64_FRAC_BITS);
/// `ln`'s table index: the top fraction bits of `z`, shifted down by
/// [`LN_SHIFT`].
pub const LN_INDEX_MASK: u64 = (1 << LN_TABLE_BITS) - 1;
/// See [`LN_INDEX_MASK`].
pub const LN_SHIFT: u32 = F64_FRAC_BITS - LN_TABLE_BITS;
/// The sign and exponent bits of an `f64`.
pub const LN_EXP_MASK: u64 = u64::MAX << F64_FRAC_BITS;

/// Binary floating-point operations used by [`emit_exp_ln`].
#[derive(Clone, Copy)]
pub enum ExpLnOp {
    Add,
    Sub,
    Mul,
}

/// Operand of [`ExpLnBackend::bin`] or [`ExpLnBackend::madd`]: either a value
/// in a register or a scalar constant.
#[derive(Clone, Copy)]
pub enum ExpLnArg<V> {
    V(V),
    C(f64),
}

/// Domain and special-value guard applied by [`ExpLnBackend::guard`].
#[derive(Clone, Copy)]
pub enum ExpLnGuard<V> {
    ZeroIfLt(f64),
    XIfNan,
    IfGt(f64, V),
    XIfNlt(f64),
    CIfLe(f64, f64),
}

/// Primitive operations over which [`emit_exp_ln`] express the
/// exponential and the logarithm once for the Rust reference and every native
/// code generator.
pub trait ExpLnBackend {
    type Val: Copy;
    type Reg: Copy;
    type GuardSkip;

    fn bin(&mut self, op: ExpLnOp, d: Self::Reg, a: Self::Val, b: ExpLnArg<Self::Val>)
        -> Self::Val;
    fn madd(
        &mut self,
        d: Self::Reg,
        a: Self::Val,
        b: ExpLnArg<Self::Val>,
        c: ExpLnArg<Self::Val>,
    ) -> Self::Val;
    fn exp_table_scale(
        &mut self,
        t: Self::Val,
        tail: Self::Reg,
        scale: Self::Reg,
        tmp1: Self::Reg,
        tmp2: Self::Reg,
    ) -> (Self::Val, Self::Val);
    fn ln_table_reduce(&mut self, x: Self::Val, regs: [Self::Reg; 6]) -> [Self::Val; 6];
    fn begin_exp_guards(&mut self, x: Self::Val) -> Self::GuardSkip;
    fn end_exp_guards(&mut self, skip: Self::GuardSkip);
    fn guard(
        &mut self,
        d: Self::Reg,
        v: Self::Val,
        x: Self::Val,
        g: ExpLnGuard<Self::Val>,
    ) -> Self::Val;
}

/// Shared `exp` (`ln == false`) and `ln` (`ln == true`) algorithm over `B`.
/// When `GUARDED` is true, also applies the [`EXP_LIMIT`] linear tail and
/// [`LN_FLOOR`] clamp.
#[inline(always)]
pub fn emit_exp_ln<B: ExpLnBackend, const GUARDED: bool>(
    b: &mut B,
    ln: bool,
    x: B::Val,
    d: B::Reg,
    [r_a, r_b, r_c, r_e, r_f]: [B::Reg; 5],
    r_extra: B::Reg,
) -> B::Val {
    use ExpLnArg::{C, V};
    use ExpLnGuard::*;
    use ExpLnOp::*;
    if ln {
        let [kd, z, invc, c_row, logc_hi, logc_lo] =
            b.ln_table_reduce(x, [r_b, r_e, r_a, r_c, r_f, d]);
        let r = b.bin(Sub, r_e, z, V(c_row));
        let r = b.bin(Mul, r_e, r, V(invc));
        let w = b.madd(r_a, kd, C(LN_LN2_HI), V(logc_hi));
        let hi = b.bin(Add, r_c, w, V(r));
        let lo = b.bin(Sub, r_a, w, V(hi));
        let lo = b.bin(Add, r_a, lo, V(r));
        let k_lo = b.madd(r_f, kd, C(LN_LN2_LO), V(logc_lo));
        let lo = b.bin(Add, r_a, lo, V(k_lo));
        let a = LN_POLY;
        let r2 = b.bin(Mul, r_f, r, V(r));
        let q01 = b.madd(r_b, r, C(a[1]), C(a[0]));
        let q23 = b.madd(d, r, C(a[3]), C(a[2]));
        let q03 = b.madd(r_b, r2, V(q23), V(q01));
        let q45 = b.madd(d, r, C(a[5]), C(a[4]));
        let q46 = b.madd(d, r2, C(a[6]), V(q45));
        let r4 = b.bin(Mul, r_extra, r2, V(r2));
        let poly = b.madd(r_b, r4, V(q46), V(q03));
        let t = b.madd(r_a, r2, C(-0.5), V(lo));
        let r3 = b.bin(Mul, r_f, r2, V(r));
        let t = b.madd(r_a, r3, V(poly), V(t));
        let v = b.bin(Add, d, t, V(hi));
        let v = b.guard(d, v, x, XIfNlt(f64::INFINITY));
        return if GUARDED {
            b.guard(d, v, x, CIfLe(LN_FLOOR, LN_AT_FLOOR))
        } else {
            v
        };
    }
    let t = b.madd(r_a, x, C(EXP_INV_LN2_N), C(MAGIC));
    let kd = b.bin(Sub, r_b, t, C(MAGIC));
    let r = b.madd(r_c, kd, C(-EXP_LN2_HI_N), V(x));
    let r = b.madd(r_c, kd, C(-EXP_LN2_LO_N), V(r));
    let (tail, scale) = b.exp_table_scale(t, r_f, d, r_b, r_e);
    let [c2, c3, c4, c5] = EXP_POLY;
    let r2 = b.bin(Mul, r_a, r, V(r));
    let p23 = b.madd(r_b, r, C(c3), C(c2));
    let p45 = b.madd(r_e, r, C(c5), C(c4));
    let p = b.bin(Add, r_f, tail, V(r));
    let p = b.madd(r_f, r2, V(p23), V(p));
    let r4 = b.bin(Mul, r_a, r2, V(r2));
    let p = b.madd(r_f, r4, V(p45), V(p));
    let v = b.madd(d, scale, V(p), V(scale));
    let v = b.bin(Mul, d, v, C(EXP_UNBIAS));
    let skip = if GUARDED {
        Some(b.begin_exp_guards(x))
    } else {
        None
    };
    let v = b.guard(d, v, x, ZeroIfLt(EXP_UNDERFLOW));
    let mut v = b.guard(d, v, x, XIfNan);
    if let Some(skip) = skip {
        let lin = b.bin(Sub, r_extra, x, C(EXP_LIMIT));
        let lin = b.bin(Add, r_extra, lin, C(1.0));
        let lin = b.bin(Mul, r_extra, lin, C(EXP_AT_LIMIT));
        v = b.guard(d, v, x, IfGt(EXP_LIMIT, lin));
        b.end_exp_guards(skip);
    }
    v
}

struct ScalarExpLn<M>(std::marker::PhantomData<M>);

impl<M: MulAdd> ExpLnBackend for ScalarExpLn<M> {
    type Val = f64;
    type Reg = ();
    type GuardSkip = ();

    #[inline(always)]
    fn bin(&mut self, op: ExpLnOp, (): (), a: f64, b: ExpLnArg<f64>) -> f64 {
        let b = match b {
            ExpLnArg::V(v) => v,
            ExpLnArg::C(c) => c,
        };
        match op {
            ExpLnOp::Add => a + b,
            ExpLnOp::Sub => a - b,
            ExpLnOp::Mul => a * b,
        }
    }
    #[inline(always)]
    fn madd(&mut self, (): (), a: f64, b: ExpLnArg<f64>, c: ExpLnArg<f64>) -> f64 {
        let b = match b {
            ExpLnArg::V(v) => v,
            ExpLnArg::C(c) => c,
        };
        let c = match c {
            ExpLnArg::V(v) => v,
            ExpLnArg::C(c) => c,
        };
        M::mul_add(a, b, c)
    }
    #[inline(always)]
    fn exp_table_scale(&mut self, t: f64, (): (), (): (), (): (), (): ()) -> (f64, f64) {
        let ki = t.to_bits();
        let j = (ki & EXP_INDEX_MASK) as usize;
        let tail = f64::from_bits(EXP_TABLE[2 * j]);
        let scale = f64::from_bits(EXP_TABLE[2 * j + 1].wrapping_add(ki << EXP_SHIFT));
        (tail, scale)
    }
    #[inline(always)]
    fn ln_table_reduce(&mut self, x: f64, _: [(); 6]) -> [f64; 6] {
        let ix = x.to_bits();
        let tmp = ix.wrapping_sub(LN_OFF);
        let i = ((tmp >> LN_SHIFT) & LN_INDEX_MASK) as usize;
        let kd = ((tmp as i64) >> F64_FRAC_BITS) as f64;
        let z = f64::from_bits(ix.wrapping_sub(tmp & LN_EXP_MASK));
        let [invc, c, logc_hi, logc_lo] = LN_TABLE[i];
        [kd, z, invc, c, logc_hi, logc_lo]
    }
    #[inline(always)]
    fn begin_exp_guards(&mut self, _x: f64) {}
    #[inline(always)]
    fn end_exp_guards(&mut self, (): ()) {}
    #[inline(always)]
    fn guard(&mut self, (): (), v: f64, x: f64, g: ExpLnGuard<f64>) -> f64 {
        match g {
            ExpLnGuard::ZeroIfLt(c) => {
                if x < c {
                    0.0
                } else {
                    v
                }
            }
            ExpLnGuard::XIfNan => {
                if x.is_nan() {
                    x
                } else {
                    v
                }
            }
            ExpLnGuard::IfGt(c, t) => {
                if x > c {
                    t
                } else {
                    v
                }
            }
            ExpLnGuard::XIfNlt(c) => {
                if x.is_nan() || x >= c {
                    x
                } else {
                    v
                }
            }
            ExpLnGuard::CIfLe(c, repl) => {
                if x <= c {
                    repl
                } else {
                    v
                }
            }
        }
    }
}

/// `exp(x)` for `x <= EXP_LIMIT` (and NaN), multiply-adds by `M`: `x = k
/// ln 2 / N + r`, `exp(x) = 2^(k / N) exp(r)`. Zero below the subnormals.
#[inline(always)]
pub fn exp_with<M: MulAdd>(x: f64) -> f64 {
    emit_exp_ln::<_, false>(
        &mut ScalarExpLn::<M>(std::marker::PhantomData),
        false,
        x,
        (),
        [(); 5],
        (),
    )
}

/// `ln(x)` for normal `x > 0` (and `+inf`, NaN), multiply-adds by `M`: `x
/// = 2^k z`, `log x = k ln 2 + logc + log1p(r)` with `r = (z - c) invc`.
#[inline(always)]
pub fn ln_with<M: MulAdd>(x: f64) -> f64 {
    emit_exp_ln::<_, false>(
        &mut ScalarExpLn::<M>(std::marker::PhantomData),
        true,
        x,
        (),
        [(); 5],
        (),
    )
}

#[cfg(target_arch = "x86_64")]
mod fma {
    use super::{exp_with, ln_with, Fused};

    #[target_feature(enable = "fma")]
    pub(super) unsafe fn exp(x: f64) -> f64 {
        exp_with::<Fused>(x)
    }
    #[target_feature(enable = "fma")]
    pub(super) unsafe fn ln(x: f64) -> f64 {
        ln_with::<Fused>(x)
    }
}

/// [`exp_with`] in this machine's rounding ([`fused`]).
#[inline]
pub fn exp_core(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if fused() {
        // SAFETY: `fused` holds only where the CPU has FMA.
        return unsafe { fma::exp(x) };
    }
    #[cfg(target_arch = "aarch64")]
    if fused() {
        return exp_with::<Fused>(x);
    }
    exp_with::<Split>(x)
}

/// [`ln_with`] in this machine's rounding ([`fused`]).
#[inline]
pub fn ln_core(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if fused() {
        // SAFETY: `fused` holds only where the CPU has FMA.
        return unsafe { fma::ln(x) };
    }
    #[cfg(target_arch = "aarch64")]
    if fused() {
        return ln_with::<Fused>(x);
    }
    ln_with::<Split>(x)
}

/// The guarded exponential of [`unary_f64`]: linear above [`EXP_LIMIT`].
#[inline(always)]
pub fn exp_guarded(x: f64) -> f64 {
    let tail = EXP_AT_LIMIT * (1.0 + (x - EXP_LIMIT));
    if x > EXP_LIMIT {
        tail
    } else {
        exp_core(x)
    }
}

/// The guarded logarithm of [`unary_f64`]: `ln(LN_FLOOR)` at or below
/// [`LN_FLOOR`], a NaN argument staying NaN.
#[inline(always)]
pub fn ln_guarded(x: f64) -> f64 {
    if x <= LN_FLOOR {
        LN_AT_FLOOR
    } else {
        ln_core(x)
    }
}

/// `x^n` for an integer `n`, the reference every evaluator takes: square
/// and multiply over `|n|` from the low bit, then one division for a
/// negative exponent. `n = 2` is exactly `x * x` and `n = -1` exactly
/// `1 / x`, the forms native code emits inline. Not the platform's `powi`,
/// whose rounding is unspecified and differs between targets (a runtime
/// `x.powi(-1)` is not `1 / x` on every one).
pub fn powi_f64(x: f64, n: i32) -> f64 {
    let mut e = n.unsigned_abs();
    let mut base = x;
    let mut acc: Option<f64> = None;
    while e > 0 {
        if e & 1 == 1 {
            acc = Some(match acc {
                None => base,
                Some(a) => a * base,
            });
        }
        e >>= 1;
        if e > 0 {
            base *= base;
        }
    }
    let r = acc.unwrap_or(1.0);
    if n < 0 {
        1.0 / r
    } else {
        r
    }
}

/// Whether [`unary_f64`] computes `op` with inline arithmetic (the
/// reference exponential and logarithm, the square root, the absolute
/// value and the sign) rather than a call into a library routine.
pub fn unary_is_arithmetic(op: UnaryOp) -> bool {
    matches!(
        op,
        UnaryOp::Exp | UnaryOp::Ln | UnaryOp::Sqrt | UnaryOp::Abs | UnaryOp::Sign
    )
}

/// Evaluate a unary op on a real argument. Single source of truth shared by
/// constant folding and every backend of `rsdag-tape`.
///
/// `exp`/`ln`/`sqrt` are domain-guarded (limited exponential, log floor, and
/// `sqrt` of a negative argument clamped to 0): on an out-of-range intermediate
/// Newton iterate these return a finite, smoothly-extrapolated value instead of
/// `inf`/`NaN`, so a single out-of-range internal node cannot poison the residual
/// and Jacobian. Every in-range argument evaluates identically to the bare op.
/// The derivative rules in [`crate::autodiff`] mirror these guards exactly.
#[inline(always)]
pub fn unary_f64(op: UnaryOp, x: f64) -> f64 {
    match op {
        UnaryOp::Exp => exp_guarded(x),
        UnaryOp::Ln => ln_guarded(x),
        UnaryOp::Sqrt => {
            if x <= 0.0 {
                0.0
            } else {
                x.sqrt()
            }
        }
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Sinh => x.sinh(),
        UnaryOp::Cosh => x.cosh(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Atan => x.atan(),
        UnaryOp::Floor => x.floor(),
        UnaryOp::Tan => libm::tan(x),
        UnaryOp::Log10 => libm::log10(x),
        UnaryOp::Log2 => libm::log2(x),
        UnaryOp::Log1p => libm::log1p(x),
        UnaryOp::Expm1 => libm::expm1(x),
        UnaryOp::Cbrt => libm::cbrt(x),
        UnaryOp::Abs => x.abs(),
        UnaryOp::Sign => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                x
            }
        }
        UnaryOp::Ceil => x.ceil(),
        UnaryOp::Round => libm::round(x),
        UnaryOp::Trunc => x.trunc(),
        UnaryOp::Asin => libm::asin(x),
        UnaryOp::Acos => libm::acos(x),
        UnaryOp::Asinh => libm::asinh(x),
        UnaryOp::Acosh => libm::acosh(x),
        UnaryOp::Atanh => libm::atanh(x),
        UnaryOp::Erf => libm::erf(x),
        UnaryOp::Erfc => libm::erfc(x),
        UnaryOp::Lgamma => libm::lgamma(x),
        UnaryOp::Tgamma => libm::tgamma(x),
        UnaryOp::Digamma => digamma(x),
        UnaryOp::Trigamma => trigamma(x),
        UnaryOp::RandUniform => rand_uniform(x),
    }
}

pub(crate) fn cmp_ordering(op: CmpOp, ord: Option<std::cmp::Ordering>) -> bool {
    use std::cmp::Ordering::*;
    match (op, ord) {
        (_, None) => op == CmpOp::Ne,
        (CmpOp::Gt, Some(o)) => o == Greater,
        (CmpOp::Ge, Some(o)) => o != Less,
        (CmpOp::Lt, Some(o)) => o == Less,
        (CmpOp::Le, Some(o)) => o != Greater,
        (CmpOp::Eq, Some(o)) => o == Equal,
        (CmpOp::Ne, Some(o)) => o != Equal,
    }
}

/// Evaluate a [`CmpOp`] on two ordered arguments. Single source of truth shared
/// by the arena evaluator, the complex evaluator, the compiled tape (all `f64`)
/// and the constant-folding interner (exact `BigRational`), so a `Cmp` node's
/// `1.0`/`0.0` result agrees across every backend.
pub fn cmp_bool<T: PartialOrd>(op: CmpOp, x: T, y: T) -> bool {
    cmp_ordering(op, x.partial_cmp(&y))
}

/// The inner product folded over four accumulators merged as
/// `(a0 + a1) + (a2 + a3)`, then the tail in order. Each step uses hardware
/// FMA when [`fused`] holds and separate rounding otherwise.
pub fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    crate::simd::dot(a, b)
}

/// A dense matrix-vector product: `out[i] = dot(a[i*n..(i+1)*n], x)` for
/// `m` rows, each row the fold of [`dot_slice`], so a fused product is
/// bit-identical to its rows as separate dots.
pub fn gemv(a: &[f64], x: &[f64], m: usize, n: usize, out: &mut [f64]) {
    crate::simd::gemv(a, x, m, n, out)
}

/// [`gemv`] with its rows folded per `codes` against `c` (see
/// [`gemm_fold`]).
pub fn gemv_fold(
    a: &[f64],
    x: &[f64],
    m: usize,
    n: usize,
    c: Option<&[f64]>,
    codes: &[u32],
    out: &mut [f64],
) {
    crate::simd::gemv_fold(a, x, m, n, c, codes, out)
}

/// A dense matrix-matrix product against rows: `out[i*n + j] =
/// dot(a[i*k..], b[j*k..])` for `m` rows of `a` and `n` rows of `b`, each
/// of `k` (the right factor by columns, each contiguous). Every entry is
/// the fold of [`dot_slice`], so a fused product is bit-identical to its
/// entries as separate dots.
pub fn gemm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, out: &mut [f64]) {
    crate::simd::gemm(a, b, m, k, n, out)
}

/// [`gemm`] with its entries folded per `codes` (see [`Fold`])
/// against the accumulator `c`: an entry folded with an operand is folded
/// as it is stored; a self fold (against another entry's product) is
/// folded after every product is stored, the products it reads being those
/// of entries that stay plain.
#[allow(clippy::too_many_arguments)]
pub fn gemm_fold(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    c: Option<&[f64]>,
    codes: &[u32],
    out: &mut [f64],
) {
    crate::simd::gemm_fold(a, b, m, k, n, c, codes, out)
}

pub(crate) fn fold_in_place(codes: &[u32], c: Option<&[f64]>, out: &mut [f64]) {
    for i in 0..out.len() {
        let f = Fold(codes[i]);
        if f.is_plain() {
            continue;
        }
        let acc = if f.is_self() {
            out[f.self_index()]
        } else {
            c.map_or(out[i], |c| c[i])
        };
        out[i] = f.fold(acc, out[i]);
    }
}

/// How a product kernel folds one of its entries `d` after the fold of
/// its dot: kept as is, `c - d`, `c + d` or `-d`, one rounding, as the
/// `Sub`, `Add` or `Neg` it replaces; `c` is the entry's accumulator, an
/// operand of the kernel or, for a self fold, another entry's product. A
/// kernel with `acc` carries one code per entry in the arg pool
/// (`acc.1 ..`) and the accumulator operand at `acc.0` (a plain or self
/// fold's entry there is a placeholder).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fold(pub u32);

impl Fold {
    pub const PLAIN: Fold = Fold(0);
    pub const NEG: Fold = Fold(3);
    /// `c - d` with `c` the accumulator operand.
    pub const SUB: Fold = Fold(1);
    /// `c + d` with `c` the accumulator operand.
    pub const ADD: Fold = Fold(2);
    /// The bits of a code that say which fold: [`PLAIN`](Self::PLAIN),
    /// [`SUB`](Self::SUB), [`ADD`](Self::ADD) or [`NEG`](Self::NEG).
    pub const KIND: u32 = 3;
    /// The bit of a self fold, whose accumulator is another entry's product.
    pub const SELF: u32 = 4;
    /// Where a self fold's code keeps that entry's index.
    pub const SELF_SHIFT: u32 = 3;
    pub fn is_plain(self) -> bool {
        self.0 & Self::KIND == 0
    }
    pub fn is_self(self) -> bool {
        self.0 & Self::SELF != 0
    }
    /// The entry whose product is the accumulator of a self fold.
    pub fn self_index(self) -> usize {
        (self.0 >> Self::SELF_SHIFT) as usize
    }
    /// The product `d` folded against the accumulator `a` (unused by a
    /// plain or negating fold).
    #[inline]
    pub fn fold(self, a: f64, d: f64) -> f64 {
        match self.0 & Self::KIND {
            0 => d,
            1 => a - d,
            2 => a + d,
            _ => -d,
        }
    }
    /// Whether the fold reads the accumulator operand.
    pub fn reads_operand(self) -> bool {
        matches!(self.0 & Self::KIND, 1 | 2) && !self.is_self()
    }
}
