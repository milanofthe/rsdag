//! The dense kernels behind [`crate::semantics`]. The dot-fold kernels
//! (four accumulators, merged as `(0 + 1) + (2 + 3)`, then the tail in
//! order) are written once over a four-lane vector [`Quad`] whose lane
//! `l` is accumulator `l`. Where the CPU has hardware FMA (x86-64 with
//! AVX2 and FMA unless `RSDAG_SSE2` is set; AArch64 NEON always), each
//! accumulate step is a single fused multiply-add; otherwise every product
//! and every sum rounds separately.
//!
//! A `Quad` is one 256-bit AVX register on x86-64 CPUs that have AVX
//! (detected at run time), else a pair of two-lane vectors: NEON on
//! AArch64, SSE2 on x86-64, two scalars elsewhere. `RSDAG_SSE2` set in the
//! environment keeps x86-64 to non-FMA SSE2 (here and in the JIT), so both
//! paths can be tested on one machine.

use crate::constants::{
    FOLD_LANES, GEMM_COL_BLOCK, GEMM_COL_PANEL, GEMM_ROW_BLOCK, GEMV_ROW_BLOCK,
};

const LANES: usize = FOLD_LANES;

trait Quad: Copy {
    fn splat(v: f64) -> Self;
    /// # Safety
    /// `p` points at four readable `f64`.
    unsafe fn load(p: *const f64) -> Self;
    /// `self * b + c`, fused where the target provides hardware FMA.
    fn mul_add(self, b: Self, c: Self) -> Self;
    /// Scalar tail step `a * b + c`, matching [`mul_add`](Self::mul_add).
    fn scalar_mul_add(a: f64, b: f64, c: f64) -> f64;
    /// Horizontal reduction in the exact order `(l0 + l1) + (l2 + l3)`.
    fn sum4(self) -> f64;
    #[inline(always)]
    fn zero() -> Self {
        Self::splat(0.0)
    }
}

#[derive(Clone, Copy)]
struct V2(Inner);

#[cfg(target_arch = "aarch64")]
type Inner = std::arch::aarch64::float64x2_t;
#[cfg(target_arch = "x86_64")]
type Inner = std::arch::x86_64::__m128d;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
type Inner = [f64; 2];

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is part of the base architecture, and loads and stores are
// the caller's contract.
impl V2 {
    #[inline(always)]
    fn splat(v: f64) -> V2 {
        unsafe { V2(std::arch::aarch64::vdupq_n_f64(v)) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> V2 {
        V2(std::arch::aarch64::vld1q_f64(p))
    }
    #[inline(always)]
    fn mul_add(self, b: V2, c: V2) -> V2 {
        unsafe { V2(std::arch::aarch64::vfmaq_f64(c.0, self.0, b.0)) }
    }
    #[inline(always)]
    fn scalar_mul_add(a: f64, b: f64, c: f64) -> f64 {
        a.mul_add(b, c)
    }
    #[inline(always)]
    fn sum_pair(self, hi: V2) -> f64 {
        unsafe {
            let pairs = std::arch::aarch64::vpaddq_f64(self.0, hi.0);
            std::arch::aarch64::vpaddd_f64(pairs)
        }
    }
}

#[cfg(target_arch = "x86_64")]
// SAFETY: SSE2 is part of the base architecture, and loads are
// the caller's contract.
impl V2 {
    #[inline(always)]
    fn splat(v: f64) -> V2 {
        unsafe { V2(std::arch::x86_64::_mm_set1_pd(v)) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> V2 {
        V2(std::arch::x86_64::_mm_loadu_pd(p))
    }
    #[inline(always)]
    fn mul_add(self, b: V2, c: V2) -> V2 {
        unsafe {
            let p = std::arch::x86_64::_mm_mul_pd(self.0, b.0);
            V2(std::arch::x86_64::_mm_add_pd(p, c.0))
        }
    }
    #[inline(always)]
    fn scalar_mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
    #[inline(always)]
    fn sum_pair(self, hi: V2) -> f64 {
        unsafe {
            let even = std::arch::x86_64::_mm_unpacklo_pd(self.0, hi.0);
            let odd = std::arch::x86_64::_mm_unpackhi_pd(self.0, hi.0);
            let pair_sums = std::arch::x86_64::_mm_add_pd(even, odd);
            let s23 = std::arch::x86_64::_mm_unpackhi_pd(pair_sums, pair_sums);
            std::arch::x86_64::_mm_cvtsd_f64(std::arch::x86_64::_mm_add_sd(pair_sums, s23))
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
impl V2 {
    #[inline(always)]
    fn splat(v: f64) -> V2 {
        V2([v; 2])
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> V2 {
        V2([*p, *p.add(1)])
    }
    #[inline(always)]
    fn mul_add(self, b: V2, c: V2) -> V2 {
        V2([self.0[0] * b.0[0] + c.0[0], self.0[1] * b.0[1] + c.0[1]])
    }
    #[inline(always)]
    fn scalar_mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
    #[inline(always)]
    fn sum_pair(self, hi: V2) -> f64 {
        (self.0[0] + self.0[1]) + (hi.0[0] + hi.0[1])
    }
}

#[derive(Clone, Copy)]
struct Pair(V2, V2);

impl Quad for Pair {
    #[inline(always)]
    fn splat(v: f64) -> Pair {
        Pair(V2::splat(v), V2::splat(v))
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> Pair {
        Pair(V2::load(p), V2::load(p.add(2)))
    }
    #[inline(always)]
    fn mul_add(self, b: Pair, c: Pair) -> Pair {
        Pair(self.0.mul_add(b.0, c.0), self.1.mul_add(b.1, c.1))
    }
    #[inline(always)]
    fn scalar_mul_add(a: f64, b: f64, c: f64) -> f64 {
        V2::scalar_mul_add(a, b, c)
    }
    #[inline(always)]
    fn sum4(self) -> f64 {
        self.0.sum_pair(self.1)
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx<const FMA: bool>(std::arch::x86_64::__m256d);

#[cfg(target_arch = "x86_64")]
// SAFETY: an `Avx<false>` is only made inside the AVX instances of `entry!`
// (after `avx()` detected AVX), an `Avx<true>` only inside the AVX2+FMA
// instances (after `avx2_fma()` detected AVX2 and FMA), and loads are the
// caller's contract.
impl<const FMA: bool> Quad for Avx<FMA> {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        unsafe { Avx(std::arch::x86_64::_mm256_set1_pd(v)) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> Self {
        Avx(std::arch::x86_64::_mm256_loadu_pd(p))
    }
    #[inline(always)]
    fn mul_add(self, b: Self, c: Self) -> Self {
        if FMA {
            unsafe { Avx(std::arch::x86_64::_mm256_fmadd_pd(self.0, b.0, c.0)) }
        } else {
            unsafe {
                let p = std::arch::x86_64::_mm256_mul_pd(self.0, b.0);
                Avx(std::arch::x86_64::_mm256_add_pd(p, c.0))
            }
        }
    }
    #[inline(always)]
    fn scalar_mul_add(a: f64, b: f64, c: f64) -> f64 {
        if FMA {
            unsafe {
                use std::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_set_sd};
                _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
            }
        } else {
            a * b + c
        }
    }
    #[inline(always)]
    fn sum4(self) -> f64 {
        unsafe {
            let lo = V2(std::arch::x86_64::_mm256_castpd256_pd128(self.0));
            let hi = V2(std::arch::x86_64::_mm256_extractf128_pd::<1>(self.0));
            lo.sum_pair(hi)
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2_fma() -> bool {
    static AVX2_FMA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX2_FMA.get_or_init(|| {
        !sse2_baseline()
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
fn avx() -> bool {
    static AVX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX.get_or_init(|| !sse2_baseline() && std::is_x86_feature_detected!("avx"))
}

#[cfg(target_arch = "x86_64")]
pub fn sse2_baseline() -> bool {
    static BASELINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BASELINE.get_or_init(|| std::env::var_os("RSDAG_SSE2").is_some())
}

/// `fn $name` running `$imp::<Avx<true>>` compiled for AVX2+FMA where
/// [`avx2_fma`] holds, `$imp::<Avx<false>>` compiled for AVX where [`avx`]
/// holds, and `$imp::<Pair>` otherwise. `$imp` and everything it calls
/// inline into it, so the whole kernel is one wide function. A closure does
/// not inherit the feature: one holding a [`Quad`] operation would call
/// every wide intrinsic out of line, so none does.
macro_rules! entry {
    ($(#[$m:meta])* fn $name:ident<$($g:ident: $b:path),*>($($a:ident: $t:ty),*) $(-> $r:ty)? = $imp:ident) => {
        $(#[$m])*
        pub(crate) fn $name<$($g: $b),*>($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            if avx2_fma() {
                #[target_feature(enable = "avx2,fma")]
                fn wide_fma<$($g: $b),*>($($a: $t),*) $(-> $r)? {
                    $imp::<Avx<true>, $($g),*>($($a),*)
                }
                // SAFETY: the CPU has AVX2 and FMA.
                unsafe {
                    return wide_fma($($a),*);
                }
            }
            #[cfg(target_arch = "x86_64")]
            if avx() {
                #[target_feature(enable = "avx")]
                fn wide<$($g: $b),*>($($a: $t),*) $(-> $r)? {
                    $imp::<Avx<false>, $($g),*>($($a),*)
                }
                // SAFETY: the CPU has AVX.
                unsafe {
                    return wide($($a),*);
                }
            }
            $imp::<Pair, $($g),*>($($a),*)
        }
    };
}

entry!(
    /// [`crate::semantics::dot_slice`].
    fn dot<>(a: &[f64], b: &[f64]) -> f64 = dot_q
);
entry!(
    /// [`gemv`] with every row stored through `st(row, value)`.
    fn gemv_with<F: FnMut(usize, f64)>(a: &[f64], x: &[f64], m: usize, n: usize, st: F) = gemv_q
);
entry!(
    /// [`gemm`] with every entry stored through `st(index, value)`.
    fn gemm_with<F: FnMut(usize, f64)>(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, st: F) = gemm_q
);
#[inline(always)]
fn finish<Q: Quad>(acc: Q, a: &[f64], b: &[f64], from: usize) -> f64 {
    let mut s = acc.sum4();
    for l in from..a.len() {
        s = Q::scalar_mul_add(a[l], b[l], s);
    }
    s
}

#[inline(always)]
fn dot_q<Q: Quad>(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    assert!(b.len() >= n, "dot operands of one length");
    let ch = n / LANES;
    if ch == 0 {
        let mut s = 0.0;
        for l in 0..n {
            s = Q::scalar_mul_add(a[l], b[l], s);
        }
        return s;
    }
    let mut acc = Q::zero();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    for c in 0..ch {
        let o = LANES * c;
        // SAFETY: `o + 3 < 4 * ch <= n <= a.len(), b.len()`.
        unsafe { acc = Q::load(pa.add(o)).mul_add(Q::load(pb.add(o)), acc) }
    }
    finish(acc, a, b, ch * LANES)
}

const _: () = assert!(GEMV_ROW_BLOCK == GEMM_ROW_BLOCK);

#[inline(always)]
fn dot_rows4<Q: Quad>(
    a: &[f64],
    row0: usize,
    k: usize,
    x: &[f64],
    ch: usize,
    mut store: impl FnMut(usize, f64),
) {
    let p: [*const f64; GEMV_ROW_BLOCK] = std::array::from_fn(|r| a[(row0 + r) * k..].as_ptr());
    let px = x.as_ptr();
    let mut acc = [Q::zero(); GEMV_ROW_BLOCK];
    for c in 0..ch {
        let o = LANES * c;
        // SAFETY: row `r` starts at `(row0 + r) * k` with `k` elements,
        // `o + 3 < k`; `x` has `k`.
        unsafe {
            let xv = Q::load(px.add(o));
            for (r, ar) in acc.iter_mut().enumerate() {
                *ar = Q::load(p[r].add(o)).mul_add(xv, *ar);
            }
        }
    }
    for (r, &ar) in acc.iter().enumerate() {
        store(r, finish(ar, &a[(row0 + r) * k..][..k], x, ch * LANES));
    }
}

#[inline(always)]
fn gemv_q<Q: Quad, F: FnMut(usize, f64)>(a: &[f64], x: &[f64], m: usize, n: usize, mut st: F) {
    assert!(a.len() >= m * n && x.len() >= n);
    let ch = n / LANES;
    if ch == 0 {
        for r in 0..m {
            st(r, dot_q::<Q>(&a[r * n..][..n], x));
        }
        return;
    }
    let mut i = 0;
    while i + GEMV_ROW_BLOCK <= m {
        dot_rows4::<Q>(a, i, n, x, ch, |r, v| st(i + r, v));
        i += GEMV_ROW_BLOCK;
    }
    for r in i..m {
        st(r, dot_q::<Q>(&a[r * n..][..n], x));
    }
}

pub(crate) fn gemv(a: &[f64], x: &[f64], m: usize, n: usize, out: &mut [f64]) {
    assert!(a.len() >= m * n && x.len() >= n && out.len() >= m);
    gemv_with(a, x, m, n, |i, v| out[i] = v);
}

pub(crate) fn gemm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, out: &mut [f64]) {
    assert!(a.len() >= m * k && b.len() >= n * k && out.len() >= m * n);
    gemm_with(a, b, m, k, n, |i, v| out[i] = v);
}

trait StoreKernel {
    fn run(self, st: impl FnMut(usize, f64));
}

struct GemvKernel<'a> {
    a: &'a [f64],
    x: &'a [f64],
    m: usize,
    n: usize,
}

impl StoreKernel for GemvKernel<'_> {
    fn run(self, st: impl FnMut(usize, f64)) {
        gemv_with(self.a, self.x, self.m, self.n, st);
    }
}

struct GemmKernel<'a> {
    a: &'a [f64],
    b: &'a [f64],
    m: usize,
    k: usize,
    n: usize,
}

impl StoreKernel for GemmKernel<'_> {
    fn run(self, st: impl FnMut(usize, f64)) {
        gemm_with(self.a, self.b, self.m, self.k, self.n, st);
    }
}

fn fold_with(
    len: usize,
    c: Option<&[f64]>,
    codes: &[u32],
    out: &mut [f64],
    kernel: impl StoreKernel,
) {
    use crate::semantics::Fold;
    if len == 0 {
        return;
    }
    let codes = &codes[..len];
    let one_code_for_every_entry = codes.windows(2).all(|w| w[0] == w[1]);
    let f = Fold(codes[0]);
    match (one_code_for_every_entry, f.0 & Fold::KIND, f.is_self(), c) {
        (true, 0, _, _) => kernel.run(|i, v| out[i] = v),
        (true, 3, _, _) => kernel.run(|i, v| out[i] = -v),
        (true, 1, false, Some(c)) => {
            let c = &c[..len];
            kernel.run(|i, v| out[i] = c[i] - v);
        }
        (true, 2, false, Some(c)) => {
            let c = &c[..len];
            kernel.run(|i, v| out[i] = c[i] + v);
        }
        _ if codes.iter().any(|&code| Fold(code).is_self()) => {
            kernel.run(|i, v| out[i] = v);
            crate::semantics::fold_in_place(codes, c, &mut out[..len]);
        }
        _ => kernel.run(|i, v| {
            out[i] = Fold(codes[i]).fold(c.map_or(v, |c| c[i]), v);
        }),
    }
}

pub(crate) fn gemv_fold(
    a: &[f64],
    x: &[f64],
    m: usize,
    n: usize,
    c: Option<&[f64]>,
    codes: &[u32],
    out: &mut [f64],
) {
    if m == 0 {
        return;
    }
    assert!(a.len() >= m * n && x.len() >= n && out.len() >= m);
    fold_with(m, c, codes, out, GemvKernel { a, x, m, n });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_fold(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    c: Option<&[f64]>,
    codes: &[u32],
    out: &mut [f64],
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(a.len() >= m * k && b.len() >= n * k && out.len() >= m * n);
    fold_with(m * n, c, codes, out, GemmKernel { a, b, m, k, n });
}

#[inline(always)]
fn gemm_tile<Q: Quad, const CB: usize, F: FnMut(usize, f64)>(
    a: &[f64],
    b: &[f64],
    pa: [*const f64; GEMM_ROW_BLOCK],
    i: usize,
    j: usize,
    k: usize,
    n: usize,
    ch: usize,
    st: &mut F,
) {
    let pb: [*const f64; CB] = std::array::from_fn(|q| b[(j + q) * k..].as_ptr());
    let mut acc = [[Q::zero(); CB]; GEMM_ROW_BLOCK];
    for c in 0..ch {
        let o = LANES * c;
        // SAFETY: every row has `k` elements and `o + 3 < k`.
        unsafe {
            let bv: [Q; CB] = std::array::from_fn(|q| Q::load(pb[q].add(o)));
            for (r, ar) in acc.iter_mut().enumerate() {
                let av = Q::load(pa[r].add(o));
                for (q, acc_rq) in ar.iter_mut().enumerate() {
                    *acc_rq = av.mul_add(bv[q], *acc_rq);
                }
            }
        }
    }
    for (r, ar) in acc.iter().enumerate() {
        let ra = &a[(i + r) * k..][..k];
        for (q, &aq) in ar.iter().enumerate() {
            st(
                (i + r) * n + j + q,
                finish(aq, ra, &b[(j + q) * k..][..k], ch * LANES),
            );
        }
    }
}

#[inline(always)]
fn gemm_q<Q: Quad, F: FnMut(usize, f64)>(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    mut st: F,
) {
    assert!(a.len() >= m * k && b.len() >= n * k);
    let ch = k / LANES;
    if ch == 0 {
        for r in 0..m {
            for j in 0..n {
                st(r * n + j, dot_q::<Q>(&a[r * k..][..k], &b[j * k..][..k]));
            }
        }
        return;
    }
    let mut j0 = 0;
    while j0 < n {
        let j_end = (j0 + GEMM_COL_PANEL).min(n);
        let mut i = 0;
        while i + GEMM_ROW_BLOCK <= m {
            let pa: [*const f64; GEMM_ROW_BLOCK] =
                std::array::from_fn(|r| a[(i + r) * k..].as_ptr());
            let mut j = j0;
            while j + GEMM_COL_BLOCK <= j_end {
                gemm_tile::<Q, GEMM_COL_BLOCK, F>(a, b, pa, i, j, k, n, ch, &mut st);
                j += GEMM_COL_BLOCK;
            }
            if j + 2 <= j_end {
                gemm_tile::<Q, 2, F>(a, b, pa, i, j, k, n, ch, &mut st);
                j += 2;
            }
            for jj in j..j_end {
                dot_rows4::<Q>(a, i, k, &b[jj * k..][..k], ch, |r, v| {
                    st((i + r) * n + jj, v);
                });
            }
            i += GEMM_ROW_BLOCK;
        }
        for r in i..m {
            for j in j0..j_end {
                st(r * n + j, dot_q::<Q>(&a[r * k..][..k], &b[j * k..][..k]));
            }
        }
        j0 = j_end;
    }
}
