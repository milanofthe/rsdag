//! The dense kernels behind [`crate::semantics`]. The dot-fold kernels
//! (four accumulators, merged as `(0 + 1) + (2 + 3)`, then the tail in
//! order: the fold of [`crate::semantics::reduce_slice`] over the
//! products) are written once over a four-lane vector [`Quad`] whose lane
//! `l` is accumulator `l`. Every product and every sum rounds once, nothing
//! is fused, so no result depends on the vector width.
//!
//! A `Quad` is one 256-bit AVX register on x86-64 CPUs that have AVX
//! (detected at run time), else a pair of two-lane vectors: NEON on
//! AArch64, SSE2 on x86-64, two scalars elsewhere. `RSDAG_SSE2` set in the
//! environment keeps x86-64 to SSE2 (here and in the JIT), so both paths
//! can be tested on one machine.

use crate::constants::{FOLD_LANES, GEMM_COL_BLOCK, GEMM_ROW_BLOCK, GEMV_ROW_BLOCK};

const LANES: usize = FOLD_LANES;

trait Quad: Copy {
    fn splat(v: f64) -> Self;
    /// # Safety
    /// `p` points at four readable `f64`.
    unsafe fn load(p: *const f64) -> Self;
    /// # Safety
    /// `p` points at four writable `f64`.
    unsafe fn store(self, p: *mut f64);
    fn add(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    #[inline(always)]
    fn zero() -> Self {
        Self::splat(0.0)
    }
    #[inline(always)]
    fn lanes(self) -> [f64; LANES] {
        let mut v = [0.0; LANES];
        // SAFETY: `v` holds four.
        unsafe { self.store(v.as_mut_ptr()) };
        v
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
    unsafe fn store(self, p: *mut f64) {
        std::arch::aarch64::vst1q_f64(p, self.0)
    }
    #[inline(always)]
    fn add(self, o: V2) -> V2 {
        unsafe { V2(std::arch::aarch64::vaddq_f64(self.0, o.0)) }
    }
    #[inline(always)]
    fn mul(self, o: V2) -> V2 {
        unsafe { V2(std::arch::aarch64::vmulq_f64(self.0, o.0)) }
    }
}

#[cfg(target_arch = "x86_64")]
// SAFETY: SSE2 is part of the base architecture, and loads and stores are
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
    unsafe fn store(self, p: *mut f64) {
        std::arch::x86_64::_mm_storeu_pd(p, self.0)
    }
    #[inline(always)]
    fn add(self, o: V2) -> V2 {
        unsafe { V2(std::arch::x86_64::_mm_add_pd(self.0, o.0)) }
    }
    #[inline(always)]
    fn mul(self, o: V2) -> V2 {
        unsafe { V2(std::arch::x86_64::_mm_mul_pd(self.0, o.0)) }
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
    unsafe fn store(self, p: *mut f64) {
        *p = self.0[0];
        *p.add(1) = self.0[1];
    }
    #[inline(always)]
    fn add(self, o: V2) -> V2 {
        V2([self.0[0] + o.0[0], self.0[1] + o.0[1]])
    }
    #[inline(always)]
    fn mul(self, o: V2) -> V2 {
        V2([self.0[0] * o.0[0], self.0[1] * o.0[1]])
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
    unsafe fn store(self, p: *mut f64) {
        self.0.store(p);
        self.1.store(p.add(2));
    }
    #[inline(always)]
    fn add(self, o: Pair) -> Pair {
        Pair(self.0.add(o.0), self.1.add(o.1))
    }
    #[inline(always)]
    fn mul(self, o: Pair) -> Pair {
        Pair(self.0.mul(o.0), self.1.mul(o.1))
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx(std::arch::x86_64::__m256d);

#[cfg(target_arch = "x86_64")]
// SAFETY: an `Avx` is only made inside the AVX instances of `entry!`, which
// run after `avx()` found that the CPU has AVX, and loads and stores are the
// caller's contract.
impl Quad for Avx {
    #[inline(always)]
    fn splat(v: f64) -> Avx {
        unsafe { Avx(std::arch::x86_64::_mm256_set1_pd(v)) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> Avx {
        Avx(std::arch::x86_64::_mm256_loadu_pd(p))
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f64) {
        std::arch::x86_64::_mm256_storeu_pd(p, self.0)
    }
    #[inline(always)]
    fn add(self, o: Avx) -> Avx {
        unsafe { Avx(std::arch::x86_64::_mm256_add_pd(self.0, o.0)) }
    }
    #[inline(always)]
    fn mul(self, o: Avx) -> Avx {
        unsafe { Avx(std::arch::x86_64::_mm256_mul_pd(self.0, o.0)) }
    }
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

/// `fn $name` running `$imp::<Avx>` compiled for AVX where [`avx`] holds,
/// `$imp::<Pair>` otherwise. `$imp` and everything it calls inline into
/// it, so the whole kernel is one AVX function. A closure does not inherit
/// the feature: one holding a [`Quad`] operation would call every AVX
/// intrinsic out of line, so none does.
macro_rules! entry {
    ($(#[$m:meta])* fn $name:ident<$($g:ident: $b:path),*>($($a:ident: $t:ty),*) $(-> $r:ty)? = $imp:ident) => {
        $(#[$m])*
        pub(crate) fn $name<$($g: $b),*>($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            if avx() {
                #[target_feature(enable = "avx")]
                fn wide<$($g: $b),*>($($a: $t),*) $(-> $r)? {
                    $imp::<Avx, $($g),*>($($a),*)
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
    /// [`crate::semantics::gemv`]: four rows at a time, the
    /// vector loaded once per chunk for all four.
    fn gemv<>(a: &[f64], x: &[f64], m: usize, n: usize, out: &mut [f64]) = gemv_q
);
entry!(
    /// [`gemm`] with every entry stored through `st(index, value)`.
    fn gemm_with<F: FnMut(usize, f64)>(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, st: F) = gemm_q
);
#[inline(always)]
fn finish<Q: Quad>(acc: Q, a: &[f64], b: &[f64], from: usize) -> f64 {
    let [l0, l1, l2, l3] = acc.lanes();
    let mut s = (l0 + l1) + (l2 + l3);
    for l in from..a.len() {
        s += a[l] * b[l];
    }
    s
}

#[inline(always)]
fn dot_q<Q: Quad>(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    assert!(b.len() >= n, "dot operands of one length");
    let ch = n / LANES;
    let mut acc = Q::zero();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    for c in 0..ch {
        let o = LANES * c;
        // SAFETY: `o + 3 < 4 * ch <= n <= a.len(), b.len()`.
        unsafe { acc = acc.add(Q::load(pa.add(o)).mul(Q::load(pb.add(o)))) }
    }
    finish(acc, a, b, ch * LANES)
}

#[inline(always)]
fn gemv_q<Q: Quad>(a: &[f64], x: &[f64], m: usize, n: usize, out: &mut [f64]) {
    assert!(a.len() >= m * n && x.len() >= n && out.len() >= m);
    let ch = n / LANES;
    let px = x.as_ptr();
    let mut i = 0;
    while i + GEMV_ROW_BLOCK <= m {
        let p: [*const f64; GEMV_ROW_BLOCK] = std::array::from_fn(|r| a[(i + r) * n..].as_ptr());
        let mut acc = [Q::zero(); GEMV_ROW_BLOCK];
        for c in 0..ch {
            let o = LANES * c;
            // SAFETY: row `r` starts at `(i + r) * n` with `n` elements,
            // `o + 3 < n`; `x` has `n`.
            unsafe {
                let xv = Q::load(px.add(o));
                for (r, ar) in acc.iter_mut().enumerate() {
                    *ar = ar.add(Q::load(p[r].add(o)).mul(xv));
                }
            }
        }
        for (r, &ar) in acc.iter().enumerate() {
            out[i + r] = finish(ar, &a[(i + r) * n..][..n], x, ch * LANES);
        }
        i += GEMV_ROW_BLOCK;
    }
    for r in i..m {
        out[r] = dot_q::<Q>(&a[r * n..][..n], x);
    }
}

pub(crate) fn gemm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, out: &mut [f64]) {
    assert!(a.len() >= m * k && b.len() >= n * k && out.len() >= m * n);
    gemm_with(a, b, m, k, n, |i, v| out[i] = v);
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
    use crate::semantics::Fold;
    assert!(a.len() >= m * k && b.len() >= n * k && out.len() >= m * n);
    let codes = &codes[..m * n];
    let one_code_for_every_entry = codes.windows(2).all(|w| w[0] == w[1]);
    let f = Fold(codes[0]);
    match (one_code_for_every_entry, f.0 & Fold::KIND, f.is_self(), c) {
        (true, 0, _, _) => gemm_with(a, b, m, k, n, |i, v| out[i] = v),
        (true, 3, _, _) => gemm_with(a, b, m, k, n, |i, v| out[i] = -v),
        (true, 1, false, Some(c)) => {
            let c = &c[..m * n];
            gemm_with(a, b, m, k, n, |i, v| out[i] = c[i] - v)
        }
        (true, 2, false, Some(c)) => {
            let c = &c[..m * n];
            gemm_with(a, b, m, k, n, |i, v| out[i] = c[i] + v)
        }
        _ if codes.iter().any(|&code| Fold(code).is_self()) => {
            gemm_with(a, b, m, k, n, |i, v| out[i] = v);
            crate::semantics::fold_in_place(codes, c, out);
        }
        _ => gemm_with(a, b, m, k, n, |i, v| {
            out[i] = Fold(codes[i]).fold(c.map_or(v, |c| c[i]), v)
        }),
    }
}

const _: () = assert!(GEMM_COL_BLOCK == 2);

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
    let mut i = 0;
    while i + GEMM_ROW_BLOCK <= m {
        let pa: [*const f64; GEMM_ROW_BLOCK] = std::array::from_fn(|r| a[(i + r) * k..].as_ptr());
        let mut j = 0;
        while j + GEMM_COL_BLOCK <= n {
            let pb0 = b[j * k..].as_ptr();
            let pb1 = b[(j + 1) * k..].as_ptr();
            let mut acc = [[Q::zero(); GEMM_COL_BLOCK]; GEMM_ROW_BLOCK];
            for c in 0..ch {
                let o = LANES * c;
                // SAFETY: every row has `k` elements and `o + 3 < k`.
                unsafe {
                    let b0 = Q::load(pb0.add(o));
                    let b1 = Q::load(pb1.add(o));
                    for (r, ar) in acc.iter_mut().enumerate() {
                        let av = Q::load(pa[r].add(o));
                        ar[0] = ar[0].add(av.mul(b0));
                        ar[1] = ar[1].add(av.mul(b1));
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
            j += GEMM_COL_BLOCK;
        }
        for r in 0..GEMM_ROW_BLOCK {
            for jj in j..n {
                st(
                    (i + r) * n + jj,
                    dot_q::<Q>(&a[(i + r) * k..][..k], &b[jj * k..][..k]),
                );
            }
        }
        i += GEMM_ROW_BLOCK;
    }
    for r in i..m {
        for j in 0..n {
            st(r * n + j, dot_q::<Q>(&a[r * k..][..k], &b[j * k..][..k]));
        }
    }
}
