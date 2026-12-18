//! Numerical references and semantics contracts: double-double exp/ln bounds,
//! digamma/trigamma exact values, domain guard NaN propagation, op table
//! invariants, central-difference op derivatives, and SIMD dense kernel folds.

mod common;
use common::constants::{
    CENTRAL_DIFFERENCE_STEP, DIGAMMA_ERROR, FINITE_DIFFERENCE, LN2_LO, POLYGAMMA_MPMATH,
    TRIGAMMA_ERROR,
};
use common::{identical, sym};

use std::collections::HashMap;

use rsdag_graph::node::{BINARY_OPS, UNARY_OPS};
use rsdag_graph::semantics::{
    digamma, dot_slice, elementary_f64, exp_core, exp_guarded, exp_with, gemm, gemv, ln_core,
    ln_guarded, ln_with, rand_stream, reduce_slice, trigamma, unary_f64, MulAdd, Split,
    EXP_AT_LIMIT, EXP_LIMIT, LN_AT_FLOOR, LN_FLOOR,
};
use rsdag_graph::{
    differentiate, gradient, BigRational, BinOp, Elementary, ExprId, Field, Graph, Node, ReduceOp,
    SymbolId, UnaryOp, F64,
};
use rsdag_tape::eval::eval;
use rsdag_tape::{Program, Tape};

const EXP_ULPS: f64 = 0.51;
const EXP_SUBNORMAL_ROUNDED_TWICE_ULPS: f64 = 0.76;
const LN_ULPS: f64 = 0.63;

#[derive(Clone, Copy)]
struct DoubleDouble(f64, f64);

fn two_sum(a: f64, b: f64) -> DoubleDouble {
    let s = a + b;
    let bb = s - a;
    DoubleDouble(s, (a - (s - bb)) + (b - bb))
}
fn two_prod(a: f64, b: f64) -> DoubleDouble {
    let p = a * b;
    DoubleDouble(p, a.mul_add(b, -p))
}
fn dd_add(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
    let s = two_sum(a.0, b.0);
    let t = two_sum(a.1, b.1);
    let s = two_sum(s.0, s.1 + t.0);
    two_sum(s.0, s.1 + t.1)
}
fn dd_mul(a: DoubleDouble, b: DoubleDouble) -> DoubleDouble {
    let p = two_prod(a.0, b.0);
    two_sum(p.0, p.1 + (a.0 * b.1 + a.1 * b.0))
}
fn dd_neg(a: DoubleDouble) -> DoubleDouble {
    DoubleDouble(-a.0, -a.1)
}
fn dd_div_int(t: DoubleDouble, n: f64) -> DoubleDouble {
    let q = t.0 / n;
    let p = two_prod(q, n);
    two_sum(q, (((t.0 - p.0) - p.1) + t.1) / n)
}

const LN2: DoubleDouble = DoubleDouble(std::f64::consts::LN_2, LN2_LO);

fn exp_series(r: DoubleDouble) -> DoubleDouble {
    let (mut term, mut sum) = (DoubleDouble(1.0, 0.0), DoubleDouble(1.0, 0.0));
    for n in 1..=30 {
        term = dd_div_int(dd_mul(term, r), n as f64);
        sum = dd_add(sum, term);
    }
    sum
}

fn exp_ref(x: f64) -> (i32, DoubleDouble) {
    let k = (x / std::f64::consts::LN_2).round();
    let r = dd_add(
        DoubleDouble(x, 0.0),
        dd_neg(dd_mul(DoubleDouble(k, 0.0), LN2)),
    );
    (k as i32, exp_series(r))
}

fn exp_ulps(y: f64, k: i32, v: DoubleDouble) -> f64 {
    let h = k / 2;
    let scaled = y * 2f64.powi(-h) * 2f64.powi(-(k - h));
    let ev = v.0.log2().floor() as i32;
    let d = (scaled - v.0) - v.1;
    let e = (k + ev).max(-1022) - k;
    d.abs() * 2f64.powi(52 - e)
}

fn ln_ref(x: f64) -> DoubleDouble {
    let mut e = x.log2().floor() as i32;
    let mut m = x * 2f64.powi(-e);
    if m > std::f64::consts::SQRT_2 {
        m /= 2.0;
        e += 1;
    }
    let t = m - 1.0;
    let lm = if t.abs() < 1.0 / 16.0 {
        let (mut p, mut sum) = (DoubleDouble(1.0, 0.0), DoubleDouble(0.0, 0.0));
        for n in 1..=40 {
            p = dd_mul(p, DoubleDouble(t, 0.0));
            let term = dd_div_int(p, n as f64);
            sum = dd_add(sum, if n % 2 == 1 { term } else { dd_neg(term) });
        }
        sum
    } else {
        let y = m.ln();
        let ey = exp_series(DoubleDouble(-y, 0.0));
        dd_add(
            DoubleDouble(y, 0.0),
            dd_add(dd_mul(DoubleDouble(m, 0.0), ey), DoubleDouble(-1.0, 0.0)),
        )
    };
    dd_add(dd_mul(DoubleDouble(e as f64, 0.0), LN2), lm)
}

fn ln_ulps(y: f64, l: DoubleDouble) -> f64 {
    let e = l.0.abs().log2().floor() as i32;
    ((y - l.0) - l.1).abs() * 2f64.powi(52 - e)
}

fn xorshift_uniforms(mut s: u64) -> impl FnMut() -> f64 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn check_exp<M: MulAdd>(how: &str) {
    let mut u = xorshift_uniforms(0x9E37_79B9_7F4A_7C15);
    let (mut normal, mut subnormal) = (0.0f64, 0.0f64);
    for _ in 0..100_000 {
        for x in [
            -708.3 + u() * (EXP_LIMIT + 708.3),
            -40.0 + 80.0 * u(),
            (u() - 0.5) * 10f64.powf(-12.0 * u()),
        ] {
            let (k, v) = exp_ref(x);
            normal = normal.max(exp_ulps(exp_with::<M>(x), k, v));
        }
        let x = -745.13 + u() * (745.13 - 708.4);
        let (k, v) = exp_ref(x);
        subnormal = subnormal.max(exp_ulps(exp_with::<M>(x), k, v));
    }
    assert!(normal < EXP_ULPS, "exp {how}: {normal} ulps");
    assert!(
        subnormal < EXP_SUBNORMAL_ROUNDED_TWICE_ULPS,
        "exp {how}, subnormal: {subnormal} ulps"
    );
}

fn check_ln<M: MulAdd>(how: &str) {
    let mut u = xorshift_uniforms(0xD1B5_4A32_D192_ED03);
    let mut worst = 0.0f64;
    for _ in 0..100_000 {
        for x in [
            10f64.powf(-30.0 + 338.0 * u()),
            1.0 + (u() - 0.5) / 4.0,
            1.0 + (u() - 0.5) * 10f64.powf(-15.0 * u()),
        ] {
            if x != 1.0 {
                worst = worst.max(ln_ulps(ln_with::<M>(x), ln_ref(x)));
            }
        }
    }
    assert!(worst < LN_ULPS, "ln {how}: {worst} ulps");
}

#[test]
fn exp_and_ln_are_within_stated_error_and_special_values() {
    check_exp::<Split>("unfused");
    check_ln::<Split>("unfused");
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        check_exp::<rsdag_graph::semantics::Fused>("fused");
        check_ln::<rsdag_graph::semantics::Fused>("fused");
    }
    assert_eq!(exp_core(0.0), 1.0);
    assert_eq!(exp_core(-0.0), 1.0);
    assert_eq!(ln_core(1.0), 0.0);
    assert_eq!(ln_core(f64::INFINITY), f64::INFINITY);
    assert!(exp_core(f64::NAN).is_nan() && ln_core(f64::NAN).is_nan());
    assert_eq!(exp_core(f64::NEG_INFINITY), 0.0);
    assert_eq!(exp_core(-800.0), 0.0);
    assert_eq!(exp_core(f64::MIN_POSITIVE.ln() - 40.0), 0.0);
    assert_eq!(exp_guarded(EXP_LIMIT + 1.0), EXP_AT_LIMIT * 2.0);
    assert_eq!(exp_guarded(f64::INFINITY), f64::INFINITY);
    for x in [
        0.0,
        -0.0,
        -1.0,
        5e-324,
        f64::MIN_POSITIVE,
        LN_FLOOR,
        f64::NEG_INFINITY,
    ] {
        assert_eq!(ln_guarded(x), LN_AT_FLOOR, "ln({x:e})");
    }
    assert!(ln_guarded(f64::NAN).is_nan() && exp_guarded(f64::NAN).is_nan());
    let (k, v) = exp_ref(EXP_LIMIT);
    assert!(exp_ulps(EXP_AT_LIMIT, k, v) <= 0.5);
    assert!(ln_ulps(LN_AT_FLOOR, ln_ref(LN_FLOOR)) <= 0.5);
}

#[test]
fn digamma_and_trigamma_reference_and_totality() {
    for x in [f64::NEG_INFINITY, -1e300, -1e17, -3.0, 0.0, f64::NAN] {
        let _ = (digamma(x), trigamma(x));
    }
    assert!(digamma(f64::NEG_INFINITY).is_nan() && digamma(-3.0).is_nan());
    assert_eq!(trigamma(-3.0), f64::INFINITY);
    assert_eq!(digamma(f64::INFINITY), f64::INFINITY);
    assert_eq!(trigamma(f64::INFINITY), 0.0);
    let scale = |f: fn(f64) -> f64, x: f64, value: f64| {
        1.0 + value.abs() + if x <= 0.0 { f(1.0 - x).abs() } else { 0.0 }
    };
    for (x, psi, psi1) in POLYGAMMA_MPMATH {
        let (a, b) = (digamma(x), trigamma(x));
        assert!((a - psi).abs() <= DIGAMMA_ERROR * scale(digamma, x, psi));
        assert!((b - psi1).abs() <= TRIGAMMA_ERROR * scale(trigamma, x, psi1));
    }
}

#[test]
fn nan_passes_guards_and_derivatives_and_powers_stay_in_range() {
    for op in [UnaryOp::Exp, UnaryOp::Ln, UnaryOp::Sqrt] {
        assert!(unary_f64(op, f64::NAN).is_nan(), "{op:?}");
    }
    assert_eq!(unary_f64(UnaryOp::Ln, 0.0), LN_FLOOR.ln());
    assert_eq!(unary_f64(UnaryOp::Ln, -3.0), LN_FLOOR.ln());
    assert_eq!(unary_f64(UnaryOp::Sqrt, -1.0), 0.0);
    assert_eq!(unary_f64(UnaryOp::Sqrt, -0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(unary_f64(UnaryOp::Sqrt, 4.0), 2.0);

    let mut g: Graph<F64> = Graph::new();
    let (x, xs) = sym(&mut g, "x");
    let (_, ys) = sym(&mut g, "y");
    let mut roots = Vec::new();
    for op in [UnaryOp::Exp, UnaryOp::Ln, UnaryOp::Sqrt] {
        let v = g.unary(op, x);
        roots.push(v);
        roots.push(differentiate(&mut g, v, xs));
    }
    let tape = Tape::compile(&g, &roots, &[xs], &rsdag_tape::Cache::new());
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&[f64::NAN], &mut w, &mut o);
    assert!(o.iter().all(|v| v.is_nan()));
    tape.eval(&[-2.0], &mut w, &mut o);
    assert_eq!(o[3], 0.0);
    assert_eq!(o[5], 0.0);
    let tape = Tape::compile(&g, &roots, &[ys, xs], &rsdag_tape::Cache::new());
    tape.eval(&[1.0], &mut w, &mut o);
    assert!(o.iter().all(|v| v.is_nan()));

    let big = g.pow_i(x, 1 << 40);
    assert!(matches!(g.node(big), Node::Binary(BinOp::Powf, ..)));
    let p = g.pow_i(x, 1 << 20);
    let pp = g.pow_i(p, 1 << 20);
    assert!(matches!(*g.node(pp), Node::Pow(b, n) if b == p && n == 1 << 20));
    let tape = Tape::compile(&g, &[big, pp], &[xs], &rsdag_tape::Cache::new());
    tape.eval(&[1.0], &mut w, &mut o);
    assert_eq!(o, vec![1.0, 1.0]);
    tape.eval(&[0.5], &mut w, &mut o);
    assert_eq!(o, vec![0.0, 0.0]);

    let mut q: Graph<BigRational> = Graph::new();
    let three = q.konst_int(3);
    let e = q.pow_i(three, 1_000_000);
    assert!(matches!(q.node(e), Node::Pow(..)));
    let neg_one = q.konst_int(-1);
    let odd_pow = q.pow_i(neg_one, 1_000_001);
    assert!(q.const_f64(odd_pow).is_some());
}

#[test]
fn op_tables_names_roughness_and_rand_stream() {
    for (i, spec) in UNARY_OPS.iter().enumerate() {
        assert_eq!(spec.op as usize, i);
        assert_eq!(spec.op.spec().name, spec.name);
        assert_eq!(UnaryOp::from_code(spec.op.code()), spec.op);
        assert!(!spec.name.is_empty());
    }
    for (i, spec) in BINARY_OPS.iter().enumerate() {
        assert_eq!(spec.op as usize, i);
        assert_eq!(BinOp::from_code(spec.op.code()), spec.op);
    }
    assert_eq!(UNARY_OPS.len(), UnaryOp::RandUniform as usize + 1);
    assert_eq!(BINARY_OPS.len(), BinOp::FloorMod as usize + 1);
    let mut names: Vec<&str> = UNARY_OPS.iter().map(|s| s.name).collect();
    names.sort_unstable();
    let n = names.len();
    names.dedup();
    assert_eq!(names.len(), n);
    for op in [
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::Round,
        UnaryOp::Trunc,
        UnaryOp::Sign,
        UnaryOp::Abs,
        UnaryOp::RandUniform,
    ] {
        assert!(!op.is_smooth());
    }
    assert!(!BinOp::RandStream.is_smooth() && !BinOp::Mod.is_smooth());
    for op in [UnaryOp::Exp, UnaryOp::Sin, UnaryOp::Erf, UnaryOp::Lgamma] {
        assert!(op.is_smooth());
    }
    let all_names = UNARY_OPS
        .iter()
        .map(|s| s.name)
        .chain(BINARY_OPS.iter().map(|s| s.name))
        .chain(["pow", "min", "max"]);
    for name in all_names {
        let f = Elementary::from_name(name).expect("known name");
        let mut g: Graph = Graph::new();
        let args: Vec<ExprId> = (0..f.arity()).map(|k| g.sym(&format!("a{k}"))).collect();
        let e = g.elementary(f, &args);
        let at = [0.7, 0.3];
        let env = (0..f.arity())
            .map(|k| (g.as_symbol(args[k]).unwrap(), at[k]))
            .collect();
        let want = elementary_f64(f, &at[..f.arity()]);
        let got = eval(&g, &[e], &env)[0];
        assert!(got == want || (got.is_nan() && want.is_nan()), "{name}");
    }
    assert_eq!(Elementary::from_name("nope"), None);

    let n = 20_000;
    let a: Vec<f64> = (0..n).map(|k| rand_stream(52924.0, k as f64)).collect();
    let b: Vec<f64> = (0..n).map(|k| rand_stream(52925.0, k as f64)).collect();
    assert_eq!(rand_stream(52924.0, 7.0), a[7]);
    assert!(a.iter().all(|&u| (0.0..1.0).contains(&u)));
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (ma, mb) = (mean(&a), mean(&b));
    let var = a.iter().map(|u| (u - ma).powi(2)).sum::<f64>() / n as f64;
    let cov = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - ma) * (y - mb))
        .sum::<f64>()
        / n as f64;
    let lag = a.windows(2).map(|w| (w[0] - ma) * (w[1] - ma)).sum::<f64>() / n as f64;
    let s = 5.0 / (n as f64).sqrt();
    assert!((ma - 0.5).abs() < 0.29 * s);
    assert!((var - 1.0 / 12.0).abs() < 0.075 * s);
    assert!(cov.abs() < s / 12.0 && lag.abs() < s / 12.0);
    assert_ne!(rand_stream(3.0, 5.0), rand_stream(5.0, 3.0));
}

#[test]
fn every_smooth_op_derivative_matches_central_difference() {
    let check = |name: &str, ctx: &mut Graph<BigRational>, f: ExprId, point: &[(SymbolId, f64)]| {
        let wrt: Vec<SymbolId> = point.iter().map(|&(s, _)| s).collect();
        let reverse = gradient(ctx, f, &wrt);
        let forward: Vec<ExprId> = wrt.iter().map(|&s| differentiate(ctx, f, s)).collect();
        let mut env: HashMap<SymbolId, f64> = point.iter().copied().collect();
        let h = CENTRAL_DIFFERENCE_STEP;
        for (k, &(s, x)) in point.iter().enumerate() {
            env.insert(s, x + h);
            let up = eval(ctx, &[f], &env)[0];
            env.insert(s, x - h);
            let down = eval(ctx, &[f], &env)[0];
            env.insert(s, x);
            let central = (up - down) / (2.0 * h);
            for (mode, d) in [("forward", forward[k]), ("reverse", reverse[k])] {
                let analytic = eval(ctx, &[d], &env)[0];
                assert!(
                    (analytic - central).abs() <= FINITE_DIFFERENCE * (1.0 + analytic.abs()),
                    "{name} {mode} d/d{k}: {analytic} vs {central}"
                );
            }
        }
    };
    for op in UNARY_OPS.iter().map(|s| s.op).filter(|&op| op.is_smooth()) {
        let mut ctx: Graph<BigRational> = Graph::new();
        let x = ctx.sym("x");
        let f = ctx.unary(op, x);
        let xs = ctx.symbol_id("x");
        let pt = if matches!(
            op,
            UnaryOp::Tan | UnaryOp::Asin | UnaryOp::Acos | UnaryOp::Atanh
        ) {
            0.5
        } else {
            1.5
        };
        check(&format!("{op:?}"), &mut ctx, f, &[(xs, pt)]);
    }
    for op in [
        BinOp::Powf,
        BinOp::Mod,
        BinOp::FloorDiv,
        BinOp::FloorMod,
        BinOp::Atan2,
        BinOp::Hypot,
    ] {
        let mut ctx: Graph<BigRational> = Graph::new();
        let (a, b) = (ctx.sym("a"), ctx.sym("b"));
        let f = ctx.binary(op, a, b);
        let pt = [(ctx.symbol_id("a"), 1.5), (ctx.symbol_id("b"), 0.7)];
        check(&format!("{op:?}"), &mut ctx, f, &pt);
    }
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let f = ctx.pow_i(x, 3);
    let xs = ctx.symbol_id("x");
    check("pow_i", &mut ctx, f, &[(xs, 1.5)]);
}

#[test]
fn simd_dense_kernels_match_fold_reference() {
    let values = |rng: &mut rsdag_synth::Rng, len: usize| -> Vec<f64> {
        (0..len)
            .map(|_| (rng.val() - 0.5) * 10f64.powi((rng.val() * 8.0) as i32 - 4))
            .collect()
    };
    let mut rng = rsdag_synth::Spec::new(3).rng();
    for n in 0..70 {
        let (a, b) = (values(&mut rng, n), values(&mut rng, n));
        let got = dot_slice(&a, &b);
        if !rsdag_graph::semantics::fused() {
            let products: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
            assert_eq!(
                got.to_bits(),
                reduce_slice(ReduceOp::Sum, &products).to_bits(),
                "dot n={n}"
            );
        } else {
            let mut exact = BigRational::zero();
            let mut abs_sum = BigRational::zero();
            for (&x, &y) in a.iter().zip(&b) {
                let p = BigRational::from_f64(x).unwrap() * BigRational::from_f64(y).unwrap();
                let ap = if p < BigRational::zero() {
                    p.neg()
                } else {
                    p.clone()
                };
                abs_sum += ap;
                exact += p;
            }
            let nu = BigRational::from_i64(n as i64) * BigRational::from_ratio(1, 1 << 53);
            let bound = (nu.clone() / (BigRational::one() - nu)) * abs_sum;
            let diff = BigRational::from_f64(got).unwrap() - exact;
            let err = if diff < BigRational::zero() {
                diff.neg()
            } else {
                diff
            };
            assert!(err <= bound, "dot n={n}: got={got:e}");
        }
    }
    for (m, n) in (0..11)
        .flat_map(|m| (0..13).map(move |n| (m, n)))
        .chain([(37, 129), (100, 100)])
    {
        let (a, x) = (values(&mut rng, m * n), values(&mut rng, n));
        let mut y = vec![0.0; m];
        gemv(&a, &x, m, n, &mut y);
        let rows: Vec<f64> = (0..m).map(|i| dot_slice(&a[i * n..][..n], &x)).collect();
        assert!(identical(&y, &rows), "gemv {m}x{n}");
    }
    let shapes = (0..7)
        .flat_map(|m| (0..18).flat_map(move |k| (0..10).map(move |n| (m, k, n))))
        .chain([
            (9, 33, 7),
            (16, 64, 16),
            (33, 17, 6),
            (5, 16, 64),
            (3, 8, 128),
        ]);
    for (m, k, n) in shapes {
        let (a, b) = (values(&mut rng, m * k), values(&mut rng, n * k));
        let mut c = vec![0.0; m * n];
        gemm(&a, &b, m, k, n, &mut c);
        let entries: Vec<f64> = (0..m * n)
            .map(|e| dot_slice(&a[e / n * k..][..k], &b[e % n * k..][..k]))
            .collect();
        assert!(identical(&c, &entries), "gemm {m}x{k}x{n}");
    }
}
