//! Arithmetic edge cases, integer powers, single-rounding quotients, min/max
//! reductions, and dense product / scatter-sum / folded kernels natively.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::{cells, exp_ln_device, identical, same_bits, sym};

use rsdag_graph::{
    differentiate, gradient, BinOp, ExprId, Graph, OutputRole, ParamRole, Placement, ReduceOp,
    Scope, SymbolId, UnaryOp, F64,
};
use rsdag_jit::{Lanes, NativeTape, Options};
use rsdag_tape::tape::Op;
use rsdag_tape::{Cache, Program, Tape};

fn check_2d(g: &mut Graph<F64>, roots: &[ExprId], cases: &[([f64; 2], &[f64])], tolerance: f64) {
    let symbols = [g.symbol_id("x"), g.symbol_id("y")];
    let tape = Tape::compile(g, roots, &symbols, &Cache::new());
    let native = NativeTape::compile(&tape).unwrap();
    for &(input, expected) in cases {
        let (mut w, mut out, mut jit) = (Vec::new(), Vec::new(), Vec::new());
        tape.eval(&input, &mut w, &mut out);
        native.eval(&input, &mut w, &mut jit);
        assert!(identical(&out, &jit), "{input:?}: {out:?} vs {jit:?}");
        assert_eq!(out.len(), roots.len());
        for (&a, &b) in out.iter().zip(expected) {
            assert!(
                a.to_bits() == b.to_bits()
                    || (tolerance > 0.0 && b != 0.0 && (a / b - 1.).abs() <= tolerance),
                "{input:?}: {out:?} vs {expected:?}"
            );
        }
    }
}

fn partials(g: &mut Graph<F64>, f: ExprId, s: &str) -> [ExprId; 2] {
    let id = g.symbol_id(s);
    [differentiate(g, f, id), gradient(g, f, &[id])[0]]
}

#[test]
fn python_divmod_with_and_without_a_shared_reciprocal() {
    let mut g = Graph::<F64>::new();
    let (x, y) = (g.sym("x"), g.sym("y"));
    let roots = [g.floordiv(x, y), g.floormod(x, y), g.recip(y)];
    for roots in [&roots[..2], &roots[..]] {
        check_2d(
            &mut g,
            roots,
            &[
                ([49., 49.], &[1., 0.]),
                ([1., 0.1], &[9., 0.09999999999999995]),
                ([-1., 0.1], &[-10., 5.551115123125783e-17]),
                ([1., -0.1], &[-10., -5.551115123125783e-17]),
                ([-1., -0.1], &[9., -0.09999999999999995]),
                ([4., -2.], &[-2., -0.]),
                ([0., -2.], &[-0., -0.]),
            ],
            0.0,
        );
    }
    let four = g.konst_int(4);
    let minus_two = g.konst_int(-2);
    let constant = g.floormod(four, minus_two);
    check_2d(&mut g, &[constant], &[([0., 0.], &[-0.])], 0.0);
}

#[test]
fn power_uses_the_logarithm_of_the_base_below_the_ln_floor() {
    let mut g = Graph::<F64>::new();
    let (x, y) = (g.sym("x"), g.sym("y"));
    let f = g.binary(BinOp::Powf, x, y);
    let roots = partials(&mut g, f, "y");
    check_2d(
        &mut g,
        &roots,
        &[([1e-100, 0.], &[1e-100_f64.ln(); 2]), ([0., 2.], &[0., 0.])],
        4. * f64::EPSILON,
    );
}

#[test]
fn atan2_partials_scale_inversely_with_radius() {
    let mut g = Graph::<F64>::new();
    let (x, y) = (g.sym("x"), g.sym("y"));
    let f = g.binary(BinOp::Atan2, x, y);
    let roots = [partials(&mut g, f, "x"), partials(&mut g, f, "y")].concat();
    for v in [1e-200, 1e200] {
        let d = 0.5 / v;
        check_2d(
            &mut g,
            &roots,
            &[([v, v], &[d, d, -d, -d])],
            8. * f64::EPSILON,
        );
    }
}

#[test]
fn extrema_skip_nan_and_keep_the_first_tie() {
    let mut g = Graph::<F64>::new();
    let (x, y) = (g.sym("x"), g.sym("y"));
    let log = g.unary(UnaryOp::Log2, x);
    for op in [ReduceOp::Min, ReduceOp::Max] {
        let f = g.reduce(op, vec![log, y]);
        let mut roots = vec![f];
        roots.extend(partials(&mut g, f, "y"));
        check_2d(
            &mut g,
            &roots,
            &[([-1., 2.], &[2., 1., 1.]), ([4., 2.], &[2., 0., 0.])],
            0.0,
        );
    }
}

#[test]
fn integer_powers_agree_with_the_reference_natively() {
    let xs = [
        f64::from_bits(0x48e7e93a8799be39),
        0.1,
        -3.7,
        1.0 + f64::EPSILON,
        7.25e-200,
        0.0,
        -0.0,
        1.0 - f64::EPSILON,
        -0.999,
        1.7e10,
        f64::INFINITY,
        f64::NAN,
    ];
    let mut g: Graph<F64> = Graph::new();
    let (x, s) = sym(&mut g, "x");
    let ns: Vec<i64> = (-70..=70).filter(|&n| n != 0).collect();
    let roots: Vec<ExprId> = ns.iter().map(|&n| g.pow_i(x, n)).collect();
    let tape = Tape::compile(&g, &roots, &[s], &Cache::new());
    let native = NativeTape::compile(&tape).expect("native code");
    for &v in &xs {
        let (mut w, mut o, mut wn, mut on) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&[v], &mut w, &mut o);
        native.eval(&[v], &mut wn, &mut on);
        for (k, &n) in ns.iter().enumerate() {
            let r = rsdag_graph::semantics::powi_f64(v, n as i32);
            assert!(same_bits(o[k], r), "interpreter {v:e}^{n}");
            assert!(
                same_bits(on[k], r),
                "native {v:e}^{n}: {:e} vs {r:e}",
                on[k]
            );
        }
        assert_eq!(
            rsdag_graph::semantics::powi_f64(v, -1).to_bits(),
            (1.0 / v).to_bits()
        );
        assert_eq!(
            rsdag_graph::semantics::powi_f64(v, 2).to_bits(),
            (v * v).to_bits()
        );
    }
}

const QUOTIENT_PAIRS: [(f64, f64); 12] = [
    (3.0, 10.0),
    (-7.0, 3.0),
    (1e300, 1e-10),
    (1e-300, 1e10),
    (0.0, -2.0),
    (-0.0, 0.0),
    (1.5, 0.0),
    (f64::INFINITY, 3.0),
    (2.0, f64::INFINITY),
    (f64::NAN, 1.0),
    (5e-324, 0.5),
    (0.1, 0.7),
];

fn quotient_sample() -> Vec<(f64, f64)> {
    let (a, b) = QUOTIENT_PAIRS[0];
    assert_ne!(
        (a * (1.0 / b)).to_bits(),
        (a / b).to_bits(),
        "the first pair rounds differently as a product"
    );
    let mut s: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        f64::from_bits((s >> 12) | 0x3FF0_0000_0000_0000) - 1.5
    };
    let mut pairs = QUOTIENT_PAIRS.to_vec();
    pairs.extend((0..500).map(|_| (next() * 1e3, next())));
    pairs
}

#[test]
fn a_quotient_rounds_once_however_its_divisor_was_built() {
    let mut g: Graph<F64> = Graph::new();
    let (x, sx) = sym(&mut g, "x");
    let (y, sy) = sym(&mut g, "y");
    let q = g.div(x, y);
    let y2 = g.pow_i(y, 2);
    let by_power = g.div(x, y2);
    let yy = g.mul(y, y);
    let by_product = g.div(x, yy);
    let tape = Tape::compile(&g, &[q, by_power, by_product], &[sx, sy], &Cache::new());
    let native = NativeTape::compile(&tape).expect("native code");
    let (mut w, mut o) = (Vec::new(), Vec::new());
    for (a, b) in quotient_sample() {
        let want = [a / b, a / (b * b), a / (b * b)];
        tape.eval(&[a, b], &mut w, &mut o);
        for (k, &v) in want.iter().enumerate() {
            assert!(same_bits(o[k], v), "interpreter, root {k} at {a:e}, {b:e}");
        }
        native.eval(&[a, b], &mut w, &mut o);
        for (k, &v) in want.iter().enumerate() {
            assert!(same_bits(o[k], v), "native, root {k} at {a:e}, {b:e}");
        }
    }
}

#[test]
fn a_quotient_in_a_body_rounds_once_in_blocks_and_lanes() {
    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "quotient");
    let a = s.param("a", ParamRole::State { id: 0 });
    let b = s.param("b", ParamRole::State { id: 1 });
    let q = s.div(a, b);
    let mut long = a;
    for _ in 0..16 {
        let t = s.mul(long, b);
        long = s.add(t, a);
    }
    let f = s.close([(q, OutputRole::Plain), (long, OutputRole::Plain)]);
    let pairs = quotient_sample();
    let (mut roots, mut syms, mut x) = (Vec::new(), Vec::new(), Vec::new());
    for (k, &(va, vb)) in pairs.iter().enumerate() {
        let (ea, sa) = sym(&mut g, &format!("a{k}"));
        let (eb, sb) = sym(&mut g, &format!("b{k}"));
        roots.push(g.call(f, 0, &[ea, eb]));
        syms.extend([sa, sb]);
        x.extend([va, vb]);
    }
    let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
    assert!(!tape.bundles().is_empty(), "the instances call the body");
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&x, &mut w, &mut o);
    for lanes in [Lanes::Never, Lanes::Always] {
        let opts = Options {
            lanes,
            ..Options::default()
        };
        let native = NativeTape::compile_opts(&tape, &opts, &[]).expect("native code");
        let (mut wn, mut on) = (Vec::new(), Vec::new());
        native.eval(&x, &mut wn, &mut on);
        for (k, &(va, vb)) in pairs.iter().enumerate() {
            let want = va / vb;
            assert!(same_bits(o[k], want), "interpreter {va:e} / {vb:e}");
            assert!(same_bits(on[k], want), "{lanes:?} {va:e} / {vb:e}");
        }
    }
}

#[test]
fn two_constants_fold_to_their_quotient() {
    let mut g: Graph<F64> = Graph::new();
    for (a, b) in quotient_sample() {
        if a == 0.0 || b == 0.0 || !a.is_finite() || !(a / b).is_finite() {
            continue;
        }
        let (ca, cb) = (g.konst_f64(a), g.konst_f64(b));
        let q = g.div(ca, cb);
        let got = g.const_f64(q).expect("a constant");
        assert!(same_bits(got, a / b), "{a:e} / {b:e}: {got:e}");
    }
}

#[test]
fn min_and_max_match_the_interpreter_with_nans_and_signed_zeros() {
    let values: Vec<Vec<f64>> = vec![
        vec![1.0],
        vec![2.0, -3.0],
        vec![f64::NAN, 1.0],
        vec![1.0, f64::NAN],
        vec![f64::NAN, f64::NAN, 2.0],
        vec![0.0, -0.0],
        vec![-0.0, 0.0],
        vec![3.0, 1.0, 2.0, -7.5, 4.0, 4.0, 0.5],
        (0..20).map(|k| ((k * 7919) % 23) as f64 - 11.0).collect(),
        (0..37)
            .map(|k| {
                if k % 9 == 4 {
                    f64::NAN
                } else {
                    (k as f64).sin()
                }
            })
            .collect(),
    ];
    for op in [ReduceOp::Min, ReduceOp::Max] {
        for vals in &values {
            let n = vals.len();
            let mut g: Graph<F64> = Graph::new();
            let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
            let syms: Vec<SymbolId> = (0..n as u32).map(SymbolId).collect();
            let sines: Vec<ExprId> = xs.iter().map(|&x| g.sin(x)).collect();
            let r1 = g.reduce(op, sines);
            let r2 = g.reduce(op, xs);
            let tape = Tape::compile(&g, &[r1, r2], &syms, &Cache::new());
            let native = NativeTape::compile(&tape).expect("compile");
            let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            tape.eval(vals, &mut w1, &mut o1);
            native.eval(vals, &mut w2, &mut o2);
            assert!(
                identical(&o1, &o2),
                "{op:?} over {vals:?}: {o1:?} vs {o2:?}"
            );
        }
    }
}

#[test]
fn the_gemv_kernel_matches_the_interpreter() {
    for (n, m, computed) in [(8usize, 2usize, 0u8), (40, 3, 0), (12, 1, 1), (16, 2, 2)] {
        let mut g: Graph<F64> = Graph::new();
        let a: Vec<ExprId> = (0..n * n).map(|k| g.sym(&format!("a{k}"))).collect();
        let x: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
        let b: Vec<ExprId> = (0..n * m).map(|k| g.sym(&format!("b{k}"))).collect();
        let u: Vec<ExprId> = (0..m).map(|i| g.sym(&format!("u{i}"))).collect();
        let syms: Vec<SymbolId> = (0..(n * n + n + n * m + m) as u32).map(SymbolId).collect();
        let (a, x) = match computed {
            1 => (
                a.iter().map(|&e| g.exp(e)).collect(),
                x.iter().map(|&e| g.sin(e)).collect(),
            ),
            2 => (a, x.iter().map(|&e| g.sin(e)).collect()),
            _ => (a, x),
        };
        let roots: Vec<ExprId> = (0..n)
            .map(|i| {
                let ax = g.dot(a[i * n..(i + 1) * n].to_vec(), x.clone());
                let bu = g.dot(b[i * m..(i + 1) * m].to_vec(), u.clone());
                g.add(ax, bu)
            })
            .collect();
        let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
        assert!(tape.dump().contains("Gemv"));
        let native = NativeTape::compile(&tape).expect("compile");
        let inputs: Vec<f64> = (0..syms.len())
            .map(|k| 0.03 * (k % 17) as f64 - 0.2)
            .collect();
        let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&inputs, &mut w1, &mut o1);
        native.eval(&inputs, &mut w2, &mut o2);
        assert!(identical(&o1, &o2), "n {n} computed {computed}");
    }
}

#[test]
fn the_gemm_kernel_matches_the_interpreter() {
    for (m, k, n, computed) in [
        (8usize, 5usize, 3usize, false),
        (33, 17, 6, false),
        (9, 4, 2, true),
    ] {
        let mut g: Graph<F64> = Graph::new();
        let a: Vec<ExprId> = (0..m * k).map(|i| g.sym(&format!("a{i}"))).collect();
        let b: Vec<ExprId> = (0..k * n).map(|i| g.sym(&format!("b{i}"))).collect();
        let syms: Vec<SymbolId> = (0..(m * k + k * n) as u32).map(SymbolId).collect();
        let (a, b) = if computed {
            (
                a.iter().map(|&e| g.exp(e)).collect(),
                b.iter().map(|&e| g.sin(e)).collect(),
            )
        } else {
            (a, b)
        };
        let mut roots = Vec::new();
        for i in 0..m {
            for j in 0..n {
                let col: Vec<ExprId> = (0..k).map(|l| b[l * n + j]).collect();
                roots.push(g.dot(a[i * k..(i + 1) * k].to_vec(), col));
            }
        }
        let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
        assert!(tape.dump().contains("Gemm"), "{}", tape.dump());
        let native = NativeTape::compile(&tape).expect("compile");
        let inputs: Vec<f64> = (0..syms.len())
            .map(|i| 0.03 * (i % 17) as f64 - 0.2)
            .collect();
        let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&inputs, &mut w1, &mut o1);
        native.eval(&inputs, &mut w2, &mut o2);
        assert!(identical(&o1, &o2), "m {m} k {k} n {n} computed {computed}");
    }
}

#[test]
fn the_sums_of_a_scatter_match_the_interpreter() {
    const ENTRIES: usize = 5;
    for instances in [3usize, 40] {
        let mut g: Graph<F64> = Graph::new();
        let f = exp_ln_device(&mut g, 2);
        let bound = g.bind(f, &[]);
        let (mut syms, mut pure, mut args, mut at) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..instances {
            let (x, xs) = sym(&mut g, &format!("x{}", i % 7));
            let (p, ps) = sym(&mut g, &format!("p{i}"));
            args.extend([g.sin(x), p]);
            at.extend([(i % ENTRIES) as u32, ((3 * i + 1) % ENTRIES) as u32]);
            for (s, is_param) in [(xs, false), (ps, true)] {
                if !syms.contains(&s) {
                    syms.push(s);
                    pure.push(is_param);
                }
            }
        }
        let placement = Placement {
            bound,
            outs: &[0, 1],
            args: &args,
            at: &at,
        };
        let entries = g.scatter(ENTRIES, &[placement]);
        let doubled: Vec<ExprId> = entries.iter().map(|&e| g.add(e, e)).collect();
        let roots: Vec<ExprId> = entries.iter().chain(&doubled).copied().collect();
        let inputs: Vec<f64> = (0..syms.len())
            .map(|k| 0.03 * (k % 17) as f64 + 0.2)
            .collect();
        for tape in [
            Tape::compile(&g, &roots, &syms, &Cache::new()),
            Tape::compile_split(&g, &roots, &syms, &pure, &Cache::new()),
        ] {
            assert!(tape.dump().contains("Sums"));
            let native = NativeTape::compile(&tape).expect("compile");
            let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            tape.eval(&inputs, &mut w1, &mut o1);
            native.eval(&inputs, &mut w2, &mut o2);
            assert!(identical(&o1, &o2), "instances {instances}");
        }
    }
}

#[test]
fn the_plan_of_a_composite_function_matches_the_interpreter() {
    for sites in [2usize, 30] {
        let c = cells(sites, 5);
        let inputs: Vec<f64> = (0..c.syms.len())
            .map(|k| 0.2 + 0.03 * (k % 11) as f64)
            .collect();
        for tape in [
            Tape::compile(&c.g, &c.roots, &c.syms, &Cache::new()),
            Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &Cache::new()),
        ] {
            let native = NativeTape::compile(&tape).expect("compile");
            let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            tape.eval(&inputs, &mut w1, &mut o1);
            native.eval(&inputs, &mut w2, &mut o2);
            assert!(identical(&o1, &o2), "sites {sites}");
        }
    }
}

#[test]
fn chained_block_updates_run_natively_with_folded_kernels() {
    for b in [3usize, 4, 8] {
        let updates = 3usize;
        let mut g: Graph<F64> = Graph::new();
        let mut syms = Vec::new();
        let matrix = |g: &mut Graph<F64>, name: &str, syms: &mut Vec<SymbolId>| -> Vec<ExprId> {
            (0..b * b)
                .map(|k| {
                    let (e, s) = sym(g, &format!("{name}{k}"));
                    syms.push(s);
                    e
                })
                .collect()
        };
        let mut acc = matrix(&mut g, "c", &mut syms);
        let factors: Vec<(Vec<ExprId>, Vec<ExprId>)> = (0..updates)
            .map(|u| {
                (
                    matrix(&mut g, &format!("l{u}_"), &mut syms),
                    matrix(&mut g, &format!("u{u}_"), &mut syms),
                )
            })
            .collect();
        let n_pure = syms.len();
        let v: Vec<ExprId> = (0..b)
            .map(|k| {
                let (e, s) = sym(&mut g, &format!("v{k}"));
                syms.push(s);
                e
            })
            .collect();
        for (l, r) in &factors {
            acc = (0..b * b)
                .map(|q| {
                    let (i, j) = (q / b, q % b);
                    let row: Vec<ExprId> = (0..b).map(|k| l[i * b + k]).collect();
                    let col: Vec<ExprId> = (0..b).map(|k| r[j * b + k]).collect();
                    let d = g.dot(row, col);
                    g.sub(acc[q], d)
                })
                .collect();
        }
        let roots: Vec<ExprId> = (0..b)
            .map(|i| {
                let row: Vec<ExprId> = (0..b).map(|k| acc[i * b + k]).collect();
                let d = g.dot(row, v.clone());
                g.sub(v[i], d)
            })
            .collect();
        let vals: Vec<f64> = (0..syms.len())
            .map(|k| ((k * 7 + 3) % 11) as f64 * 0.125 - 0.6)
            .collect();
        let mut pure = vec![true; n_pure];
        pure.resize(syms.len(), false);
        let tape = Tape::compile_split(&g, &roots, &syms, &pure, &Cache::new());
        let folding = tape
            .ops()
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    Op::Gemv { acc: Some(_), .. } | Op::Gemm { acc: Some(_), .. }
                )
            })
            .count();
        let subtractions = tape
            .ops()
            .iter()
            .filter(|op| matches!(op, Op::Sub(..)))
            .count();
        assert_eq!((folding, subtractions), (updates + 1, 0), "{}", tape.dump());
        let native = NativeTape::compile(&tape).expect("compile");
        let (mut w, mut o, mut wn, mut on) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&vals, &mut w, &mut o);
        native.eval(&vals, &mut wn, &mut on);
        assert!(identical(&o, &on));
        native.eval_prolog(&vals, &mut wn);
        native.eval_main(&vals, &mut wn, &mut on);
        assert!(identical(&o, &on));
    }
}

#[test]
fn a_small_kernel_folding_its_own_outputs_runs_natively() {
    let (m, n) = (6usize, 4usize);
    let mut g: Graph<F64> = Graph::new();
    let mut syms = Vec::new();
    let es: Vec<ExprId> = (0..2 * m * n + 2 * n)
        .map(|k| {
            let (e, s) = sym(&mut g, &format!("s{k}"));
            syms.push(s);
            e
        })
        .collect();
    let br: Vec<_> = es[2 * m * n..2 * m * n + n].to_vec();
    let bi: Vec<_> = es[2 * m * n + n..].to_vec();
    let mut roots = Vec::new();
    for i in 0..m {
        let ar = es[i * n..(i + 1) * n].to_vec();
        let ai = es[(m + i) * n..(m + i + 1) * n].to_vec();
        let rr = g.dot(ar.clone(), br.clone());
        let ii = g.dot(ai.clone(), bi.clone());
        let ri = g.dot(ar, bi.clone());
        let ir = g.dot(ai, br.clone());
        roots.push(g.sub(rr, ii));
        roots.push(g.add(ri, ir));
        roots.push(g.neg(rr));
    }
    let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
    let d = tape.dump();
    assert!(d.contains("-#") && d.contains("+#"), "{d}");
    let native = NativeTape::compile(&tape).expect("compile");
    let vals: Vec<f64> = (0..syms.len()).map(|k| (k as f64 * 0.61).cos()).collect();
    let (mut w, mut o, mut wn, mut on) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    tape.eval(&vals, &mut w, &mut o);
    native.eval(&vals, &mut wn, &mut on);
    assert!(identical(&o, &on));
}
