//! Autodiff contracts: exp/expm1 guards, forward-vs-reverse parity across all
//! node kinds and calls, sparse Jacobian modes, reverse Select isolation of
//! non-finite untaken branches, deep-chain stack safety, VJP, and affine split.

mod common;
use common::constants::REORDERED;
use common::sym;

use std::collections::HashMap;

use rsdag_graph::autodiff::REVERSE_MIN_TOUCHED;
use rsdag_graph::semantics::EXP_LIMIT;
use rsdag_graph::{
    affine_in, differentiate, gradient, sparse_jacobian, vjp, BigRational, BinOp, CmpOp, ExprId,
    Graph, Node, OutputRole, ParamRole, ReduceOp, Scope, SymbolId, UnaryOp, F64,
};
use rsdag_tape::eval::eval;
use rsdag_tape::{Cache, Program, Tape};

#[test]
fn exp_and_expm1_derivatives_match_limexp_and_unguarded_exp() {
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let e = ctx.exp(x);
    let xid = ctx.symbol_id("x");
    let de = differentiate(&mut ctx, e, xid);
    let n_exp = (0..ctx.len())
        .filter(|&i| matches!(ctx.node(ExprId(i as u32)), Node::Unary(UnaryOp::Exp, _)))
        .count();
    assert_eq!(n_exp, 1, "derivative reuses primal exp node");
    let mut env: HashMap<SymbolId, f64> = HashMap::new();
    for &xv in &[-3.0, 0.0, 10.0, EXP_LIMIT, EXP_LIMIT + 5.0, 500.0] {
        env.insert(xid, xv);
        let v = eval(&ctx, &[de], &env)[0];
        let want = if xv <= EXP_LIMIT {
            xv.exp()
        } else {
            EXP_LIMIT.exp()
        };
        assert_eq!(v.to_bits(), want.to_bits(), "exp' at x={xv}");
    }

    let f = ctx.unary(UnaryOp::Expm1, x);
    let df = differentiate(&mut ctx, f, xid);
    let d2f = differentiate(&mut ctx, df, xid);
    for &xv in &[-700.0, -50.0, -1e-12, 0.0, 1.0, EXP_LIMIT, 90.0, 700.0] {
        env.insert(xid, xv);
        let want = xv.exp();
        for (order, v) in eval(&ctx, &[df, d2f], &env).iter().enumerate() {
            assert!(
                (v - want).abs() <= 4.0 * f64::EPSILON * want,
                "expm1 deriv {} at x={xv}: {v} vs {want}",
                order + 1
            );
        }
    }
}

#[test]
fn gradient_matches_forward_mode_on_all_node_kinds_and_calls() {
    let mut ctx: Graph<BigRational> = Graph::new();
    let (x, y, z) = (ctx.sym("x"), ctx.sym("y"), ctx.sym("z"));
    let arg = ctx.div(x, y);
    let e = ctx.exp(arg);
    let x2 = ctx.pow_i(x, 3);
    let ln = ctx.ln(y);
    let zero = ctx.zero();
    let cond = ctx.cmp(CmpOp::Gt, z, zero);
    let t = ctx.mul(x2, ln);
    let nx = ctx.neg(x);
    let sel = ctx.select(cond, t, nx);
    let red = ctx.reduce(ReduceOp::Product, vec![x, y, z]);
    let mn = ctx.reduce(ReduceOp::Min, vec![x, y, z]);
    let dot = ctx.dot(vec![x, sel], vec![y, z]);
    let p = ctx.sym("p");
    let ps = ctx.symbol_id("p");
    let p3 = ctx.pow_i(p, 3);
    let mut sc = Scope::new(&mut ctx, "cube");
    sc.param(ps, ParamRole::Free);
    let cube = sc.close([(p3, OutputRole::Plain)]);
    let two = ctx.konst_int(2);
    let two_x = ctx.mul(two, x);
    let called = ctx.call(cube, 0, &[two_x]);
    let s1 = ctx.add(e, red);
    let s2 = ctx.add(mn, dot);
    let s3 = ctx.add(s1, s2);
    let f = ctx.add(s3, called);

    let (xs, ys, zs, ws) = (
        ctx.symbol_id("x"),
        ctx.symbol_id("y"),
        ctx.symbol_id("z"),
        ctx.symbol_id("w"),
    );
    let grad = gradient(&mut ctx, f, &[xs, ys, zs, ws]);
    assert!(ctx.is_zero(grad[3]), "absent symbol derivative is zero");
    let fwd: Vec<ExprId> = [xs, ys, zs]
        .iter()
        .map(|&s| differentiate(&mut ctx, f, s))
        .collect();
    for &(xv, yv, zv) in &[
        (0.7, 1.3, 0.4),
        (-0.5, 2.0, -1.1),
        (1.9, 0.3, 2.5),
        (-2.0, -0.7, 0.9),
    ] {
        let env: HashMap<SymbolId, f64> = [(xs, xv), (ys, yv), (zs, zv)].into_iter().collect();
        for (g, d) in grad[..3].iter().zip(&fwd) {
            let (gv, dv) = (eval(&ctx, &[*g], &env)[0], eval(&ctx, &[*d], &env)[0]);
            assert!(
                (gv - dv).abs() <= REORDERED * (1.0 + dv.abs()),
                "at ({xv},{yv},{zv}): reverse={gv} forward={dv}"
            );
        }
    }
}

#[test]
fn sparse_jacobian_modes_agree_with_forward_and_hold_all_nonzeros() {
    use rsdag_synth::{build, inputs, Spec, Vocabulary};
    for (seed, params) in [(1u64, 4usize), (2, 40), (3, 64)] {
        let mut g: Graph<F64> = Graph::new();
        let mut spec = Spec::new(seed)
            .steps(1500)
            .params(params)
            .outputs(6)
            .vocab(Vocabulary::Elementary)
            .width(params.max(8))
            .smooth();
        let (roots, syms) = build(&mut g, &mut spec);
        let jac = sparse_jacobian(&mut g, &roots, &syms);
        let (mut fast, mut slow, mut reverse_rows) = (Vec::new(), Vec::new(), 0);
        for (i, row) in jac.iter().enumerate() {
            if g.free_symbols(roots[i]).len() >= REVERSE_MIN_TOUCHED {
                reverse_rows += 1;
            }
            for &(j, e) in row {
                fast.push(e);
                slow.push(differentiate(&mut g, roots[i], syms[j]));
            }
            for (j, &s) in syms.iter().enumerate() {
                let d = differentiate(&mut g, roots[i], s);
                if !g.is_zero(d) {
                    assert!(row.iter().any(|&(c, _)| c == j), "missing ({i}, {j})");
                }
            }
        }
        if params >= REVERSE_MIN_TOUCHED {
            assert!(reverse_rows > 0);
        }
        let ins = inputs(&mut spec.rng(), syms.len());
        let (mut w, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        Tape::compile(&g, &fast, &syms, &Cache::new()).eval(&ins, &mut w, &mut a);
        Tape::compile(&g, &slow, &syms, &Cache::new()).eval(&ins, &mut w, &mut b);
        for (k, (x, y)) in a.iter().zip(&b).enumerate() {
            let tol = 1e-12 * (1.0 + x.abs().max(y.abs()));
            assert!(
                (x.is_nan() && y.is_nan()) || x == y || (x - y).abs() <= tol,
                "seed {seed} entry {k}: {x} vs {y}"
            );
        }
    }
}

#[test]
fn deep_chains_differentiate_on_a_small_stack() {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut g: Graph = Graph::new();
            let x = g.sym("x");
            let xs = g.symbol_id("x");
            let (mut sines, mut sum) = (x, x);
            for _ in 0..100_000 {
                sines = g.sin(sines);
                sum = g.add(sum, x);
            }
            let n = g.konst_int(100_001);
            assert_eq!(differentiate(&mut g, sum, xs), n);
            assert_eq!(gradient(&mut g, sum, &[xs])[0], n);
            let d = differentiate(&mut g, sines, xs);
            let gd = gradient(&mut g, sines, &[xs])[0];
            assert!(!g.is_zero(d) && !g.is_zero(gd));
            let jac = sparse_jacobian(&mut g, &[sum, sines], &[xs]);
            assert_eq!(jac[0], vec![(0, n)]);
            assert_eq!(jac[1], vec![(0, d)]);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn constant_subgraphs_and_support_through_nested_calls() {
    let mut g: Graph = Graph::new();
    let (x, z) = (g.sym("x"), g.sym("z"));
    let xs = g.symbol_id("x");
    let mut deep = z;
    for _ in 0..1000 {
        deep = g.tanh(deep);
    }
    let f = g.mul(x, deep);
    let before = g.len();
    assert_eq!(differentiate(&mut g, f, xs), deep);
    assert_eq!(gradient(&mut g, f, &[xs])[0], deep);
    assert_eq!(g.len(), before);

    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "f");
    let (a, b, c) = (
        s.param("a", ParamRole::Free),
        s.param("b", ParamRole::Free),
        s.param("c", ParamRole::Free),
    );
    let ab = s.mul(a, b);
    let zero = s.zero();
    let pos = s.cmp(CmpOp::Gt, a, zero);
    let sc = s.sin(c);
    let pick = s.select(pos, sc, c);
    let f = s.close([(ab, OutputRole::Plain), (pick, OutputRole::Plain)]);
    let mut s = Scope::new(&mut g, "g");
    let (x, y, z, w) = (
        s.param("x", ParamRole::Free),
        s.param("y", ParamRole::Free),
        s.param("z", ParamRole::Free),
        s.param("w", ParamRole::Free),
    );
    let f0 = s.call(f, 0, &[x, y, z]);
    let g0 = s.add(f0, w);
    let zw = s.mul(z, w);
    let g1 = s.call(f, 1, &[x, y, zw]);
    let gf = s.close([(g0, OutputRole::Plain), (g1, OutputRole::Plain)]);
    let names = ["p", "q", "r", "t"];
    let args: Vec<ExprId> = names.iter().map(|n| g.sym(n)).collect();
    let wrt: Vec<SymbolId> = names.iter().map(|n| g.symbol_id(n)).collect();
    let cols = |g: &mut Graph<F64>, func, out, n: usize| -> Vec<usize> {
        let call = g.call(func, out, &args[..n]);
        sparse_jacobian(g, &[call], &wrt[..n])[0]
            .iter()
            .map(|&(k, _)| k)
            .collect()
    };
    assert_eq!(cols(&mut g, f, 0, 3), [0, 1]);
    assert_eq!(cols(&mut g, f, 1, 3), [2]);
    assert_eq!(cols(&mut g, gf, 0, 4), [0, 1, 3]);
    assert_eq!(cols(&mut g, gf, 1, 4), [2, 3]);
    let call = g.call(gf, 1, &args);
    let g0 = g.call(gf, 0, &args);
    assert_eq!(g.depends_on(&[call, g0], &[wrt[0]]), [true, true]);
    assert_eq!(g.depends_on(&[call, g0], &[wrt[1]]), [false, true]);
}

#[test]
fn wide_and_nested_call_jacobians_and_vjps_match_inlined_and_forward() {
    const N: usize = 24;
    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "f");
    let xs: Vec<ExprId> = (0..N)
        .map(|k| s.param(&format!("x{k}"), ParamRole::Free))
        .collect();
    let outs: Vec<ExprId> = (0..N)
        .map(|k| {
            let e = s.exp(xs[(k + 1) % N]);
            s.mul(xs[k], e)
        })
        .collect();
    let f = s.close(outs.into_iter().map(|e| (e, OutputRole::Plain)));
    let mut s = Scope::new(&mut g, "h");
    let ys: Vec<ExprId> = (0..N)
        .map(|k| s.param(&format!("y{k}"), ParamRole::Free))
        .collect();
    let outs: Vec<ExprId> = (0..N)
        .map(|k| {
            let c = s.call(f, k as u32, &ys);
            s.add(c, ys[k])
        })
        .collect();
    let h = s.close(outs.into_iter().map(|e| (e, OutputRole::Plain)));
    let us: Vec<ExprId> = (0..N).map(|k| g.sym(&format!("u{k}"))).collect();
    let wrt: Vec<SymbolId> = (0..N).map(|k| g.symbol_id(&format!("u{k}"))).collect();
    let rows: Vec<ExprId> = (0..N).map(|k| g.call(h, k as u32, &us)).collect();

    let jac = sparse_jacobian(&mut g, &rows, &wrt);
    let flat = g.inline_all(&rows);
    let flat_jac = sparse_jacobian(&mut g, &flat, &wrt);
    let sum = g.reduce(ReduceOp::Sum, rows.clone());
    let flat_sum = g.reduce(ReduceOp::Sum, flat);
    let mut a: Vec<ExprId> = jac.iter().flatten().map(|&(_, e)| e).collect();
    let mut b: Vec<ExprId> = flat_jac.iter().flatten().map(|&(_, e)| e).collect();
    a.extend(gradient(&mut g, sum, &wrt));
    b.extend(gradient(&mut g, flat_sum, &wrt));
    assert_eq!(a.len(), b.len());
    let ins: Vec<f64> = (0..N)
        .map(|k| 0.1 + 0.37 * ((k * 7) % 11) as f64 / 11.0)
        .collect();
    let (mut work, mut va, mut vb) = (Vec::new(), Vec::new(), Vec::new());
    Tape::compile(&g, &a, &wrt, &Cache::new()).eval(&ins, &mut work, &mut va);
    Tape::compile(&g, &b, &wrt, &Cache::new()).eval(&ins, &mut work, &mut vb);
    for (k, (p, q)) in va.iter().zip(&vb).enumerate() {
        assert!((p - q).abs() <= REORDERED * (1.0 + q.abs()), "entry {k}");
    }

    let build_vjp = |g: &mut Graph| -> (ExprId, Vec<SymbolId>) {
        let n = 20;
        let q = g.sym("q");
        let qs = g.symbol_id("q");
        let eq = g.exp(q);
        let qe = g.mul(q, eq);
        let mut s = Scope::new(g, "inner");
        s.param(qs, ParamRole::Free);
        let inner = s.close([(qe, OutputRole::Plain)]);
        let ps: Vec<ExprId> = (0..n).map(|k| g.sym(&format!("p{k}"))).collect();
        let pids: Vec<SymbolId> = (0..n).map(|k| g.symbol_id(&format!("p{k}"))).collect();
        let (mut acc, mut sq) = (g.zero(), g.zero());
        for k in 0..n {
            let c = g.call(inner, 0, &[ps[(k + 1) % n]]);
            let t = g.mul(ps[k], c);
            acc = g.add(acc, t);
            let sn = g.sin(ps[k]);
            let st = g.mul(sn, ps[(k + 3) % n]);
            sq = g.add(sq, st);
        }
        let mut s = Scope::new(g, "dev");
        for p in pids {
            s.param(p, ParamRole::Free);
        }
        let dev = s.close([(acc, OutputRole::Plain), (sq, OutputRole::Plain)]);
        let args: Vec<ExprId> = (0..n)
            .map(|k| {
                let a = g.sym(&format!("a{k}"));
                let half = g.konst_f64(0.5);
                g.mul(half, a)
            })
            .collect();
        let aids: Vec<SymbolId> = (0..n).map(|k| g.symbol_id(&format!("a{k}"))).collect();
        let mut outs = g.calls(dev, &[0, 1], &args);
        outs.push(differentiate(g, outs[0], aids[3]));
        let terms: Vec<ExprId> = outs
            .iter()
            .zip([1.3, -0.7, 2.1])
            .map(|(&o, w)| {
                let c = g.konst_f64(w);
                g.mul(c, o)
            })
            .collect();
        (g.reduce(ReduceOp::Sum, terms), aids)
    };
    let (mut rg, mut fg): (Graph, Graph) = (Graph::new(), Graph::new());
    let (rf, rs) = build_vjp(&mut rg);
    let (ff, fs) = build_vjp(&mut fg);
    let rev = gradient(&mut rg, rf, &rs);
    let fwd: Vec<ExprId> = fs.iter().map(|&s| differentiate(&mut fg, ff, s)).collect();
    let env = |ids: &[SymbolId]| -> HashMap<SymbolId, f64> {
        ids.iter()
            .enumerate()
            .map(|(k, &s)| (s, 0.03 * (k as f64 + 1.0)))
            .collect()
    };
    for (a, b) in eval(&rg, &rev, &env(&rs))
        .iter()
        .zip(eval(&fg, &fwd, &env(&fs)))
    {
        assert!((a - b).abs() <= REORDERED * b.abs().max(1.0), "{a} vs {b}");
    }
}

#[test]
fn vjp_and_affine_split_contracts() {
    let mut ctx: Graph = Graph::new();
    let (x, y) = (ctx.sym("x"), ctx.sym("y"));
    let (sx, sy) = (ctx.symbol_id("x"), ctx.symbol_id("y"));
    let xy = ctx.mul(x, y);
    let sx2 = ctx.sin(x);
    let (w, g) = vjp(&mut ctx, &[xy, sx2], &[sx, sy]);
    assert_eq!(w.len(), 2);
    assert_ne!(w[0], w[1]);
    let env: HashMap<SymbolId, f64> = [(sx, 0.3), (sy, 2.0), (w[0], 1.5), (w[1], -0.5)]
        .into_iter()
        .collect();
    assert_eq!(
        eval(&ctx, &g, &env),
        [1.5 * 2.0 - 0.5 * 0.3f64.cos(), 1.5 * 0.3]
    );

    let (m, n) = (ctx.sym("m"), ctx.sym("n"));
    let (sm, sn) = (ctx.symbol_id("m"), ctx.symbol_id("n"));
    let xm = ctx.mul(x, m);
    let ex = ctx.exp(x);
    let r0 = ctx.add(xm, ex);
    let r1 = ctx.add(n, x);
    let (rest, coefs) = affine_in(&mut ctx, &[r0, r1], &[sm, sn]).unwrap();
    assert_eq!(rest, vec![ex, x]);
    assert_eq!(coefs[0], vec![(0, x)]);
    assert_eq!(coefs[1].len(), 1);
    let mm = ctx.mul(m, m);
    assert_eq!(affine_in(&mut ctx, &[r1, mm], &[sm, sn]), Err(1));
}

#[test]
fn reverse_select_keeps_untaken_nonfinite_branches_out_of_gradients() {
    let check_reverse =
        |g: &mut Graph<F64>, f: ExprId, wrt: &[SymbolId], env: &HashMap<SymbolId, f64>| {
            let rev = gradient(g, f, wrt);
            let fwd: Vec<ExprId> = wrt.iter().map(|&s| differentiate(g, f, s)).collect();
            for (k, (r, d)) in eval(g, &rev, env)
                .iter()
                .zip(eval(g, &fwd, env))
                .enumerate()
            {
                assert!(d.is_finite(), "forward {k}: {d}");
                assert!(
                    (r - d).abs() <= 4.0 * f64::EPSILON * d.abs(),
                    "by {k}: {r} vs {d}"
                );
            }
        };
    let mut g: Graph<F64> = Graph::new();
    let div = {
        let mut s = Scope::new(&mut g, "div");
        let (a, b) = (s.param("a", ParamRole::Free), s.param("b", ParamRole::Free));
        let q = s.div(a, b);
        s.close([(q, OutputRole::Plain)])
    };
    let (x, xs) = sym(&mut g, "x");
    let (y, ys) = sym(&mut g, "y");
    let env: HashMap<SymbolId, f64> = [(xs, 0.0), (ys, 2.0)].into_iter().collect();
    let (zero, one) = (g.zero(), g.one());
    let pos = g.cmp(CmpOp::Gt, x, zero);
    let ypos = g.cmp(CmpOp::Gt, y, zero);
    let q = g.div(y, x);
    let ix = g.div(one, x);
    let iy = g.div(one, y);
    let yy = g.mul(y, y);
    let xy = g.mul(x, y);
    let ux = g.div(xy, x);
    let uy = g.add(xy, y);
    let inner = g.select(ypos, ix, iy);
    let nested = g.select(pos, inner, xy);
    let after = g.mul(nested, y);
    let mn = g.reduce(ReduceOp::Min, vec![y, ix]);
    for f in [
        g.select(pos, q, yy),
        g.select(pos, ux, uy),
        nested,
        after,
        mn,
    ] {
        check_reverse(&mut g, f, &[xs, ys], &env);
    }

    let nq = g.neg(q);
    let cases = [
        g.add(q, y),
        nq,
        g.mul(ix, y),
        g.pow_i(q, 2),
        g.unary(UnaryOp::Tanh, q),
        g.binary(BinOp::Powf, y, ix),
        g.reduce(ReduceOp::Sum, vec![q, y]),
        g.reduce(ReduceOp::Product, vec![q, y]),
        g.dot(vec![ix, y], vec![y, y]),
        g.call(div, 0, &[y, x]),
        g.unary(UnaryOp::Tanh, nq),
    ];
    for r in cases {
        for f in [g.select(pos, r, yy), g.select(pos, r, zero)] {
            check_reverse(&mut g, f, &[xs, ys], &env);
        }
    }

    for n in [REVERSE_MIN_TOUCHED - 1, REVERSE_MIN_TOUCHED + 4] {
        let mut g: Graph<F64> = Graph::new();
        let (x, xs) = sym(&mut g, "x");
        let zero = g.zero();
        let pos = g.cmp(CmpOp::Gt, x, zero);
        let mut wrt = vec![xs];
        let mut env: HashMap<SymbolId, f64> = [(xs, 0.0)].into_iter().collect();
        let mut terms = Vec::new();
        for k in 0..n {
            let (p, ps) = sym(&mut g, &format!("p{k}"));
            wrt.push(ps);
            env.insert(ps, 1.0 + k as f64);
            let q = g.div(p, x);
            let pp = g.mul(p, p);
            terms.push(g.select(pos, q, pp));
        }
        let row = g.reduce(ReduceOp::Sum, terms);
        let rows = sparse_jacobian(&mut g, &[row], &wrt);
        let fwd: Vec<ExprId> = wrt.iter().map(|&s| differentiate(&mut g, row, s)).collect();
        let d = eval(&g, &fwd, &env);
        let (cols, vals): (Vec<usize>, Vec<ExprId>) = rows[0].iter().copied().unzip();
        for (&j, r) in cols.iter().zip(eval(&g, &vals, &env)) {
            assert!(d[j].is_finite() && (r - d[j]).abs() <= 4.0 * f64::EPSILON * d[j].abs());
        }
    }
}
