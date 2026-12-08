mod common;
use common::constants::{CENTRAL_DIFFERENCE_STEP, FINITE_DIFFERENCE, REORDERED};
use rsdag_graph::BigRational;
use rsdag_graph::*;
use rsdag_tape::eval::eval;
use rsdag_tape::*;
use std::collections::HashMap;

#[test]
fn derivative_matches_finite_difference() {
    let mut ctx: Graph<BigRational> = Graph::new();
    let v = ctx.sym("v");
    let vt = ctx.sym("Vt");
    let is = ctx.sym("Is");
    let g = ctx.sym("g");
    let arg = ctx.div(v, vt);
    let e = ctx.exp(arg);
    let one = ctx.one();
    let em1 = ctx.sub(e, one);
    let diode = ctx.mul(is, em1);
    let v2 = ctx.pow_i(v, 2);
    let gv2 = ctx.mul(g, v2);
    let f = ctx.add(diode, gv2);

    let v_id = ctx.symbol_id("v");
    let df = differentiate(&mut ctx, f, v_id);

    let w_id = ctx.symbol_id("w");
    let dfw = differentiate(&mut ctx, f, w_id);
    assert!(
        ctx.is_zero(dfw),
        "the derivative by an absent symbol is not structurally zero"
    );

    let vt_id = ctx.symbol_id("Vt");
    let is_id = ctx.symbol_id("Is");
    let g_id = ctx.symbol_id("g");

    let mut env: HashMap<SymbolId, f64> = HashMap::new();
    env.insert(vt_id, 0.05);
    env.insert(is_id, 1e-12);
    env.insert(g_id, 0.3);

    let h = CENTRAL_DIFFERENCE_STEP;
    for &x0 in &[-0.1, 0.0, 0.1, 0.3] {
        env.insert(v_id, x0);
        let analytic = eval(&ctx, &[df], &env)[0];
        env.insert(v_id, x0 + h);
        let fp = eval(&ctx, &[f], &env)[0];
        env.insert(v_id, x0 - h);
        let fm = eval(&ctx, &[f], &env)[0];
        let numeric = (fp - fm) / (2.0 * h);
        assert!(
            (analytic - numeric).abs() <= FINITE_DIFFERENCE * (1.0 + analytic.abs()),
            "x0={x0}: analytic={analytic} numeric={numeric}"
        );
    }
}

#[test]
fn exp_derivative_shares_primal_and_matches_limexp_tail() {
    use rsdag_graph::semantics::EXP_LIMIT;
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let e = ctx.exp(x);
    let xid = ctx.symbol_id("x");
    let de = differentiate(&mut ctx, e, xid);
    let n_exp = (0..ctx.len())
        .filter(|&i| matches!(ctx.node(ExprId(i as u32)), Node::Unary(UnaryOp::Exp, _)))
        .count();
    assert_eq!(
        n_exp, 1,
        "the derivative does not reuse the primal exp node"
    );
    let mut env: HashMap<SymbolId, f64> = HashMap::new();
    for &xv in &[-3.0, 0.0, 10.0, EXP_LIMIT, EXP_LIMIT + 5.0, 500.0] {
        env.insert(xid, xv);
        let v = rsdag_tape::eval(&ctx, &[de], &env)[0];
        let want = if xv <= EXP_LIMIT {
            xv.exp()
        } else {
            EXP_LIMIT.exp()
        };
        assert_eq!(v.to_bits(), want.to_bits(), "x={xv}");
    }
}

#[test]
fn expm1_derivative_is_the_unguarded_exponential() {
    use rsdag_graph::semantics::EXP_LIMIT;
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let f = ctx.unary(UnaryOp::Expm1, x);
    let xid = ctx.symbol_id("x");
    let df = differentiate(&mut ctx, f, xid);
    let d2f = differentiate(&mut ctx, df, xid);
    let mut env: HashMap<SymbolId, f64> = HashMap::new();
    for &xv in &[
        -700.0,
        -50.0,
        -1.0,
        -1e-12,
        0.0,
        1e-12,
        1.0,
        EXP_LIMIT - 0.1,
        EXP_LIMIT,
        EXP_LIMIT + 0.1,
        81.0,
        90.0,
        500.0,
        700.0,
    ] {
        env.insert(xid, xv);
        let got = rsdag_tape::eval(&ctx, &[df, d2f], &env);
        let want = xv.exp();
        for (order, v) in got.iter().enumerate() {
            assert!(
                (v - want).abs() <= 4.0 * f64::EPSILON * want,
                "x={xv}, derivative {}: {v} against exp {want}",
                order + 1
            );
        }
    }
}

#[test]
fn select_and_opaque_autodiff() {
    use rsdag_graph::node::CmpOp;
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let zero = ctx.zero();
    let cond = ctx.cmp(CmpOp::Gt, x, zero);
    let x2 = ctx.mul(x, x);
    let negx = ctx.neg(x);
    let f = ctx.select(cond, x2, negx);
    let xid = ctx.symbol_id("x");
    let df = differentiate(&mut ctx, f, xid);

    let eval_at = |ctx: &Graph<BigRational>, e: ExprId, xv: f64| {
        let mut env = HashMap::new();
        env.insert(xid, xv);
        eval(ctx, &[e], &env)[0]
    };
    assert_eq!(eval_at(&ctx, df, 3.0), 2.0 * 3.0);
    assert_eq!(eval_at(&ctx, df, -2.0), -1.0);

    let two = ctx.konst_int(2);
    let two_x = ctx.mul(two, x);
    let p = ctx.sym("p");
    let ps = ctx.symbol_id("p");
    let p3 = ctx.pow_i(p, 3);
    let mut s = Scope::new(&mut ctx, "cube");
    s.param(ps, ParamRole::Free);
    let f = s.close([(p3, OutputRole::Plain)]);
    let g = ctx.call(f, 0, &[two_x]);
    let dg = differentiate(&mut ctx, g, xid);
    assert!(!ctx.is_zero(dg));
    assert!(
        rsdag_graph::to_string(&ctx, dg).contains("cube#1"),
        "the chain rule does not call the derivative output of cube"
    );
    let cube_derivative_at_2_times_2 = 3.0 * 2.0f64.powi(2) * 2.0;
    assert_eq!(eval_at(&ctx, dg, 1.0), cube_derivative_at_2_times_2);
}

#[test]
fn gradient_matches_forward_mode_on_every_node_kind() {
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let y = ctx.sym("y");
    let z = ctx.sym("z");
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
    let s1 = ctx.add(e, red);
    let s2 = ctx.add(mn, dot);
    let f = ctx.add(s1, s2);

    let (xs, ys, zs) = (ctx.symbol_id("x"), ctx.symbol_id("y"), ctx.symbol_id("z"));
    let grad = gradient(&mut ctx, f, &[xs, ys, zs]);
    let fwd: Vec<ExprId> = [xs, ys, zs]
        .iter()
        .map(|&s| differentiate(&mut ctx, f, s))
        .collect();

    let pts = [
        (0.7, 1.3, 0.4),
        (-0.5, 2.0, -1.1),
        (1.9, 0.3, 2.5),
        (-2.0, -0.7, 0.9),
    ];
    for &(xv, yv, zv) in &pts {
        let mut env: HashMap<SymbolId, f64> = HashMap::new();
        env.insert(xs, xv);
        env.insert(ys, yv);
        env.insert(zs, zv);
        for (g, d) in grad.iter().zip(&fwd) {
            let gv = eval(&ctx, &[*g], &env)[0];
            let dv = eval(&ctx, &[*d], &env)[0];
            assert!(
                (gv - dv).abs() <= REORDERED * (1.0 + dv.abs()),
                "at ({xv},{yv},{zv}): reverse={gv} forward={dv}"
            );
        }
    }
}

#[test]
fn gradient_handles_calls_and_absent_symbols() {
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let two = ctx.konst_int(2);
    let two_x = ctx.mul(two, x);
    let p = ctx.sym("p");
    let ps = ctx.symbol_id("p");
    let p3 = ctx.pow_i(p, 3);
    let mut s = Scope::new(&mut ctx, "cube");
    s.param(ps, ParamRole::Free);
    let f = s.close([(p3, OutputRole::Plain)]);
    let g = ctx.call(f, 0, &[two_x]);
    let xs = ctx.symbol_id("x");
    let ws = ctx.symbol_id("w");
    let grad = gradient(&mut ctx, g, &[xs, ws]);
    assert!(!ctx.is_zero(grad[0]));
    assert!(rsdag_graph::to_string(&ctx, grad[0]).contains("cube#1"));
    assert!(
        ctx.is_zero(grad[1]),
        "the gradient by an absent symbol is not structurally zero"
    );
}

#[test]
fn the_jacobian_is_sparse() {
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let y = ctx.sym("y");
    let a = ctx.sym("a");
    let b = ctx.sym("b");
    let ax = ctx.mul(a, x);
    let by = ctx.mul(b, y);
    let r0 = ctx.add(ax, by);
    let r1 = x;

    let x_id = ctx.symbol_id("x");
    let y_id = ctx.symbol_id("y");
    let jac = sparse_jacobian(&mut ctx, &[r0, r1], &[x_id, y_id]);
    let pattern: Vec<Vec<usize>> = jac
        .iter()
        .map(|row| row.iter().map(|&(j, _)| j).collect())
        .collect();
    assert_eq!(pattern, vec![vec![0, 1], vec![0]]);
    assert_eq!(jac[0][0].1, a);
    assert_eq!(jac[1][0].1, ctx.one());
}

#[test]
fn sparse_jacobian_modes_agree_with_forward_derivatives() {
    use rsdag_graph::{autodiff::REVERSE_MIN_TOUCHED, differentiate, sparse_jacobian, F64};
    use rsdag_synth::{build, inputs, Spec, Vocabulary};
    use rsdag_tape::Tape;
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
        let mut fast = Vec::new();
        let mut slow = Vec::new();
        let mut reverse_rows = 0;
        for (i, row) in jac.iter().enumerate() {
            if g.free_symbols(roots[i]).len() >= REVERSE_MIN_TOUCHED {
                reverse_rows += 1;
            }
            for &(j, e) in row {
                fast.push(e);
                slow.push(differentiate(&mut g, roots[i], syms[j]));
            }
        }
        if params >= REVERSE_MIN_TOUCHED {
            assert!(
                reverse_rows > 0,
                "seed {seed}: no row took the reverse sweep"
            );
        }
        let ins = inputs(&mut spec.rng(), syms.len());
        let (mut w, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        Tape::compile(&g, &fast, &syms, &rsdag_tape::Cache::new()).eval(&ins, &mut w, &mut a);
        Tape::compile(&g, &slow, &syms, &rsdag_tape::Cache::new()).eval(&ins, &mut w, &mut b);
        for (k, (x, y)) in a.iter().zip(&b).enumerate() {
            let tol = 1e-12 * (1.0 + x.abs().max(y.abs()));
            let same = (x.is_nan() && y.is_nan()) || x == y || (x - y).abs() <= tol;
            assert!(same, "seed {seed} entry {k}: {x} vs {y}");
        }
        for (i, row) in jac.iter().enumerate() {
            for (j, &s) in syms.iter().enumerate() {
                let d = differentiate(&mut g, roots[i], s);
                if !g.is_zero(d) {
                    assert!(
                        row.iter().any(|&(c, _)| c == j),
                        "seed {seed}: the structural nonzero ({i}, {j}) is missing from the sparse pattern"
                    );
                }
            }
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
            assert_eq!(
                differentiate(&mut g, sum, xs),
                n,
                "d/dx of a sum of x does not fold to the count"
            );
            assert_eq!(
                gradient(&mut g, sum, &[xs])[0],
                n,
                "the gradient of a sum of x does not fold to the count"
            );
            let d = differentiate(&mut g, sines, xs);
            assert!(!g.is_zero(d));
            let r = gradient(&mut g, sines, &[xs])[0];
            assert!(!g.is_zero(r));
            let jac = sparse_jacobian(&mut g, &[sum, sines], &[xs]);
            assert_eq!(jac[0], vec![(0, n)]);
            assert_eq!(jac[1], vec![(0, d)]);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn derivatives_build_nothing_for_constant_subgraphs_and_constant_call_arguments() {
    let mut g: Graph = Graph::new();
    let x = g.sym("x");
    let z = g.sym("z");
    let (xs, zs) = (g.symbol_id("x"), g.symbol_id("z"));
    let mut deep = z;
    for _ in 0..1000 {
        deep = g.tanh(deep);
    }
    let f = g.mul(x, deep);
    let before = g.len();
    assert_eq!(differentiate(&mut g, f, xs), deep);
    assert_eq!(gradient(&mut g, f, &[xs])[0], deep);
    assert_eq!(g.len(), before, "nothing built below the constant factor");

    let p = g.sym("p");
    let q = g.sym("q");
    let (ps, qs) = (g.symbol_id("p"), g.symbol_id("q"));
    let pq = g.mul(p, q);
    let body = g.sin(pq);
    let mut s = Scope::new(&mut g, "h");
    s.param(ps, ParamRole::Free);
    s.param(qs, ParamRole::Free);
    let h = s.close([(body, OutputRole::Plain)]);
    let three = g.konst_int(3);
    let call = g.call(h, 0, &[x, three]);
    let rev = gradient(&mut g, call, &[xs, zs]);
    assert_eq!(differentiate(&mut g, call, xs), rev[0]);
    assert!(g.is_zero(rev[1]));
    assert_eq!(g.func(h).outputs().len(), 2, "d/dp only");
}

#[test]
fn the_sparse_jacobian_holds_every_nonzero_derivative() {
    let mut g: Graph<F64> = Graph::new();
    let n = 40;
    let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
    let syms: Vec<SymbolId> = (0..n).map(|i| g.symbol_id(&format!("x{i}"))).collect();
    let f: Vec<ExprId> = (0..n)
        .map(|i| {
            let (l, c, r) = (xs[(i + n - 1) % n], xs[i], xs[(i + 1) % n]);
            let d1 = g.sub(c, l);
            let d2 = g.sub(r, c);
            let e1 = g.exp(d1);
            let e2 = g.exp(d2);
            let s = g.sub(e1, e2);
            let two = g.konst_f64(2.0);
            let t = g.mul(two, c);
            g.add(s, t)
        })
        .collect();
    let sparse = sparse_jacobian(&mut g, &f, &syms);
    for (i, row) in sparse.iter().enumerate() {
        assert_eq!(row.len(), 3, "row {i} touches three unknowns");
        for (j, &s) in syms.iter().enumerate() {
            let d = differentiate(&mut g, f[i], s);
            match row.iter().find(|&&(c, _)| c == j) {
                Some(&(_, e)) => assert_eq!(e, d, "entry ({i}, {j})"),
                None => assert!(g.is_zero(d), "entry ({i}, {j}) is missing"),
            }
        }
    }
}

#[test]
fn many_moving_call_arguments_take_one_vector_jacobian_call() {
    fn build(g: &mut Graph) -> (ExprId, Vec<SymbolId>, FuncId) {
        let n = 20;
        let ps: Vec<ExprId> = (0..n).map(|k| g.sym(&format!("p{k}"))).collect();
        let pids: Vec<SymbolId> = (0..n).map(|k| g.symbol_id(&format!("p{k}"))).collect();
        let mut acc = g.zero();
        for k in 0..n {
            let e = g.exp(ps[(k + 1) % n]);
            let t = g.mul(ps[k], e);
            acc = g.add(acc, t);
        }
        let body = g.sin(acc);
        let mut s = Scope::new(g, "dev");
        for p in pids {
            s.param(p, ParamRole::Free);
        }
        let f = s.close([(body, OutputRole::Plain)]);
        let args: Vec<ExprId> = (0..n).map(|k| g.sym(&format!("a{k}"))).collect();
        let call = g.call(f, 0, &args);
        let aids = (0..n).map(|k| g.symbol_id(&format!("a{k}"))).collect();
        (call, aids, f)
    }
    let (mut rg, mut fg): (Graph, Graph) = (Graph::new(), Graph::new());
    let (rc, rs, rf) = build(&mut rg);
    let (fc, fs, ff) = build(&mut fg);
    let rev = gradient(&mut rg, rc, &rs);
    let fwd: Vec<ExprId> = fs.iter().map(|&s| differentiate(&mut fg, fc, s)).collect();
    assert_eq!(
        rg.func(rf).outputs().len(),
        1,
        "the reverse sweep changed the body"
    );
    assert_eq!(
        rg.n_funcs(),
        2,
        "the reverse sweep did not make exactly one vector-Jacobian product function"
    );
    assert_eq!(
        rg.func(rsdag_graph::FuncId(1)).outputs().len(),
        20,
        "the vector-Jacobian product does not have one output per argument"
    );
    assert_eq!(
        fg.func(ff).outputs().len(),
        21,
        "the forward sweeps on the twin graph did not add one derivative output per argument"
    );
    let env = |ids: &[SymbolId]| -> HashMap<SymbolId, f64> {
        ids.iter()
            .enumerate()
            .map(|(k, &s)| (s, 0.05 * (k as f64 + 1.0)))
            .collect()
    };
    let vr: Vec<f64> = eval(&rg, &rev, &env(&rs));
    let vf: Vec<f64> = eval(&fg, &fwd, &env(&fs));
    for (a, b) in vr.iter().zip(&vf) {
        assert!((a - b).abs() <= REORDERED * b.abs().max(1.0), "{a} vs {b}");
    }
}

#[test]
fn the_support_reads_through_nested_calls_and_not_comparison_operands() {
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
    let jacobian_columns = |g: &mut Graph<F64>, func, out, n: usize| -> Vec<usize> {
        let call = g.call(func, out, &args[..n]);
        let rows = sparse_jacobian(g, &[call], &wrt[..n]);
        rows[0].iter().map(|&(k, _)| k).collect()
    };
    assert_eq!(jacobian_columns(&mut g, f, 0, 3), [0, 1]);
    assert_eq!(jacobian_columns(&mut g, f, 1, 3), [2]);
    assert_eq!(jacobian_columns(&mut g, gf, 0, 4), [0, 1, 3]);
    assert_eq!(jacobian_columns(&mut g, gf, 1, 4), [2, 3]);
    let call = g.call(gf, 1, &args);
    let (p, q) = (g.symbol_id("p"), g.symbol_id("q"));
    let g0 = g.call(gf, 0, &args);
    assert_eq!(
        g.depends_on(&[call, g0], &[p]),
        [true, true],
        "the value of a call does not read the condition of its select"
    );
    assert_eq!(g.depends_on(&[call, g0], &[q]), [false, true]);
}

#[test]
fn a_jacobian_through_wide_calls_makes_only_its_entries() {
    const N: usize = 48;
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
    for (k, row) in jac.iter().enumerate() {
        let cols: Vec<usize> = row.iter().map(|&(j, _)| j).collect();
        let mut want = vec![k, (k + 1) % N];
        want.sort_unstable();
        assert_eq!(cols, want, "row {k}");
    }
    let n_out = 3 * N;
    assert_eq!(
        g.func(f).outputs().len(),
        n_out,
        "f has more than one derivative output per structural nonzero"
    );
    assert_eq!(
        g.func(h).outputs().len(),
        n_out,
        "h has more than one derivative output per structural nonzero"
    );

    let flat = g.inline_all(&rows);
    let flat_jac = sparse_jacobian(&mut g, &flat, &wrt);
    let sum = g.reduce(ReduceOp::Sum, rows.clone());
    let flat_sum = g.reduce(ReduceOp::Sum, flat.clone());
    let grad = gradient(&mut g, sum, &wrt);
    let flat_grad = gradient(&mut g, flat_sum, &wrt);
    let mut a: Vec<ExprId> = jac.iter().flatten().map(|&(_, e)| e).collect();
    let mut b: Vec<ExprId> = flat_jac.iter().flatten().map(|&(_, e)| e).collect();
    a.extend(grad);
    b.extend(flat_grad);
    assert_eq!(a.len(), b.len());
    let ins: Vec<f64> = (0..N)
        .map(|k| 0.1 + 0.37 * ((k * 7) % 11) as f64 / 11.0)
        .collect();
    let (mut work, mut va, mut vb) = (Vec::new(), Vec::new(), Vec::new());
    Tape::compile(&g, &a, &wrt, &rsdag_tape::Cache::new()).eval(&ins, &mut work, &mut va);
    Tape::compile(&g, &b, &wrt, &rsdag_tape::Cache::new()).eval(&ins, &mut work, &mut vb);
    for (k, (p, q)) in va.iter().zip(&vb).enumerate() {
        assert!(
            (p - q).abs() <= REORDERED * (1.0 + q.abs()),
            "entry {k}: {p} vs {q}"
        );
    }
}

#[test]
fn a_call_site_with_several_outputs_and_their_derivatives_takes_one_vjp() {
    fn build(g: &mut Graph) -> (ExprId, Vec<SymbolId>) {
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
        let mut acc = g.zero();
        let mut sq = g.zero();
        for k in 0..n {
            let c = g.call(inner, 0, &[ps[(k + 1) % n]]);
            let t = g.mul(ps[k], c);
            acc = g.add(acc, t);
            let s = g.sin(ps[k]);
            let st = g.mul(s, ps[(k + 3) % n]);
            sq = g.add(sq, st);
        }
        let mut s = Scope::new(g, "dev");
        for p in pids {
            s.param(p, ParamRole::Free);
        }
        let f = s.close([(acc, OutputRole::Plain), (sq, OutputRole::Plain)]);
        let args: Vec<ExprId> = (0..n)
            .map(|k| {
                let a = g.sym(&format!("a{k}"));
                let h = g.konst_f64(0.5);
                g.mul(h, a)
            })
            .collect();
        let aids: Vec<SymbolId> = (0..n).map(|k| g.symbol_id(&format!("a{k}"))).collect();
        let mut outs = g.calls(f, &[0, 1], &args);
        let a3 = g.symbol_id("a3");
        outs.push(differentiate(g, outs[0], a3));
        let w = [1.3, -0.7, 2.1];
        let terms: Vec<ExprId> = (outs.iter().zip(w))
            .map(|(&o, w)| {
                let c = g.konst_f64(w);
                g.mul(c, o)
            })
            .collect();
        (g.reduce(ReduceOp::Sum, terms), aids)
    }
    let (mut rg, mut fg): (Graph, Graph) = (Graph::new(), Graph::new());
    let (rf, rs) = build(&mut rg);
    let (ff, fs) = build(&mut fg);
    let rev = gradient(&mut rg, rf, &rs);
    let fwd: Vec<ExprId> = fs.iter().map(|&s| differentiate(&mut fg, ff, s)).collect();
    let env = |ids: &[SymbolId]| -> HashMap<SymbolId, f64> {
        ids.iter()
            .enumerate()
            .map(|(k, &s)| (s, 0.03 * (k as f64 + 1.0)))
            .collect()
    };
    let vr: Vec<f64> = eval(&rg, &rev, &env(&rs));
    let vf: Vec<f64> = eval(&fg, &fwd, &env(&fs));
    for (a, b) in vr.iter().zip(&vf) {
        assert!((a - b).abs() <= REORDERED * b.abs().max(1.0), "{a} vs {b}");
    }
    let vjps = (0..rg.n_funcs())
        .filter(|&f| rg.func(FuncId(f as u32)).name().starts_with("dev#vjp"))
        .count();
    assert_eq!(
        vjps, 1,
        "the call site did not take exactly one vector-Jacobian product of dev"
    );
}

#[test]
fn vjp_is_the_weighted_gradient() {
    let mut ctx: Graph = Graph::new();
    let (x, y) = (ctx.sym("x"), ctx.sym("y"));
    let (sx, sy) = (ctx.symbol_id("x"), ctx.symbol_id("y"));
    let xy = ctx.mul(x, y);
    let sx2 = ctx.sin(x);
    let (w, g) = vjp(&mut ctx, &[xy, sx2], &[sx, sy]);
    assert_eq!(w.len(), 2);
    assert_ne!(w[0], w[1]);
    assert!(![sx, sy].contains(&w[0]) && ![sx, sy].contains(&w[1]));
    let env: HashMap<SymbolId, f64> = [(sx, 0.3), (sy, 2.0), (w[0], 1.5), (w[1], -0.5)]
        .into_iter()
        .collect();
    let got = eval(&ctx, &g, &env);
    let want = [1.5 * 2.0 - 0.5 * 0.3f64.cos(), 1.5 * 0.3];
    assert_eq!(got, want);
}

#[test]
fn affine_split_and_its_refusal() {
    let mut ctx: Graph = Graph::new();
    let (x, m, n) = (ctx.sym("x"), ctx.sym("m"), ctx.sym("n"));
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
fn a_jacobian_through_calls_by_some_operands_is_the_inlined_ones() {
    const P: usize = 12;
    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "dev");
    let v0 = s.param("v0", ParamRole::State { id: 0 });
    let v1 = s.param("v1", ParamRole::State { id: 1 });
    let ps: Vec<ExprId> = (0..P)
        .map(|k| s.param(&format!("p{k}"), ParamRole::Param))
        .collect();
    let sum = s.reduce(ReduceOp::Sum, ps.clone());
    let sq: Vec<ExprId> = ps.iter().map(|&p| s.mul(p, p)).collect();
    let sq = s.reduce(ReduceOp::Sum, sq);
    let arg = s.mul(v1, sum);
    let e = s.exp(arg);
    let ve = s.mul(v0, e);
    let i = s.add(ve, sq);
    let q = s.mul(v1, ps[0]);
    let dev = s.close([(i, OutputRole::Plain), (q, OutputRole::Plain)]);
    let n = 5;
    let xs: Vec<ExprId> = (0..=n).map(|k| g.sym(&format!("x{k}"))).collect();
    let states: Vec<SymbolId> = (0..=n).map(|k| g.symbol_id(&format!("x{k}"))).collect();
    let mut params = Vec::new();
    let mut rows = vec![g.zero(); n + 1];
    for k in 0..n {
        let mut args = vec![xs[k], xs[k + 1]];
        for j in 0..P {
            let name = format!("p{k}_{j}");
            args.push(g.sym(&name));
            params.push(g.symbol_id(&name));
        }
        let i = g.call(dev, 0, &args);
        let q = g.call(dev, 1, &args);
        rows[k] = g.add(rows[k], i);
        rows[k + 1] = g.sub(rows[k + 1], i);
        rows[k + 1] = g.add(rows[k + 1], q);
    }
    let flat = g.inline_all(&rows);
    let all: Vec<SymbolId> = states.iter().chain(&params).copied().collect();
    let ins: Vec<f64> = (0..all.len())
        .map(|k| 0.05 + 0.3 * ((k * 5) % 7) as f64 / 7.0)
        .collect();
    for wrt in [&states[..], &all[..]] {
        let jac = sparse_jacobian(&mut g, &rows, wrt);
        let flat_jac = sparse_jacobian(&mut g, &flat, wrt);
        let cols = |j: &[Vec<(usize, ExprId)>]| -> Vec<Vec<usize>> {
            j.iter()
                .map(|r| r.iter().map(|&(c, _)| c).collect())
                .collect()
        };
        assert_eq!(cols(&jac), cols(&flat_jac));
        let a: Vec<ExprId> = jac.iter().flatten().map(|&(_, e)| e).collect();
        let b: Vec<ExprId> = flat_jac.iter().flatten().map(|&(_, e)| e).collect();
        let (mut work, mut va, mut vb) = (Vec::new(), Vec::new(), Vec::new());
        Tape::compile(&g, &a, &all, &rsdag_tape::Cache::new()).eval(&ins, &mut work, &mut va);
        Tape::compile(&g, &b, &all, &rsdag_tape::Cache::new()).eval(&ins, &mut work, &mut vb);
        for (k, (p, q)) in va.iter().zip(&vb).enumerate() {
            assert!(
                (p - q).abs() <= REORDERED * (1.0 + q.abs()),
                "entry {k}: {p} vs {q}"
            );
        }
    }
}
