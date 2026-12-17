//! Graph, scope, substitution, nonlinearity, determinism, and tape-interface
//! contracts.

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use common::constants::AGAINST_LIBM;
use common::{outputs, sym};
use rsdag_graph::{
    differentiate, nonlinearity_of, pin, sparse_jacobian, substitute, substitute_with, to_string,
    Arg, BigRational, CmpOp, Degree, ExprId, ExternBundle, Graph, Node, Output, OutputRole,
    ParamRole, ReduceOp, Scope, Signature, SymbolId, UnaryOp, F64,
};
use rsdag_synth::{build, inputs, Spec, Vocabulary};
use rsdag_tape::{eval, Cache, Program, Tape};

struct Square;

impl ExternBundle for Square {
    fn n_outputs(&self) -> usize {
        1
    }
    fn call_into(&self, args: &[f64], _work: &mut [f64], out: &mut [f64]) {
        out[0] = args[0] * args[0];
    }
}

#[test]
fn hash_consing_folding_and_field_eval() {
    let mut g: Graph<F64> = Graph::new();
    let x = g.sym("x");
    let half = g.konst_f64(0.5);
    let quarter = g.konst_f64(0.25);
    let c = g.mul(half, quarter);
    assert_eq!(g.const_f64(c), Some(0.125));
    let e = g.add(x, c);
    assert_eq!(
        outputs(
            &Tape::compile(&g, &[e], &[SymbolId(0)], &Cache::new()),
            &[2.0]
        ),
        vec![2.125]
    );
    assert_eq!(to_string(&g, e), "(x + 0.125)");

    let mut q: Graph<BigRational> = Graph::new();
    let (a, b) = (q.sym("a"), q.sym("b"));
    let s1 = q.add(a, b);
    assert_eq!(s1, q.add(b, a));
    let before = q.len();
    let _ = q.mul(s1, s1);
    assert_eq!(q.len(), before + 1);

    let zero = q.zero();
    let one = q.one();
    assert_eq!(q.add(a, zero), a);
    assert_eq!(q.mul(a, one), a);
    let az = q.mul(a, zero);
    assert!(q.is_zero(az));
    let two = q.konst_int(2);
    let three = q.konst_int(3);
    let six = q.mul(two, three);
    assert_eq!(q.div(six, six), one);
    assert_eq!(q.exp(zero), one);
    let ln1 = q.ln(one);
    assert!(q.is_zero(ln1));

    let (v, vt) = (q.sym("v"), q.sym("Vt"));
    let arg = q.div(v, vt);
    let expr = q.exp(arg);
    let env = [
        (q.as_symbol(v).unwrap(), 0.5),
        (q.as_symbol(vt).unwrap(), 0.025),
    ]
    .into_iter()
    .collect();
    let got = eval(&q, &[expr], &env)[0];
    let want = (0.5_f64 / 0.025).exp();
    assert!((got - want).abs() <= AGAINST_LIBM * want);
}

#[test]
fn scope_params_roles_globals_and_interning() {
    let mut g: Graph<F64> = Graph::new();
    let (a, b, c, d) = (g.sym("a"), g.sym("b"), g.sym("ns.c"), g.sym("glob"));
    let ab = g.mul(a, b);
    let cd = g.add(c, d);
    let out = g.add(ab, cd);
    let [sa, sb, sc, sd] = ["a", "b", "ns.c", "glob"].map(|n| g.symbol_id(n));

    let mut s = Scope::new(&mut g, "f");
    s.param(sb, ParamRole::Free);
    let dup = s.param(sb, ParamRole::State { id: 3 });
    assert_eq!(dup, b);
    s.param(sa, ParamRole::Param);
    s.global(sd);
    let f = s.close([(out, OutputRole::Plain)]);
    assert_eq!(g.func(f).params(), &[sb, sa, sc]);
    assert_eq!(
        g.func(f).param_roles(),
        &[
            ParamRole::State { id: 3 },
            ParamRole::Param,
            ParamRole::Free
        ]
    );

    let mut s = Scope::new(&mut g, "rc");
    let x = s.param("x", ParamRole::State { id: 0 });
    let r = s.param("r", ParamRole::Param);
    let cap = s.param("c", ParamRole::Param);
    let n = s.param("n", ParamRole::Noise { id: 0 });
    let i = s.div(x, r);
    let i_n = s.add(i, n);
    let q = s.mul(cap, x);
    let rc = s.close([
        (i_n, OutputRole::Residual { id: 0 }),
        (q, OutputRole::Charge { id: 0 }),
    ]);
    assert_eq!(
        g.func(rc)
            .exprs_with_role(|o| matches!(o, OutputRole::Charge { .. })),
        vec![(q, OutputRole::Charge { id: 0 })]
    );
    let sx = g.as_symbol(x).unwrap();
    assert_eq!(differentiate(&mut g, q, sx), cap);
    let sig = Signature::of(g.func(rc)).without(|role| matches!(role, ParamRole::Noise { .. }));
    assert_eq!(sig.syms.len(), 3);
    assert_eq!(
        g.func(rc)
            .exprs_with_role(|role| matches!(role, OutputRole::Residual { .. }))
            .len(),
        1
    );

    let define = |g: &mut Graph<F64>, name: &str, role: OutputRole| {
        let mut s = Scope::new(g, name);
        let x = s.param("x", ParamRole::State { id: 0 });
        let k = s.param("k", ParamRole::Param);
        let kx = s.mul(k, x);
        let y = s.sin(kx);
        s.close([(y, role)])
    };
    let h = define(&mut g, "f1", OutputRole::Plain);
    assert_eq!(define(&mut g, "f2", OutputRole::Plain), h);
    assert_ne!(define(&mut g, "f3", OutputRole::Residual { id: 0 }), h);
    let call = g.call(h, 0, &[a, b]);
    let _ = differentiate(&mut g, call, sa);
    assert_eq!(g.func(h).outputs().len(), 2);
    assert_eq!(define(&mut g, "f4", OutputRole::Plain), h);
}

#[test]
fn calls_partial_constants_and_symbols() {
    let mut g: Graph<F64> = Graph::new();
    let [p, q, r] = ["p", "q", "r"].map(|n| g.symbol_id(n));
    let mut s = Scope::new(&mut g, "f");
    let [pe, qe, re] = [p, q, r].map(|id| s.param(id, ParamRole::Free));
    let pq = s.mul(pe, qe);
    let body = s.sub(pq, re);
    let three = s.konst_f64(3.0);
    let f = s.close([(body, OutputRole::Plain), (three, OutputRole::Plain)]);

    let (two, x, y) = (g.konst_f64(2.0), g.sym("x"), g.sym("y"));
    let (b, args) = g.partial(f, |_, id| {
        if id == q {
            Arg::Bind(two)
        } else if id == p {
            Arg::Pass(x)
        } else {
            Arg::Pass(y)
        }
    });
    assert_eq!(args, vec![x, y]);
    let calls = g.calls_bound(b, &[0, 1], &args);
    assert!(matches!(g.node(calls[0]), Node::Call(..)));
    assert_eq!(calls[1], three);
    let env = [
        (g.as_symbol(x).unwrap(), 3.0),
        (g.as_symbol(y).unwrap(), 1.0),
    ]
    .into_iter()
    .collect();
    assert_eq!(eval(&g, &[calls[0]], &env), vec![5.0]);

    let mut s = Scope::new(&mut g, "inner");
    let pe = s.param("p", ParamRole::Free);
    let glob = s.global("glob");
    let body = s.mul(pe, glob);
    let inner = s.close([(body, OutputRole::Plain)]);
    let call = g.call(inner, 0, &[x]);
    let outer = Scope::new(&mut g, "outer").close([(call, OutputRole::Plain)]);
    assert_eq!(g.func(outer).params(), &[g.as_symbol(x).unwrap()]);

    assert_eq!(g.find_symbol("missing"), None);
    let a_id = g.symbol_id("a_sym");
    assert_eq!(g.find_symbol("a_sym"), Some(a_id));
    let ea = g.symbol_expr(a_id);
    let sum = g.reduce(ReduceOp::Sum, vec![ea, y]);
    assert_eq!(g.summands(sum).len(), 2);
    let zero = g.zero();
    assert!(g.summands(zero).is_empty());
    assert_eq!(g.summands(ea), vec![ea]);
    assert_eq!(g.as_symbol(sum), None);
    assert_eq!(g.as_symbol(ea), Some(a_id));
}

#[test]
fn substitute_pin_and_cone_growth() {
    let mut g: Graph<F64> = Graph::new();
    let (a, b) = (g.sym("a"), g.sym("b"));
    let f = g.mul(a, b);
    let out = substitute_with(&mut g, &[f], |g, s| {
        let name = format!("X.{}", g.symbol_name(s));
        (name != "X.b").then(|| g.sym(&name))
    });
    let xa = g.sym("X.a");
    assert_eq!(out[0], g.mul(xa, b));

    let mut s = Scope::new(&mut g, "mul");
    let (pe, qe) = (s.param("p", ParamRole::Free), s.param("q", ParamRole::Free));
    let body = s.mul(pe, qe);
    let func = s.close([(body, OutputRole::Plain)]);
    let call = g.call(func, 0, &[a, b]);
    let sb = g.as_symbol(b).unwrap();
    let two = g.konst_f64(2.0);
    let map = [(sb, two)].into_iter().collect();
    let pinned = pin(&mut g, &[call], &map)[0];
    let env = [(g.as_symbol(a).unwrap(), 3.0)].into_iter().collect();
    assert_eq!(eval(&g, &[pinned], &env), vec![6.0]);
    assert!(!g.free_symbols(pinned).contains(&sb));

    let mut h: Graph<F64> = Graph::new();
    let mut spec = Spec::new(5).steps(400).params(6);
    let (roots, syms) = build(&mut h, &mut spec);
    let before = h.len();
    let extra = h.sym("extra");
    let two = h.konst_f64(2.0);
    let replacement = h.mul(two, extra);
    let after_rep = h.len();
    let one = std::iter::once((syms[0], replacement)).collect();
    let changed = substitute(&mut h, &[roots[0]], &one)[0];
    assert!(h.len() - after_rep < before / 2);
    assert_eq!(substitute(&mut h, &[roots[0]], &one)[0], changed);
}

#[test]
fn printing_a_shared_or_deep_dag_stays_linear() {
    let mut g: Graph<F64> = Graph::new();
    let x = g.sym("x");
    let mut e = x;
    for _ in 0..40 {
        e = g.mul(e, e);
    }
    assert_eq!(to_string(&g, e).lines().count(), 41);
    let y = g.sym("y");
    let small = g.add(x, y);
    assert_eq!(to_string(&g, small), "(x + y)");
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            let mut acc = x;
            for _ in 0..100_000 {
                acc = g.sin(acc);
            }
            assert!(to_string(&g, acc).lines().count() > 100_000);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn nonlinearity_classification_and_calls() {
    let vars =
        |g: &Graph<BigRational>, of: &[ExprId]| -> BTreeSet<SymbolId> { g.free_symbols_in(of) };
    let mut g: Graph<BigRational> = Graph::new();
    let (x, y, a, b, c) = (g.sym("x"), g.sym("y"), g.sym("a"), g.sym("b"), g.sym("c"));
    let vx = vars(&g, &[x]);
    let vxy = vars(&g, &[x, y]);

    let x2 = g.pow_i(x, 2);
    let ax2 = g.mul(a, x2);
    let bx = g.mul(b, x);
    let poly = {
        let s = g.add(ax2, bx);
        g.add(s, c)
    };
    let nl = nonlinearity_of(&g, &[poly], &vx);
    assert_eq!(nl.degree, Degree::Finite(2));
    assert!(nl.is_polynomial() && nl.transcendental.is_empty());
    assert_eq!(nl.alias_free_samples(3), Some(13));

    let ea = g.exp(a);
    let lin = g.mul(ea, x);
    assert_eq!(nonlinearity_of(&g, &[lin], &vx).degree, Degree::Finite(1));
    assert!(nonlinearity_of(&g, &[lin], &vx).transcendental.is_empty());

    let q = g.div(x, a);
    let diode = g.exp(q);
    let nl = nonlinearity_of(&g, &[diode], &vx);
    assert_eq!(nl.degree, Degree::Unbounded);
    assert!(nl.transcendental.contains(&UnaryOp::Exp) && nl.alias_free_samples(5).is_none());

    let recip = g.pow_i(x, -1);
    let nl = nonlinearity_of(&g, &[recip], &vx);
    assert!(nl.rational && nl.degree == Degree::Unbounded);

    let zero = g.zero();
    let on_x = g.cmp(CmpOp::Gt, x, zero);
    let nx = g.neg(x);
    let abs_like = g.select(on_x, x, nx);
    let nl = nonlinearity_of(&g, &[abs_like], &vx);
    assert!(nl.piecewise && nl.degree == Degree::Unbounded);

    let on_a = g.cmp(CmpOp::Gt, a, zero);
    let fixed = g.select(on_a, x2, x);
    let nl = nonlinearity_of(&g, &[fixed], &vx);
    assert!(!nl.piecewise && nl.degree == Degree::Finite(2));

    let prod = g.reduce(ReduceOp::Product, vec![x, y, a]);
    let sum = g.reduce(ReduceOp::Sum, vec![x, prod]);
    let dot = g.dot(vec![x, y], vec![x, a]);
    let max_e = g.reduce(ReduceOp::Max, vec![x, a]);
    assert_eq!(nonlinearity_of(&g, &[prod], &vxy).degree, Degree::Finite(2));
    assert_eq!(nonlinearity_of(&g, &[sum], &vxy).degree, Degree::Finite(2));
    assert_eq!(nonlinearity_of(&g, &[dot], &vxy).degree, Degree::Finite(2));
    let nl = nonlinearity_of(&g, &[max_e], &vxy);
    assert!(nl.piecewise && nl.degree == Degree::Unbounded);

    let cubic = g.pow_i(y, 3);
    assert_eq!(
        nonlinearity_of(&g, &[lin, cubic], &vxy).degree,
        Degree::Finite(3)
    );
    assert_eq!(
        nonlinearity_of(&g, &[lin, cubic, diode], &vxy).degree,
        Degree::Unbounded
    );

    let mut s = Scope::new(&mut g, "cube");
    let v = s.param("v", ParamRole::Free);
    let k = s.param("k", ParamRole::Free);
    let v3 = s.pow_i(v, 3);
    let i = s.mul(k, v3);
    let cube = s.close([(i, OutputRole::Plain)]);
    let mut s = Scope::new(&mut g, "pair");
    let (pa, pb, pk) = (
        s.param("a", ParamRole::Free),
        s.param("b", ParamRole::Free),
        s.param("k", ParamRole::Free),
    );
    let ia = s.call(cube, 0, &[pa, pk]);
    let ib = s.call(cube, 0, &[pb, pk]);
    let ps = s.add(ia, ib);
    let pair = s.close([(ps, OutputRole::Plain)]);

    let xy = g.mul(x, y);
    let call = g.call(pair, 0, &[xy, y, a]);
    let flat = g.inline_all(&[call])[0];
    let through = nonlinearity_of(&g, &[call], &vxy);
    assert_eq!(through, nonlinearity_of(&g, &[flat], &vxy));
    assert_eq!(through.degree, Degree::Finite(6));
    assert!(!through.opaque);
    assert_eq!(
        nonlinearity_of(&g, &[call], &vars(&g, &[a])).degree,
        Degree::Finite(1)
    );

    let ext = g.define_extern_func(
        "ext",
        &[ParamRole::Free; 1],
        Arc::new(Square),
        [(Output::Slot(0), OutputRole::Plain)],
    );
    let opaque = g.call(ext, 0, &[x]);
    assert!(nonlinearity_of(&g, &[opaque], &vxy).opaque);
}

#[test]
fn tape_reads_and_interface_permutation_invariance() {
    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "dev");
    let v = s.param("v", ParamRole::State { id: 0 });
    let p = s.param("p", ParamRole::Param);
    let e = s.exp(p);
    let o = s.mul(v, e);
    let f = s.close([(o, OutputRole::Plain)]);
    let (mut syms, mut pure) = (Vec::new(), Vec::new());
    let mut input = |g: &mut Graph<F64>, name: &str, is_pure: bool| {
        let (e, id) = sym(g, name);
        syms.push(id);
        pure.push(is_pure);
        e
    };
    let shared = input(&mut g, "p_shared", true);
    let mut roots = Vec::new();
    for i in (0..5).rev() {
        let x = input(&mut g, &format!("x{i}"), false);
        let q = if i % 2 == 0 {
            shared
        } else {
            input(&mut g, &format!("p{i}"), true)
        };
        roots.push(g.call(f, 0, &[x, q]));
    }
    let y = input(&mut g, "y", false);
    let t = g.sin(y);
    roots.push(g.add(roots[0], t));
    let tape = Tape::compile_split(&g, &roots, &syms, &pure, &Cache::new());
    let n = tape.n_ops();
    for range in [0..tape.prolog_len(), tape.prolog_len()..n, 0..n] {
        let mut want = Vec::new();
        for i in range.clone() {
            tape.for_each_operand(i, |k| want.extend(rsdag_tape::tape::input_index(k)));
        }
        want.sort_unstable();
        want.dedup();
        assert_eq!(tape.reads(range.clone()), want, "{range:?}");
    }

    let mut h: Graph<F64> = Graph::new();
    let mut spec = Spec::new(17).steps(200).params(5).outputs(3);
    let (roots, syms) = build(&mut h, &mut spec);
    let row: Vec<f64> = (0..syms.len()).map(|k| 0.1 + 0.3 * k as f64).collect();
    let base = outputs(&Tape::compile(&h, &roots, &syms, &Cache::new()), &row);
    let perm: Vec<SymbolId> = syms.iter().rev().copied().collect();
    let prow: Vec<f64> = row.iter().rev().copied().collect();
    let p_out = outputs(&Tape::compile(&h, &roots, &perm, &Cache::new()), &prow);
    assert!(base
        .iter()
        .zip(&p_out)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    let rev_roots: Vec<ExprId> = roots.iter().rev().copied().collect();
    let r_out = outputs(&Tape::compile(&h, &rev_roots, &syms, &Cache::new()), &row);
    assert!(base
        .iter()
        .rev()
        .zip(&r_out)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn sums_and_jacobians_are_independent_of_build_order() {
    let terms = |g: &mut Graph<F64>, xs: &[ExprId], order: &[usize]| -> Vec<ExprId> {
        order
            .iter()
            .map(|&k| {
                let c = g.konst_f64(1.0 + (k as f64) * 1e-3);
                let e = g.exp(xs[k % xs.len()]);
                let p = g.mul(c, e);
                g.pow_i(p, 1 + (k % 3) as i64)
            })
            .collect()
    };
    let n = 7;
    let ins: Vec<f64> = (0..n).map(|i| 0.3 + 0.37 * i as f64).collect();
    let forward: Vec<usize> = (0..40).collect();
    let backward: Vec<usize> = (0..40).rev().collect();

    let mut a: Graph<F64> = Graph::new();
    let (xa, sa): (Vec<_>, Vec<_>) = (0..n).map(|i| sym(&mut a, &format!("x{i}"))).unzip();
    let ta = terms(&mut a, &xa, &forward);
    let ra = a.reduce(ReduceOp::Sum, ta);

    let mut b: Graph<F64> = Graph::new();
    for k in 0..500 {
        let q = b.sym(&format!("noise{k}"));
        let _ = b.sin(q);
    }
    let rev: Vec<(ExprId, SymbolId)> = (0..n)
        .rev()
        .map(|i| sym(&mut b, &format!("x{i}")))
        .collect();
    let (xb, sb): (Vec<_>, Vec<_>) = rev.into_iter().rev().unzip();
    let tb = terms(&mut b, &xb, &backward);
    let rb = b.reduce(ReduceOp::Sum, tb);

    let va = outputs(&Tape::compile(&a, &[ra], &sa, &Cache::new()), &ins)[0].to_bits();
    let vb = outputs(&Tape::compile(&b, &[rb], &sb, &Cache::new()), &ins)[0].to_bits();
    assert_eq!(va, vb);

    for seed in 0..12u64 {
        let spec = || {
            Spec::new(seed)
                .steps(800)
                .params(10)
                .outputs(5)
                .vocab(Vocabulary::Elementary)
                .width(12)
                .smooth()
        };
        let mut g: Graph<F64> = Graph::new();
        let (roots, ss) = build(&mut g, &mut spec());
        let jac = sparse_jacobian(&mut g, &roots, &ss);
        let fast: Vec<ExprId> = jac.iter().flat_map(|r| r.iter().map(|&(_, e)| e)).collect();

        let mut h: Graph<F64> = Graph::new();
        let (roots_h, ss_h) = build(&mut h, &mut spec());
        let mut slow = Vec::new();
        for (i, row) in jac.iter().enumerate() {
            for &(j, _) in row {
                slow.push(differentiate(&mut h, roots_h[i], ss_h[j]));
            }
        }
        let ins = inputs(&mut spec().rng(), ss.len());
        let (mut w, mut out_a, mut out_b) = (Vec::new(), Vec::new(), Vec::new());
        Tape::compile(&g, &fast, &ss, &Cache::new()).eval(&ins, &mut w, &mut out_a);
        Tape::compile(&h, &slow, &ss_h, &Cache::new()).eval(&ins, &mut w, &mut out_b);
        for (k, (x, y)) in out_a.iter().zip(&out_b).enumerate() {
            assert!(
                x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                "seed {seed} entry {k}: {x} vs {y}"
            );
        }
    }
}
