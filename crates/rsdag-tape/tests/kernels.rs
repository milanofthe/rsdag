//! Dense product kernels (Gemv/Gemm), accumulator folding, specialization
//! survival, and Lowered views over subsets of roots.

mod common;
use common::constants::REORDERED;
use common::{assert_matches_eval, sym};

use rsdag_graph::{
    sparse_jacobian, CmpOp, ExprId, FuncId, Graph, Node, OutputRole, ParamRole, Scope, SymbolId,
    F64,
};
use rsdag_tape::tape::Op;
use rsdag_tape::{Cache, Lowered, Program, Tape};

fn syms_by_name(g: &mut Graph<F64>, names: &[String]) -> (Vec<ExprId>, Vec<SymbolId>) {
    let mut es = Vec::with_capacity(names.len());
    let mut ss = Vec::with_capacity(names.len());
    for n in names {
        let (e, s) = sym(g, n);
        es.push(e);
        ss.push(s);
    }
    (es, ss)
}

fn matmul(
    g: &mut Graph<F64>,
    m: usize,
    k: usize,
    n: usize,
    column_major: bool,
) -> (Vec<ExprId>, Vec<SymbolId>) {
    let a: Vec<ExprId> = (0..m * k).map(|i| g.sym(&format!("a{i}"))).collect();
    let b: Vec<ExprId> = (0..k * n).map(|i| g.sym(&format!("b{i}"))).collect();
    let col = |j: usize| -> Vec<ExprId> { (0..k).map(|l| b[l * n + j]).collect() };
    let mut roots = vec![g.zero(); m * n];
    let entries: Vec<(usize, usize)> = if column_major {
        (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).collect()
    } else {
        (0..m).flat_map(|i| (0..n).map(move |j| (i, j))).collect()
    };
    for (i, j) in entries {
        roots[i * n + j] = g.dot(a[i * k..(i + 1) * k].to_vec(), col(j));
    }
    let syms = (0..(m * k + k * n) as u32).map(SymbolId).collect();
    (roots, syms)
}

#[test]
fn gemv_gathers_computed_entries_and_reads_short_inputs_as_nan() {
    let n = 10;
    let mut g: Graph<F64> = Graph::new();
    let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
    let syms: Vec<SymbolId> = (0..n as u32).map(SymbolId).collect();
    let one = g.one();
    let a: Vec<ExprId> = (0..n * n)
        .map(|k| {
            let p = g.mul(xs[k / n], xs[k % n]);
            g.add(p, one)
        })
        .collect();
    let x_rev: Vec<ExprId> = xs.iter().rev().copied().collect();
    let roots: Vec<ExprId> = (0..n)
        .map(|i| g.dot(a[i * n..(i + 1) * n].to_vec(), x_rev.clone()))
        .collect();
    let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
    let inputs: Vec<f64> = (0..n).map(|k| 0.1 + 0.07 * k as f64).collect();
    assert_matches_eval(&g, &roots, &syms, &tape, &inputs);

    let (roots2, syms2) = matmul(&mut g, 8, 8, 1, false);
    let tape2 = Tape::compile(&g, &roots2, &syms2, &Cache::new());
    let short = vec![0.5; 20];
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape2.eval(&short, &mut w, &mut o);
    assert!(o.iter().all(|v| v.is_nan()));
}

#[test]
fn gemm_matches_dots_for_entry_orders_computed_factors_and_specialization() {
    for column_major in [false, true] {
        let mut g: Graph<F64> = Graph::new();
        let (roots, syms) = matmul(&mut g, 9, 7, 3, column_major);
        let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
        assert!(tape.ops().iter().any(|op| matches!(op, Op::Gemm { .. })));
        let inputs: Vec<f64> = (0..syms.len())
            .map(|i| 0.01 * (i % 13) as f64 - 0.05)
            .collect();
        assert_matches_eval(&g, &roots, &syms, &tape, &inputs);
    }
    let (m, k, n) = (8, 5, 2);
    let mut g: Graph<F64> = Graph::new();
    let xs: Vec<ExprId> = (0..m * k + k * n)
        .map(|i| g.sym(&format!("x{i}")))
        .collect();
    let syms: Vec<SymbolId> = (0..xs.len() as u32).map(SymbolId).collect();
    let a: Vec<ExprId> = xs[..m * k].iter().map(|&e| g.exp(e)).collect();
    let b: Vec<ExprId> = xs[m * k..].iter().map(|&e| g.sin(e)).collect();
    let mut roots = Vec::new();
    for i in 0..m {
        for j in 0..n {
            let col: Vec<ExprId> = (0..k).map(|l| b[l * n + j]).collect();
            roots.push(g.dot(a[i * k..(i + 1) * k].to_vec(), col));
        }
    }
    let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
    let inputs: Vec<f64> = (0..syms.len()).map(|i| 0.1 + 0.07 * i as f64).collect();
    assert_matches_eval(&g, &roots, &syms, &tape, &inputs);

    let mut g: Graph<F64> = Graph::new();
    let (entries, syms) = matmul(&mut g, 8, 6, 4, false);
    let zero = g.zero();
    let roots: Vec<ExprId> = entries
        .iter()
        .map(|&r| {
            let c = g.cmp(CmpOp::Gt, r, zero);
            let nr = g.neg(r);
            g.select(c, r, nr)
        })
        .collect();
    let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
    let inputs: Vec<f64> = (0..syms.len())
        .map(|i| 0.02 * (i % 11) as f64 - 0.09)
        .collect();
    let (mut w, mut o, mut choices) = (Vec::new(), Vec::new(), Vec::new());
    tape.eval_with(&inputs, &mut w, &mut o, &mut choices);
    let spec = tape.specialize(&choices, &vec![true; tape.n_selects()]);
    let (mut w2, mut o2) = (Vec::new(), Vec::new());
    assert!(spec.eval_checked(&inputs, &mut w2, &mut o2));
    assert_eq!(common::bits(&o), common::bits(&o2));
}

#[test]
fn accumulator_folding_preserves_values_signed_zero_self_folds_and_cycles() {
    let (m, n) = (10usize, 4usize);
    let mut g: Graph<F64> = Graph::new();
    let names: Vec<String> = (0..m * n)
        .map(|k| format!("a{k}"))
        .chain((0..n).map(|k| format!("x{k}")))
        .chain((0..m).map(|k| format!("c{k}")))
        .collect();
    let (es, ss) = syms_by_name(&mut g, &names);
    let x = es[m * n..m * n + n].to_vec();
    let roots: Vec<_> = (0..m)
        .map(|i| {
            let d = g.dot(es[i * n..(i + 1) * n].to_vec(), x.clone());
            g.sub(es[m * n + n + i], d)
        })
        .collect();
    let tape = Tape::compile(&g, &roots, &ss, &Cache::new());
    let vals: Vec<f64> = (0..names.len()).map(|k| (k as f64 * 0.37).sin()).collect();
    assert_matches_eval(&g, &roots, &ss, &tape, &vals);

    let (m, n) = (9usize, 3usize);
    let mut g: Graph<F64> = Graph::new();
    let names: Vec<String> = (0..m * n)
        .map(|k| format!("a{k}"))
        .chain((0..n).map(|k| format!("x{k}")))
        .collect();
    let (es, ss) = syms_by_name(&mut g, &names);
    let x = es[m * n..].to_vec();
    let roots: Vec<_> = (0..m)
        .map(|i| {
            let d = g.dot(es[i * n..(i + 1) * n].to_vec(), x.clone());
            g.neg(d)
        })
        .collect();
    let tape = Tape::compile(&g, &roots, &ss, &Cache::new());
    let mut vals = vec![0.0; names.len()];
    vals[0] = 1.0;
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&vals, &mut w, &mut o);
    assert!(o.iter().all(|v| v.is_sign_negative() && *v == 0.0));

    let (m, n) = (6usize, 4usize);
    let mut g: Graph<F64> = Graph::new();
    let names: Vec<String> = (0..2 * m * n)
        .map(|k| format!("a{k}"))
        .chain((0..2 * n).map(|k| format!("b{k}")))
        .collect();
    let (es, ss) = syms_by_name(&mut g, &names);
    let (br, bi) = (
        es[2 * m * n..2 * m * n + n].to_vec(),
        es[2 * m * n + n..].to_vec(),
    );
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
    }
    let tape = Tape::compile(&g, &roots, &ss, &Cache::new());
    let vals: Vec<f64> = (0..names.len()).map(|k| (k as f64 * 0.61).cos()).collect();
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&vals, &mut w, &mut o);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let (brv, biv) = (&vals[2 * m * n..2 * m * n + n], &vals[2 * m * n + n..]);
    for i in 0..m {
        let (ar, ai) = (
            &vals[i * n..(i + 1) * n],
            &vals[(m + i) * n..(m + i + 1) * n],
        );
        let (re, im) = (dot(ar, brv) - dot(ai, biv), dot(ar, biv) + dot(ai, brv));
        assert!((o[2 * i] - re).abs() <= REORDERED * re.abs().max(1.0));
        assert!((o[2 * i + 1] - im).abs() <= REORDERED * im.abs().max(1.0));
    }

    let mut g: Graph<F64> = Graph::new();
    let device = common::exp_ln_device(&mut g, 2);
    let around = |g: &mut Graph<F64>, name: &str| {
        let mut s = Scope::new(g, name);
        let u = s.param(format!("{name}.u").as_str(), ParamRole::Free);
        let y = s.call(device, 0, &[u, u]);
        s.close([(y, OutputRole::Plain)])
    };
    let (first, second) = (around(&mut g, "first"), around(&mut g, "second"));
    let names: Vec<String> = ["p", "a0", "a1", "a2", "a3", "x0", "x1"]
        .map(String::from)
        .to_vec();
    let (es, ss) = syms_by_name(&mut g, &names);
    let x = es[5..7].to_vec();
    let row0 = g.dot(es[1..3].to_vec(), x.clone());
    let row1 = g.dot(es[3..5].to_vec(), x);
    let through_first = g.call(first, 0, &[es[0]]);
    let reads_first = g.sin(through_first);
    let through_second = g.call(second, 0, &[row1]);
    let sum = g.add(row0, reads_first);
    let roots = [through_second, sum];
    let tape = Tape::compile(&g, &roots, &ss, &Cache::new());
    let vals: Vec<f64> = (0..names.len()).map(|k| 0.3 + 0.1 * k as f64).collect();
    assert_matches_eval(&g, &roots, &ss, &tape, &vals);
}

#[test]
fn lowered_views_match_fresh_compilation_and_narrow_calls() {
    let device = |g: &mut Graph<F64>, pure_params: bool| -> FuncId {
        let mut s = Scope::new(g, "d");
        let va = s.param("va", ParamRole::State { id: 0 });
        let vb = s.param("vb", ParamRole::State { id: 1 });
        let role = if pure_params {
            ParamRole::Param
        } else {
            ParamRole::State { id: 2 }
        };
        let k = s.param("k", role);
        let w = s.param("w", role);
        let dv = s.sub(va, vb);
        let kw = s.mul(k, w);
        let th = s.tanh(dv);
        let i = s.mul(kw, th);
        let e = s.exp(va);
        let i = s.add(i, e);
        let q = s.mul(kw, vb);
        let q = s.mul(q, va);
        s.close([(i, OutputRole::Plain), (q, OutputRole::Plain)])
    };
    let call_widths = |tape: &Tape| -> Vec<u32> {
        let mut w: Vec<u32> = tape
            .ops()
            .iter()
            .filter_map(|op| match *op {
                Op::Call { n_out, .. } => Some(n_out),
                _ => None,
            })
            .collect();
        w.sort_unstable();
        w
    };
    for pure_params in [true, false] {
        let cache = Cache::new();
        let mut g: Graph<F64> = Graph::new();
        let d = device(&mut g, pure_params);
        let (a, sa) = sym(&mut g, "cell.a");
        let (b, sb) = sym(&mut g, "cell.b");
        let (w, sw) = sym(&mut g, "cell.w");
        let (k, sk) = sym(&mut g, "k");
        let half = g.konst_f64(0.5);
        let w2 = g.mul(w, half);
        let first = g.calls(d, &[0, 1], &[a, b, k, w]);
        let second = g.calls(d, &[0, 1], &[b, a, k, w2]);
        let i = g.add(first[0], second[0]);
        let q = g.add(first[1], second[1]);
        let mut s = Scope::new(&mut g, "cell");
        s.param(sa, ParamRole::Free);
        s.param(sb, ParamRole::Free);
        s.param(sw, ParamRole::Free);
        s.global(sk);
        let cell = s.close([(i, OutputRole::Plain), (q, OutputRole::Plain)]);
        let n = 6;
        let v: Vec<_> = (0..n).map(|j| sym(&mut g, &format!("v{j}"))).collect();
        let ws: Vec<_> = (0..n).map(|j| sym(&mut g, &format!("w{j}"))).collect();
        let (currents, charges) = common::ring_kcl(&mut g, n, false, |g, j| {
            g.calls(cell, &[0, 1], &[v[j].0, v[(j + 1) % n].0, ws[j].0])
        });
        let states: Vec<SymbolId> = v.iter().map(|&(_, s)| s).collect();
        let flat = |rows: rsdag_graph::SparseRows| -> Vec<ExprId> {
            rows.into_iter().flatten().map(|(_, e)| e).collect()
        };
        let jac_i = flat(sparse_jacobian(&mut g, &currents, &states));
        let jac_q = flat(sparse_jacobian(&mut g, &charges, &states));
        let Node::Symbol(sk) = *g.node(k) else {
            unreachable!()
        };
        let params: Vec<SymbolId> = ws.iter().map(|&(_, s)| s).chain([sk]).collect();
        let pure: Vec<bool> = (0..states.len() + params.len())
            .map(|j| j >= states.len())
            .collect();
        let inputs: Vec<SymbolId> = states.into_iter().chain(params).collect();
        let values: Vec<f64> = (0..inputs.len()).map(|j| 0.1 + 0.07 * j as f64).collect();
        let all: Vec<ExprId> = currents
            .iter()
            .chain(&charges)
            .chain(&jac_i)
            .chain(&jac_q)
            .copied()
            .collect();
        let views: Vec<Vec<ExprId>> = vec![
            currents.clone(),
            currents.iter().chain(&jac_i).copied().collect(),
            all.clone(),
            jac_q,
        ];
        for split in [false, true] {
            let p = split.then_some(pure.as_slice());
            let lowered = Lowered::new(&g, &all, &inputs, p, &cache);
            for roots in &views {
                let view = lowered.tape(&g, roots, &cache);
                let own = match p {
                    Some(p) => Tape::compile_split(&g, roots, &inputs, p, &cache),
                    None => Tape::compile(&g, roots, &inputs, &cache),
                };
                assert_eq!(
                    common::bits(&common::outputs(&view, &values)),
                    common::bits(&common::outputs(&own, &values)),
                );
                assert_eq!(call_widths(&view), call_widths(&own));
            }
        }
    }

    let cache = Cache::new();
    let mut g: Graph<F64> = Graph::new();
    let d = device(&mut g, true);
    let v: Vec<_> = (0..3).map(|j| sym(&mut g, &format!("v{j}"))).collect();
    let (k, sk) = sym(&mut g, "k");
    let (w, sw) = sym(&mut g, "w");
    let currents: Vec<ExprId> = (0..3)
        .map(|j| g.call(d, 0, &[v[j].0, v[(j + 1) % 3].0, k, w]))
        .collect();
    let states: Vec<SymbolId> = v.iter().map(|&(_, s)| s).collect();
    let inputs: Vec<SymbolId> = states.iter().copied().chain([sk, sw]).collect();
    let pure = [false, false, false, true, true];
    let first = Tape::compile_split(&g, &currents, &inputs, &pure, &cache);
    let jac: Vec<ExprId> = sparse_jacobian(&mut g, &currents, &states)
        .into_iter()
        .flatten()
        .map(|(_, e)| e)
        .collect();
    let all: Vec<ExprId> = currents.iter().chain(&jac).copied().collect();
    let lowered = Lowered::new(&g, &all, &inputs, Some(&pure), &cache);
    let view = lowered.tape(&g, &currents, &cache);
    let vals = [0.3, 0.5, 0.7, 1.1, 1.3];
    assert_eq!(
        common::bits(&common::outputs(&view, &vals)),
        common::bits(&common::outputs(&first, &vals)),
    );
    assert_eq!(call_widths(&view), call_widths(&first));
}
