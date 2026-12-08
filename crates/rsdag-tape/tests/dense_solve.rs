//! The dense solve as a node: one pivoting kernel for all components,
//! exact against the reference routine and differentiable in both modes.

mod common;
use common::constants::FINITE_DIFFERENCE;
use common::symbol_of;

use rsdag_tape::Program;
use std::collections::HashMap;

use rsdag_graph::{ExprId, Graph, SymbolId, F64};
use rsdag_synth::Spec;
use rsdag_tape::Tape;

fn diagonally_dominant_system(
    g: &mut Graph<F64>,
    n: usize,
    seed: u64,
) -> (Vec<ExprId>, Vec<ExprId>, Vec<SymbolId>, Vec<f64>) {
    let mut rng = Spec::new(seed).rng();
    let (mut syms, mut vals) = (Vec::new(), Vec::new());
    let a: Vec<ExprId> = (0..n * n)
        .map(|k| {
            let e = g.sym(&format!("a{k}"));
            syms.push(symbol_of(g, e));
            vals.push(if k / n == k % n {
                4.0 + rng.val()
            } else {
                rng.val() - 0.5
            });
            e
        })
        .collect();
    let b: Vec<ExprId> = (0..n)
        .map(|i| {
            let e = g.sym(&format!("b{i}"));
            syms.push(symbol_of(g, e));
            vals.push(rng.val());
            e
        })
        .collect();
    (a, b, syms, vals)
}

#[test]
fn the_kernel_is_the_reference_solve_to_the_bit() {
    for (n, seed) in [(2usize, 1u64), (5, 2), (12, 3), (40, 4)] {
        let mut g: Graph<F64> = Graph::new();
        let (a, b, syms, vals) = diagonally_dominant_system(&mut g, n, seed);
        let x = g.solve_dense(a.clone(), b.clone());
        let tape = Tape::compile(&g, &x, &syms, &rsdag_tape::Cache::new());
        assert!(tape.dump().contains("Solve"), "{}", tape.dump());
        let (mut w, mut o) = (Vec::new(), Vec::new());
        tape.eval(&vals, &mut w, &mut o);
        let mut want = vec![0.0; n];
        rsdag_graph::semantics::solve(&vals[..n * n], &vals[n * n..], n, &mut want);
        for (k, (p, q)) in want.iter().zip(&o).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "n {n} x[{k}]: {p} vs {q}");
        }
        let env: HashMap<SymbolId, f64> = syms.iter().copied().zip(vals.iter().copied()).collect();
        let arena = rsdag_tape::eval(&g, &x, &env);
        for (k, (p, q)) in want.iter().zip(&arena).enumerate() {
            assert_eq!(p.to_bits(), q.to_bits(), "arena x[{k}]");
        }
    }
}

#[test]
fn forward_and_reverse_derivatives_agree_with_finite_differences() {
    let n = 6;
    let mut g: Graph<F64> = Graph::new();
    let (a, b, syms, vals) = diagonally_dominant_system(&mut g, n, 7);
    let x = g.solve_dense(a.clone(), b.clone());
    let squares: Vec<ExprId> = x.iter().map(|&xi| g.mul(xi, xi)).collect();
    let f = g.reduce(rsdag_graph::ReduceOp::Sum, squares);
    let grad = rsdag_graph::gradient(&mut g, f, &syms);
    let fwd: Vec<ExprId> = syms
        .iter()
        .map(|&s| rsdag_graph::differentiate(&mut g, f, s))
        .collect();
    let tape = Tape::compile(&g, &[f], &syms, &rsdag_tape::Cache::new());
    let gtape = Tape::compile(&g, &grad, &syms, &rsdag_tape::Cache::new());
    let ftape = Tape::compile(&g, &fwd, &syms, &rsdag_tape::Cache::new());
    let (mut w, mut o) = (Vec::new(), Vec::new());
    gtape.eval(&vals, &mut w, &mut o);
    let g_rev = o.clone();
    ftape.eval(&vals, &mut w, &mut o);
    let g_fwd = o.clone();
    for k in 0..syms.len() {
        let h = 1e-6;
        let mut vp = vals.clone();
        vp[k] += h;
        tape.eval(&vp, &mut w, &mut o);
        let fp = o[0];
        vp[k] -= 2.0 * h;
        tape.eval(&vp, &mut w, &mut o);
        let fm = o[0];
        let fd = (fp - fm) / (2.0 * h);
        assert!(
            (g_rev[k] - fd).abs() <= FINITE_DIFFERENCE * (1.0 + fd.abs()),
            "reverse d/d{k}: {} vs fd {fd}",
            g_rev[k]
        );
        assert!(
            (g_fwd[k] - fd).abs() <= FINITE_DIFFERENCE * (1.0 + fd.abs()),
            "forward d/d{k}: {} vs fd {fd}",
            g_fwd[k]
        );
    }
}

#[test]
fn solves_over_one_matrix_fuse_into_one_kernel_and_match_the_single_solves() {
    use rsdag_graph::semantics::{solve, solve_many};
    let (n, k) = (5usize, 4usize);
    let mut g: Graph<F64> = Graph::new();
    let a: Vec<ExprId> = (0..n * n).map(|i| g.sym(&format!("a{i}"))).collect();
    let bs: Vec<Vec<ExprId>> = (0..k)
        .map(|c| (0..n).map(|i| g.sym(&format!("b{c}_{i}"))).collect())
        .collect();
    let syms: Vec<SymbolId> = (0..(n * n + n * k) as u32).map(SymbolId).collect();
    let mut roots = Vec::new();
    for b in &bs {
        roots.extend(g.solve_dense(a.clone(), b.clone()));
    }
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    let d = tape.dump();
    assert_eq!(d.matches("SolveMany(").count(), 1, "{d}");
    assert_eq!(d.matches("Solve(").count(), 0, "{d}");
    let inputs: Vec<f64> = (0..syms.len())
        .map(|i| {
            let (r, c) = ((i / n) % n, i % n);
            if i < n * n && r == c {
                3.0 + i as f64 * 0.01
            } else {
                0.1 * ((i % 7) as f64 - 3.0)
            }
        })
        .collect();
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&inputs, &mut w, &mut o);
    let av = &inputs[..n * n];
    let mut many = vec![0.0; n * k];
    solve_many(av, &inputs[n * n..], n, k, &mut many);
    for c in 0..k {
        let mut x = vec![0.0; n];
        solve(av, &inputs[n * n + c * n..n * n + (c + 1) * n], n, &mut x);
        for i in 0..n {
            assert_eq!(o[c * n + i].to_bits(), x[i].to_bits(), "column {c} row {i}");
            assert_eq!(
                many[c * n + i].to_bits(),
                x[i].to_bits(),
                "many column {c} row {i}"
            );
        }
    }
}
