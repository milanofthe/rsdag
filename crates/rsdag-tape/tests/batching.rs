//! Instance batching: the calls of one function evaluate as one batched
//! call whatever their arguments are, instances that feed instances batch
//! by call depth, and the calls of a body of a few ops are inlined.

mod common;
use common::symbol_of;

use rsdag_tape::Program;
use std::collections::HashMap;

use rsdag_graph::{ExprId, Graph, OutputRole, ParamRole, Scope, SymbolId, F64};
use rsdag_tape::Tape;

fn cell(g: &mut Graph<F64>) -> rsdag_graph::FuncId {
    let mut s = Scope::new(g, "cell");
    let a = s.param("a", ParamRole::Free);
    let b = s.param("b", ParamRole::Free);
    let e = s.exp(a);
    let bb = s.mul(b, b);
    let d = s.sub(e, bb);
    let sum = s.add(d, a);
    let scaled = s.mul(sum, b);
    let t = s.tanh(scaled);
    let u = s.mul(t, a);
    let v = s.sin(u);
    let w = s.add(v, b);
    let out = s.mul(w, scaled);
    s.close([(out, OutputRole::Plain)])
}

fn batches_in(tape: &Tape) -> usize {
    tape.dump().matches("CallBatch").count()
}

#[test]
fn instances_with_computed_arguments_batch_into_one_call() {
    let n = 50;
    let mut g: Graph<F64> = Graph::new();
    let f = cell(&mut g);
    let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
    let syms: Vec<SymbolId> = xs.iter().map(|&e| symbol_of(&g, e)).collect();
    let roots: Vec<ExprId> = (0..n)
        .map(|i| {
            let two = g.konst_f64(2.0);
            let a = g.mul(two, xs[i]);
            let b = g.add(xs[i], xs[(i + 1) % n]);
            g.call(f, 0, &[a, b])
        })
        .collect();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    assert_eq!(batches_in(&tape), 1, "one batched call:\n{}", tape.dump());
    let row: Vec<f64> = (0..n).map(|i| 0.1 + (i % 7) as f64 * 0.05).collect();
    let env: HashMap<SymbolId, f64> = syms.iter().copied().zip(row.iter().copied()).collect();
    let want = rsdag_tape::eval(&g, &roots, &env);
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&row, &mut w, &mut o);
    for (k, (a, b)) in want.iter().zip(&o).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "output {k}");
    }
}

#[test]
fn instances_that_feed_instances_batch_by_depth() {
    let n = 20;
    let mut g: Graph<F64> = Graph::new();
    let f = cell(&mut g);
    let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
    let syms: Vec<SymbolId> = xs.iter().map(|&e| symbol_of(&g, e)).collect();
    let first: Vec<ExprId> = (0..n)
        .map(|i| g.call(f, 0, &[xs[i], xs[(i + 1) % n]]))
        .collect();
    let second: Vec<ExprId> = (0..n)
        .map(|i| {
            let s = g.mul(first[i], first[(i + 3) % n]);
            let h = g.konst_f64(0.5);
            let t = g.mul(h, s);
            g.call(f, 0, &[t, xs[i]])
        })
        .collect();
    let roots: Vec<ExprId> = first.iter().chain(&second).copied().collect();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    assert_eq!(
        batches_in(&tape),
        2,
        "one batch per depth:\n{}",
        tape.dump()
    );
    let row: Vec<f64> = (0..n).map(|i| 0.05 + (i % 5) as f64 * 0.04).collect();
    let env: HashMap<SymbolId, f64> = syms.iter().copied().zip(row.iter().copied()).collect();
    let want = rsdag_tape::eval(&g, &roots, &env);
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&row, &mut w, &mut o);
    for (k, (a, b)) in want.iter().zip(&o).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "output {k}");
    }
}

#[test]
fn the_calls_of_a_body_of_a_few_ops_are_inlined() {
    let n = 50;
    let mut g: Graph<F64> = Graph::new();
    let f = {
        let mut s = Scope::new(&mut g, "conductance");
        let a = s.param("a", ParamRole::Free);
        let b = s.param("b", ParamRole::Free);
        let r = s.param("r", ParamRole::Param);
        let d = s.sub(a, b);
        let out = s.div(d, r);
        s.close([(out, OutputRole::Plain)])
    };
    let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
    let syms: Vec<SymbolId> = xs.iter().map(|&e| symbol_of(&g, e)).collect();
    let roots: Vec<ExprId> = (0..n)
        .map(|i| {
            let r = g.konst_f64(1.0 + i as f64);
            g.call(f, 0, &[xs[i], xs[(i + 1) % n], r])
        })
        .collect();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    assert!(
        !tape.dump().contains("Call"),
        "no call left:\n{}",
        tape.dump()
    );
    let row: Vec<f64> = (0..n).map(|i| 0.1 + (i % 7) as f64 * 0.05).collect();
    let env: HashMap<SymbolId, f64> = syms.iter().copied().zip(row.iter().copied()).collect();
    let want = rsdag_tape::eval(&g, &roots, &env);
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&row, &mut w, &mut o);
    for (k, (a, b)) in want.iter().zip(&o).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "output {k}");
    }
}
