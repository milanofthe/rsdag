//! A caller's work buffer is reused across tapes: a buffer left larger by a
//! bigger tape serves a smaller one's prolog and main passes unchanged, and
//! nothing an evaluation reads depends on what the buffer held before.

mod common;
use common::sine_series;

use rsdag_graph::{Graph, F64};
use rsdag_tape::Program;
use rsdag_tape::Tape;

#[test]
fn a_larger_buffer_from_another_tape_serves_prolog_and_main() {
    let mut g: Graph<F64> = Graph::new();
    let (big, syms) = sine_series(&mut g, 200);
    let (small, _) = sine_series(&mut g, 5);
    let big_tape =
        Tape::compile_split(&g, &[big], &syms, &[true, false], &rsdag_tape::Cache::new());
    let small_tape = Tape::compile_split(
        &g,
        &[small],
        &syms,
        &[true, false],
        &rsdag_tape::Cache::new(),
    );
    let inputs: [f64; 2] = [0.3, 0.7];
    let (mut work, mut out) = (Vec::new(), Vec::new());
    big_tape.eval(&inputs, &mut work, &mut out);
    let stale = work.len();
    small_tape.eval_prolog(&inputs, &mut work);
    assert_eq!(work.len(), stale, "the buffer keeps its larger size");
    small_tape.eval_main(&inputs, &mut work, &mut out);
    let (mut fresh_w, mut fresh_o) = (Vec::new(), Vec::new());
    small_tape.eval(&inputs, &mut fresh_w, &mut fresh_o);
    assert_eq!(out[0].to_bits(), fresh_o[0].to_bits());
    let mut poisoned = vec![f64::NAN; stale];
    small_tape.eval_prolog(&inputs, &mut poisoned);
    small_tape.eval_main(&inputs, &mut poisoned, &mut out);
    assert_eq!(out[0].to_bits(), fresh_o[0].to_bits());
}

#[test]
fn multi_output_blocks_recycle_dead_slots() {
    use rsdag_graph::{ExprId, OutputRole, ParamRole, Scope};
    use rsdag_tape::Cache;

    let mut g: Graph<F64> = Graph::new();
    let f = {
        let mut s = Scope::new(&mut g, "cell");
        let a = s.param("a", ParamRole::Free);
        let b = s.param("b", ParamRole::Free);
        let mut y = s.add(a, b);
        for _ in 0..8 {
            let t = s.tanh(y);
            y = s.add(t, a);
        }
        let z = s.mul(y, b);
        s.close([(y, OutputRole::Plain), (z, OutputRole::Plain)])
    };
    let n = 16;
    let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
    let syms: Vec<_> = xs
        .iter()
        .map(|&e| match *g.node(e) {
            rsdag_graph::Node::Symbol(s) => s,
            _ => unreachable!(),
        })
        .collect();
    let mut layer: Vec<ExprId> = xs.clone();
    for _ in 0..4 {
        let mut next = Vec::with_capacity(n);
        for i in 0..n {
            let c = g.calls(f, &[0, 1], &[layer[i], layer[(i + 1) % n]]);
            next.push(g.add(c[0], c[1]));
        }
        layer = next;
    }
    let tape = Tape::compile(&g, &layer, &syms, &Cache::new());
    let total_call_outputs: usize = tape
        .ops()
        .iter()
        .map(|op| match *op {
            rsdag_tape::tape::Op::Call {
                n_groups, n_out, ..
            } => (n_groups * n_out) as usize,
            _ => 0,
        })
        .sum();
    assert!(
        tape.n_slots() < total_call_outputs,
        "dead call output blocks were recycled: {} slots vs {} total call outputs",
        tape.n_slots(),
        total_call_outputs
    );
    let ins: Vec<f64> = (0..n).map(|i| 0.1 + 0.03 * i as f64).collect();
    let env: std::collections::HashMap<_, _> =
        syms.iter().copied().zip(ins.iter().copied()).collect();
    let want = rsdag_tape::eval(&g, &layer, &env);
    let mut work = vec![0.0; tape.work_len()];
    let mut out = vec![0.0; tape.out_len()];
    tape.eval_into(&ins, &mut work, &mut out);
    for (k, (a, b)) in want.iter().zip(&out).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "output {k}");
    }
}
