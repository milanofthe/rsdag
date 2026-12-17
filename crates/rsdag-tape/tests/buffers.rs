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

#[test]
fn the_state_prefix_carries_the_prolog() {
    use common::same;
    use rsdag_synth::{build, inputs, Spec, Vocabulary};

    for (seed, vocab) in (0..40u64).zip(
        [Vocabulary::Ring, Vocabulary::Elementary, Vocabulary::Full]
            .iter()
            .cycle(),
    ) {
        let mut g: Graph<F64> = Graph::new();
        let mut spec = Spec::new(seed)
            .steps(600)
            .params(12)
            .outputs(5)
            .vocab(*vocab)
            .width(16)
            .smooth();
        let (roots, syms) = build(&mut g, &mut spec);
        let pure: Vec<bool> = (0..syms.len()).map(|k| k % 2 == 0).collect();
        let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
        let ins = inputs(&mut spec.rng(), syms.len());
        let (mut w, mut want) = (Vec::new(), Vec::new());
        tape.eval(&ins, &mut w, &mut want);

        let check = |t: &Tape| {
            let (n, s) = (t.work_len(), t.state_len());
            assert!(s <= n, "seed {seed}");
            let mut a = vec![0.0; n];
            t.eval_prolog_into(&ins, &mut a);
            let mut b = vec![f64::NAN; n];
            b[..s].copy_from_slice(&a[..s]);
            let mut got = vec![0.0; t.out_len()];
            t.eval_main_into(&ins, &mut b, &mut got);
            assert!(
                same(&got[..want.len()], &want),
                "seed {seed}: state {s} of {n}"
            );
        };
        check(&tape);
        let mut trace = Vec::new();
        let (mut w2, mut o2) = (Vec::new(), Vec::new());
        tape.eval_with(&ins, &mut w2, &mut o2, &mut trace);
        let spec_tape = tape.specialize(&trace, &vec![true; trace.len()]);
        check(spec_tape.tape());
    }
}

const LANE_POISONS: [f64; 6] = [
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MIN_POSITIVE / 1024.0,
    1e308,
    -1e308,
];

fn fill_scratch_depth(depth: usize, len: usize, v: f64) {
    if depth > 0 {
        rsdag_graph::scratch::with_len(len, v, |b| {
            b.fill(v);
            fill_scratch_depth(depth - 1, len, v);
        });
    }
}

#[test]
fn spare_lanes_holding_any_value_leave_the_instances_bit_for_bit() {
    use common::{bits, circuit, exp_ln_device, same};
    use rsdag_synth::{cases, inputs, Spec, Vocabulary};
    use rsdag_tape::Cache;

    assert!(LANE_POISONS[3] != 0.0 && LANE_POISONS[3].is_subnormal());
    for case in cases(0..10, |seed| {
        Spec::new(seed)
            .steps(30 + 7 * seed as usize)
            .params(3)
            .outputs(2)
            .vocab(Vocabulary::Full)
    }) {
        let tape = &case.tape;
        assert!(tape.batch_lanes() > 1, "seed {}: blocks", case.seed);
        let stride = case.rows[0].len();
        let n_out = tape.out_len();
        let mut rng = case.spec.rng();
        let rows: Vec<f64> = (0..15).flat_map(|_| inputs(&mut rng, stride)).collect();
        let scratch_len = 64 * (tape.work_len() + stride);
        for n in [3, 5, 7, 9, 12, 15] {
            let flat = &rows[..n * stride];
            let mut clean = vec![0.0; n * n_out];
            let mut work = vec![0.0; tape.work_len()];
            fill_scratch_depth(1, scratch_len, 0.0);
            tape.eval_many_into(flat, stride, &mut work, &mut clean);
            let mut one = vec![0.0; n_out];
            for (k, ins) in flat.chunks_exact(stride).enumerate() {
                tape.eval_into(ins, &mut work, &mut one);
                assert!(
                    same(&clean[k * n_out..(k + 1) * n_out], &one),
                    "seed {} n {n}: instance {k}",
                    case.seed
                );
            }
            for v in LANE_POISONS {
                let mut out = vec![0.0; n * n_out];
                fill_scratch_depth(1, scratch_len, v);
                tape.eval_many_into(flat, stride, &mut work, &mut out);
                assert_eq!(bits(&out), bits(&clean), "seed {} n {n}: {v:e}", case.seed);
            }
        }
    }
    for n in [3, 5, 9, 12] {
        let c = circuit(n, |g| exp_ln_device(g, 2), &["p"]);
        let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &Cache::new());
        let x: Vec<f64> = (0..c.syms.len()).map(|k| 0.3 + 0.07 * k as f64).collect();
        let (mut work, mut clean, mut out, mut whole) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval_prolog(&x, &mut work);
        fill_scratch_depth(4, 1 << 16, 0.0);
        tape.eval_main(&x, &mut work, &mut clean);
        tape.eval(&x, &mut Vec::new(), &mut whole);
        assert!(same(&clean, &whole), "n {n}: main phase as whole");
        for v in LANE_POISONS {
            fill_scratch_depth(4, 1 << 16, v);
            tape.eval_main(&x, &mut work, &mut out);
            assert_eq!(bits(&out), bits(&clean), "n {n}: spare lanes {v:e}");
        }
    }
}
