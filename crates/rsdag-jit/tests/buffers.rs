//! These tests cover the caller's work and output buffers.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::{bits, outputs, sine_series, sym};

use rsdag_graph::{Graph, F64};
use rsdag_jit::{NativeTape, Options};
use rsdag_tape::Program;
use rsdag_tape::Tape;

#[test]
fn sine_and_cosine_follow_values_across_chunks_and_slot_reuse() {
    let mut g = Graph::<F64>::new();
    let (x, xs) = sym(&mut g, "x");
    let (y, ys) = sym(&mut g, "y");
    let sum = g.add(x, y);
    let mut chain = sum;
    for _ in 0..6 {
        let s = g.sin(chain);
        chain = g.cos(s);
    }
    let roots = [g.sin(x), g.cos(y), g.cos(sum), chain, g.cos(x), g.sin(y)];
    let tape = Tape::compile(&g, &roots, &[xs, ys], &rsdag_tape::Cache::new());
    for chunk_ops in [1, rsdag_jit::CHUNK_OPS] {
        let opts = Options {
            chunk_ops,
            ..Options::default()
        };
        let native = NativeTape::compile_opts(&tape, &opts, &[]).unwrap();
        let mut work = vec![f64::NAN; native.work_len()];
        let mut out = [f64::NAN; 6];
        for x in [-0.0, 0.25, -2.0, f64::MAX, f64::INFINITY, f64::NAN] {
            let inputs = [x, 0.75];
            native.eval_into(&inputs, &mut work, &mut out);
            assert!(common::same(&out, &outputs(&tape, &inputs)), "{x}");
        }
    }
}

#[test]
fn mixed_outputs_keep_their_order_across_main_passes() {
    let mut g = Graph::<F64>::new();
    let (p, ps) = sym(&mut g, "p");
    let (x, xs) = sym(&mut g, "x");
    let scale = g.mul(p, p);
    let scaled = g.mul(scale, x);
    let mut result = scaled;
    for _ in 0..6 {
        result = g.sin(result);
    }
    let square = g.mul(x, x);
    let total = g.add(result, x);
    let roots = [total, result, x, scale, scaled, result, square];
    let tape = Tape::compile_split(
        &g,
        &roots,
        &[ps, xs],
        &[true, false],
        &rsdag_tape::Cache::new(),
    );
    let live = *tape.outputs().last().unwrap();
    for chunk_ops in [1, rsdag_jit::CHUNK_OPS] {
        let opts = Options {
            chunk_ops,
            ..Options::default()
        };
        let native = NativeTape::compile_opts(&tape, &opts, &[live]).unwrap();
        let mut work = vec![f64::NAN; native.work_len()];
        native.eval_prolog_into(&[1.5], &mut work);
        for x in [-0.0, 0.25, -2.0] {
            let inputs = [1.5, x];
            let expected = outputs(&tape, &inputs);
            let mut out = vec![f64::NAN; roots.len()];
            native.eval_main_into(&inputs, &mut work, &mut out);
            assert_eq!(bits(&out), bits(&expected), "{chunk_ops} ops, x = {x}");
            assert_eq!(
                work[live as usize].to_bits(),
                expected.last().unwrap().to_bits()
            );
        }
    }
}

#[test]
fn a_short_output_slice_is_rejected_before_writing_past_it() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let mut g = Graph::<F64>::new();
    let (x, xs) = sym(&mut g, "x");
    let square = g.mul(x, x);
    let tape = Tape::compile(&g, &[x, square], &[xs], &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).unwrap();
    let mut work = vec![0.0; native.work_len()];
    let mut out = [0.0, -1.0];
    let caught = catch_unwind(AssertUnwindSafe(|| {
        native.eval_into(&[2.0], &mut work, &mut out[..1]);
    }));
    assert!(caught.is_err());
    assert_eq!(out[1], -1.0);
}

#[test]
fn a_reused_buffer_gives_the_fresh_result() {
    let mut g: Graph<F64> = Graph::new();
    let (big, syms) = sine_series(&mut g, 300);
    let (small, _) = sine_series(&mut g, 7);
    let big_tape =
        Tape::compile_split(&g, &[big], &syms, &[true, false], &rsdag_tape::Cache::new());
    let small_tape = Tape::compile_split(
        &g,
        &[small],
        &syms,
        &[true, false],
        &rsdag_tape::Cache::new(),
    );
    let big_native = NativeTape::compile(&big_tape).expect("compile");
    let small_native = NativeTape::compile(&small_tape).expect("compile");
    let inputs: [f64; 2] = [0.3, 0.7];
    let (mut work, mut out) = (Vec::new(), Vec::new());
    big_native.eval(&inputs, &mut work, &mut out);
    let stale = work.len();
    small_native.eval_prolog(&inputs, &mut work);
    assert_eq!(work.len(), stale);
    small_native.eval_main(&inputs, &mut work, &mut out);
    let (mut fw, mut fo) = (Vec::new(), Vec::new());
    small_native.eval(&inputs, &mut fw, &mut fo);
    assert_eq!(out[0].to_bits(), fo[0].to_bits());
    let mut poisoned = vec![f64::NAN; stale];
    small_native.eval_prolog(&inputs, &mut poisoned);
    small_native.eval_main(&inputs, &mut poisoned, &mut out);
    assert_eq!(out[0].to_bits(), fo[0].to_bits());
}
