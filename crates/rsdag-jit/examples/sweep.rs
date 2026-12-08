//! Size sweep of the interpreter and the native code: ns per op evaluated
//! and ns per op compiled, per program size and vocabulary, as CSV on
//! stdout (`docs/bench/data/ops.csv` for the README figures).
//!
//!     cargo run --release -p rsdag-jit --example sweep > docs/bench/data/ops.csv

use rsdag_tape::Program;
mod common;
use common::per_call;
use rsdag_graph::{Graph, F64};
use rsdag_jit::NativeTape;
use rsdag_synth::{build, inputs, Spec, Vocabulary};
use rsdag_tape::Tape;
use std::time::Instant;
fn main() {
    let _run = common::Run::new("sweep");
    println!("vocab,steps,ops,interp_ns_per_op,native_ns_per_op,compile_ns_per_op,tape_compile_ns_per_op");
    for (name, vocab) in [
        ("ring", Vocabulary::Ring),
        ("elementary", Vocabulary::Elementary),
        ("full", Vocabulary::Full),
    ] {
        for steps in [1024usize, 4096, 16384, 65536, 262144, 1048576] {
            let mut g: Graph<F64> = Graph::new();
            let mut spec = Spec::new(7)
                .steps(steps)
                .params(8)
                .outputs(4)
                .vocab(vocab)
                .width(64)
                .smooth();
            let (roots, syms) = build(&mut g, &mut spec);
            let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
            let best_of = 5;
            let t_t = (0..best_of)
                .map(|_| {
                    let t = Instant::now();
                    let _ = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
                    t.elapsed().as_secs_f64() * 1e9
                })
                .fold(f64::INFINITY, f64::min)
                / tape.n_ops().max(1) as f64;
            let ins = inputs(&mut spec.rng(), syms.len());
            let n = tape.n_ops().max(1);
            let (mut w, mut o) = (Vec::new(), Vec::new());
            let t_i = per_call(|| tape.eval(&ins, &mut w, &mut o)) * 1e9 / n as f64;
            let t0 = Instant::now();
            let native = NativeTape::compile(&tape).expect("compile");
            let t_c = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
            let (mut nw, mut no) = (Vec::new(), Vec::new());
            let t_n = per_call(|| native.eval(&ins, &mut nw, &mut no)) * 1e9 / n as f64;
            println!("{name},{steps},{n},{t_i:.3},{t_n:.3},{t_c:.2},{t_t:.2}");
        }
    }
}
