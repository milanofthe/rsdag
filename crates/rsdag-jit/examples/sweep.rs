//! Size sweep of the interpreter and the native code over the programs of
//! `rsdag_synth` (seed 7, 8 parameters, 4 outputs, width 64, smooth), as CSV
//! on stdout, one line per program as soon as it is measured
//! (`docs/bench/data/ops.csv` for the README figures). Nothing lends a pool,
//! so every stage runs on the calling thread. The columns:
//!
//! - `vocab`, `steps`: the vocabulary and the number of drawn nodes.
//! - `ops`: `Tape::n_ops` of the compiled tape, after hash-consing and
//!   fusion. Every cost below is divided by it.
//! - `interp_ns_per_op`: one `Tape::eval` of one input vector, with the work
//!   and output vectors reused, timed by `common::per_call` (the best of five
//!   batches of more than 50 ms each).
//! - `native_ns_per_op`: the same for `NativeTape::eval`.
//! - `compile_ns_per_op`: `NativeTape::compile` of the tape, the best of
//!   five. The programs call no function, so the tape holds no body whose
//!   compiled form one compile could leave to the next.
//! - `tape_compile_ns_per_op`: `Tape::compile` of the built graph, the best
//!   of five, each with a fresh `Cache`. Building the graph is not included.
//!
//! `--vocab` and `--steps` take comma-separated lists and run only those
//! rows, in the order of the full sweep.
//!
//!     cargo run --release -p rsdag-jit --example sweep > docs/bench/data/ops.csv
//!     cargo run --release -p rsdag-jit --example sweep -- --vocab ring --steps 1048576

use rsdag_tape::Program;
mod common;
use common::per_call;
use rsdag_graph::{Graph, F64};
use rsdag_jit::NativeTape;
use rsdag_synth::{build, inputs, Spec, Vocabulary};
use rsdag_tape::Tape;
use std::time::Instant;

const VOCABULARIES: [(&str, Vocabulary); 3] = [
    ("ring", Vocabulary::Ring),
    ("elementary", Vocabulary::Elementary),
    ("full", Vocabulary::Full),
];
const STEPS: [usize; 6] = [1024, 4096, 16384, 65536, 262144, 1048576];
const COMPILES: usize = 5;

fn best_seconds_and_last<T>(mut compile: impl FnMut() -> T) -> (f64, T) {
    let mut best = f64::INFINITY;
    let mut last = None;
    for _ in 0..COMPILES {
        drop(last.take());
        let t = Instant::now();
        let r = compile();
        best = best.min(t.elapsed().as_secs_f64());
        last = Some(r);
    }
    (best, last.expect("at least one compile"))
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut option = |flag: &str| {
        args.iter().position(|a| a == flag).map(|i| {
            let v = args.remove(i + 1);
            args.remove(i);
            v
        })
    };
    let vocab_arg = option("--vocab");
    let steps_arg = option("--steps");
    assert!(args.is_empty(), "unknown arguments {args:?}");
    let vocabs: Vec<(&str, Vocabulary)> = match &vocab_arg {
        None => VOCABULARIES.to_vec(),
        Some(list) => {
            let names: Vec<&str> = list.split(',').map(str::trim).collect();
            for n in &names {
                assert!(
                    VOCABULARIES.iter().any(|(name, _)| name == n),
                    "--vocab ring|elementary|full[,...], not {n}"
                );
            }
            (VOCABULARIES.into_iter())
                .filter(|(name, _)| names.contains(name))
                .collect()
        }
    };
    let steps: Vec<usize> = match &steps_arg {
        None => STEPS.to_vec(),
        Some(list) => {
            let mut s: Vec<usize> = (list.split(','))
                .map(|v| v.trim().parse().expect("--steps <n>[,<n>...]"))
                .collect();
            s.sort_unstable();
            s.dedup();
            s
        }
    };
    let run = common::Run::new("sweep");
    run.param("vocab", vocab_arg.as_deref().unwrap_or("all"));
    run.param("steps", steps_arg.as_deref().unwrap_or("all"));
    println!("vocab,steps,ops,interp_ns_per_op,native_ns_per_op,compile_ns_per_op,tape_compile_ns_per_op");
    for &(name, vocab) in &vocabs {
        for &steps in &steps {
            let mut g: Graph<F64> = Graph::new();
            let mut spec = Spec::new(7)
                .steps(steps)
                .params(8)
                .outputs(4)
                .vocab(vocab)
                .width(64)
                .smooth();
            let (roots, syms) = build(&mut g, &mut spec);
            let (t_t, tape) = best_seconds_and_last(|| {
                Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new())
            });
            assert!(
                tape.bundles().is_empty(),
                "a synth program calls no function"
            );
            let n = tape.n_ops().max(1) as f64;
            let ins = inputs(&mut spec.rng(), syms.len());
            let (mut w, mut o) = (Vec::new(), Vec::new());
            let t_i = per_call(|| tape.eval(&ins, &mut w, &mut o)) * 1e9 / n;
            let (t_c, native) =
                best_seconds_and_last(|| NativeTape::compile(&tape).expect("compile"));
            let (mut nw, mut no) = (Vec::new(), Vec::new());
            let t_n = per_call(|| native.eval(&ins, &mut nw, &mut no)) * 1e9 / n;
            let (t_c, t_t) = (t_c * 1e9 / n, t_t * 1e9 / n);
            println!(
                "{name},{steps},{},{t_i:.3},{t_n:.3},{t_c:.2},{t_t:.2}",
                tape.n_ops()
            );
        }
    }
}
