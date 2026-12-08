//! The interpreter and the native code behind one interface: the same
//! outputs through `Program`, and a prolog by either serves the other's
//! main phase.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::allocs::after_a_warm_up;
use common::{cells, pool, same};

use rsdag_graph::{Graph, F64};
use rsdag_jit::{Batch, NativeTape, Options};
use rsdag_synth::{build, inputs, Spec, Vocabulary};
use rsdag_tape::{parallel, Adaptive, Policy, Program, Tape};

#[test]
fn both_backends_through_one_interface() {
    for (seed, vocab) in (0..24u64).zip(
        [Vocabulary::Ring, Vocabulary::Elementary, Vocabulary::Full]
            .iter()
            .cycle(),
    ) {
        let mut g: Graph<F64> = Graph::new();
        let mut spec = Spec::new(seed)
            .steps(500)
            .params(10)
            .outputs(4)
            .vocab(*vocab)
            .width(12)
            .smooth();
        let (roots, syms) = build(&mut g, &mut spec);
        let pure: Vec<bool> = (0..syms.len()).map(|k| k % 3 == 0).collect();
        let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
        let native = NativeTape::compile(&tape).expect("native");
        let backends: [&dyn Program; 2] = [&tape, &native];
        let ins = inputs(&mut spec.rng(), syms.len());
        let mut outs = Vec::new();
        for p in backends {
            assert!(ins.len() >= p.n_inputs());
            let mut w = vec![0.0; p.work_len()];
            let mut o = vec![0.0; p.out_len()];
            p.eval_into(&ins, &mut w, &mut o);
            outs.push(o);
        }
        assert!(same(&outs[0], &outs[1]), "seed {seed}: eval_into");
        for (a, b) in [(0, 1), (1, 0)] {
            let (pa, pb) = (backends[a], backends[b]);
            assert_eq!(pa.state_len(), pb.state_len());
            let mut wa = vec![0.0; pa.work_len()];
            pa.eval_prolog_into(&ins, &mut wa);
            let mut wb = vec![f64::NAN; pb.work_len()];
            let s = pb.state_len();
            wb[..s].copy_from_slice(&wa[..s]);
            let mut o = vec![0.0; pb.out_len()];
            pb.eval_main_into(&ins, &mut wb, &mut o);
            assert!(
                same(&o, &outs[0]),
                "seed {seed}: prolog by {a}, main by {b}"
            );
        }
    }
}

#[test]
fn native_phases_and_the_adaptive_program_do_not_allocate_once_warm() {
    let c = cells(64, 16);
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let ins: Vec<f64> = (0..c.syms.len()).map(|k| 0.2 + 0.01 * k as f64).collect();
    let batched = Options {
        batch: Batch::Always,
        ..Options::default()
    };
    for native in [
        NativeTape::compile(&tape).expect("native"),
        NativeTape::compile_opts(&tape, &batched, &[]).expect("native"),
    ] {
        let mut work = vec![0.0; native.work_len()];
        let mut out = vec![0.0; native.out_len()];
        native.eval_into(&ins, &mut work, &mut out);
        rspool::background::drain();
        let mut phases = || {
            let prolog = after_a_warm_up(5, || native.eval_prolog_into(&ins, &mut work));
            let main = after_a_warm_up(5, || native.eval_main_into(&ins, &mut work, &mut out));
            [prolog, main]
        };
        assert_eq!(phases(), [0; 2], "serial");
        assert_eq!(
            parallel::install_lent(pool(4), &mut phases),
            [0; 2],
            "on a pool"
        );
    }

    let policy = Policy::default();
    let settle = u64::from(policy.kick_after) + policy.choices.compile_after;
    let program = Adaptive::new(tape, policy, Some(rsdag_jit::compiler()));
    let (mut work, mut out) = (Vec::new(), Vec::new());
    let mut episode = program.eval_prolog(&ins, &mut work);
    for _ in 0..settle {
        program.eval_main(&mut episode, &ins, &mut work, &mut out);
    }
    rspool::background::drain();
    assert!(program.native().is_some(), "the native code landed");
    assert_eq!(
        after_a_warm_up(20, || program.eval_main(
            &mut episode,
            &ins,
            &mut work,
            &mut out
        )),
        0,
        "the adaptive main phase on native code"
    );
}
