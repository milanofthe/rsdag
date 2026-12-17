//! Per-binding variants natively: the variants compiled like the full body,
//! bit for bit the interpreter through bindings that flip the branches,
//! built in the background or by the prolog that needs them, taken up by
//! an episode already running, a state one backend's prolog left read alike
//! by the other's main phase, and a form of the body per set of options.

use rsdag_tape::Program;
#[path = "../../rsdag-tape/tests/param_variants.rs"]
mod variants;

use rsdag_jit::{Batch, Lanes, NativeTape, Options, CHUNK_OPS};
use rsdag_tape::{Adaptive, Policy, Tape};
use variants::common::identical;
use variants::{circuit, inputs, main_phase_allocations, variant_of};

#[test]
fn variants_run_natively() {
    for n in [1usize, 12] {
        let c = circuit(n);
        let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
        let native = NativeTape::compile(&tape).expect("native");
        let (mut w, mut want) = (Vec::new(), Vec::new());
        let (mut nw, mut got) = (Vec::new(), Vec::new());
        for binding in [0u32, 0b1010_0101, 0xff, 0] {
            native.eval_prolog(&inputs(n, 0.0, binding), &mut nw);
            for t in [0.0, 0.5] {
                let ins = inputs(n, t, binding);
                tape.eval(&ins, &mut w, &mut want);
                native.eval_main(&ins, &mut nw, &mut got);
                assert!(
                    identical(&got, &want),
                    "{n} at {binding:#x}, t = {t}, full body"
                );
            }
            for _ in 0..3 {
                rspool::background::drain();
                native.eval_prolog(&inputs(n, 0.0, binding), &mut nw);
            }
            for t in [0.0, 0.5, -1.25] {
                let ins = inputs(n, t, binding);
                tape.eval(&ins, &mut w, &mut want);
                native.eval_main(&ins, &mut nw, &mut got);
                assert!(identical(&got, &want), "{n} at {binding:#x}, t = {t}");
            }
        }
    }
}

#[test]
fn an_episode_takes_the_variants_that_land_after_its_prolog() {
    let n = 12;
    let c = circuit(n);
    let reference =
        Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let s = tape.state_len();
    let policy = Policy {
        jit: true,
        kick_after: 1,
        choices: rsdag_tape::ChoicePolicy {
            enabled: false,
            ..Default::default()
        },
        ..Policy::default()
    };
    let program = Adaptive::new(tape, policy, Some(rsdag_jit::compiler()));
    let binding = 0b1010_0101;
    let (mut w, mut want) = (Vec::new(), Vec::new());
    let (mut aw, mut got) = (Vec::new(), Vec::new());
    let mut ep = program.eval_prolog(&inputs(n, 0.0, binding), &mut aw);
    let full = aw[..s].to_vec();
    for k in 0..8 {
        rspool::background::drain();
        let ins = inputs(n, 0.25 * k as f64, binding);
        reference.eval(&ins, &mut w, &mut want);
        program.eval_main(&mut ep, &ins, &mut aw, &mut got);
        assert!(identical(&got, &want), "pass {k}");
    }
    assert!(program.native().is_some(), "the native code landed");
    assert!(program.tape().forms_epoch() > 0, "the variants landed");
    assert!(
        !identical(&aw[..s], &full),
        "the episode laid its state out again, on the variants"
    );
}

#[test]
fn a_native_prolog_builds_its_variant_without_the_background() {
    let n = 12;
    let c = circuit(n);
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let opts = Options {
        background: false,
        ..Options::default()
    };
    let native = NativeTape::compile_opts(&tape, &opts, &[]).expect("native");
    let body = native.bundles()[0].clone();
    assert_ne!(variant_of(body.as_ref(), &[0.4, 2.0]), 0.0);
    let (mut w, mut want) = (Vec::new(), Vec::new());
    let (mut nw, mut got) = (Vec::new(), Vec::new());
    for binding in [0u32, 0b0110_1001] {
        native.eval_prolog(&inputs(n, 0.0, binding), &mut nw);
        let ins = inputs(n, 0.5, binding);
        tape.eval(&ins, &mut w, &mut want);
        native.eval_main(&ins, &mut nw, &mut got);
        assert!(identical(&got, &want), "at {binding:#x}");
    }
}

#[test]
fn programs_compiled_with_other_options_run_other_forms_of_a_body() {
    let c = circuit(1);
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let base = Options::default();
    let options = [
        base,
        Options {
            chunk_ops: CHUNK_OPS | 1 << 29,
            background: false,
            ..base
        },
        Options {
            chunk_ops: CHUNK_OPS | 1 << 30,
            ..base
        },
        Options {
            batch: Batch::Parallel,
            ..base
        },
        Options {
            lanes: Lanes::Always,
            ..base
        },
        Options {
            lanes: Lanes::Never,
            ..base
        },
        Options {
            background: false,
            ..base
        },
    ];
    let form = |opts: &Options| {
        let native = NativeTape::compile_opts(&tape, opts, &[]).expect("native");
        native.bundles()[0].clone()
    };
    let forms: Vec<_> = options.iter().map(|o| (o, form(o))).collect();
    assert!(
        std::sync::Arc::ptr_eq(&forms[0].1, &form(&base)),
        "the same options find the same form"
    );
    for (k, (a, fa)) in forms.iter().enumerate() {
        for (b, fb) in &forms[k + 1..] {
            assert!(
                !std::sync::Arc::ptr_eq(fa, fb),
                "{a:?} and {b:?} share a form"
            );
        }
    }
}

#[test]
fn a_prolog_of_one_backend_serves_the_main_phase_of_the_other() {
    let n = 12;
    let c = circuit(n);
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).expect("native");
    let s = tape.state_len();
    let (mut w, mut want) = (Vec::new(), Vec::new());
    let mut got = Vec::new();
    for binding in [0x3cu32, 0xc3] {
        let ins = inputs(n, 0.75, binding);
        tape.eval(&ins, &mut w, &mut want);
        let mut iw = vec![0.0; tape.work_len()];
        tape.eval_prolog_into(&inputs(n, 0.0, binding), &mut iw);
        let mut nw = Vec::new();
        native.eval_prolog(&inputs(n, 0.0, binding ^ 0xff), &mut nw);
        nw[..s].copy_from_slice(&iw[..s]);
        native.eval_main(&ins, &mut nw, &mut got);
        assert!(identical(&got, &want), "interpreter prolog, native main");
        native.eval_prolog(&inputs(n, 0.0, binding), &mut nw);
        let mut iw2 = vec![f64::NAN; tape.work_len()];
        iw2[..s].copy_from_slice(&nw[..s]);
        let mut o = vec![0.0; tape.out_len()];
        tape.eval_main_into(&ins, &mut iw2, &mut o);
        assert!(identical(&o, &want), "native prolog, interpreter main");
    }
}

#[test]
fn the_native_main_phase_of_a_binding_does_not_allocate() {
    let native =
        |t: Tape| -> Box<dyn Program> { Box::new(NativeTape::compile(&t).expect("native")) };
    assert_eq!(main_phase_allocations(native, rspool::background::drain), 0);
}

#[test]
fn variant_body_runs_natively_in_whole_phase_and_steady_state_prolog_allocates_nothing() {
    let n = 12;
    let c = circuit(n);
    let whole_tape = Tape::compile(&c.g, &c.roots, &c.syms, &rsdag_tape::Cache::new());
    assert!(
        variants::runs_variants(&whole_tape.bundles()[0]),
        "the body with selects is a VariantBody"
    );
    let whole_native = NativeTape::compile(&whole_tape).expect("native whole");
    let body = &whole_native.bundles()[0];
    assert_eq!(
        body.rate().ns_per_op(),
        f64::from(rsdag_tape::constants::NATIVE_NS_PER_OP),
        "VariantBody must report native rate"
    );
    assert!(
        body.batch_lanes() <= 4,
        "VariantBody must report native batch_lanes (<= 4), got {}",
        body.batch_lanes()
    );
    let ins = inputs(n, 0.5, 0b1010_0101);
    let (mut iw, mut want) = (Vec::new(), Vec::new());
    let (mut nw, mut got) = (Vec::new(), Vec::new());
    whole_tape.eval(&ins, &mut iw, &mut want);
    whole_native.eval(&ins, &mut nw, &mut got);
    assert!(identical(&got, &want), "Phase::Whole native vs interpreter");

    let split_tape =
        Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let opts = Options {
        background: false,
        ..Options::default()
    };
    let split_native = NativeTape::compile_opts(&split_tape, &opts, &[]).expect("native split");
    let mut sw = vec![0.0; split_native.work_len()];
    let mut so = vec![0.0; split_native.out_len()];
    let prolog_allocs = variants::common::allocs::after_a_warm_up(20, || {
        split_native.eval_prolog_into(&ins, &mut sw)
    });
    assert_eq!(
        prolog_allocs, 0,
        "steady-state VariantBody prolog allocated"
    );
    let main_allocs = variants::common::allocs::after_a_warm_up(20, || {
        split_native.eval_main_into(&ins, &mut sw, &mut so)
    });
    assert_eq!(main_allocs, 0, "steady-state VariantBody main allocated");
}
