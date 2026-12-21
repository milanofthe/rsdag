//! Adaptive compilation, choice-specialized native bodies, and per-binding
//! parameter variants: every rung agrees with the interpreter bit for bit,
//! including background compilation, option keying, cross-backend state
//! sharing, and steady-state allocation freedom.

#[path = "../../rsdag-tape/tests/param_variants.rs"]
mod variants;

use rsdag_graph::{Graph, Node, OutputRole, ParamRole, Scope, SymbolId, F64};
use rsdag_jit::{Batch, Lanes, NativeTape, Options, CHUNK_OPS};
use rsdag_synth::{build, inputs as synth_inputs, Rng, Spec, Vocabulary};
use rsdag_tape::{Adaptive, Policy, Program, Tape};
use variants::common::{choice_device, choice_tape, circuit as make_circuit, identical, same};
use variants::{circuit, inputs as variant_inputs, main_phase_allocations, variant_of};

fn program(seed: u64) -> (Tape, Vec<f64>, Vec<bool>) {
    let mut g: Graph<F64> = Graph::new();
    let mut spec = Spec::new(seed)
        .steps(900)
        .params(10)
        .outputs(5)
        .vocab(Vocabulary::Full)
        .width(14)
        .selects(2);
    let (roots, syms) = build(&mut g, &mut spec);
    let pure: Vec<bool> = (0..syms.len()).map(|k| k % 3 == 0).collect();
    let ins = synth_inputs(&mut spec.rng(), syms.len());
    (
        Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new()),
        ins,
        pure,
    )
}

fn drift(rng: &mut Rng, ins: &mut [f64], pure: &[bool], params_too: bool) {
    for (x, &p) in ins.iter_mut().zip(pure) {
        if !p || params_too {
            *x += ((rng.next_u64() % 2001) as f64 / 1000.0 - 1.0) * 0.3;
        }
    }
}

fn matches_episode_main(
    reference: &Tape,
    native_ref: &NativeTape,
    ins: &[f64],
    iw: &[f64],
    got: &[f64],
    native_ready: bool,
) -> bool {
    let (mut rw, mut ro) = (Vec::new(), Vec::new());
    reference.eval(ins, &mut rw, &mut ro);
    if !rsdag_graph::semantics::fused() || !native_ready {
        return same(got, &ro);
    }
    if same(got, &ro) {
        return true;
    }
    let (mut rnw, mut rno) = (Vec::new(), Vec::new());
    native_ref.eval(ins, &mut rnw, &mut rno);
    if same(got, &rno) {
        return true;
    }
    let s = reference.state_len();
    let mut mix_w = vec![0.0; native_ref.work_len()];
    mix_w[..s].copy_from_slice(&iw[..s]);
    let mut mix_o = vec![0.0; native_ref.out_len()];
    native_ref.eval_main_into(ins, &mut mix_w, &mut mix_o);
    same(got, &mix_o)
}

#[test]
fn every_rung_is_the_interpreter() {
    let mut seen_flip = false;
    for seed in 0..6u64 {
        let (tape, mut ins, pure) = program(seed);
        let policy = Policy {
            choices: rsdag_tape::ChoicePolicy {
                min_selects: 1,
                min_shrink_pct: 0,
                ..Default::default()
            },
            kick_after: 2,
            ..Policy::default()
        };
        let a = Adaptive::new(tape, policy, Some(rsdag_jit::compiler()));
        let reference = a.tape();
        let native_ref = NativeTape::compile(reference).expect("native reference");
        let mut rng = Rng::new(seed + 100);
        let (mut w, mut o, mut rw, mut ro, mut rnw, mut rno) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let mut iw = vec![0.0; reference.work_len()];
        for episode in 0..60 {
            drift(&mut rng, &mut ins, &pure, true);
            if episode % 3 == 0 {
                a.eval(&ins, &mut w, &mut o);
                reference.eval(&ins, &mut rw, &mut ro);
                if !rsdag_graph::semantics::fused() || a.native().is_none() {
                    assert!(same(&o, &ro), "seed {seed} episode {episode}: eval");
                } else {
                    native_ref.eval(&ins, &mut rnw, &mut rno);
                    assert!(
                        same(&o, &ro) || same(&o, &rno),
                        "seed {seed} episode {episode}: eval"
                    );
                }
                continue;
            }
            let mut ep = a.eval_prolog(&ins, &mut w);
            reference.eval_prolog_into(&ins, &mut iw);
            for it in 0..8 {
                drift(&mut rng, &mut ins, &pure, false);
                a.eval_main(&mut ep, &ins, &mut w, &mut o);
                assert!(
                    matches_episode_main(
                        reference,
                        &native_ref,
                        &ins,
                        &iw,
                        &o,
                        a.native().is_some(),
                    ),
                    "seed {seed} episode {episode} iteration {it}"
                );
            }
            if episode % 10 == 5 {
                rspool::background::drain();
            }
        }
        rspool::background::drain();
        let st = a.stats();
        assert!(st.native, "seed {seed}: the native code landed");
        assert!(
            st.specializations > 0 || st.spec_off,
            "seed {seed}: specialization ran: {st:?}"
        );
        seen_flip |= st.flips > 0;
    }
    assert!(seen_flip, "some region flipped in some run");
}

#[test]
fn without_the_jit_it_stays_interpreted_and_correct() {
    let (tape, ins, _) = program(7);
    let a = Adaptive::new(
        tape,
        Policy {
            jit: false,
            ..Policy::default()
        },
        Some(rsdag_jit::compiler()),
    );
    let reference = a.tape();
    let (mut w, mut o, mut rw, mut ro) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..20 {
        a.eval(&ins, &mut w, &mut o);
    }
    rspool::background::drain();
    assert!(a.native().is_none());
    reference.eval(&ins, &mut rw, &mut ro);
    assert!(same(&o, &ro));
}

#[test]
fn a_pass_dearer_than_the_compile_waits_for_it() {
    let mut g: Graph<F64> = Graph::new();
    let x = g.sym("x");
    let Node::Symbol(xs) = *g.node(x) else {
        unreachable!()
    };
    let mut y = x;
    for k in 0..32 {
        let w = g.konst_f64(0.9 + 1e-3 * k as f64);
        let t = g.tanh(y);
        y = g.mul(w, t);
    }
    let mut s = Scope::new(&mut g, "f");
    s.param(xs, ParamRole::Free);
    let f = s.close([(y, OutputRole::Plain)]);
    let n = 20000;
    let mut syms: Vec<SymbolId> = Vec::new();
    let mut calls = Vec::new();
    for k in 0..n {
        let e = g.sym(&format!("x{k}"));
        let Node::Symbol(s) = *g.node(e) else {
            unreachable!()
        };
        syms.push(s);
        calls.push(g.call(f, 0, &[e]));
    }
    let sum = g.reduce(rsdag_graph::ReduceOp::Sum, calls);
    let ins: Vec<f64> = (0..n).map(|k| 1e-4 * k as f64).collect();
    for wait in [true, false] {
        let tape = Tape::compile(&g, &[sum], &syms, &rsdag_tape::Cache::new());
        let policy = Policy {
            kick_after: u32::MAX,
            wait,
            ..Policy::default()
        };
        let a = Adaptive::new(tape, policy, Some(rsdag_jit::compiler()));
        let (mut w, mut o, mut rw, mut ro) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        a.eval(&ins, &mut w, &mut o);
        rspool::background::drain();
        assert_eq!(a.native().is_some(), wait, "wait {wait}");
        a.tape().eval(&ins, &mut rw, &mut ro);
        assert!(same(&o, &ro), "wait {wait}");
    }
}

#[test]
fn adaptive_and_session_into_match_vec_paths_with_native_code() {
    let (tape, mut ins, pure) = program(11);
    let policy = Policy {
        choices: rsdag_tape::ChoicePolicy {
            min_selects: 1,
            min_shrink_pct: 0,
            ..Default::default()
        },
        kick_after: 2,
        ..Policy::default()
    };
    let a = Adaptive::new(tape, policy, Some(rsdag_jit::compiler()));
    let reference = a.tape();
    let native_ref = NativeTape::compile(reference).expect("native reference");
    let mut rng = Rng::new(77);
    let mut work = vec![0.0; a.work_len()];
    let mut out = vec![0.0; a.out_len()];
    let (mut rw, mut ro, mut rnw, mut rno) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut iw = vec![0.0; reference.work_len()];
    let mut session = rsdag_tape::Session::new(&a, ins.clone());
    for episode in 0..30 {
        drift(&mut rng, &mut ins, &pure, true);
        if episode % 3 == 0 {
            a.eval_into(&ins, &mut work, &mut out);
            reference.eval(&ins, &mut rw, &mut ro);
            if !rsdag_graph::semantics::fused() || a.native().is_none() {
                assert!(same(&out, &ro), "episode {episode}: eval_into");
            } else {
                native_ref.eval(&ins, &mut rnw, &mut rno);
                assert!(
                    same(&out, &ro) || same(&out, &rno),
                    "episode {episode}: eval_into"
                );
            }
            continue;
        }
        let mut ep = a.eval_prolog_into(&ins, &mut work);
        reference.eval_prolog_into(&ins, &mut iw);
        session.inputs_mut().copy_from_slice(&ins);
        session.eval_prolog_into(&a);
        for it in 0..6 {
            drift(&mut rng, &mut ins, &pure, false);
            a.eval_main_into(&mut ep, &ins, &mut work, &mut out);
            assert!(
                matches_episode_main(
                    reference,
                    &native_ref,
                    &ins,
                    &iw,
                    &out,
                    a.native().is_some(),
                ),
                "episode {episode} iter {it}: eval_main_into"
            );
            let mut sout = vec![0.0; a.out_len()];
            session.inputs_mut().copy_from_slice(&ins);
            session.eval_into(&a, &mut sout);
            assert!(
                matches_episode_main(
                    reference,
                    &native_ref,
                    &ins,
                    &iw,
                    &sout,
                    a.native().is_some(),
                ),
                "episode {episode} iter {it}: session.eval_into"
            );
        }
        if episode % 8 == 4 {
            rspool::background::drain();
        }
    }
    rspool::background::drain();
    assert!(a.stats().native, "native code landed during *_into calls");
}

#[test]
fn native_bodies_specialized_over_their_choices_are_the_full_bodies() {
    let build_choice = |n: usize, choices: bool| -> (Tape, Vec<f64>) {
        let c = make_circuit(n, |g| choice_device(g, true), &["p"]);
        let ins = (0..n)
            .flat_map(|i| [0.7 + 0.2 * i as f64 / n as f64, 0.6 + 0.001 * i as f64])
            .collect();
        (choice_tape(&c, choices), ins)
    };
    for lanes in [Lanes::Never, Lanes::Always] {
        for n in [5usize, 64] {
            for background in [false, true] {
                let (spec, mut ins) = build_choice(n, true);
                let (plain, _) = build_choice(n, false);
                let opts = Options {
                    background,
                    lanes,
                    ..Options::default()
                };
                let native = NativeTape::compile_opts(&spec, &opts, &[]).expect("native code");
                let (mut wn, mut wp) = (Vec::new(), Vec::new());
                let (mut got, mut want) = (Vec::new(), Vec::new());
                native.eval_prolog(&ins, &mut wn);
                plain.eval_prolog(&ins, &mut wp);
                for k in 0..80 {
                    for i in 0..n {
                        ins[2 * i] += 0.004 * if i % 2 == 0 { 1.0 } else { -1.0 };
                    }
                    native.eval_main(&ins, &mut wn, &mut got);
                    plain.eval_main(&ins, &mut wp, &mut want);
                    assert!(
                        same(&got, &want),
                        "{n} instances, step {k}, {lanes:?}, background {background}"
                    );
                    if background && k % 20 == 0 {
                        rspool::background::drain();
                    }
                }
            }
        }
    }
}

#[test]
fn variants_run_natively() {
    for n in [1usize, 12] {
        let c = circuit(n);
        let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
        let native = NativeTape::compile(&tape).expect("native");
        let (mut w, mut want) = (Vec::new(), Vec::new());
        let (mut nw, mut got) = (Vec::new(), Vec::new());
        for binding in [0u32, 0b1010_0101, 0xff, 0] {
            native.eval_prolog(&variant_inputs(n, 0.0, binding), &mut nw);
            for t in [0.0, 0.5] {
                let ins = variant_inputs(n, t, binding);
                tape.eval(&ins, &mut w, &mut want);
                native.eval_main(&ins, &mut nw, &mut got);
                assert!(
                    identical(&got, &want),
                    "{n} at {binding:#x}, t = {t}, full body"
                );
            }
            for _ in 0..3 {
                rspool::background::drain();
                native.eval_prolog(&variant_inputs(n, 0.0, binding), &mut nw);
            }
            for t in [0.0, 0.5, -1.25] {
                let ins = variant_inputs(n, t, binding);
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
    let mut ep = program.eval_prolog(&variant_inputs(n, 0.0, binding), &mut aw);
    let full = aw[..s].to_vec();
    for k in 0..8 {
        rspool::background::drain();
        let ins = variant_inputs(n, 0.25 * k as f64, binding);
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
    assert_ne!(variant_of(&*body, &[0.4, 2.0]), 0.0);
    let (mut w, mut want) = (Vec::new(), Vec::new());
    let (mut nw, mut got) = (Vec::new(), Vec::new());
    for binding in [0u32, 0b0110_1001] {
        native.eval_prolog(&variant_inputs(n, 0.0, binding), &mut nw);
        let ins = variant_inputs(n, 0.5, binding);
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
        NativeTape::compile_opts(&tape, opts, &[])
            .expect("native")
            .bundles()[0]
            .clone()
    };
    let forms: Vec<_> = options.iter().map(|o| (o, form(o))).collect();
    assert!(
        forms[0].1.same(&form(&base)),
        "the same options find the same form"
    );
    for (k, (a, fa)) in forms.iter().enumerate() {
        for (b, fb) in &forms[k + 1..] {
            assert!(!fa.same(fb), "{a:?} and {b:?} share a form");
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
        let ins = variant_inputs(n, 0.75, binding);
        tape.eval(&ins, &mut w, &mut want);
        let mut iw = vec![0.0; tape.work_len()];
        tape.eval_prolog_into(&variant_inputs(n, 0.0, binding), &mut iw);
        let mut nw = Vec::new();
        native.eval_prolog(&variant_inputs(n, 0.0, binding ^ 0xff), &mut nw);
        nw[..s].copy_from_slice(&iw[..s]);
        native.eval_main(&ins, &mut nw, &mut got);
        assert!(identical(&got, &want), "interpreter prolog, native main");
        native.eval_prolog(&variant_inputs(n, 0.0, binding), &mut nw);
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
    let ins = variant_inputs(n, 0.5, 0b1010_0101);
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

#[test]
fn native_compile_and_background_jobs_record_scopes_under_caller_context() {
    use rsprobe::{Context, Level, Tally};
    use std::sync::Arc;

    let (tape, ins, _) = program(0);
    let opts = Options {
        chunk_ops: 64,
        lanes: Lanes::Always,
        ..Options::default()
    };

    let direct_tally = Tally::default();
    let direct_ctx = Context::builder()
        .threshold(Level::DEBUG)
        .sink(direct_tally.clone())
        .build();
    let widest_block = {
        let _on = direct_ctx.enter();
        let _root = rsprobe::scope!("direct jit");
        rspool::install_lent(variants::common::pool(4), || {
            let native = NativeTape::compile_opts(&tape, &opts, &[]).expect("native");
            let n = 4;
            let many: Vec<f64> = (0..n).flat_map(|_| ins.iter().copied()).collect();
            let mut work = vec![0.0; native.work_len()];
            let mut outs = vec![0.0; n * native.out_len()];
            native.eval_many_chunk(&many, ins.len(), &mut work, &mut outs);
            native.widest_block()
        })
    };
    assert_eq!(direct_tally.at(Level::WARN), 0);
    assert_eq!(direct_tally.at(Level::ERROR), 0);
    let direct = direct_ctx.record();
    if direct.find(&["direct jit"]).is_some() {
        assert!(
            direct.threads >= 2,
            "direct parallel emit should run across pool workers: threads={}",
            direct.threads
        );
        let native_id = direct
            .find(&["direct jit", "native"])
            .expect("native scope under direct jit");
        let native_node = &direct.nodes[native_id as usize];
        assert!(native_node.get("ops") > 0);
        assert!(
            native_node.get("chunks") >= 2,
            "expected multi-chunk compile: chunks={}",
            native_node.get("chunks")
        );
        assert!(native_node.get("code bytes") > 0);
        assert!(direct.find(&["direct jit", "native", "bundles"]).is_some());
        let emit_id = direct
            .find(&["direct jit", "native", "emit"])
            .expect("emit scope under native");
        assert!(
            direct.nodes[emit_id as usize].get("tasks") >= 1,
            "rspool::background::map should propagate origin to emit tasks"
        );
        assert!(direct.find(&["direct jit", "native", "map"]).is_some());
        if widest_block > 1 {
            assert!(
                direct.find(&["direct jit", "compile lanes"]).is_some(),
                "lazy LaneSet::compile should record compile lanes scope"
            );
        }
    }

    let bg_tally = Tally::default();
    let bg_ctx = Context::builder()
        .threshold(Level::DEBUG)
        .sink(bg_tally.clone())
        .build();
    let compiler: Arc<dyn rsdag_tape::Compiler> = Arc::new(rsdag_jit::Jit { options: opts });
    let bg_stats = {
        let _on = bg_ctx.enter();
        let _root = rsprobe::scope!("adaptive jit");
        let adaptive = Adaptive::new(
            tape,
            Policy {
                kick_after: 1,
                choices: rsdag_tape::ChoicePolicy {
                    enabled: false,
                    ..Default::default()
                },
                ..Policy::default()
            },
            Some(compiler),
        );
        rspool::install_lent(variants::common::pool(4), || {
            let (mut work, mut out) = (Vec::new(), Vec::new());
            for _ in 0..2 {
                adaptive.eval(&ins, &mut work, &mut out);
            }
            rspool::background::drain();
        });
        adaptive.stats()
    };
    assert!(bg_stats.native, "background native compile landed");
    assert_eq!(bg_tally.at(Level::WARN), 0);
    assert_eq!(bg_tally.at(Level::ERROR), 0);
    let bg = bg_ctx.record();
    if bg.find(&["adaptive jit"]).is_some() {
        assert!(
            bg.threads >= 2,
            "background compile should run on pool worker: threads={}",
            bg.threads
        );
        let bg_id = bg
            .find(&["adaptive jit", "background"])
            .expect("background scope under adaptive jit");
        assert!(
            bg.nodes[bg_id as usize].get("worker_calls") >= 1,
            "background job should record worker calls"
        );
        let native_id = bg
            .find(&["adaptive jit", "background", "native"])
            .expect("native scope under adaptive jit/background");
        let native_node = &bg.nodes[native_id as usize];
        assert!(native_node.get("worker_calls") >= 1);
        assert!(native_node.get("ops") > 0);
        assert!(native_node.get("chunks") >= 2);
        assert!(native_node.get("code bytes") > 0);
        for child in ["bundles", "emit", "map"] {
            let id = bg
                .find(&["adaptive jit", "background", "native", child])
                .unwrap_or_else(|| panic!("missing {child} scope under background native"));
            assert!(
                bg.nodes[id as usize].get("worker_calls") >= 1,
                "{child} should record worker calls"
            );
        }
        assert!(
            bg_tally.at(Level::DEBUG) >= 1,
            "background compile should deliver DEBUG event to caller Tally"
        );
    }
}
