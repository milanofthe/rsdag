//! The adaptive program is the interpreter's result, bit for bit, whichever
//! rung serves a call: across region flips, parameter changes between
//! episodes, and the native code landing in the middle of an episode.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::same;

use rsdag_graph::{Graph, F64};
use rsdag_graph::{OutputRole, ParamRole, Scope};
use rsdag_synth::{build, inputs, Rng, Spec, Vocabulary};
use rsdag_tape::Program;
use rsdag_tape::Tape;
use rsdag_tape::{Adaptive, Policy};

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
    let ins = inputs(&mut spec.rng(), syms.len());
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
        let mut rng = Rng::new(seed + 100);
        let (mut w, mut o, mut rw, mut ro) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for episode in 0..60 {
            drift(&mut rng, &mut ins, &pure, true);
            if episode % 3 == 0 {
                a.eval(&ins, &mut w, &mut o);
                reference.eval(&ins, &mut rw, &mut ro);
                assert!(same(&o, &ro), "seed {seed} episode {episode}: eval");
                continue;
            }
            let mut ep = a.eval_prolog(&ins, &mut w);
            for it in 0..8 {
                drift(&mut rng, &mut ins, &pure, false);
                a.eval_main(&mut ep, &ins, &mut w, &mut o);
                reference.eval(&ins, &mut rw, &mut ro);
                assert!(
                    same(&o, &ro),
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
    use rsdag_graph::{Node, SymbolId};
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
    let mut rng = Rng::new(77);
    let mut work = vec![0.0; a.work_len()];
    let mut out = vec![0.0; a.out_len()];
    let (mut rw, mut ro) = (Vec::new(), Vec::new());
    let mut session = rsdag_tape::Session::new(&a, ins.clone());
    for episode in 0..30 {
        drift(&mut rng, &mut ins, &pure, true);
        if episode % 3 == 0 {
            a.eval_into(&ins, &mut work, &mut out);
            reference.eval(&ins, &mut rw, &mut ro);
            assert!(same(&out, &ro), "episode {episode}: eval_into");
            continue;
        }
        let mut ep = a.eval_prolog_into(&ins, &mut work);
        session.inputs_mut().copy_from_slice(&ins);
        session.eval_prolog_into(&a);
        for it in 0..6 {
            drift(&mut rng, &mut ins, &pure, false);
            a.eval_main_into(&mut ep, &ins, &mut work, &mut out);
            reference.eval(&ins, &mut rw, &mut ro);
            assert!(
                same(&out, &ro),
                "episode {episode} iter {it}: eval_main_into"
            );
            session.inputs_mut().copy_from_slice(&ins);
            session.eval_into(&a, &mut out);
            assert!(
                same(&out, &ro),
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
