//! A body whose main phase branches on its state specializes over the
//! choices its instances take: a batch runs on the main phase shortened
//! against a trace, an instance whose guards fail runs again on the full
//! one, and the outputs are bit for bit those of the body unspecialized,
//! while instances cross their regions, while they thrash, and through the
//! derivatives.

mod common;
use common::{choice_device, choice_tape, same, Circuit};

use rsdag_tape::Program;

use rsdag_graph::ExprId;
use rsdag_tape::Tape;

fn circuit(n: usize) -> Circuit {
    common::circuit(n, |g| choice_device(g, false), &["p"])
}

fn tape(c: &Circuit, specialize_over_choices: bool) -> Tape {
    choice_tape(c, specialize_over_choices)
}

fn spec_counts(f: impl FnOnce()) -> Option<[u64; 2]> {
    let ctx = rsprobe::Context::new();
    {
        let _on = ctx.enter();
        let _s = rsprobe::scope!("counted");
        f();
    }
    let r = ctx.record();
    r.find(&["counted"])?;
    let sum = |m: &str| r.nodes.iter().map(|n| n.get(m)).sum();
    Some([sum("specializations built"), sum("specializations off")])
}

fn rng(s: &mut u64) -> f64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

fn match_plain(n: usize, steps: usize, step: impl Fn(usize, usize) -> f64) {
    let c = circuit(n);
    let (spec, plain) = (tape(&c, true), tape(&c, false));
    let mut ins: Vec<f64> = (0..n)
        .flat_map(|i| [0.7 + 0.2 * i as f64 / n as f64, 0.6 + 0.001 * i as f64])
        .collect();
    let (mut ws, mut wp) = (vec![0.0; spec.work_len()], vec![0.0; plain.work_len()]);
    let (mut got, mut want) = (vec![0.0; spec.out_len()], vec![0.0; plain.out_len()]);
    spec.eval_prolog_into(&ins, &mut ws);
    plain.eval_prolog_into(&ins, &mut wp);
    for k in 0..steps {
        for i in 0..n {
            ins[2 * i] += step(i, k);
        }
        spec.eval_main_into(&ins, &mut ws, &mut got);
        plain.eval_main_into(&ins, &mut wp, &mut want);
        assert!(same(&got, &want), "{n} instances, step {k}");
    }
}

#[test]
fn bodies_specialize_over_their_choices_and_stay_the_full_bodies() {
    let drift =
        spec_counts(|| match_plain(64, 60, |i, _| 0.004 * if i % 2 == 0 { 1.0 } else { -1.0 }));
    let change = spec_counts(|| match_plain(64, 30, |_, k| if k == 4 { 1.2 } else { 0.0 }));
    let seed = std::cell::Cell::new(11u64);
    let jumps = spec_counts(|| {
        match_plain(64, 40, |_, k| {
            if k < 3 {
                return 0.0;
            }
            let mut s = seed.get();
            let d = 2.4 * rng(&mut s) - 1.2;
            seed.set(s);
            d
        })
    });
    if let (Some(drift), Some(change), Some(jumps)) = (drift, change, jumps) {
        let [built, off] = drift;
        assert!(
            built >= 2,
            "built, and built again without what flipped: {built}"
        );
        assert_eq!(off, 0, "drift keeps it on");
        assert!(change[0] > 0, "rebuilt after the change");
        assert_eq!(change[1], 0, "one change of every instance keeps it on");
        assert!(jumps[1] > 0, "jumps turn it off");
    }
}

#[test]
fn derivatives_through_the_specialized_bodies_are_the_full_bodies() {
    let n = 32;
    let mut c = circuit(n);
    let jac = rsdag_graph::sparse_jacobian(&mut c.g, &c.roots, &c.syms);
    let entries: Vec<ExprId> = jac.iter().flat_map(|r| r.iter().map(|&(_, e)| e)).collect();
    let d = Circuit {
        roots: entries,
        ..c
    };
    let (spec, plain) = (tape(&d, true), tape(&d, false));
    let mut ins: Vec<f64> = (0..n)
        .flat_map(|i| [0.7 + 0.2 * i as f64 / n as f64, 0.6])
        .collect();
    let (mut ws, mut wp) = (vec![0.0; spec.work_len()], vec![0.0; plain.work_len()]);
    let (mut got, mut want) = (vec![0.0; spec.out_len()], vec![0.0; plain.out_len()]);
    spec.eval_prolog_into(&ins, &mut ws);
    plain.eval_prolog_into(&ins, &mut wp);
    for k in 0..30 {
        for i in 0..n {
            ins[2 * i] += 0.005 * if (i + k) % 3 == 0 { 1.0 } else { -0.5 };
        }
        spec.eval_main_into(&ins, &mut ws, &mut got);
        plain.eval_main_into(&ins, &mut wp, &mut want);
        assert!(same(&got, &want), "step {k}");
    }
}
