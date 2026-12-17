//! Native bodies specialized over their run-time choices: the shortened
//! main phase compiled and run in lanes, an instance whose guards fail run
//! again on the full one, the outputs bit for bit the interpreter's with
//! no specialization, whether the shortened bodies are compiled where they
//! are first needed or in the background while the evaluations go on.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::{choice_device, choice_tape, circuit, same};

use rsdag_jit::{Lanes, NativeTape, Options};
use rsdag_tape::Program;
use rsdag_tape::Tape;

fn tape(n: usize, choices: bool) -> (Tape, Vec<f64>) {
    let c = circuit(n, |g| choice_device(g, true), &["p"]);
    let ins = (0..n)
        .flat_map(|i| [0.7 + 0.2 * i as f64 / n as f64, 0.6 + 0.001 * i as f64])
        .collect();
    (choice_tape(&c, choices), ins)
}

fn run(n: usize, background: bool, lanes: Lanes) {
    let (spec, mut ins) = tape(n, true);
    let (plain, _) = tape(n, false);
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

#[test]
fn native_bodies_specialized_over_their_choices_are_the_full_bodies() {
    for lanes in [Lanes::Never, Lanes::Always] {
        for n in [5usize, 64] {
            run(n, false, lanes);
            run(n, true, lanes);
        }
    }
}
