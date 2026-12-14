//! A solver drives the evaluation paths from its inner loop, so they must not
//! allocate once the caller's buffers exist.

mod common;
use common::allocs::after_a_warm_up;
use common::{cells, pool, symbol_of};

use rsdag_graph::{Graph, OutputRole, ParamRole, Scope, F64};
use rsdag_synth::{build, inputs, Spec};
use rsdag_tape::{Adaptive, Policy, Program, Session, Tape};

#[test]
fn the_evaluation_paths_do_not_allocate() {
    let mut g: Graph<F64> = Graph::new();
    let xs: Vec<_> = (0..4).map(|i| g.sym(&format!("x{i}"))).collect();
    let syms: Vec<_> = xs.iter().map(|&x| symbol_of(&g, x)).collect();
    let roots: Vec<_> = (0..4)
        .map(|i| {
            let a = g.mul(xs[i], xs[(i + 1) % 4]);
            let b = g.exp(xs[(i + 2) % 4]);
            g.add(a, b)
        })
        .collect();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    let inputs = [0.3, 0.7, 1.1, 1.9];

    let mut work = vec![0.0; tape.work_len()];
    let mut out = vec![0.0; tape.out_len()];
    assert_eq!(
        after_a_warm_up(50, || tape.eval_into(&inputs, &mut work, &mut out)),
        0,
        "eval_into allocated"
    );
    assert!(tape.batch_lanes() > 1, "the instances run in blocks");
    let many: Vec<f64> = (0..21).flat_map(|_| inputs).collect();
    let mut outs = vec![0.0; 21 * tape.out_len()];
    let mut grown = Vec::new();
    let mut blocks = || {
        let into = after_a_warm_up(5, || tape.eval_many_into(&many, 4, &mut work, &mut outs));
        let pooled = after_a_warm_up(5, || tape.eval_many(&many, 4, &mut grown));
        [into, pooled]
    };
    assert_eq!(blocks(), [0; 2], "serial: eval_many_into, eval_many");
    assert_eq!(
        rspool::install_lent(pool(4), &mut blocks),
        [0; 2],
        "on a pool: eval_many_into, eval_many"
    );

    let mut s = Scope::new(&mut g, "body");
    for &x in &syms {
        s.param(x, ParamRole::Free);
    }
    let f = s.close(roots.into_iter().map(|e| (e, OutputRole::Plain)));
    let calls = g.calls(f, &[0, 1, 2, 3], &xs);
    let tape = Tape::compile(&g, &calls, &syms, &rsdag_tape::Cache::new());
    let mut work = vec![0.0; tape.work_len()];
    let mut out = vec![0.0; tape.out_len()];
    assert_eq!(
        after_a_warm_up(50, || tape.eval_into(&inputs, &mut work, &mut out)),
        0,
        "a call of a body allocated"
    );

    let orders = [3usize, 80];
    assert!(orders[0] <= rsdag_graph::constants::LU_UNBLOCKED_MAX);
    assert!(orders[1] > rsdag_graph::constants::LU_UNBLOCKED_MAX);
    for n in orders {
        let mut g: Graph<F64> = Graph::new();
        let xs: Vec<_> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
        let syms: Vec<_> = xs.iter().map(|&x| symbol_of(&g, x)).collect();
        let one = g.one();
        let a: Vec<_> = (0..n * n)
            .map(|k| {
                if k / n == k % n {
                    g.add(xs[k % n], one)
                } else {
                    xs[(k + 1) % n]
                }
            })
            .collect();
        let x = g.solve_dense(a, xs.clone());
        let tape = Tape::compile(&g, &x, &syms, &rsdag_tape::Cache::new());
        let vals: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.01).collect();
        let mut work = vec![0.0; tape.work_len()];
        let mut out = vec![0.0; tape.out_len()];
        assert_eq!(
            after_a_warm_up(5, || tape.eval_into(&vals, &mut work, &mut out)),
            0,
            "solve of {n} allocated"
        );
    }
}

#[test]
fn the_phases_of_a_split_program_of_scatters_do_not_allocate_on_a_pool_or_without() {
    let c = cells(64, 16);
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    assert!(!tape.stages().is_empty(), "the sites form stages");
    let n = c.syms.len();
    let ins: Vec<f64> = (0..n).map(|k| 0.2 + 0.01 * k as f64).collect();
    let many: Vec<f64> = (0..3).flat_map(|_| ins.iter().copied()).collect();
    let mut work = vec![0.0; tape.work_len()];
    let mut out = vec![0.0; tape.out_len()];
    let mut outs = vec![0.0; 3 * tape.out_len()];
    let mut grown = Vec::new();
    let mut phases = || {
        let prolog = after_a_warm_up(5, || tape.eval_prolog_into(&ins, &mut work));
        let main = after_a_warm_up(5, || tape.eval_main_into(&ins, &mut work, &mut out));
        let whole = after_a_warm_up(5, || tape.eval_into(&ins, &mut work, &mut out));
        let into = after_a_warm_up(5, || tape.eval_many_into(&many, n, &mut work, &mut outs));
        let pooled = after_a_warm_up(5, || tape.eval_many(&many, n, &mut grown));
        [prolog, main, whole, into, pooled]
    };
    assert_eq!(
        phases(),
        [0; 5],
        "serial: prolog, main, whole, eval_many_into, eval_many"
    );
    assert_eq!(
        rspool::install_lent(pool(4), &mut phases),
        [0; 5],
        "on a pool: prolog, main, whole, eval_many_into, eval_many"
    );
}

#[test]
fn an_adaptive_program_and_its_session_do_not_allocate_once_warm() {
    let mut g: Graph<F64> = Graph::new();
    let mut spec = Spec::new(3)
        .steps(400)
        .params(6)
        .outputs(3)
        .width(10)
        .selects(2);
    let (roots, syms) = build(&mut g, &mut spec);
    let pure: Vec<bool> = (0..syms.len()).map(|k| k % 2 == 0).collect();
    let ins = inputs(&mut spec.rng(), syms.len());
    let policy = Policy::default();
    let settle =
        u64::from(policy.kick_after) + policy.choices.flip_cooldown + policy.choices.compile_after;
    let program = Adaptive::new(
        Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new()),
        policy,
        None,
    );
    let (mut work, mut out) = (Vec::new(), Vec::new());
    let mut episode = program.eval_prolog(&ins, &mut work);
    let warm = |f: &mut dyn FnMut()| {
        for _ in 0..settle {
            f();
        }
        after_a_warm_up(20, f)
    };
    assert_eq!(
        warm(&mut || program.eval_main(&mut episode, &ins, &mut work, &mut out)),
        0,
        "the main phase allocated"
    );
    let mut session = Session::new(&program, ins.clone());
    assert_eq!(
        warm(&mut || session.eval(&program, &mut out)),
        0,
        "the session allocated"
    );
}
