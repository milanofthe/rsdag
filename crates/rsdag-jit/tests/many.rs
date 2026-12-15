//! `Program::eval_many` is `eval` per instance, on the lent pool or without
//! one, and inside a section of it: the same outputs bit for bit, in
//! instance order, for any number of instances including none, on the
//! interpreter and on the native code alike.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::{pool, same};

use rsdag_jit::NativeTape;
use rsdag_synth::{cases, inputs, Spec, Vocabulary};
use rsdag_tape::{Program, Tape};

fn on_both(tape: &Tape, mut f: impl FnMut(&str, &dyn Program)) {
    f("interpreter", tape);
    f("native", &NativeTape::compile(tape).expect("compile"));
}

fn one_by_one(p: &dyn Program, rows: impl Iterator<Item = Vec<f64>>) -> Vec<f64> {
    let (mut w, mut o, mut all) = (Vec::new(), Vec::new(), Vec::new());
    for row in rows {
        p.eval(&row, &mut w, &mut o);
        all.extend_from_slice(&o);
    }
    all
}

#[test]
fn eval_many_is_eval_per_instance_at_any_width() {
    for case in cases(0..40, |seed| {
        Spec::new(seed)
            .steps(10 + seed as usize % 40)
            .params(3)
            .outputs(2)
            .vocab(Vocabulary::Full)
    }) {
        let stride = case.rows[0].len();
        let flat: Vec<f64> = case.rows.iter().flatten().copied().collect();
        let mut per_backend = Vec::new();
        on_both(&case.tape, |name, p| {
            let want = one_by_one(p, case.rows.iter().cloned());
            let mut many = Vec::new();
            p.eval_many(&flat, stride, &mut many);
            assert!(same(&many, &want), "seed {} {name}: serial", case.seed);
            for threads in [2, 4] {
                rspool::install_lent(pool(threads), || p.eval_many(&flat, stride, &mut many));
                assert!(
                    same(&many, &want),
                    "seed {} {name}: {threads} threads",
                    case.seed
                );
            }
            let nested = rspool::install_lent(pool(4), || {
                rspool::map(2, rspool::Work::ns(f64::INFINITY), |_| {
                    let mut many = Vec::new();
                    p.eval_many(&flat, stride, &mut many);
                    many
                })
            });
            for many in &nested {
                assert!(same(many, &want), "seed {} {name}: nested", case.seed);
            }
            p.eval_many(&[], stride, &mut many);
            assert!(many.is_empty());
            per_backend.push(want);
        });
        assert!(
            same(&per_backend[0], &per_backend[1]),
            "seed {}: the backends differ",
            case.seed
        );
    }
}

fn matches_per_instance_for_counts(name: &str, tape: &Tape, rows: &[Vec<f64>], counts: &[usize]) {
    let stride = rows[0].len();
    on_both(tape, |backend, p| {
        for &n in counts {
            let want = one_by_one(p, rows[..n].iter().cloned());
            let flat: Vec<f64> = rows[..n].iter().flatten().copied().collect();
            let mut many = Vec::new();
            p.eval_many(&flat, stride, &mut many);
            assert!(same(&many, &want), "{name} {backend}: {n} serial");
            rspool::install_lent(pool(4), || p.eval_many(&flat, stride, &mut many));
            assert!(same(&many, &want), "{name} {backend}: {n} on 4 threads");
        }
    });
}

#[test]
fn eval_many_in_blocks_is_eval_per_instance_for_any_count() {
    for case in cases(0..12, |seed| {
        Spec::new(seed)
            .steps(30 + 7 * seed as usize)
            .params(3)
            .outputs(2)
            .vocab(Vocabulary::Full)
    }) {
        let lanes = case.tape.batch_lanes();
        assert!(lanes > 1, "seed {}: the instances run in blocks", case.seed);
        let mut rng = case.spec.rng();
        let stride = case.rows[0].len();
        let rows: Vec<Vec<f64>> = (0..2 * lanes + 3)
            .map(|_| inputs(&mut rng, stride))
            .collect();
        let counts = [
            1,
            2,
            3,
            5,
            lanes / 2 + 1,
            lanes - 1,
            lanes,
            lanes + 1,
            rows.len(),
        ];
        let name = format!("seed {}", case.seed);
        matches_per_instance_for_counts(&name, &case.tape, &rows, &counts);
    }
}

#[test]
fn a_program_with_calls_runs_its_instances_one_after_the_other() {
    let c = common::circuit(3, |g| common::exp_ln_device(g, 2), &["p"]);
    let tape = Tape::compile(&c.g, &c.roots, &c.syms, &rsdag_tape::Cache::new());
    assert_eq!(tape.batch_lanes(), 1, "a call runs one instance at a time");
    let mut rng = Spec::new(5).rng();
    let rows: Vec<Vec<f64>> = (0..5).map(|_| inputs(&mut rng, c.syms.len())).collect();
    matches_per_instance_for_counts("calls", &tape, &rows, &[1, 2, 5]);
}

#[test]
fn short_input_vectors_read_nan_past_their_end() {
    let case = cases(3..4, |seed| Spec::new(seed).steps(20).params(3).outputs(2))
        .next()
        .unwrap();
    let stride = case.rows[0].len();
    assert!(stride >= 2);
    let short: Vec<f64> = case
        .rows
        .iter()
        .flat_map(|r| r[..stride - 1].iter().copied())
        .collect();
    on_both(&case.tape, |name, p| {
        let want = one_by_one(p, case.rows.iter().map(|r| r[..stride - 1].to_vec()));
        let mut many = Vec::new();
        rspool::install_lent(pool(4), || p.eval_many(&short, stride - 1, &mut many));
        assert!(same(&many, &want), "{name}");
    });
}
