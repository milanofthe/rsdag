//! `Program::eval_many` is `eval` per instance, on the lent pool or without
//! one, and inside a section of it: the same outputs bit for bit, in
//! instance order, for any number of instances including none, on the
//! interpreter and on the native code alike.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::{pool, same};

use rsdag_jit::NativeTape;
use rsdag_synth::{cases, Spec, Vocabulary};
use rsdag_tape::{Program, Tape};

/// `f` on the interpreter and on the native code of `tape`.
fn on_both(tape: &Tape, mut f: impl FnMut(&str, &dyn Program)) {
    f("interpreter", tape);
    f("native", &NativeTape::compile(tape).expect("compile"));
}

/// The outputs of `rows` evaluated one by one, back to back.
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
