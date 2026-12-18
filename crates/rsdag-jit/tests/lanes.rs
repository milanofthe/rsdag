//! Multi-lane native execution and `Program::eval_many`: bit-exact parity
//! against the scalar code and interpreter across all ops, special values,
//! uneven batch tails, pool parallelism, and short input vectors.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::constants::REORDERED;
use common::{close, pool, same, same_bits, sym};

use rsdag_graph::node::{CmpOp, ReduceOp, BINARY_OPS, UNARY_OPS};
use rsdag_graph::{ExprId, FuncId, Graph, OutputRole, ParamRole, Scope, SymbolId, F64};
use rsdag_jit::{Lanes, NativeTape, Options};
use rsdag_synth::{cases, inputs as synth_inputs, Spec, Vocabulary};
use rsdag_tape::{Program, Tape};

const CMP: [CmpOp; 6] = [
    CmpOp::Lt,
    CmpOp::Le,
    CmpOp::Gt,
    CmpOp::Ge,
    CmpOp::Eq,
    CmpOp::Ne,
];

fn body(g: &mut Graph<F64>) -> FuncId {
    let mut s = Scope::new(g, "every");
    let a = s.param("a", ParamRole::State { id: 0 });
    let b = s.param("b", ParamRole::State { id: 1 });
    let p = s.param("p", ParamRole::Param);
    let q = s.param("q", ParamRole::Param);
    let mut outs = Vec::new();
    let pq = s.mul(p, q);
    let pe = s.exp(pq);
    let ab = s.mul(a, b);
    let x = s.add(ab, pe);
    outs.push(x);
    let d = s.sub(a, b);
    let dv = s.div(a, b);
    outs.extend([d, dv]);
    for n in [-3i64, -1, 2, 3, 5, 70] {
        outs.push(s.pow_i(a, n));
    }
    for spec in UNARY_OPS {
        outs.push(s.unary(spec.op, d));
    }
    for spec in BINARY_OPS {
        outs.push(s.binary(spec.op, a, b));
    }
    for op in CMP {
        outs.push(s.cmp(op, a, b));
    }
    let c = s.cmp(CmpOp::Lt, a, q);
    outs.push(s.select(c, b, p));
    outs.push(s.reduce(ReduceOp::Sum, vec![a, b, p, q, x]));
    outs.push(s.reduce(ReduceOp::Product, vec![a, b, q]));
    outs.push(s.reduce(ReduceOp::Min, vec![a, b, p]));
    outs.push(s.reduce(ReduceOp::Max, vec![a, b, q, d]));
    let wide_terms: Vec<ExprId> = (0..20)
        .map(|k| {
            let c = s.konst_f64((k as f64) * 0.25 - 2.0);
            let base = if k % 2 == 0 { a } else { b };
            s.add(base, c)
        })
        .collect();
    outs.push(s.reduce(ReduceOp::Min, wide_terms.clone()));
    outs.push(s.reduce(ReduceOp::Max, wide_terms));
    outs.push(s.dot(vec![a, b, p], vec![q, a, b]));
    let neg = s.neg(a);
    outs.push(neg);
    s.close(outs.into_iter().map(|e| (e, OutputRole::Plain)))
}

const SPECIAL: [f64; 13] = [
    0.75,
    -1.5,
    0.0,
    -0.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    1e-300,
    -2.5e8,
    0.5,
    3.0,
    -0.999,
    1.0,
];

fn native_lanes(tape: &Tape) -> NativeTape {
    let opts = Options {
        lanes: Lanes::Always,
        ..Options::default()
    };
    NativeTape::compile_opts(tape, &opts, &[]).expect("native code")
}

fn program(n: usize) -> (Graph<F64>, Vec<ExprId>, Vec<SymbolId>, Vec<bool>) {
    let mut g: Graph<F64> = Graph::new();
    let f = body(&mut g);
    let outs: Vec<u32> = (0..g.func(f).outputs().len() as u32).collect();
    let (mut roots, mut syms, mut pure) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..n {
        let (a, sa) = sym(&mut g, &format!("a{k}"));
        let (b, sb) = sym(&mut g, &format!("b{k}"));
        let (p, sp) = sym(&mut g, &format!("p{k}"));
        let (q, sq) = sym(&mut g, &format!("q{k}"));
        roots.extend(g.calls(f, &outs, &[a, b, p, q]));
        syms.extend([sa, sb, sp, sq]);
        pure.extend([false, false, true, true]);
    }
    (g, roots, syms, pure)
}

fn special_inputs(n: usize, shift: usize) -> Vec<f64> {
    (0..4 * n)
        .map(|k| SPECIAL[(k * 5 + shift) % SPECIAL.len()])
        .collect()
}

#[test]
fn lanes_are_the_scalar_code_for_every_op_and_value() {
    for n in [2usize, 3, 7] {
        let (g, roots, syms, pure) = program(n);
        let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
        let native = native_lanes(&tape);
        for shift in 0..SPECIAL.len() {
            let x = special_inputs(n, shift);
            let (mut w, mut o, mut wn, mut on) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            tape.eval_prolog(&x, &mut w);
            tape.eval_main(&x, &mut w, &mut o);
            native.eval_prolog(&x, &mut wn);
            native.eval_main(&x, &mut wn, &mut on);
            for (k, (a, b)) in o.iter().zip(&on).enumerate() {
                assert!(
                    same_bits(*a, *b),
                    "n={n} shift={shift} output {k}: {a:e} vs {b:e}"
                );
            }
            let s = tape.state_len();
            for (k, (a, b)) in w[..s].iter().zip(&wn[..s]).enumerate() {
                assert!(
                    same_bits(*a, *b),
                    "n={n} shift={shift} state {k}: {a:e} vs {b:e}"
                );
            }
        }
    }
}

#[test]
fn lanes_without_state_are_the_scalar_code() {
    let n = 5;
    let (g, roots, syms, _) = program(n);
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    let native = native_lanes(&tape);
    for shift in 0..SPECIAL.len() {
        let x = special_inputs(n, shift);
        let (mut w, mut o, mut wn, mut on) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&x, &mut w, &mut o);
        native.eval(&x, &mut wn, &mut on);
        for (k, (a, b)) in o.iter().zip(&on).enumerate() {
            assert!(
                same_bits(*a, *b),
                "shift={shift} output {k}: {a:e} vs {b:e}"
            );
        }
    }
}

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
        let continuous = !case.tape.ops().iter().any(|op| {
            matches!(
                op,
                rsdag_tape::tape::Op::Cmp(..)
                    | rsdag_tape::tape::Op::Select(..)
                    | rsdag_tape::tape::Op::Unary(
                        rsdag_graph::UnaryOp::Floor
                            | rsdag_graph::UnaryOp::Ceil
                            | rsdag_graph::UnaryOp::Round
                            | rsdag_graph::UnaryOp::Trunc
                            | rsdag_graph::UnaryOp::Sign
                            | rsdag_graph::UnaryOp::RandUniform,
                        _,
                    )
                    | rsdag_tape::tape::Op::Binary(
                        rsdag_graph::BinOp::Mod
                            | rsdag_graph::BinOp::FloorDiv
                            | rsdag_graph::BinOp::FloorMod
                            | rsdag_graph::BinOp::RandStream,
                        ..,
                    )
            )
        });
        if !rsdag_graph::semantics::fused() || continuous {
            assert!(
                close(&per_backend[0], &per_backend[1], REORDERED),
                "seed {}: the backends differ: {:?} vs {:?}",
                case.seed,
                per_backend[0],
                per_backend[1]
            );
        }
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
            .map(|_| synth_inputs(&mut rng, stride))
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
        matches_per_instance_for_counts(&format!("seed {}", case.seed), &case.tape, &rows, &counts);
    }
}

#[test]
fn a_program_with_calls_runs_its_instances_one_after_the_other() {
    let c = common::circuit(3, |g| common::exp_ln_device(g, 2), &["p"]);
    let tape = Tape::compile(&c.g, &c.roots, &c.syms, &rsdag_tape::Cache::new());
    assert_eq!(tape.batch_lanes(), 1, "a call runs one instance at a time");
    let mut rng = Spec::new(5).rng();
    let rows: Vec<Vec<f64>> = (0..5)
        .map(|_| synth_inputs(&mut rng, c.syms.len()))
        .collect();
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
