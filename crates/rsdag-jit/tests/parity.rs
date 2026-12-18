//! Native parity with the arena and tape interpreter: chunk boundaries,
//! specialized tapes, output/work buffers, prolog guard slots, the shared
//! `Program` interface, and steady-state allocation freedom.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::allocs::after_a_warm_up;
use common::constants::REORDERED;
use common::reference::reference;
use common::{bits, cells, close, close_value, outputs, pool, same, sine_series, sym, symbol_of};

use rsdag_graph::{CmpOp, Graph, OutputRole, ParamRole, Scope, F64};
use rsdag_jit::{Batch, NativeTape, Options};
use rsdag_synth::{build, cases, inputs, Spec, Vocabulary};
use rsdag_tape::{Adaptive, Policy, Program, Tape};

fn corpus(seeds: std::ops::Range<u64>) -> impl Iterator<Item = rsdag_synth::Case> {
    cases(seeds, |seed| {
        let spec = Spec::new(seed)
            .steps(6 + (seed as usize % 30))
            .params(3)
            .outputs(1 + seed as usize % 3);
        match seed % 3 {
            0 => spec.vocab(Vocabulary::Ring).max_list(20),
            1 => spec.vocab(Vocabulary::Elementary),
            _ => spec.vocab(Vocabulary::Full),
        }
    })
}

#[test]
fn native_matches_the_arena_at_every_chunk_size() {
    for (i, case) in corpus(0..250).enumerate() {
        let (mut w, mut o) = (Vec::new(), Vec::new());
        case.expect_bits("tape", |row| {
            case.tape.eval(row, &mut w, &mut o);
            o.clone()
        });
        let chunk_ops = [3, 7, rsdag_jit::CHUNK_OPS][i % 3];
        let opts = Options {
            chunk_ops,
            ..Options::default()
        };
        let jit = NativeTape::compile_opts(&case.tape, &opts, &[]).expect("compile chunks");
        let full = NativeTape::compile(&case.tape).expect("compile full");
        let (mut jw, mut jo) = (Vec::new(), Vec::new());
        let (mut fw, mut fo) = (Vec::new(), Vec::new());
        if !rsdag_graph::semantics::fused() {
            case.expect_bits(&format!("native (chunk {chunk_ops})"), |row| {
                jit.eval(row, &mut jw, &mut jo);
                jo.clone()
            });
            continue;
        }
        for (row, want) in case.rows.iter().zip(case.reference()) {
            jit.eval(row, &mut jw, &mut jo);
            full.eval(row, &mut fw, &mut fo);
            assert!(
                same(&jo, &fo),
                "seed {}: chunk {chunk_ops} vs full native differ",
                case.seed
            );
            let refs = (case.spec.vocab == Vocabulary::Ring && case.spec.steps <= 16)
                .then(|| reference(&case.graph, &case.roots, &case.syms, row));
            for (k, (&got, &w)) in jo.iter().zip(&want).enumerate() {
                if let Some(Some(r)) = refs.as_ref().and_then(|rs| rs.get(k)) {
                    assert!(
                        r.admits(got),
                        "seed {} output {k}: native {got:e} outside rational reference {r:?}",
                        case.seed
                    );
                } else {
                    assert!(
                        close_value(got, w, REORDERED),
                        "seed {} output {k}: arena {w:e} vs native {got:e}",
                        case.seed
                    );
                }
            }
        }
    }
}

#[test]
fn compiled_specialized_tape_matches_the_interpreter() {
    for (i, case) in corpus(1000..1150).enumerate() {
        let row = &case.rows[0];
        let (mut w, mut o, mut choices) = (Vec::new(), Vec::new(), Vec::new());
        case.tape.eval_with(row, &mut w, &mut o, &mut choices);
        let spec = case
            .tape
            .specialize(&choices, &vec![true; case.tape.n_selects()]);
        let opts = Options {
            chunk_ops: [3, rsdag_jit::CHUNK_OPS][i % 2],
            ..Options::default()
        };
        let jit = NativeTape::compile_opts(spec.tape(), &opts, &[]).expect("compile specialized");

        let (mut wi, mut oi) = (Vec::new(), Vec::new());
        let (mut wn, mut on) = (Vec::new(), Vec::new());
        for probe in &case.rows {
            spec.tape().eval(probe, &mut wi, &mut oi);
            jit.eval(probe, &mut wn, &mut on);
            assert!(
                close(&oi, &on, REORDERED),
                "seed {}: specialized interpreter {oi:?} vs native {on:?}",
                case.seed
            );
        }
    }
}

#[test]
fn function_call_and_short_input_parity() {
    let mut ctx: Graph = Graph::new();
    let (x, xi) = sym(&mut ctx, "x");
    let (y, yi) = sym(&mut ctx, "y");
    let (p, ps) = sym(&mut ctx, "p");
    let pp = ctx.mul(p, p);
    let one = ctx.one();
    let body = ctx.add(pp, one);
    let mut s = Scope::new(&mut ctx, "sq1");
    s.param(ps, ParamRole::Free);
    let f = s.close([(body, OutputRole::Plain)]);
    let o = ctx.call(f, 0, &[x]);
    let s = ctx.add(o, y);
    let e = ctx.exp(s);

    let tape = Tape::compile(&ctx, &[e, s], &[xi, yi], &rsdag_tape::Cache::new());
    let opts = Options {
        chunk_ops: 2,
        ..Options::default()
    };
    let jit = NativeTape::compile_opts(&tape, &opts, &[]).expect("compile");

    let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    tape.eval(&[0.5f64, 2.0], &mut w1, &mut o1);
    jit.eval(&[0.5f64, 2.0], &mut w2, &mut o2);
    assert_eq!(o1[1], 0.25 + 1.0 + 2.0);
    assert_eq!(bits(&o1), bits(&o2));

    tape.eval(&[0.5f64], &mut w1, &mut o1);
    jit.eval(&[0.5f64], &mut w2, &mut o2);
    assert!(o1.iter().chain(&o2).all(|v| v.is_nan()));
}

#[test]
fn sine_and_cosine_follow_values_across_chunks_and_slot_reuse() {
    let mut g = Graph::<F64>::new();
    let (x, xs) = sym(&mut g, "x");
    let (y, ys) = sym(&mut g, "y");
    let sum = g.add(x, y);
    let mut chain = sum;
    for _ in 0..6 {
        let s = g.sin(chain);
        chain = g.cos(s);
    }
    let roots = [g.sin(x), g.cos(y), g.cos(sum), chain, g.cos(x), g.sin(y)];
    let tape = Tape::compile(&g, &roots, &[xs, ys], &rsdag_tape::Cache::new());
    for chunk_ops in [1, rsdag_jit::CHUNK_OPS] {
        let opts = Options {
            chunk_ops,
            ..Options::default()
        };
        let native = NativeTape::compile_opts(&tape, &opts, &[]).unwrap();
        let mut work = vec![f64::NAN; native.work_len()];
        let mut out = [f64::NAN; 6];
        for x in [-0.0, 0.25, -2.0, f64::MAX, f64::INFINITY, f64::NAN] {
            let inputs = [x, 0.75];
            native.eval_into(&inputs, &mut work, &mut out);
            assert!(same(&out, &outputs(&tape, &inputs)), "{x}");
        }
    }
}

#[test]
fn mixed_outputs_keep_their_order_across_main_passes() {
    let mut g = Graph::<F64>::new();
    let (p, ps) = sym(&mut g, "p");
    let (x, xs) = sym(&mut g, "x");
    let scale = g.mul(p, p);
    let scaled = g.mul(scale, x);
    let mut result = scaled;
    for _ in 0..6 {
        result = g.sin(result);
    }
    let square = g.mul(x, x);
    let total = g.add(result, x);
    let roots = [total, result, x, scale, scaled, result, square];
    let tape = Tape::compile_split(
        &g,
        &roots,
        &[ps, xs],
        &[true, false],
        &rsdag_tape::Cache::new(),
    );
    let live = *tape.outputs().last().unwrap();
    for chunk_ops in [1, rsdag_jit::CHUNK_OPS] {
        let opts = Options {
            chunk_ops,
            ..Options::default()
        };
        let native = NativeTape::compile_opts(&tape, &opts, &[live]).unwrap();
        let mut work = vec![f64::NAN; native.work_len()];
        native.eval_prolog_into(&[1.5], &mut work);
        for x in [-0.0, 0.25, -2.0] {
            let inputs = [1.5, x];
            let expected = outputs(&tape, &inputs);
            let mut out = vec![f64::NAN; roots.len()];
            native.eval_main_into(&inputs, &mut work, &mut out);
            assert_eq!(bits(&out), bits(&expected), "{chunk_ops} ops, x = {x}");
            assert_eq!(
                work[live as usize].to_bits(),
                expected.last().unwrap().to_bits()
            );
        }
    }
}

#[test]
fn a_short_output_slice_is_rejected_before_writing_past_it() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let mut g = Graph::<F64>::new();
    let (x, xs) = sym(&mut g, "x");
    let square = g.mul(x, x);
    let tape = Tape::compile(&g, &[x, square], &[xs], &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).unwrap();
    let mut work = vec![0.0; native.work_len()];
    let mut out = [0.0, -1.0];
    let caught = catch_unwind(AssertUnwindSafe(|| {
        native.eval_into(&[2.0], &mut work, &mut out[..1]);
    }));
    assert!(caught.is_err());
    assert_eq!(out[1], -1.0);
}

#[test]
fn a_reused_buffer_gives_the_fresh_result() {
    let mut g: Graph<F64> = Graph::new();
    let (big, syms) = sine_series(&mut g, 300);
    let (small, _) = sine_series(&mut g, 7);
    let big_tape =
        Tape::compile_split(&g, &[big], &syms, &[true, false], &rsdag_tape::Cache::new());
    let small_tape = Tape::compile_split(
        &g,
        &[small],
        &syms,
        &[true, false],
        &rsdag_tape::Cache::new(),
    );
    let big_native = NativeTape::compile(&big_tape).expect("compile");
    let small_native = NativeTape::compile(&small_tape).expect("compile");
    let inputs = [0.3, 0.7];
    let (mut work, mut out) = (Vec::new(), Vec::new());
    big_native.eval(&inputs, &mut work, &mut out);
    let stale = work.len();
    small_native.eval_prolog(&inputs, &mut work);
    assert_eq!(work.len(), stale);
    small_native.eval_main(&inputs, &mut work, &mut out);
    let (mut fw, mut fo) = (Vec::new(), Vec::new());
    small_native.eval(&inputs, &mut fw, &mut fo);
    assert_eq!(out[0].to_bits(), fo[0].to_bits());
    let mut poisoned = vec![f64::NAN; stale];
    small_native.eval_prolog(&inputs, &mut poisoned);
    small_native.eval_main(&inputs, &mut poisoned, &mut out);
    assert_eq!(out[0].to_bits(), fo[0].to_bits());
}

#[test]
fn prolog_guards_are_checked_against_the_native_prolog() {
    let mut g: Graph<F64> = Graph::new();
    let (p, x) = (g.sym("p"), g.sym("x"));
    let syms = [symbol_of(&g, p), symbol_of(&g, x)];
    let zero = g.zero();
    let c = g.cmp(CmpOp::Gt, p, zero);
    let two = g.konst_f64(2.0);
    let three = g.konst_f64(3.0);
    let a = g.mul(two, x);
    let b = g.mul(three, x);
    let root = g.select(c, a, b);
    let tape = Tape::compile_split(
        &g,
        &[root],
        &syms,
        &[true, false],
        &rsdag_tape::Cache::new(),
    );
    let (mut w, mut o, mut choices) = (Vec::new(), Vec::new(), Vec::new());
    tape.eval_with(&[1.0, 0.5], &mut w, &mut o, &mut choices);
    let spec = tape.specialize(&choices, &vec![true; tape.n_selects()]);
    let guards: Vec<u32> = spec.prolog_guards().iter().map(|&(s, _)| s).collect();
    assert!(!guards.is_empty(), "{}", spec.tape().dump());
    let native =
        NativeTape::compile_opts(spec.tape(), &Options::default(), &guards).expect("compile");
    for (inputs, holds) in [
        ([1.0, 0.5], true),
        ([-1.0, 0.5], false),
        ([2.0, -4.0], true),
    ] {
        let mut wn = Vec::new();
        native.eval_prolog(&inputs, &mut wn);
        assert_eq!(spec.check_prolog_guards(&inputs, &wn), holds, "{inputs:?}");
        let mut wi = Vec::new();
        assert_eq!(
            spec.eval_prolog_checked(&inputs, &mut wi),
            holds,
            "{inputs:?}"
        );
        if holds {
            let (mut on, mut oi) = (Vec::new(), Vec::new());
            native.eval_main(&inputs, &mut wn, &mut on);
            assert!(spec.eval_main_checked(&inputs, &mut wi, &mut oi));
            assert_eq!(on[0].to_bits(), oi[0].to_bits());
        }
    }
}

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
        if !rsdag_graph::semantics::fused() {
            assert!(
                same(&outs[0], &outs[1]),
                "seed {seed}: eval_into {:?} vs {:?}",
                outs[0],
                outs[1]
            );
        }
        for (a, b) in [(0, 0), (1, 1), (0, 1), (1, 0)] {
            let (pa, pb) = (backends[a], backends[b]);
            assert_eq!(pa.state_len(), pb.state_len());
            let mut wa = vec![0.0; pa.work_len()];
            pa.eval_prolog_into(&ins, &mut wa);
            let mut wb = vec![f64::NAN; pb.work_len()];
            let s = pb.state_len();
            wb[..s].copy_from_slice(&wa[..s]);
            let mut o = vec![0.0; pb.out_len()];
            pb.eval_main_into(&ins, &mut wb, &mut o);
            if a == b {
                assert!(
                    same(&o, &outs[a]),
                    "seed {seed}: prolog and main on backend {a} match whole"
                );
            } else if !rsdag_graph::semantics::fused() {
                assert!(
                    same(&o, &outs[0]),
                    "seed {seed}: prolog by {a}, main by {b}"
                );
            } else {
                assert_eq!(o.len(), outs[b].len());
                for (&got, &expected) in o.iter().zip(&outs[b]) {
                    assert_eq!(
                        got.is_nan(),
                        expected.is_nan(),
                        "seed {seed}: NaN mismatch prolog {a} main {b}"
                    );
                    assert_eq!(
                        got.is_infinite(),
                        expected.is_infinite(),
                        "seed {seed}: Inf mismatch prolog {a} main {b}"
                    );
                }
            }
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
            rspool::install_lent(pool(4), &mut phases),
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

#[test]
fn muladd_dot_and_sum_are_bit_identical_between_interpreter_and_native() {
    let mut g = Graph::<F64>::new();
    let syms: Vec<_> = (0..7).map(|i| sym(&mut g, &format!("x{i}"))).collect();
    let xs: Vec<_> = syms.iter().map(|&(n, _)| n).collect();
    let ss: Vec<_> = syms.iter().map(|&(_, s)| s).collect();

    let p0 = g.mul(xs[0], xs[1]);
    let ma0 = g.add(p0, xs[2]);
    let p1 = g.mul(ma0, xs[3]);
    let ma1 = g.add(p1, xs[4]);
    let dot_short = g.dot(xs[..3].to_vec(), xs[4..7].to_vec());
    let dot_long = g.dot(
        xs[..7].to_vec(),
        vec![xs[6], xs[5], xs[4], xs[3], xs[2], xs[1], xs[0]],
    );
    let sum_long = g.reduce(rsdag_graph::node::ReduceOp::Sum, xs.clone());
    let roots = [ma0, ma1, dot_short, dot_long, sum_long];

    let tape = Tape::compile(&g, &roots, &ss, &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).expect("compile");

    let inputs = [
        1.0 + 1e-8,
        1.0 - 1e-8,
        -1.0,
        0.333_333_333_333_333_3,
        -0.123_456_789_012_345_68,
        std::f64::consts::E,
        -std::f64::consts::PI,
    ];
    let interp_out = outputs(&tape, &inputs);
    let mut work = vec![0.0; native.work_len()];
    let mut native_out = vec![0.0; roots.len()];
    native.eval_into(&inputs, &mut work, &mut native_out);
    assert_eq!(bits(&native_out), bits(&interp_out));
}
