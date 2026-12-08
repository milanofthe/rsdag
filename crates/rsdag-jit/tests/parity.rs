//! Three-leg parity for the native backend over synthetic programs.
//!
//! Arena sweep, tape interpreter and native code must agree on every program
//! the generator draws. Chunk sizes down to 3 ops force values across chunk
//! boundaries constantly, so the write-back to the work array is exercised
//! hard rather than incidentally.

use rsdag_graph::{Graph, OutputRole, ParamRole, Scope};
use rsdag_jit::{NativeTape, Options};
use rsdag_synth::{cases, Spec, Vocabulary};
use rsdag_tape::Program;
use rsdag_tape::Tape;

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
        let jit = NativeTape::compile_opts(
            &case.tape,
            &Options {
                chunk_ops,
                ..Options::default()
            },
            &[],
        )
        .expect("compile chunks");
        let (mut jw, mut jo) = (Vec::new(), Vec::new());
        case.expect_bits(&format!("native (chunk {chunk_ops})"), |row| {
            jit.eval(row, &mut jw, &mut jo);
            jo.clone()
        });
    }
}

#[test]
fn compiled_specialized_tape_matches_the_interpreter() {
    for (i, case) in corpus(1000..1150).enumerate() {
        let row = &case.rows[0];
        let (mut w, mut o, mut choices) = (Vec::new(), Vec::new(), Vec::new());
        choices.clear();
        case.tape.eval_with(row, &mut w, &mut o, &mut choices);
        let spec = case
            .tape
            .specialize(&choices, &vec![true; case.tape.n_selects()]);
        let jit = NativeTape::compile_opts(
            spec.tape(),
            &Options {
                chunk_ops: [3, rsdag_jit::CHUNK_OPS][i % 2],
                ..Options::default()
            },
            &[],
        )
        .expect("compile specialized tape");

        let (mut wi, mut oi) = (Vec::new(), Vec::new());
        let (mut wn, mut on) = (Vec::new(), Vec::new());
        for probe in &case.rows {
            spec.tape().eval(probe, &mut wi, &mut oi);
            jit.eval(probe, &mut wn, &mut on);
            assert_eq!(oi.len(), on.len());
            for (k, (a, b)) in oi.iter().zip(&on).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                    "seed {}: specialized output {k}, interpreter {a:?} vs native {b:?}",
                    case.seed
                );
            }
        }
    }
}

fn symbol_of(g: &Graph, e: rsdag_graph::ExprId) -> rsdag_graph::SymbolId {
    match *g.node(e) {
        rsdag_graph::Node::Symbol(s) => s,
        _ => unreachable!(),
    }
}

#[test]
fn function_call_and_short_input_parity() {
    let mut ctx: Graph = Graph::new();
    let x = ctx.sym("x");
    let y = ctx.sym("y");
    let p = ctx.sym("p");
    let ps = symbol_of(&ctx, p);
    let pp = ctx.mul(p, p);
    let one = ctx.one();
    let body = ctx.add(pp, one);
    let mut s = Scope::new(&mut ctx, "sq1");
    s.param(ps, ParamRole::Free);
    let f = s.close([(body, OutputRole::Plain)]);
    let o = ctx.call(f, 0, &[x]);
    let s = ctx.add(o, y);
    let e = ctx.exp(s);

    let (xi, yi) = (symbol_of(&ctx, x), symbol_of(&ctx, y));
    let tape = Tape::compile(&ctx, &[e, s], &[xi, yi], &rsdag_tape::Cache::new());
    let jit = NativeTape::compile_opts(
        &tape,
        &Options {
            chunk_ops: 2,
            ..Options::default()
        },
        &[],
    )
    .expect("compile");

    let (mut w1, mut o1) = (Vec::new(), Vec::new());
    let (mut w2, mut o2) = (Vec::new(), Vec::new());
    tape.eval(&[0.5f64, 2.0], &mut w1, &mut o1);
    jit.eval(&[0.5f64, 2.0], &mut w2, &mut o2);
    assert_eq!(o1[1], 0.25 + 1.0 + 2.0);
    assert_eq!(o1[0].to_bits(), o2[0].to_bits());
    assert_eq!(o1[1].to_bits(), o2[1].to_bits());

    tape.eval(&[0.5f64], &mut w1, &mut o1);
    jit.eval(&[0.5f64], &mut w2, &mut o2);
    assert!(o1[0].is_nan() && o2[0].is_nan());
    assert!(o1[1].is_nan() && o2[1].is_nan());
}
