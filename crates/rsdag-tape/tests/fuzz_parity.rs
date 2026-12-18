//! Properties of the tape over synthetic programs: it evaluates like the
//! arena, a split tape its expression, a specialization like the choice it
//! froze, and a symbolic derivative like a finite difference.
//!
//! A split tape and an unsplit one may round a quotient differently (a
//! reciprocal that the prolog computes is read by a product in the main
//! phase), so each is checked against the exact value of the expression
//! within the error bound of its operations ([`common::reference`]). Where
//! the expression has no reciprocal, both run the same operations and agree
//! bit for bit, and the main phase after one prolog is the split tape run
//! whole, bit for bit.
//!
//! The programs come from `rsdag_synth`, so every backend's parity suite
//! draws from the same population and a new op is covered here the moment it
//! is drawable there.

mod common;
use common::constants::{
    central_round_off, CENTRAL_DIFFERENCE_STEP, DIGAMMA_U, LIBM_ELEMENTARY_U, LIBM_GAMMA_U,
    RICHARDSON_CENTRAL, TRIGAMMA_U, TRUNCATION_ESTIMATE_MULTIPLE,
};
use common::reference::reference;
use common::same_bits;

use rsdag_tape::Program;
use std::collections::HashMap;

use rsdag_graph::dot::reachable;
use rsdag_graph::node::{Node, UnaryOp};
use rsdag_graph::BigRational;
use rsdag_graph::{differentiate, ExprId, Graph, ReduceOp, SymbolId};
use rsdag_synth::{build_over, Rng, Spec, Vocabulary};
use rsdag_tape::{eval, Tape};

fn sym_id(ctx: &Graph<BigRational>, e: ExprId) -> SymbolId {
    match *ctx.node(e) {
        Node::Symbol(s) => s,
        _ => unreachable!(),
    }
}

fn cone(ctx: &Graph<BigRational>, root: ExprId) -> Vec<Node> {
    reachable(ctx, &[root])
        .into_iter()
        .map(|e| *ctx.node(e))
        .collect()
}

fn roundings(nodes: &[Node]) -> usize {
    nodes
        .iter()
        .map(|n| match *n {
            Node::Const(_) | Node::Symbol(_) | Node::Neg(_) | Node::Cmp(..) | Node::Select(..) => 0,
            Node::Add(..) | Node::Mul(..) => 1,
            Node::Unary(u, _) => match u {
                UnaryOp::Abs | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Trunc | UnaryOp::Sign => 0,
                UnaryOp::Sqrt => 1,
                UnaryOp::Lgamma | UnaryOp::Tgamma => LIBM_GAMMA_U,
                UnaryOp::Digamma => DIGAMMA_U,
                UnaryOp::Trigamma => TRIGAMMA_U,
                _ => LIBM_ELEMENTARY_U,
            },
            Node::Binary(..) => LIBM_ELEMENTARY_U,
            Node::Pow(_, k) => {
                let e = k.unsigned_abs();
                let squarings = e.checked_ilog2().unwrap_or(0) as usize;
                let products = e.count_ones().saturating_sub(1) as usize;
                squarings + products + usize::from(k < 0)
            }
            Node::Reduce(ReduceOp::Sum | ReduceOp::Product, l) | Node::Dot(l) => {
                l.len().saturating_sub(1)
            }
            Node::Reduce(ReduceOp::Min | ReduceOp::Max, _) => 0,
            Node::Call(..) | Node::Scatter(..) => {
                unreachable!("the draw has no calls or scatters")
            }
        })
        .sum()
}

fn build_with_syms(
    ctx: &mut Graph<BigRational>,
    rng: &mut Rng,
    syms: &[ExprId],
    steps: usize,
    smooth: bool,
) -> ExprId {
    let mut spec = Spec::new(rng.next_u64())
        .steps(steps)
        .vocab(Vocabulary::Full);
    if smooth {
        spec = spec.smooth();
    }
    build_over(ctx, &mut spec, syms)
}

fn build_branchy(
    ctx: &mut Graph<BigRational>,
    rng: &mut Rng,
    syms: &[ExprId],
    steps: usize,
) -> ExprId {
    let selects = 25;
    let mut spec = Spec::new(rng.next_u64())
        .steps(steps)
        .vocab(Vocabulary::Elementary)
        .selects(selects);
    build_over(ctx, &mut spec, syms)
}

#[test]
fn tape_matches_arena_sweep_bit_exact() {
    let mut mismatches = 0;
    for seed in 1..600u64 {
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut ctx: Graph<BigRational> = Graph::new();
        let nsym = 1 + rng.below(4);
        let syms: Vec<ExprId> = (0..nsym).map(|i| ctx.sym(&format!("x{i}"))).collect();
        let sym_ids: Vec<SymbolId> = syms.iter().map(|&e| sym_id(&ctx, e)).collect();
        let steps = 6 + rng.below(20);
        let root = build_with_syms(&mut ctx, &mut rng, &syms, steps, false);

        let inputs: Vec<f64> = (0..nsym).map(|_| rng.val()).collect();
        let env: HashMap<SymbolId, f64> = sym_ids
            .iter()
            .copied()
            .zip(inputs.iter().copied())
            .collect();

        let want = eval(&ctx, &[root], &env)[0];

        let tape = Tape::compile(&ctx, &[root], &sym_ids, &rsdag_tape::Cache::new());
        let (mut work, mut out) = (Vec::new(), Vec::new());
        tape.eval(&inputs, &mut work, &mut out);
        let got = out[0];

        if !same_bits(want, got) {
            mismatches += 1;
            eprintln!("seed {seed}: arena={want:?} tape={got:?}");
        }
    }
    assert_eq!(mismatches, 0, "tape vs arena sweep diverged");
}

#[test]
fn a_split_tape_evaluates_its_expression_over_main_passes_of_one_prolog() {
    let (mut against_reference, mut bit_for_bit) = (0, 0);
    for seed in 1..400u64 {
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut ctx: Graph<BigRational> = Graph::new();
        let nsym = 2 + rng.below(4);
        let syms: Vec<ExprId> = (0..nsym).map(|i| ctx.sym(&format!("x{i}"))).collect();
        let sym_ids: Vec<SymbolId> = syms.iter().map(|&e| sym_id(&ctx, e)).collect();
        let vocab = [Vocabulary::Ring, Vocabulary::Full][seed as usize % 2];
        let steps = match vocab {
            Vocabulary::Ring => 6 + rng.below(10),
            _ => 6 + rng.below(24),
        };
        let mut spec = Spec::new(rng.next_u64()).steps(steps).vocab(vocab);
        let root = build_over(&mut ctx, &mut spec, &syms);
        let reciprocal = cone(&ctx, root)
            .iter()
            .any(|n| matches!(n, Node::Pow(_, k) if *k < 0));

        let mut pure: Vec<bool> = (0..nsym).map(|_| rng.below(2) == 0).collect();
        let at_least_one_impure = rng.below(nsym);
        pure[at_least_one_impure] = false;

        let plain = Tape::compile(&ctx, &[root], &sym_ids, &rsdag_tape::Cache::new());
        let split = Tape::compile_split(&ctx, &[root], &sym_ids, &pure, &rsdag_tape::Cache::new());

        let (mut w1, mut o1) = (Vec::new(), Vec::new());
        let (mut w2, mut o2) = (Vec::new(), Vec::new());
        let (mut w3, mut o3) = (Vec::new(), Vec::new());

        let mut inputs: Vec<f64> = (0..nsym).map(|_| rng.val()).collect();
        split.eval_prolog(&inputs, &mut w3);
        for pass in 0..4 {
            plain.eval(&inputs, &mut w1, &mut o1);
            split.eval(&inputs, &mut w2, &mut o2);
            split.eval_main(&inputs, &mut w3, &mut o3);
            let at = format!(
                "seed {seed} pass {pass}: plain={:?} split={:?}",
                o1[0], o2[0]
            );
            assert!(same_bits(o2[0], o3[0]), "{at} main={:?}", o3[0]);
            match &reference(&ctx, &[root], &sym_ids, &inputs)[0] {
                Some(r) => {
                    assert!(r.admits(o1[0]) && r.admits(o2[0]), "{at} reference {r:?}");
                    against_reference += 1;
                }
                None if !reciprocal => {
                    assert!(same_bits(o1[0], o2[0]), "{at}");
                    bit_for_bit += 1;
                }
                None => {}
            }
            for k in 0..nsym {
                if !pure[k] {
                    inputs[k] = rng.val();
                }
            }
        }
    }
    assert!(
        against_reference > 400 && bit_for_bit > 200,
        "too few passes checked: {against_reference} against the reference, {bit_for_bit} bit for bit"
    );
}

#[test]
fn liveness_reuses_slots_on_deep_chains() {
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let mut acc = x;
    for i in 0..200 {
        let c = ctx.konst_f64(i as f64);
        acc = ctx.add(acc, c);
    }
    let tape = Tape::compile(&ctx, &[acc], &[sym_id(&ctx, x)], &rsdag_tape::Cache::new());
    assert!(
        tape.n_slots() <= 8,
        "expected a handful of live slots, got {}",
        tape.n_slots()
    );

    let (mut work, mut out) = (Vec::new(), Vec::new());
    tape.eval(&[3.0f64], &mut work, &mut out);
    let expect = 3.0 + (0..200).map(|i| i as f64).sum::<f64>();
    assert_eq!(
        out[0], expect,
        "the deep chain with reused slots evaluates wrong"
    );
}

#[test]
fn long_reduce_and_dot_lists_on_the_4_lane_path_match_the_arena_bit_exact() {
    for seed in 1..200u64 {
        let mut rng = Rng::new(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
        let mut ctx: Graph<BigRational> = Graph::new();
        let nsym = 3;
        let syms: Vec<ExprId> = (0..nsym).map(|i| ctx.sym(&format!("x{i}"))).collect();
        let sym_ids: Vec<SymbolId> = syms.iter().map(|&e| sym_id(&ctx, e)).collect();
        let wide_list_len = 20 + rng.below(20);
        let mut pool = syms.clone();
        for _ in 0..3 {
            let k = ctx.konst_f64(rng.val());
            pool.push(k);
        }
        let la: Vec<ExprId> = (0..wide_list_len)
            .map(|_| pool[rng.below(pool.len())])
            .collect();
        let lb: Vec<ExprId> = (0..wide_list_len)
            .map(|_| pool[rng.below(pool.len())])
            .collect();
        let red = ctx.reduce(ReduceOp::Sum, la.clone());
        let dot = ctx.dot(la, lb);
        let root = ctx.add(red, dot);

        let inputs: Vec<f64> = (0..nsym).map(|_| rng.val()).collect();
        let env: HashMap<SymbolId, f64> = sym_ids
            .iter()
            .copied()
            .zip(inputs.iter().copied())
            .collect();
        let want = eval(&ctx, &[root], &env)[0];

        let tape = Tape::compile(&ctx, &[root], &sym_ids, &rsdag_tape::Cache::new());
        let (mut work, mut out) = (Vec::new(), Vec::new());
        tape.eval(&inputs, &mut work, &mut out);
        assert!(
            same_bits(want, out[0]),
            "seed {seed}: arena={want:?} tape={:?}",
            out[0]
        );
    }
}

#[test]
fn specialize_pins_and_guards() {
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let zero = ctx.zero();
    let c = ctx.cmp(rsdag_graph::CmpOp::Gt, x, zero);
    let ex = ctx.exp(x);
    let nx = ctx.neg(x);
    let y = ctx.select(c, ex, nx);
    let tape = Tape::compile(&ctx, &[y], &[sym_id(&ctx, x)], &rsdag_tape::Cache::new());
    assert_eq!(tape.n_selects(), 1);

    let (mut w, mut o) = (Vec::new(), Vec::new());
    let mut choices = Vec::new();
    choices.clear();
    tape.eval_with(&[1.0f64], &mut w, &mut o, &mut choices);
    assert_eq!(choices, vec![1]);

    let spec = tape.specialize(&choices, &vec![true; tape.n_selects()]);
    assert!(
        spec.n_ops() < tape.n_ops(),
        "select pinning must shorten the tape"
    );

    let mut os = Vec::new();
    assert!(
        spec.eval_checked(&[2.0], &mut w, &mut os),
        "guard must hold on the same branch"
    );
    assert_eq!(os.len(), 1);
    assert!(same_bits(os[0], 2.0f64.exp()));

    assert!(
        !spec.eval_checked(&[-1.0], &mut w, &mut os),
        "guard must fire across the branch"
    );

    choices.clear();
    tape.eval_with(&[-1.0f64], &mut w, &mut o, &mut choices);
    assert_eq!(choices, vec![0]);
    let spec = tape.specialize(&choices, &vec![true; tape.n_selects()]);
    assert!(spec.eval_checked(&[-1.0], &mut w, &mut os));
    assert!(same_bits(os[0], 1.0));
}

#[test]
fn specialized_tape_matches_full_bit_exact_and_its_guards_catch_every_live_flip() {
    let mut flips = 0;
    let mut holds = 0;
    for seed in 1..400u64 {
        let mut rng = Rng::new(seed.wrapping_mul(0xA076_1D64_78BD_642F) | 1);
        let mut ctx: Graph<BigRational> = Graph::new();
        let nsym = 1 + rng.below(4);
        let syms: Vec<ExprId> = (0..nsym).map(|i| ctx.sym(&format!("x{i}"))).collect();
        let sym_ids: Vec<SymbolId> = syms.iter().map(|&e| sym_id(&ctx, e)).collect();
        let steps = 8 + rng.below(24);
        let r1 = build_branchy(&mut ctx, &mut rng, &syms, steps);
        let r2 = build_branchy(&mut ctx, &mut rng, &syms, steps);
        let tape = Tape::compile(&ctx, &[r1, r2], &sym_ids, &rsdag_tape::Cache::new());

        let mut inputs: Vec<f64> = (0..nsym).map(|_| rng.val()).collect();
        let (mut w, mut of, mut os) = (Vec::new(), Vec::new(), Vec::new());
        let mut choices = Vec::new();
        choices.clear();
        tape.eval_with(&inputs, &mut w, &mut of, &mut choices);
        let mut spec = tape.specialize(&choices, &vec![true; tape.n_selects()]);

        for _ in 0..30 {
            for v in inputs.iter_mut() {
                *v += rng.val();
            }
            choices.clear();
            tape.eval_with(&inputs, &mut w, &mut of, &mut choices);
            if spec.eval_checked(&inputs, &mut w, &mut os) {
                holds += 1;
            } else {
                flips += 1;
                spec = tape.specialize(&choices, &vec![true; tape.n_selects()]);
                assert!(
                    spec.eval_checked(&inputs, &mut w, &mut os),
                    "seed {seed}: fresh trace must validate at its own point"
                );
            }
            assert_eq!(os.len(), 2, "seed {seed}: guard outputs must be truncated");
            for k in 0..2 {
                assert!(
                    same_bits(of[k], os[k]),
                    "seed {seed}: output {k} full={:?} specialized={:?}",
                    of[k],
                    os[k]
                );
            }
        }
    }
    assert!(
        flips > 30,
        "walk never crossed regions; test too weak (flips={flips})"
    );
    assert!(
        holds > 1000,
        "guards never held; test too weak (holds={holds})"
    );
}

#[test]
fn differentiate_matches_finite_differences() {
    let mut checked = 0;
    for seed in 1..800u64 {
        let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1);
        let mut ctx: Graph<BigRational> = Graph::new();
        let nsym = 1 + rng.below(3);
        let syms: Vec<ExprId> = (0..nsym).map(|i| ctx.sym(&format!("x{i}"))).collect();
        let sym_ids: Vec<SymbolId> = syms.iter().map(|&e| sym_id(&ctx, e)).collect();
        let steps = 4 + rng.below(10);
        let root = build_with_syms(&mut ctx, &mut rng, &syms, steps, true);
        let nodes = cone(&ctx, root);
        let n = roundings(&nodes);

        let wrt = rng.below(nsym);
        let d = differentiate(&mut ctx, root, sym_ids[wrt]);

        let point: Vec<f64> = (0..nsym).map(|_| rng.pos()).collect();
        let mut env: HashMap<SymbolId, f64> =
            sym_ids.iter().copied().zip(point.iter().copied()).collect();

        let ad = eval(&ctx, &[d], &env)[0];

        let x = point[wrt];
        let mut central = |h: f64| {
            let (xp, xm) = (x + h, x - h);
            env.insert(sym_ids[wrt], xp);
            let fp = eval(&ctx, &[root], &env)[0];
            env.insert(sym_ids[wrt], xm);
            let fm = eval(&ctx, &[root], &env)[0];
            let step = xp - xm;
            ((fp - fm) / step, central_round_off(n, fp, fm, step))
        };
        let h = CENTRAL_DIFFERENCE_STEP;
        let (fd, round_off) = central(h);
        let (fine, _) = central(h / 2.0);

        let on_a_domain_edge_or_blown_up =
            !ad.is_finite() || !fd.is_finite() || !fine.is_finite() || fd.abs() > 1e8;
        if on_a_domain_edge_or_blown_up {
            continue;
        }
        let truncation = RICHARDSON_CENTRAL * (fd - fine).abs();
        let bound = TRUNCATION_ESTIMATE_MULTIPLE * truncation + round_off;
        assert!(
            (ad - fd).abs() <= bound,
            "seed {seed}: d/dx{wrt} AD={ad:e} FD(h)={fd:e} FD(h/2)={fine:e} roundings={n} bound={bound:e}"
        );
        checked += 1;
    }
    assert!(checked > 200, "too few AD samples survived ({checked})");
}

#[test]
fn partial_specialization_checked_evals_bit_exact_while_unpinned_selects_flip() {
    let mut mismatches = 0;
    let mut checked = 0;
    for seed in 1..500u64 {
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut ctx: Graph<BigRational> = Graph::new();
        let nsym = 2 + rng.below(3);
        let syms: Vec<ExprId> = (0..nsym).map(|i| ctx.sym(&format!("x{i}"))).collect();
        let sym_ids: Vec<SymbolId> = syms.iter().map(|&e| sym_id(&ctx, e)).collect();
        let steps = 8 + rng.below(24);
        let root = if seed % 2 == 0 {
            build_branchy(&mut ctx, &mut rng, &syms, steps)
        } else {
            build_with_syms(&mut ctx, &mut rng, &syms, steps, false)
        };
        let tape = Tape::compile(&ctx, &[root], &sym_ids, &rsdag_tape::Cache::new());
        if tape.n_selects() == 0 {
            continue;
        }

        let inputs: Vec<f64> = (0..nsym).map(|_| rng.val()).collect();
        let (mut w, mut o, mut choices) = (Vec::new(), Vec::new(), Vec::new());
        choices.clear();
        tape.eval_with(&inputs, &mut w, &mut o, &mut choices);
        let pin: Vec<bool> = (0..tape.n_selects()).map(|_| rng.below(2) == 0).collect();
        let spec = tape.specialize(&choices, &pin);

        let (mut wf, mut of) = (Vec::new(), Vec::new());
        let (mut ws, mut os) = (Vec::new(), Vec::new());
        for probe in 0..10 {
            let pargs: Vec<f64> = if probe == 0 {
                inputs.clone()
            } else {
                (0..nsym).map(|_| rng.val()).collect()
            };
            tape.eval(&pargs, &mut wf, &mut of);
            let ok = spec.eval_checked(&pargs, &mut ws, &mut os);
            if probe == 0 {
                assert!(ok, "seed {seed}: guards must hold at the traced point");
            }
            if ok {
                checked += 1;
                for (a, b) in of.iter().zip(&os) {
                    if !same_bits(*a, *b) {
                        mismatches += 1;
                        eprintln!("seed {seed} probe {probe}: full={a:?} partial-spec={b:?}");
                    }
                }
            }
        }
    }
    assert!(
        checked > 100,
        "too few partial specialization evaluations checked ({checked})"
    );
    assert_eq!(
        mismatches, 0,
        "partial specialization diverged where guards held"
    );
}
