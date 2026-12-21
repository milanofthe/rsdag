//! The adaptive program without native code (a wasm build, say): the
//! interpreter and its choice specialization, bit for bit the interpreter.

mod common;
use common::same;

use rsdag_graph::{Graph, F64};
use rsdag_synth::{build, inputs, Rng, Spec, Vocabulary};
use rsdag_tape::Program;
use rsdag_tape::{Adaptive, Policy, Tape};

#[test]
fn specialization_alone_is_the_interpreter() {
    let mut flips = 0;
    for seed in 0..6u64 {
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
        let mut ins = inputs(&mut spec.rng(), syms.len());
        let policy = Policy {
            choices: rsdag_tape::ChoicePolicy {
                min_selects: 1,
                min_shrink_pct: 0,
                ..Default::default()
            },
            ..Policy::default()
        };
        let a = Adaptive::new(
            Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new()),
            policy,
            None,
        );
        let mut rng = Rng::new(seed + 7);
        let (mut w, mut o, mut rw, mut ro) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for episode in 0..40 {
            for (x, &p) in ins.iter_mut().zip(&pure) {
                let step = ((rng.next_u64() % 2001) as f64 / 1000.0 - 1.0) * 0.3;
                *x += if p { step } else { 0.0 };
            }
            let mut ep = a.eval_prolog(&ins, &mut w);
            for _ in 0..6 {
                for (x, &p) in ins.iter_mut().zip(&pure) {
                    if !p {
                        *x += ((rng.next_u64() % 2001) as f64 / 1000.0 - 1.0) * 0.3;
                    }
                }
                a.eval_main(&mut ep, &ins, &mut w, &mut o);
                a.tape().eval(&ins, &mut rw, &mut ro);
                assert!(same(&o, &ro), "seed {seed} episode {episode}");
            }
        }
        let st = a.stats();
        assert!(!st.native && st.specializations > 0, "seed {seed}: {st:?}");
        flips += st.flips;
    }
    assert!(flips > 0, "some region flipped");
}

#[test]
fn a_session_evaluates_as_the_program() {
    use rsdag_tape::Session;
    let mut g: Graph<F64> = Graph::new();
    let mut spec = Spec::new(7).steps(400).params(6).outputs(3).width(10);
    let (roots, syms) = build(&mut g, &mut spec);
    let pure: Vec<bool> = (0..syms.len()).map(|k| k % 2 == 0).collect();
    let ins = inputs(&mut spec.rng(), syms.len());
    let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
    let program = Adaptive::new(tape, Policy::default(), None);
    let (mut work, mut want) = (Vec::new(), Vec::new());
    let at = |k: usize| -> Vec<f64> {
        let mut x = ins.clone();
        for (j, v) in x.iter_mut().enumerate().filter(|(j, _)| !pure[*j]) {
            *v += 0.01 * (k * (j + 1)) as f64;
        }
        x
    };
    let mut session = Session::new(&program, ins.clone());
    let (mut row, mut block) = (Vec::new(), Vec::new());
    session.eval_points(
        &program,
        4,
        |k, x| x.copy_from_slice(&at(k)),
        &mut row,
        &mut block,
    );
    for k in 0..4 {
        program.eval(&at(k), &mut work, &mut want);
        let got: Vec<f64> = (0..want.len()).map(|o| block[o * 4 + k]).collect();
        assert!(same(&got, &want), "point {k}");
        session.inputs_mut().copy_from_slice(&at(k));
        session.eval(&program, &mut row);
        assert!(same(&row, &want), "point {k} alone");
    }
}

struct InterpreterOnACopyOfTheTape;

impl rsdag_tape::Compiler for InterpreterOnACopyOfTheTape {
    fn compile(&self, tape: &Tape, _live: &[u32]) -> Option<Box<dyn rsdag_tape::Program>> {
        let n = tape.n_selects();
        Some(Box::new(
            tape.specialize(&vec![0; n], &vec![false; n]).into_tape(),
        ))
    }
}

fn select_regions() -> (
    Graph<F64>,
    Vec<rsdag_graph::ExprId>,
    Vec<rsdag_graph::SymbolId>,
) {
    let mut g: Graph<F64> = Graph::new();
    let x = g.sym("x");
    let rsdag_graph::Node::Symbol(xs) = *g.node(x) else {
        unreachable!()
    };
    let chain = |g: &mut Graph<F64>, k: usize| {
        let mut y = x;
        for i in 0..8 {
            let w = g.konst_f64(0.9 + 1e-3 * (8 * k + i) as f64);
            let t = g.tanh(y);
            y = g.mul(w, t);
        }
        y
    };
    let mut roots = Vec::new();
    for k in 0..16 {
        let th = g.konst_f64(0.1 * k as f64 - 0.72);
        let c = g.cmp(rsdag_graph::CmpOp::Gt, x, th);
        let heavy = chain(&mut g, k);
        let w = g.konst_f64(0.5 + 0.01 * k as f64);
        let light = g.mul(w, x);
        roots.push(g.select(c, heavy, light));
        roots.push(chain(&mut g, 100 + k));
    }
    (g, roots, vec![xs])
}

#[test]
fn a_specialization_is_compiled_where_the_interpreted_one_does_not_serve() {
    let (g, roots, syms) = select_regions();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    let full = tape.n_ops();
    let a = Adaptive::new(
        tape,
        Policy::default(),
        Some(std::sync::Arc::new(InterpreterOnACopyOfTheTape)),
    );
    let (mut w, mut o, mut rw, mut ro) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for k in 0..400 {
        let x = 0.01 * (k % 7) as f64;
        a.eval(&[x], &mut w, &mut o);
        a.tape().eval(&[x], &mut rw, &mut ro);
        assert!(same(&o, &ro), "call {k}");
        if k % 8 == 3 {
            rspool::background::drain();
        }
    }
    rspool::background::drain();
    let st = a.stats();
    let mut trace = Vec::new();
    a.tape().eval_with(&[0.0], &mut rw, &mut ro, &mut trace);
    let spec = a.tape().specialize(&trace, &[true; 16]).n_ops();
    assert!(
        4 * spec > full && 100 * spec < 85 * full,
        "{spec} of {full}"
    );
    assert!(st.native && st.specializations > 0, "{st:?}");
    assert!(
        st.spec_native,
        "the specialization's native code serves: {st:?}"
    );
}

fn xorshift_unit(s: &mut u64) -> f64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn bodies_specialize_over_their_choices_and_stay_the_full_bodies() {
    use common::{choice_device, choice_tape, Circuit};
    use rsdag_graph::ExprId;

    let circuit = |n: usize| common::circuit(n, |g| choice_device(g, false), &["p"]);
    let spec_counts = |f: Box<dyn FnOnce()>| -> Option<[u64; 2]> {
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
    };
    let match_plain = |n: usize, steps: usize, step: Box<dyn Fn(usize, usize) -> f64>| {
        let c = circuit(n);
        let (spec, plain) = (choice_tape(&c, true), choice_tape(&c, false));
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
    };
    let drift = spec_counts(Box::new(|| {
        match_plain(
            64,
            60,
            Box::new(|i, _| 0.004 * if i % 2 == 0 { 1.0 } else { -1.0 }),
        )
    }));
    let change = spec_counts(Box::new(|| {
        match_plain(64, 30, Box::new(|_, k| if k == 4 { 1.2 } else { 0.0 }))
    }));
    let seed = std::cell::Cell::new(11u64);
    let jumps = spec_counts(Box::new(move || {
        match_plain(
            64,
            40,
            Box::new(move |_, k| {
                if k < 3 {
                    return 0.0;
                }
                let mut s = seed.get();
                let d = 2.4 * xorshift_unit(&mut s) - 1.2;
                seed.set(s);
                d
            }),
        )
    }));
    if let (Some(drift), Some(change), Some(jumps)) = (drift, change, jumps) {
        assert!(drift[0] >= 2 && drift[1] == 0, "drift: {drift:?}");
        assert!(change[0] > 0 && change[1] == 0, "change: {change:?}");
        assert!(jumps[1] > 0, "jumps turn specialization off: {jumps:?}");
    }

    let n = 32;
    let mut c = circuit(n);
    let jac = rsdag_graph::sparse_jacobian(&mut c.g, &c.roots, &c.syms);
    let entries: Vec<ExprId> = jac.iter().flat_map(|r| r.iter().map(|&(_, e)| e)).collect();
    let d = Circuit {
        roots: entries,
        ..c
    };
    let (spec, plain) = (choice_tape(&d, true), choice_tape(&d, false));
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
        assert!(same(&got, &want), "deriv step {k}");
    }
}

#[test]
fn specialize_main_guards_and_unpinned_selects() {
    use common::sym;
    use rsdag_graph::node::CmpOp;
    use rsdag_tape::Guards;

    let mut g: Graph<F64> = Graph::new();
    let (a, sa) = sym(&mut g, "a");
    let (b, sb) = sym(&mut g, "b");
    let (p, sp) = sym(&mut g, "p");
    let (q, sq) = sym(&mut g, "q");
    let pq = g.mul(p, q);
    let e = g.exp(pq);
    let ab = g.mul(a, b);
    let x = g.add(ab, e);
    let c1 = g.cmp(CmpOp::Lt, a, q);
    let t1 = g.mul(b, pq);
    let t1 = g.add(t1, x);
    let sx = g.sin(x);
    let e1 = g.mul(sx, e);
    let s1 = g.select(c1, t1, e1);
    let zero = g.zero();
    let c2 = g.cmp(CmpOp::Gt, x, zero);
    let sq1 = g.mul(s1, s1);
    let ns1 = g.neg(s1);
    let s2 = g.select(c2, sq1, ns1);
    let c3 = g.cmp(CmpOp::Gt, b, p);
    let eb = g.exp(b);
    let half = g.konst_f64(0.5);
    let a2 = g.mul(a, a);
    let a2 = g.add(a2, half);
    let la = g.ln(a2);
    let s3 = g.select(c3, eb, la);
    let s4 = g.select(c1, e, s3);
    let inner = g.select(c3, s1, x);
    let s5 = g.select(c2, inner, s4);
    let o1 = g.add(s2, s3);
    let o2 = g.mul(s4, s5);
    let cond = g.add(a, b);
    let s6 = g.select(cond, s2, e1);
    let t = Tape::compile_split(
        &g,
        &[o1, o2, s1, x, s6],
        &[sa, sb, sp, sq],
        &[false, false, true, true],
        &rsdag_tape::Cache::new(),
    );
    let n = t.n_main_selects();
    assert!(n >= 5);
    let sl = t.state_len();
    let draw = |s: &mut u64| xorshift_unit(s) * 4.0 - 2.0;
    let trace_main = |x: &[f64], w: &mut [f64]| {
        let mut out = vec![0.0; t.out_len()];
        let mut tr = Vec::new();
        t.eval_main_with(x, w, &mut out, &mut tr);
        (out, tr)
    };
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let (mut held, mut flipped) = (0, 0);
    for _ in 0..100 {
        let (pv, qv) = (draw(&mut s), draw(&mut s));
        let x0 = [draw(&mut s), draw(&mut s), pv, qv];
        let mut w = Vec::new();
        t.eval_prolog(&x0, &mut w);
        let (_, trace) = trace_main(&x0, &mut w);
        let sp = t.specialize_main(&trace, &vec![true; n], Guards::Each);
        let counted = t.specialize_main(&trace, &vec![true; n], Guards::Count);
        let st = sp.tape();
        assert!(sp.n_ops() < t.n_ops() && st.state_len() == sl);
        let mut ws = Vec::new();
        st.eval_prolog(&x0, &mut ws);
        assert!(same(&ws[..sl], &w[..sl]));
        ws.resize(st.work_len().max(ws.len()), 0.0);
        for _ in 0..20 {
            let mut x = [draw(&mut s), draw(&mut s), pv, qv];
            if draw(&mut s) > 1.8 {
                x[(s % 2) as usize] = f64::NAN;
            }
            let (want, _) = trace_main(&x, &mut w);
            ws[..sl].copy_from_slice(&w[..sl]);
            let mut got = vec![0.0; st.out_len()];
            st.eval_main_into(&x, &mut ws, &mut got);
            let (real, guards) = got.split_at(sp.n_real());
            let ct = counted.tape();
            let mut wc = vec![0.0; ct.work_len()];
            wc[..sl].copy_from_slice(&w[..sl]);
            let mut gc = vec![0.0; ct.out_len()];
            ct.eval_main_into(&x, &mut wc, &mut gc);
            let (real_c, count) = gc.split_at(counted.n_real());
            assert_eq!(counted.holds(count), sp.holds(guards));
            if sp.holds(guards) {
                held += 1;
                assert!(same(real, &want) && same(real_c, &want));
            } else {
                flipped += 1;
            }
        }
    }
    assert!(held > 50 && flipped > 50);

    let x0 = [0.3, -0.7, 0.2, 0.9];
    let mut w = Vec::new();
    t.eval_prolog(&x0, &mut w);
    let (_, trace) = trace_main(&x0, &mut w);
    let none = t.specialize_main(&trace, &vec![false; n], Guards::Each);
    assert_eq!(none.tape().out_len(), none.n_real());
    let mut ws = vec![0.0; none.tape().work_len()];
    none.tape().eval_prolog_into(&x0, &mut ws);
    for _ in 0..50 {
        let x = [draw(&mut s), draw(&mut s), 0.2, 0.9];
        let (want, _) = trace_main(&x, &mut w);
        ws[..sl].copy_from_slice(&w[..sl]);
        let mut got = vec![0.0; none.tape().out_len()];
        none.tape().eval_main_into(&x, &mut ws, &mut got);
        assert!(same(&got, &want));
    }
}

#[test]
fn tape_cost_accounts_for_call_body_ops() {
    use rsdag_graph::{OutputRole, ParamRole, Scope};

    let mut g: Graph<F64> = Graph::new();
    let p = g.sym("p");
    let rsdag_graph::Node::Symbol(ps) = *g.node(p) else {
        unreachable!()
    };
    let mut y = p;
    for k in 0..16 {
        let c = g.konst_f64(0.9 + 1e-3 * k as f64);
        let t = g.sin(y);
        y = g.mul(c, t);
    }
    let mut s = Scope::new(&mut g, "chain");
    s.param(ps, ParamRole::Free);
    let f = s.close([(y, OutputRole::Plain)]);

    let n_groups = 12;
    let xs: Vec<_> = (0..n_groups).map(|k| g.sym(&format!("x{k}"))).collect();
    let syms: Vec<_> = xs
        .iter()
        .map(|&e| match *g.node(e) {
            rsdag_graph::Node::Symbol(id) => id,
            _ => unreachable!(),
        })
        .collect();
    let roots: Vec<_> = xs.iter().map(|&x| g.call(f, 0, &[x])).collect();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());

    assert!(
        tape.bundles().len() == 1,
        "expected one batched body bundle"
    );
    let body = tape.bundles()[0]
        .body()
        .expect("compiled function body")
        .body();
    let body_ops = body.effective_ops();
    assert!(body_ops >= 16, "body should not be inlined: {body_ops}");
    assert!(
        tape.n_ops() < body_ops,
        "outer tape should hold a single batched call: {} vs {body_ops}",
        tape.n_ops()
    );
    assert_eq!(tape.effective_ops(), n_groups * body_ops);
    let expected_ns =
        tape.effective_ops() as f64 * f64::from(rsdag_tape::constants::INTERPRETED_NS_PER_OP);
    assert_eq!(tape.cost().time(), expected_ns);
}

struct FailingCompiler;

impl rsdag_tape::Compiler for FailingCompiler {
    fn compile(&self, _tape: &Tape, _live: &[u32]) -> Option<Box<dyn rsdag_tape::Program>> {
        None
    }
}

#[test]
fn adaptive_tally_records_expected_levels_and_compile_failure_warns() {
    use rsprobe::{Context, Level, Tally};
    use std::sync::Arc;

    let (g, roots, syms) = select_regions();
    let ok_tally = Tally::default();
    let ok_ctx = Context::builder()
        .threshold(Level::TRACE)
        .sink(ok_tally.clone())
        .build();
    let ok_stats = {
        let _on = ok_ctx.enter();
        let _root = rsprobe::scope!("adaptive ok");
        let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
        let a = Adaptive::new(
            tape,
            Policy {
                kick_after: 2,
                ..Policy::default()
            },
            Some(Arc::new(InterpreterOnACopyOfTheTape)),
        );
        rspool::install_lent(common::pool(2), || {
            let (mut w, mut o) = (Vec::new(), Vec::new());
            for k in 0..80 {
                let x = 0.01 * (k % 5) as f64;
                a.eval(&[x], &mut w, &mut o);
                if k % 16 == 7 {
                    rspool::background::drain();
                }
            }
            rspool::background::drain();
        });
        a.stats()
    };
    assert!(ok_stats.native, "background compile landed: {ok_stats:?}");
    assert_eq!(
        ok_tally.at(Level::ERROR),
        0,
        "unexpected ERROR events: {:?}",
        ok_tally.sites(Level::ERROR)
    );
    assert_eq!(
        ok_tally.at(Level::WARN),
        0,
        "unexpected WARN events: {:?}",
        ok_tally.sites(Level::WARN)
    );
    assert_eq!(
        ok_tally.at(Level::INFO),
        0,
        "unexpected INFO events: {:?}",
        ok_tally.sites(Level::INFO)
    );
    let ok_record = ok_ctx.record();
    if ok_record.find(&["adaptive ok"]).is_some() {
        assert!(
            ok_record.warnings.is_empty(),
            "warnings: {:?}",
            ok_record.warnings
        );
        let debug_count = ok_tally.at(Level::DEBUG);
        assert!(
            (1..=8).contains(&debug_count),
            "expected bounded DEBUG events, got {debug_count}: {:?}",
            ok_tally.sites(Level::DEBUG)
        );
        assert_eq!(
            ok_tally.at(Level::TRACE),
            0,
            "unexpected TRACE events: {:?}",
            ok_tally.sites(Level::TRACE)
        );
    }

    let fail_tally = Tally::default();
    let fail_ctx = Context::builder()
        .threshold(Level::TRACE)
        .sink(fail_tally.clone())
        .build();
    let fail_stats = {
        let _on = fail_ctx.enter();
        let _root = rsprobe::scope!("adaptive fail");
        let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
        let a = Adaptive::new(
            tape,
            Policy {
                kick_after: 1,
                choices: rsdag_tape::ChoicePolicy {
                    enabled: false,
                    ..Default::default()
                },
                ..Policy::default()
            },
            Some(Arc::new(FailingCompiler)),
        );
        rspool::install_lent(common::pool(2), || {
            let (mut w, mut o) = (Vec::new(), Vec::new());
            for _ in 0..4 {
                a.eval(&[0.25], &mut w, &mut o);
            }
            rspool::background::drain();
        });
        a.stats()
    };
    assert!(!fail_stats.native, "failing compiler must stay interpreted");
    assert_eq!(
        fail_tally.at(Level::ERROR),
        0,
        "unexpected ERROR events: {:?}",
        fail_tally.sites(Level::ERROR)
    );
    assert_eq!(
        fail_tally.at(Level::INFO),
        0,
        "unexpected INFO events: {:?}",
        fail_tally.sites(Level::INFO)
    );
    assert_eq!(
        fail_tally.at(Level::DEBUG),
        0,
        "unexpected DEBUG events: {:?}",
        fail_tally.sites(Level::DEBUG)
    );
    let fail_record = fail_ctx.record();
    if fail_record.find(&["adaptive fail"]).is_some() {
        assert_eq!(
            fail_tally.at(Level::WARN),
            1,
            "expected one WARN event from failed compile: {:?}",
            fail_tally.sites(Level::WARN)
        );
        assert_eq!(fail_record.warnings.len(), 1);
    }
}
