//! A bound function is its function with the binding: a call through it is
//! in every respect the call of the function with all its arguments. The
//! same circuit built both ways (the card passed by every call, or bound
//! once per card) evaluates, differentiates, specializes, inlines, compiles
//! and serializes to the same bits.

mod common;
use common::{bits, sym};

use rsdag_tape::Program;
use std::collections::HashMap;

use rsdag_graph::{
    sparse_jacobian, substitute, ExprId, FuncId, Graph, OutputRole, ParamRole, ReduceOp, Scope,
    SymbolId, F64,
};
use rsdag_tape::{eval, Tape};
use rustc_hash::FxHashMap;

const CARD: usize = 6;

fn device(g: &mut Graph<F64>) -> FuncId {
    let mut s = Scope::new(g, "d");
    let va = s.param("va", ParamRole::State { id: 0 });
    let vb = s.param("vb", ParamRole::State { id: 1 });
    let c: Vec<ExprId> = (0..CARD)
        .map(|k| s.param(&format!("c{k}"), ParamRole::Param))
        .collect();
    let w = s.param("w", ParamRole::Param);
    let dv = s.sub(va, vb);
    let k = s.reduce(ReduceOp::Sum, c.clone());
    let th = s.tanh(dv);
    let i = s.mul(k, th);
    let x = s.mul(c[1], va);
    let e = s.exp(x);
    let i = s.add(i, e);
    let i = s.mul(i, w);
    let q = s.mul(c[2], vb);
    s.close([(i, OutputRole::Plain), (q, OutputRole::Plain)])
}

struct Built {
    g: Graph<F64>,
    roots: Vec<ExprId>,
    states: Vec<SymbolId>,
    params: Vec<SymbolId>,
}

fn ring_over_two_alternating_cards(n: usize, card_through_a_binding: bool) -> Built {
    let mut g: Graph<F64> = Graph::new();
    let d = device(&mut g);
    let v: Vec<(ExprId, SymbolId)> = (0..n).map(|k| sym(&mut g, &format!("v{k}"))).collect();
    let w: Vec<(ExprId, SymbolId)> = (0..n).map(|k| sym(&mut g, &format!("w{k}"))).collect();
    let cards: Vec<Vec<(ExprId, SymbolId)>> = (0..2)
        .map(|c| {
            (0..CARD)
                .map(|k| sym(&mut g, &format!("card{c}.{k}")))
                .collect()
        })
        .collect();
    let zero = g.konst_f64(0.0);
    let binds: Vec<_> = cards
        .iter()
        .map(|card| {
            let pairs: Vec<(u32, ExprId)> = card
                .iter()
                .enumerate()
                .map(|(k, &(e, _))| ((2 + k) as u32, e))
                .collect();
            g.bind(d, &pairs)
        })
        .collect();
    let mut terms: Vec<Vec<ExprId>> = vec![Vec::new(); n];
    for k in 0..n {
        let b = if k == 3 { zero } else { v[(k + 1) % n].0 };
        let card = k % 2;
        let outs = if card_through_a_binding {
            g.calls_bound(binds[card], &[0, 1], &[v[k].0, b, w[k].0])
        } else {
            let args: Vec<ExprId> = [v[k].0, b]
                .into_iter()
                .chain(cards[card].iter().map(|&(e, _)| e))
                .chain([w[k].0])
                .collect();
            g.calls(d, &[0, 1], &args)
        };
        terms[k].push(outs[0]);
        terms[k].push(outs[1]);
        let n1 = g.neg(outs[0]);
        terms[(k + 1) % n].push(n1);
    }
    let roots = terms
        .into_iter()
        .map(|t| g.reduce(ReduceOp::Sum, t))
        .collect();
    Built {
        g,
        roots,
        states: v.iter().map(|&(_, s)| s).collect(),
        params: w
            .iter()
            .chain(cards.iter().flatten())
            .map(|&(_, s)| s)
            .collect(),
    }
}

fn env(b: &Built) -> HashMap<SymbolId, f64> {
    b.states
        .iter()
        .chain(&b.params)
        .enumerate()
        .map(|(k, &s)| (s, 0.05 + 0.037 * k as f64))
        .collect()
}

fn jacobian_values(b: &mut Built, wrt: &[SymbolId]) -> Vec<Vec<(usize, u64)>> {
    let roots = b.roots.clone();
    let rows = sparse_jacobian(&mut b.g, &roots, wrt);
    let env = env(b);
    rows.iter()
        .map(|r| {
            let es: Vec<ExprId> = r.iter().map(|&(_, e)| e).collect();
            let vals = eval(&b.g, &es, &env);
            r.iter().map(|&(j, _)| j).zip(bits(&vals)).collect()
        })
        .collect()
}

#[test]
fn a_bound_call_evaluates_and_differentiates_as_the_full_one() {
    let (mut full, mut bound) = (
        ring_over_two_alternating_cards(9, false),
        ring_over_two_alternating_cards(9, true),
    );
    assert_eq!(
        bits(&eval(&full.g, &full.roots, &env(&full))),
        bits(&eval(&bound.g, &bound.roots, &env(&bound)))
    );
    let wrt_f: Vec<SymbolId> = full.states.iter().chain(&full.params).copied().collect();
    let wrt_b: Vec<SymbolId> = bound.states.iter().chain(&bound.params).copied().collect();
    assert_eq!(
        jacobian_values(&mut full, &wrt_f),
        jacobian_values(&mut bound, &wrt_b)
    );
    let rs = bound.roots.clone();
    let card0 = bound.params[9];
    let d_card0 = sparse_jacobian(&mut bound.g, &rs, &[card0]);
    assert!(d_card0.iter().any(|row| !row.is_empty()));
    assert!(
        bound.g.free_symbols_in(&rs).contains(&card0),
        "the binding is the caller's"
    );
}

#[test]
fn a_bound_call_compiles_and_inlines_as_the_full_one() {
    let (mut full, mut bound) = (
        ring_over_two_alternating_cards(9, false),
        ring_over_two_alternating_cards(9, true),
    );
    let run = |b: &mut Built| -> Vec<Vec<u64>> {
        let syms: Vec<SymbolId> = b.states.iter().chain(&b.params).copied().collect();
        let env = env(b);
        let x: Vec<f64> = syms.iter().map(|s| env[s]).collect();
        let pure: Vec<bool> = (0..syms.len()).map(|k| k >= b.states.len()).collect();
        let roots = b.roots.clone();
        let mut out = Vec::new();
        for split in [false, true] {
            let tape = if split {
                Tape::compile_split(&b.g, &roots, &syms, &pure, &rsdag_tape::Cache::new())
            } else {
                Tape::compile(&b.g, &roots, &syms, &rsdag_tape::Cache::new())
            };
            let (mut w, mut o) = (Vec::new(), Vec::new());
            tape.eval_prolog(&x, &mut w);
            tape.eval_main(&x, &mut w, &mut o);
            out.push(bits(&o));
        }
        let spec = b.g.specialize_calls(&roots);
        out.push(bits(&eval(&b.g, &spec, &env)));
        let inl = b.g.inline_all(&roots);
        out.push(bits(&eval(&b.g, &inl, &env)));
        let comp = b.g.inline_composite(&roots);
        out.push(bits(&eval(&b.g, &comp, &env)));
        out
    };
    assert_eq!(run(&mut full), run(&mut bound));
}

#[test]
fn a_main_phase_gathers_what_it_reads() {
    let b = ring_over_two_alternating_cards(9, true);
    let syms: Vec<SymbolId> = b.states.iter().chain(&b.params).copied().collect();
    let pure: Vec<bool> = (0..syms.len()).map(|k| k >= b.states.len()).collect();
    let tape = Tape::compile_split(&b.g, &b.roots, &syms, &pure, &rsdag_tape::Cache::new());
    let calls: Vec<(u32, u32)> = tape
        .ops()
        .iter()
        .filter_map(|op| match *op {
            rsdag_tape::tape::Op::Call {
                n_args,
                n_in,
                state,
                ..
            } if state != rsdag_tape::tape::NO_STATE => Some((n_args, n_in)),
            _ => None,
        })
        .collect();
    assert!(!calls.is_empty(), "the calls keep a state");
    assert!(
        calls.iter().all(|&(n_args, n_in)| n_in == 5 && n_args == 9),
        "the main phase gathers its states, w and the card entries it multiplies a state by, and not the card's sum"
    );
}

#[test]
fn substitution_reaches_into_a_binding() {
    let run = |mut b: Built| -> (Vec<u64>, bool) {
        let mut env = env(&b);
        let roots = b.roots.clone();
        let card_param = b.params[b.states.len() + 5];
        let card_param_as_constant = b.g.konst_f64(env[&card_param]);
        let map: FxHashMap<SymbolId, ExprId> =
            [(card_param, card_param_as_constant)].into_iter().collect();
        let sub = substitute(&mut b.g, &roots, &map);
        env.remove(&card_param);
        (
            bits(&eval(&b.g, &sub, &env)),
            b.g.free_symbols_in(&sub).contains(&card_param),
        )
    };
    let (full, bound) = (
        run(ring_over_two_alternating_cards(5, false)),
        run(ring_over_two_alternating_cards(5, true)),
    );
    assert_eq!(full, bound);
    assert!(!bound.1, "the constant replaced the symbol");
}

#[test]
fn substitution_reaches_every_binding_of_one_argument_list() {
    let mut g: Graph<F64> = Graph::new();
    let d = device(&mut g);
    let (v0, s0) = sym(&mut g, "v0");
    let (v1, _) = sym(&mut g, "v1");
    let (v2, _) = sym(&mut g, "v2");
    let (w, _) = sym(&mut g, "w");
    let cards: Vec<Vec<ExprId>> = (0..2)
        .map(|c| {
            (0..CARD)
                .map(|k| sym(&mut g, &format!("card{c}.{k}")).0)
                .collect()
        })
        .collect();
    let mut bound = Vec::new();
    let mut full = Vec::new();
    for card in &cards {
        let pairs: Vec<(u32, ExprId)> = (card.iter().enumerate())
            .map(|(k, &e)| ((2 + k) as u32, e))
            .collect();
        let b = g.bind(d, &pairs);
        bound.push(g.calls_bound(b, &[0], &[v0, v1, w])[0]);
        let args: Vec<ExprId> = [v2, v1]
            .into_iter()
            .chain(card.iter().copied())
            .chain([w])
            .collect();
        full.push(g.call(d, 0, &args));
    }
    let map: FxHashMap<SymbolId, ExprId> = [(s0, v2)].into_iter().collect();
    let sub = substitute(&mut g, &bound, &map);
    let env: HashMap<SymbolId, f64> = (g.free_symbols_in(&full).into_iter().enumerate())
        .map(|(k, s)| (s, 0.05 + 0.037 * k as f64))
        .collect();
    assert_eq!(bits(&eval(&g, &sub, &env)), bits(&eval(&g, &full, &env)));
}

#[test]
fn inlining_reaches_every_binding_of_one_argument_list() {
    let mut g: Graph<F64> = Graph::new();
    let d = device(&mut g);
    let (a, sa) = sym(&mut g, "a");
    let (b, sb) = sym(&mut g, "b");
    let (w, sw) = sym(&mut g, "w");
    let terms: Vec<ExprId> = (0..2)
        .map(|c| {
            let pairs: Vec<(u32, ExprId)> = (0..CARD)
                .map(|k| ((2 + k) as u32, sym(&mut g, &format!("card{c}.{k}")).0))
                .collect();
            let bound = g.bind(d, &pairs);
            g.calls_bound(bound, &[0], &[a, b, w])[0]
        })
        .collect();
    let body = g.reduce(ReduceOp::Sum, terms);
    let mut s = Scope::new(&mut g, "pair");
    s.param(sa, ParamRole::Free);
    s.param(sb, ParamRole::Free);
    s.param(sw, ParamRole::Free);
    for c in 0..2 {
        for k in 0..CARD {
            s.global(&format!("card{c}.{k}"));
        }
    }
    let pair = s.close([(body, OutputRole::Plain)]);
    let args: Vec<ExprId> = ["v0", "v1", "w0"]
        .iter()
        .map(|n| sym(&mut g, n).0)
        .collect();
    let call = g.call(pair, 0, &args);
    let inlined = g.inline_composite(&[call]);
    let env: HashMap<SymbolId, f64> = (g.free_symbols_in(&[call]).into_iter().enumerate())
        .map(|(k, s)| (s, 0.05 + 0.037 * k as f64))
        .collect();
    assert_eq!(
        bits(&eval(&g, &inlined, &env)),
        bits(&eval(&g, &[call], &env))
    );
}

#[test]
fn a_module_keeps_its_bindings() {
    let b = ring_over_two_alternating_cards(5, true);
    let module = b.g.to_module();
    let (g2, map) = Graph::from_module(&module).expect("a valid module");
    let roots: Vec<ExprId> = b.roots.iter().map(|r| map.exprs[r.0 as usize]).collect();
    let env1 = env(&b);
    let env2: HashMap<SymbolId, f64> = env1
        .iter()
        .map(|(s, &v)| (map.symbols[s.0 as usize], v))
        .collect();
    assert_eq!(
        bits(&eval(&b.g, &b.roots, &env1)),
        bits(&eval(&g2, &roots, &env2))
    );
}

#[test]
fn a_binding_names_what_it_binds() {
    let mut g: Graph<F64> = Graph::new();
    let f = device(&mut g);
    let (c1, _) = sym(&mut g, "card.c1");
    let (w, _) = sym(&mut g, "card.w");
    let bound = g.bind(f, &[(CARD as u32 + 2, w), (3, c1)]);
    let pairs = g.bindings(bound);
    assert_eq!(pairs, [(3, c1), (CARD as u32 + 2, w)]);
    assert_eq!(g.bind(f, &pairs), bound, "the same binding");
    let none = g.bind(f, &[]);
    assert!(g.bindings(none).is_empty());
}
