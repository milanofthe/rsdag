//! Parameter bindings (`Graph::bind`) and function globals (`Scope::global`):
//! bound and global calls evaluate, compile, split, differentiate, substitute,
//! inline, and serialize identically to their explicit/inlined forms.

mod common;
use common::constants::REORDERED;
use common::{bits, sym};

use std::collections::HashMap;

use rsdag_graph::{
    sparse_jacobian, substitute, ExprId, FuncId, Graph, OutputRole, ParamRole, ReduceOp, Scope,
    SymbolId, F64,
};
use rsdag_tape::{eval, Cache, Program, Tape};
use rustc_hash::FxHashMap;

const CARD: usize = 6;

fn bound_device(g: &mut Graph<F64>) -> FuncId {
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

fn ring_cards(n: usize, use_binding: bool) -> Built {
    let mut g: Graph<F64> = Graph::new();
    let d = bound_device(&mut g);
    let v: Vec<_> = (0..n).map(|k| sym(&mut g, &format!("v{k}"))).collect();
    let w: Vec<_> = (0..n).map(|k| sym(&mut g, &format!("w{k}"))).collect();
    let cards: Vec<Vec<_>> = (0..2)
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
            let pairs: Vec<_> = card
                .iter()
                .enumerate()
                .map(|(k, &(e, _))| ((2 + k) as u32, e))
                .collect();
            g.bind(d, &pairs)
        })
        .collect();
    let (roots, _) = common::ring_kcl(&mut g, n, true, |g, k| {
        let b = if k == 3 { zero } else { v[(k + 1) % n].0 };
        let card = k % 2;
        if use_binding {
            g.calls_bound(binds[card], &[0, 1], &[v[k].0, b, w[k].0])
        } else {
            let args: Vec<ExprId> = [v[k].0, b]
                .into_iter()
                .chain(cards[card].iter().map(|&(e, _)| e))
                .chain([w[k].0])
                .collect();
            g.calls(d, &[0, 1], &args)
        }
    });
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

fn built_env(b: &Built) -> HashMap<SymbolId, f64> {
    b.states
        .iter()
        .chain(&b.params)
        .enumerate()
        .map(|(k, &s)| (s, 0.05 + 0.037 * k as f64))
        .collect()
}

#[test]
fn bound_calls_match_full_calls_across_eval_jacobian_compile_substitute_and_module() {
    let (mut full, mut bound) = (ring_cards(9, false), ring_cards(9, true));
    let (ef, eb) = (built_env(&full), built_env(&bound));
    assert_eq!(
        bits(&eval(&full.g, &full.roots, &ef)),
        bits(&eval(&bound.g, &bound.roots, &eb))
    );

    let jac_bits = |b: &mut Built, env: &HashMap<SymbolId, f64>| -> Vec<Vec<(usize, u64)>> {
        let wrt: Vec<SymbolId> = b.states.iter().chain(&b.params).copied().collect();
        let roots = b.roots.clone();
        sparse_jacobian(&mut b.g, &roots, &wrt)
            .iter()
            .map(|r| {
                let es: Vec<ExprId> = r.iter().map(|&(_, e)| e).collect();
                r.iter()
                    .map(|&(j, _)| j)
                    .zip(bits(&eval(&b.g, &es, env)))
                    .collect()
            })
            .collect()
    };
    assert_eq!(jac_bits(&mut full, &ef), jac_bits(&mut bound, &eb));

    let run_forms = |b: &mut Built, env: &HashMap<SymbolId, f64>| -> Vec<Vec<u64>> {
        let syms: Vec<SymbolId> = b.states.iter().chain(&b.params).copied().collect();
        let x: Vec<f64> = syms.iter().map(|s| env[s]).collect();
        let pure: Vec<bool> = (0..syms.len()).map(|k| k >= b.states.len()).collect();
        let roots = b.roots.clone();
        let mut out = Vec::new();
        for split in [false, true] {
            let tape = if split {
                Tape::compile_split(&b.g, &roots, &syms, &pure, &Cache::new())
            } else {
                Tape::compile(&b.g, &roots, &syms, &Cache::new())
            };
            let (mut w, mut o) = (Vec::new(), Vec::new());
            tape.eval_prolog(&x, &mut w);
            tape.eval_main(&x, &mut w, &mut o);
            out.push(bits(&o));
        }
        for transformed in [
            b.g.specialize_calls(&roots),
            b.g.inline_all(&roots),
            b.g.inline_composite(&roots),
        ] {
            out.push(bits(&eval(&b.g, &transformed, env)));
        }
        out
    };
    assert_eq!(run_forms(&mut full, &ef), run_forms(&mut bound, &eb));

    let sub_card = |mut b: Built| -> (Vec<u64>, bool) {
        let mut env = built_env(&b);
        let roots = b.roots.clone();
        let card_param = b.params[b.states.len() + 5];
        let k = b.g.konst_f64(env[&card_param]);
        let map: FxHashMap<SymbolId, ExprId> = [(card_param, k)].into_iter().collect();
        let sub = substitute(&mut b.g, &roots, &map);
        env.remove(&card_param);
        (
            bits(&eval(&b.g, &sub, &env)),
            b.g.free_symbols_in(&sub).contains(&card_param),
        )
    };
    let (sf, sb) = (
        sub_card(ring_cards(5, false)),
        sub_card(ring_cards(5, true)),
    );
    assert_eq!(sf, sb);
    assert!(!sb.1);

    let b5 = ring_cards(5, true);
    let module = b5.g.to_module();
    let (g2, map) = Graph::from_module(&module).unwrap();
    let roots2: Vec<ExprId> = b5.roots.iter().map(|r| map.exprs[r.0 as usize]).collect();
    let env1 = built_env(&b5);
    let env2: HashMap<SymbolId, f64> = env1
        .iter()
        .map(|(s, &v)| (map.symbols[s.0 as usize], v))
        .collect();
    assert_eq!(
        bits(&eval(&b5.g, &b5.roots, &env1)),
        bits(&eval(&g2, &roots2, &env2))
    );

    let mut g: Graph<F64> = Graph::new();
    let f = bound_device(&mut g);
    let (c1, _) = sym(&mut g, "card.c1");
    let (w, _) = sym(&mut g, "card.w");
    let bnd = g.bind(f, &[(CARD as u32 + 2, w), (3, c1)]);
    assert_eq!(g.bindings(bnd), [(3, c1), (CARD as u32 + 2, w)]);
    assert_eq!(g.bind(f, &g.bindings(bnd)), bnd);
    let empty = g.bind(f, &[]);
    assert!(g.bindings(empty).is_empty());
}

#[test]
fn bindings_sharing_one_argument_list_substitute_and_inline_independently() {
    let mut g: Graph<F64> = Graph::new();
    let d = bound_device(&mut g);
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
    let (mut bound, mut full) = (Vec::new(), Vec::new());
    for card in &cards {
        let pairs: Vec<_> = card
            .iter()
            .enumerate()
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
    let env: HashMap<SymbolId, f64> = g
        .free_symbols_in(&full)
        .into_iter()
        .enumerate()
        .map(|(k, s)| (s, 0.05 + 0.037 * k as f64))
        .collect();
    assert_eq!(bits(&eval(&g, &sub, &env)), bits(&eval(&g, &full, &env)));

    let mut s = Scope::new(&mut g, "pair");
    let (pa, pb, pw) = (
        s.param("pa", ParamRole::Free),
        s.param("pb", ParamRole::Free),
        s.param("pw", ParamRole::Free),
    );
    for c in 0..2 {
        for k in 0..CARD {
            s.global(&format!("card{c}.{k}"));
        }
    }
    let body_terms: Vec<ExprId> = cards
        .iter()
        .map(|card| {
            let pairs: Vec<_> = card
                .iter()
                .enumerate()
                .map(|(k, &e)| ((2 + k) as u32, e))
                .collect();
            let b = s.bind(d, &pairs);
            s.calls_bound(b, &[0], &[pa, pb, pw])[0]
        })
        .collect();
    let body = s.reduce(ReduceOp::Sum, body_terms);
    let pair = s.close([(body, OutputRole::Plain)]);
    let call = g.call(pair, 0, &[v0, v1, w]);
    let inlined = g.inline_composite(&[call]);
    let env: HashMap<SymbolId, f64> = g
        .free_symbols_in(&[call])
        .into_iter()
        .enumerate()
        .map(|(k, s)| (s, 0.05 + 0.037 * k as f64))
        .collect();
    assert_eq!(
        bits(&eval(&g, &inlined, &env)),
        bits(&eval(&g, &[call], &env))
    );
}

#[test]
fn globals_propagate_through_hierarchy_eval_jacobian_substitute_and_shadowing() {
    let close = |a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len());
        for (k, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= REORDERED * (1.0 + x.abs()),
                "value {k}: {x} vs {y}"
            );
        }
    };
    let mut g: Graph<F64> = Graph::new();
    let d = {
        let mut s = Scope::new(&mut g, "d");
        let (t1, t2) = (s.global("t1"), s.global("t2"));
        let va = s.param("va", ParamRole::State { id: 0 });
        let vb = s.param("vb", ParamRole::State { id: 1 });
        let dv = s.sub(va, vb);
        let th = s.tanh(dv);
        let i = s.mul(t1, th);
        let x = s.mul(t2, va);
        let e = s.exp(x);
        let i = s.add(i, e);
        let n = s.neg(i);
        s.close([(i, OutputRole::Plain), (n, OutputRole::Plain)])
    };
    let gt = {
        let mut s = Scope::new(&mut g, "gate");
        let a = s.param("a", ParamRole::State { id: 0 });
        let b = s.param("b", ParamRole::State { id: 1 });
        let c = s.param("c", ParamRole::State { id: 2 });
        let ab = s.calls(d, &[0, 1], &[a, b]);
        let bc = s.calls(d, &[0, 1], &[b, c]);
        let ib = s.reduce(ReduceOp::Sum, vec![ab[1], bc[0]]);
        s.close([
            (ab[0], OutputRole::Plain),
            (ib, OutputRole::Plain),
            (bc[1], OutputRole::Plain),
        ])
    };
    let (_, t1) = sym(&mut g, "t1");
    let (_, t2) = sym(&mut g, "t2");
    let card = [t1, t2];
    let n = 4;
    let v: Vec<_> = (0..=2 * n).map(|k| sym(&mut g, &format!("v{k}"))).collect();
    let mut terms: Vec<Vec<ExprId>> = vec![Vec::new(); 2 * n + 1];
    for k in 0..n {
        let i = g.calls(
            gt,
            &[0, 1, 2],
            &[v[2 * k].0, v[2 * k + 1].0, v[2 * k + 2].0],
        );
        for (j, ij) in i.into_iter().enumerate() {
            terms[2 * k + j].push(ij);
        }
    }
    let roots: Vec<ExprId> = terms
        .into_iter()
        .map(|t| g.reduce(ReduceOp::Sum, t))
        .collect();
    let states: Vec<SymbolId> = v.iter().map(|&(_, s)| s).collect();
    assert_eq!(g.globals(gt).len(), 2);
    assert!(g.free_symbols_in(&roots).contains(&t1));
    assert!(!g.mentioned_symbols_in(&roots).contains(&t1));

    let mut env: HashMap<SymbolId, f64> = states
        .iter()
        .enumerate()
        .map(|(k, &s)| (s, 0.1 + 0.07 * k as f64))
        .collect();
    env.insert(t1, 0.8);
    env.insert(t2, 0.3);

    let flat = g.inline_all(&roots);
    let want = eval(&g, &flat, &env);
    close(&eval(&g, &roots, &env), &want);
    let syms: Vec<SymbolId> = states.iter().chain(&card).copied().collect();
    let x: Vec<f64> = syms.iter().map(|s| env[s]).collect();
    let pure: Vec<bool> = (0..syms.len()).map(|k| k >= states.len()).collect();
    let split = Tape::compile_split(&g, &roots, &syms, &pure, &Cache::new());
    let (mut w, mut o) = (Vec::new(), Vec::new());
    split.eval_prolog(&x, &mut w);
    split.eval_main(&x, &mut w, &mut o);
    close(&o, &want);

    let rows = sparse_jacobian(&mut g, &roots, &syms);
    let flat_rows = sparse_jacobian(&mut g, &flat, &syms);
    for (r, fr) in rows.iter().zip(&flat_rows) {
        assert_eq!(
            r.iter().map(|&(j, _)| j).collect::<Vec<_>>(),
            fr.iter().map(|&(j, _)| j).collect::<Vec<_>>()
        );
        let es: Vec<ExprId> = r.iter().map(|&(_, e)| e).collect();
        let fes: Vec<ExprId> = fr.iter().map(|&(_, e)| e).collect();
        close(&eval(&g, &es, &env), &eval(&g, &fes, &env));
    }

    let k = g.konst_f64(env[&t1]);
    let map: FxHashMap<SymbolId, ExprId> = [(t1, k)].into_iter().collect();
    let bound = substitute(&mut g, &roots, &map);
    let mut env2 = env.clone();
    env2.remove(&t1);
    close(&eval(&g, &bound, &env2), &want);
    assert!(sparse_jacobian(&mut g, &bound, &[t1])
        .iter()
        .all(Vec::is_empty));

    let gate2 = {
        let mut s = Scope::new(&mut g, "gate2");
        let a = s.param("a", ParamRole::State { id: 0 });
        let b = s.param("b", ParamRole::State { id: 1 });
        let p_t1 = s.param("t1", ParamRole::Param);
        let i = s.calls(d, &[0], &[a, b]);
        let twice = s.mul(i[0], p_t1);
        s.close([(twice, OutputRole::Plain)])
    };
    assert_eq!(g.globals(gate2).len(), 1, "t1 shadowed by parameter");
    let ((x, xs), (y, ys), (q, qs)) = (sym(&mut g, "gx"), sym(&mut g, "gy"), sym(&mut g, "gq"));
    let root = g.call(gate2, 0, &[x, y, q]);
    let shadow_env: HashMap<SymbolId, f64> = [(xs, 0.4), (ys, 0.1), (qs, 1.7), (t2, 0.3)].into();
    let expected = 1.7 * (1.7 * (0.4f64 - 0.1).tanh() + (0.3f64 * 0.4).exp());
    close(&eval(&g, &[root], &shadow_env), &[expected]);
    let inl = g.inline_all(&[root]);
    close(&eval(&g, &inl, &shadow_env), &[expected]);
}
