//! The sites of a composite function run by its plan: its calls and sums
//! once over all the sites, and the instructions between them as bodies
//! called over the sites. The program does not grow with the sites, a leaf
//! keeps the state its pure arguments decide, and every value is the one
//! the graph evaluates to.

mod common;
use common::{cells, identical, outputs};

use std::collections::HashMap;

use rsdag_graph::{sparse_jacobian, ExprId, Graph, OutputRole, ParamRole, Scope, SymbolId, F64};
use rsdag_tape::tape::{Op, NO_STATE};
use rsdag_tape::Tape;

const ENTRIES: usize = 5;

fn inputs(n: usize) -> Vec<f64> {
    (0..n).map(|k| 0.2 + 0.03 * (k % 11) as f64).collect()
}

#[test]
fn the_program_of_many_sites_is_the_program_of_a_few() {
    let (few, many) = (cells(6, ENTRIES), cells(60, ENTRIES));
    let tape = |c: &common::Circuit| {
        Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new())
    };
    let (t_few, t_many) = (tape(&few), tape(&many));
    assert_eq!(
        t_many.n_ops(),
        t_few.n_ops(),
        "an instruction per stage, not per site"
    );
    for c in [&few, &many] {
        let at = inputs(c.syms.len());
        let env: HashMap<SymbolId, f64> = c.syms.iter().copied().zip(at.iter().copied()).collect();
        let expected = rsdag_tape::eval(&c.g, &c.roots, &env);
        assert!(identical(&outputs(&tape(c), &at), &expected));
        let whole = Tape::compile(&c.g, &c.roots, &c.syms, &rsdag_tape::Cache::new());
        assert!(identical(&outputs(&whole, &at), &expected));
    }
}

#[test]
fn a_leaf_under_a_plan_keeps_the_state_of_its_pure_arguments() {
    let c = cells(12, ENTRIES);
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let stateful = (tape.ops().iter())
        .filter(|op| matches!(op, Op::Call { state, .. } if *state != NO_STATE))
        .count();
    assert!(
        stateful >= 1,
        "the parameter a cell computes for its device is pure where the device reads it"
    );
    let prologs = tape.ops()[..tape.prolog_len()]
        .iter()
        .filter(|op| matches!(op, Op::CallProlog { .. }))
        .count();
    assert_eq!(prologs, stateful, "a prolog per stateful call");
}

#[test]
fn the_jacobian_over_composite_sites_is_the_one_of_their_expansion() {
    let mut c = cells(12, ENTRIES);
    let wrt: Vec<SymbolId> = (c.syms.iter().zip(&c.pure))
        .filter(|(_, &is_param)| !is_param)
        .map(|(&s, _)| s)
        .collect();
    let expanded = c.g.expand(&c.roots);
    let of_entries = sparse_jacobian(&mut c.g, &c.roots, &wrt);
    let of_expansion = sparse_jacobian(&mut c.g, &expanded, &wrt);
    let at = inputs(c.syms.len());
    let values = |rows: &rsdag_graph::SparseRows| -> Vec<f64> {
        let exprs: Vec<ExprId> = rows.iter().flatten().map(|&(_, e)| e).collect();
        outputs(
            &Tape::compile(&c.g, &exprs, &c.syms, &rsdag_tape::Cache::new()),
            &at,
        )
    };
    let (a, b) = (values(&of_entries), values(&of_expansion));
    assert_eq!(a.len(), b.len());
    let scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let terms = 3 * 12;
    let bound = terms as f64 * f64::EPSILON * scale;
    assert!(
        a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= bound),
        "the same partials summed in another order: a rounding per term"
    );
}

#[test]
fn an_argument_no_phase_of_a_leaf_reads_does_not_stand_for_another() {
    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "leaf");
    let v = s.param("leaf.v", ParamRole::State { id: 0 });
    let p = s.param("leaf.p", ParamRole::Param);
    let u = s.param("leaf.u", ParamRole::State { id: 1 });
    let ep = s.exp(p);
    let sv = s.sin(v);
    let reads_no_u = s.mul(sv, ep);
    let reads_u = s.mul(u, v);
    let leaf = s.close([
        (reads_no_u, OutputRole::Plain),
        (reads_u, OutputRole::Plain),
    ]);
    let mut s = Scope::new(&mut g, "around");
    let a = s.param("around.a", ParamRole::State { id: 0 });
    let w = s.param("around.w", ParamRole::Param);
    let c = s.param("around.c", ParamRole::State { id: 1 });
    let one = s.one();
    let w1 = s.add(w, one);
    let called = s.call(leaf, 0, &[a, w1, c]);
    let out = s.add(called, a);
    let around = s.close([(out, OutputRole::Plain)]);
    let (mut syms, mut pure, mut roots) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..4 {
        let mut input = |g: &mut Graph<F64>, name: String, is_param: bool| {
            let (e, s) = common::sym(g, &name);
            syms.push(s);
            pure.push(is_param);
            e
        };
        let a = input(&mut g, format!("a{i}"), false);
        let w = input(&mut g, format!("w{i}"), true);
        let c = input(&mut g, format!("c{i}"), false);
        roots.push(g.call(around, 0, &[a, w, c]));
    }
    let at = inputs(syms.len());
    let env: HashMap<SymbolId, f64> = syms.iter().copied().zip(at.iter().copied()).collect();
    let expected = rsdag_tape::eval(&g, &roots, &env);
    let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
    assert!(identical(&outputs(&tape, &at), &expected));
}
