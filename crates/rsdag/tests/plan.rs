//! The sites of a composite function run by its plan: its calls and sums
//! once over all the sites, and the instructions between them as bodies
//! called over the sites. The program does not grow with the sites, a leaf
//! keeps the state its pure arguments decide, and every value is the one
//! the graph evaluates to.

mod common;
use common::{cells, identical, outputs};

use std::collections::HashMap;

use rsdag::tape::{Op, NO_STATE};
use rsdag::{sparse_jacobian, ExprId, SymbolId, Tape};

const ENTRIES: usize = 5;

fn inputs(n: usize) -> Vec<f64> {
    (0..n).map(|k| 0.2 + 0.03 * (k % 11) as f64).collect()
}

#[test]
fn the_program_of_many_sites_is_the_program_of_a_few() {
    let (few, many) = (cells(6, ENTRIES), cells(60, ENTRIES));
    let tape = |c: &common::Circuit| Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure);
    let (t_few, t_many) = (tape(&few), tape(&many));
    assert_eq!(
        t_many.n_ops(),
        t_few.n_ops(),
        "an instruction per stage, not per site"
    );
    for c in [&few, &many] {
        let at = inputs(c.syms.len());
        let env: HashMap<SymbolId, f64> = c.syms.iter().copied().zip(at.iter().copied()).collect();
        let expected = rsdag::eval(&c.g, &c.roots, &env);
        assert!(identical(&outputs(&tape(c), &at), &expected));
        let whole = Tape::compile(&c.g, &c.roots, &c.syms);
        assert!(identical(&outputs(&whole, &at), &expected));
    }
}

#[test]
fn a_leaf_under_a_plan_keeps_the_state_of_its_pure_arguments() {
    let c = cells(12, ENTRIES);
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure);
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
    let values = |rows: &rsdag::SparseRows| -> Vec<f64> {
        let exprs: Vec<ExprId> = rows.iter().flatten().map(|&(_, e)| e).collect();
        outputs(&Tape::compile(&c.g, &exprs, &c.syms), &at)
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
