//! The domain guards clamp wild iterates, they do not invent numbers: a
//! NaN argument stays NaN through `exp`, `ln` and `sqrt` and through their
//! derivatives, while the clamped values themselves are unchanged.

mod common;
use common::sym;

use rsdag_graph::node::UnaryOp;
use rsdag_graph::semantics::{unary_f64, LN_FLOOR};
use rsdag_graph::BigRational;
use rsdag_graph::{differentiate, Graph, Node, F64};
use rsdag_tape::Program;
use rsdag_tape::Tape;

#[test]
fn nan_passes_every_guard() {
    for op in [UnaryOp::Exp, UnaryOp::Ln, UnaryOp::Sqrt] {
        assert!(unary_f64(op, f64::NAN).is_nan(), "{op:?}");
    }
    assert_eq!(unary_f64(UnaryOp::Ln, 0.0), LN_FLOOR.ln());
    assert_eq!(unary_f64(UnaryOp::Ln, -3.0), LN_FLOOR.ln());
    assert_eq!(unary_f64(UnaryOp::Sqrt, -1.0), 0.0);
    assert_eq!(unary_f64(UnaryOp::Sqrt, -0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(unary_f64(UnaryOp::Sqrt, 4.0), 2.0);
}

#[test]
fn nan_passes_the_derivatives_and_a_missing_input_shows() {
    let mut g: Graph<F64> = Graph::new();
    let (x, xs) = sym(&mut g, "x");
    let (_, ys) = sym(&mut g, "y");
    let mut roots = Vec::new();
    for op in [UnaryOp::Exp, UnaryOp::Ln, UnaryOp::Sqrt] {
        let v = g.unary(op, x);
        let d = differentiate(&mut g, v, xs);
        roots.push(v);
        roots.push(d);
    }
    let tape = Tape::compile(&g, &roots, &[xs], &rsdag_tape::Cache::new());
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&[f64::NAN], &mut w, &mut o);
    assert!(o.iter().all(|v| v.is_nan()), "{o:?}");
    tape.eval(&[-2.0], &mut w, &mut o);
    assert_eq!(o[3], 0.0, "ln' below the floor");
    assert_eq!(o[5], 0.0, "sqrt' below zero");
    let tape = Tape::compile(&g, &roots, &[ys, xs], &rsdag_tape::Cache::new());
    tape.eval(&[1.0], &mut w, &mut o);
    assert!(
        o.iter().all(|v| v.is_nan()),
        "ln or sqrt turned an input that the caller did not pass into a finite value: {o:?}"
    );
}

#[test]
fn integer_powers_stay_in_range() {
    let mut g: Graph<F64> = Graph::new();
    let (x, xs) = sym(&mut g, "x");
    let big = g.pow_i(x, 1 << 40);
    assert!(
        matches!(g.node(big), Node::Binary(rsdag_graph::BinOp::Powf, ..)),
        "an exponent past i32 is not a real power"
    );
    let p = g.pow_i(x, 1 << 20);
    let pp = g.pow_i(p, 1 << 20);
    assert!(
        matches!(*g.node(pp), Node::Pow(b, n) if b == p && n == 1 << 20),
        "a nested power whose product overflows did not stay nested"
    );
    let tape = Tape::compile(&g, &[big, pp], &[xs], &rsdag_tape::Cache::new());
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&[1.0], &mut w, &mut o);
    assert_eq!(o, vec![1.0, 1.0]);
    tape.eval(&[0.5], &mut w, &mut o);
    assert_eq!(o, vec![0.0, 0.0]);

    let mut q: Graph<BigRational> = Graph::new();
    let three = q.konst_int(3);
    let e = q.pow_i(three, 1_000_000);
    assert!(
        matches!(q.node(e), Node::Pow(..)),
        "an exact constant to a huge power did not stay a node"
    );
    let one = q.konst_int(-1);
    let e = q.pow_i(one, 1_000_001);
    assert!(q.const_f64(e).is_some());
}
