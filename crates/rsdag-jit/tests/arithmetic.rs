use rsdag_graph::{differentiate, gradient, BinOp, ExprId, Graph, ReduceOp, UnaryOp, F64};
use rsdag_jit::NativeTape;
use rsdag_tape::{Cache, Program, Tape};

fn check(g: &mut Graph<F64>, roots: &[ExprId], cases: &[([f64; 2], &[f64])], tolerance: f64) {
    let symbols = [g.symbol_id("x"), g.symbol_id("y")];
    let tape = Tape::compile(g, roots, &symbols, &Cache::new());
    let native = NativeTape::compile(&tape).unwrap();
    for &(input, expected) in cases {
        let (mut w, mut out, mut jit) = (Vec::new(), Vec::new(), Vec::new());
        tape.eval(&input, &mut w, &mut out);
        native.eval(&input, &mut w, &mut jit);
        assert_eq!(jit.len(), roots.len());
        for (&a, &b) in out.iter().zip(&jit) {
            assert_eq!(a.to_bits(), b.to_bits(), "{input:?}: {a} vs {b}");
        }
        assert_eq!(out.len(), roots.len());
        for (&a, &b) in out.iter().zip(expected) {
            assert!(
                a.to_bits() == b.to_bits()
                    || (tolerance > 0.0 && b != 0.0 && (a / b - 1.).abs() <= tolerance),
                "{input:?}: {out:?} vs {expected:?}"
            );
        }
    }
}

#[test]
fn python_divmod_with_and_without_a_shared_reciprocal() {
    let mut g = Graph::<F64>::new();
    let x = g.sym("x");
    let y = g.sym("y");
    let roots = [g.floordiv(x, y), g.floormod(x, y), g.recip(y)];
    for roots in [&roots[..2], &roots[..]] {
        check(
            &mut g,
            roots,
            &[
                ([49., 49.], &[1., 0.]),
                ([1., 0.1], &[9., 0.09999999999999995]),
                ([-1., 0.1], &[-10., 5.551115123125783e-17]),
                ([1., -0.1], &[-10., -5.551115123125783e-17]),
                ([-1., -0.1], &[9., -0.09999999999999995]),
                ([4., -2.], &[-2., -0.]),
                ([0., -2.], &[-0., -0.]),
            ],
            0.0,
        );
    }
    let four = g.konst_int(4);
    let minus_two = g.konst_int(-2);
    let constant = g.floormod(four, minus_two);
    check(&mut g, &[constant], &[([0., 0.], &[-0.])], 0.);
}

fn partials(g: &mut Graph<F64>, f: ExprId, s: &str) -> [ExprId; 2] {
    let id = g.symbol_id(s);
    [differentiate(g, f, id), gradient(g, f, &[id])[0]]
}

#[test]
fn power_uses_the_logarithm_of_the_base_below_the_ln_floor() {
    let mut g = Graph::<F64>::new();
    let x = g.sym("x");
    let y = g.sym("y");
    let f = g.binary(BinOp::Powf, x, y);
    let roots = partials(&mut g, f, "y");
    // Both logarithms and the base conversion contribute rounding error.
    check(
        &mut g,
        &roots,
        &[([1e-100, 0.], &[1e-100_f64.ln(); 2]), ([0., 2.], &[0., 0.])],
        4. * f64::EPSILON,
    );
}

#[test]
fn atan2_partials_scale_inversely_with_radius() {
    let mut g = Graph::<F64>::new();
    let x = g.sym("x");
    let y = g.sym("y");
    let f = g.binary(BinOp::Atan2, x, y);
    let roots = [partials(&mut g, f, "x"), partials(&mut g, f, "y")].concat();
    for v in [1e-200, 1e200] {
        let d = 0.5 / v;
        // The radius error enters twice, followed by two divisions
        // and the rounding of the reference and relative error.
        check(
            &mut g,
            &roots,
            &[([v, v], &[d, d, -d, -d])],
            8. * f64::EPSILON,
        );
    }
}

#[test]
fn extrema_skip_nan_and_keep_the_first_tie() {
    let mut g = Graph::<F64>::new();
    let x = g.sym("x");
    let y = g.sym("y");
    let log = g.unary(UnaryOp::Log2, x);
    for op in [ReduceOp::Min, ReduceOp::Max] {
        let f = g.reduce(op, vec![log, y]);
        let mut roots = vec![f];
        roots.extend(partials(&mut g, f, "y"));
        check(
            &mut g,
            &roots,
            &[([-1., 2.], &[2., 1., 1.]), ([4., 2.], &[2., 0., 0.])],
            0.,
        );
    }
}
