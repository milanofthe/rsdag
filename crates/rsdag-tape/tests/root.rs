//! The root of a function's residuals as a function of the graph: a Newton
//! iteration inside the program, its value against closed forms and its
//! derivative against the implicit function theorem.

mod common;
use common::constants::REORDERED;
use common::{outputs, sym};

use rsdag_graph::{ExprId, FuncId, Graph, OutputRole, ParamRole, RootError, Scope, SymbolId, F64};
use rsdag_tape::{Cache, Program, Tape};

/// Unit round-off of f64.
const U: f64 = f64::EPSILON / 2.0;

/// The tolerances of the calls whose bound is derived from them.
const ATOL: f64 = 1e-9;
const RTOL: f64 = 1e-9;

/// `z - a cos z` with the unknown `z` and the parameter `a`.
fn kepler(g: &mut Graph<F64>) -> FuncId {
    let mut s = Scope::new(g, "kepler");
    let z = s.param("kepler.z", ParamRole::Free);
    let a = s.param("kepler.a", ParamRole::Param);
    let c = s.cos(z);
    let ac = s.mul(a, c);
    let r = s.sub(z, ac);
    s.close([(r, OutputRole::Residual { id: 0 })])
}

/// `root(kepler)` called at the parameter `a`, the guess 0 and the
/// tolerances: its unknown and its scaled residual.
fn kepler_root(g: &mut Graph<F64>, iterations: u32, a: ExprId) -> (ExprId, ExprId) {
    let f = kepler(g);
    let root = g.root(f, iterations).expect("kepler has a root");
    let (zero, atol, rtol) = (g.zero(), g.konst_f64(ATOL), g.konst_f64(RTOL));
    let out = g.calls(root, &[0, 1], &[zero, a, atol, rtol]);
    (out[0], out[1])
}

fn eval(g: &Graph<F64>, roots: &[ExprId], syms: &[SymbolId], inputs: &[f64]) -> Vec<f64> {
    outputs(&Tape::compile(g, roots, syms, &Cache::new()), inputs)
}

/// A linear system `A z = b` (`A` diagonally dominant by columns, so the
/// pivoting solve exchanges no rows) from the guess 0 in one step. The
/// residual at the guess is `-b` exactly and its Jacobian is `A`, so the
/// step is the pivoting solve of `A x = b` with its sign flipped, and the
/// result is that solve bit for bit. Its error against the exact solution
/// `x = (1/10, 6/10)` is within the backward error of elimination (Higham,
/// Accuracy and Stability of Numerical Algorithms, 2002, thm. 9.4):
/// `|x^ - x| <= gamma_3n |A^-1| |L| |U| |x^|`. For `A = [[4, 1], [2, 3]]`,
/// `L = [[1, 0], [1/2, 1]]`, `U = [[4, 1], [0, 5/2]]`, `|L| |U| = A`,
/// `|A^-1| = [[3, 1], [2, 4]] / 10` and `|x^|` within an ulp of `x`, the
/// bound is `gamma_6 (0.5, 1.0)`, and the rounding of the reference adds
/// half an ulp of each component.
#[test]
fn a_linear_system_is_solved_in_one_step_by_the_pivoting_solve() {
    let mut g: Graph<F64> = Graph::new();
    let names = ["a00", "a01", "a10", "a11", "b0", "b1"];
    let p: Vec<(ExprId, SymbolId)> = names.iter().map(|n| sym(&mut g, n)).collect();
    let f = {
        let mut s = Scope::new(&mut g, "linear");
        let z0 = s.param("linear.z0", ParamRole::Free);
        let z1 = s.param("linear.z1", ParamRole::Free);
        let a: Vec<ExprId> = (0..6)
            .map(|k| s.param(format!("linear.p{k}").as_str(), ParamRole::Param))
            .collect();
        let mut rows = Vec::new();
        for i in 0..2 {
            let t0 = s.mul(a[2 * i], z0);
            let t1 = s.mul(a[2 * i + 1], z1);
            let az = s.add(t0, t1);
            rows.push(s.sub(az, a[4 + i]));
        }
        s.close([
            (rows[0], OutputRole::Residual { id: 0 }),
            (rows[1], OutputRole::Residual { id: 1 }),
        ])
    };
    let root = g.root(f, 1).expect("a square system");
    let (zero, atol, rtol) = (g.zero(), g.konst_f64(ATOL), g.konst_f64(RTOL));
    let mut args = vec![zero, zero];
    args.extend(p.iter().map(|&(e, _)| e));
    args.extend([atol, rtol]);
    let out = g.calls(root, &[0, 1, 2], &args);
    let syms: Vec<SymbolId> = p.iter().map(|&(_, s)| s).collect();
    let (a, b) = ([4.0, 1.0, 2.0, 3.0], [1.0, 2.0]);
    let got = eval(&g, &out, &syms, &[a[0], a[1], a[2], a[3], b[0], b[1]]);
    let mut pivoting = [0.0; 2];
    rsdag_graph::semantics::solve(&a, &b, 2, &mut pivoting);
    assert_eq!(got[0].to_bits(), pivoting[0].to_bits(), "{got:?}");
    assert_eq!(got[1].to_bits(), pivoting[1].to_bits(), "{got:?}");
    let gamma6 = 6.0 * U / (1.0 - 6.0 * U);
    for (k, (x, bound)) in [(0.1, 0.5 * gamma6), (0.6, 1.0 * gamma6)]
        .iter()
        .enumerate()
    {
        let reference_rounding = U * x;
        assert!(
            (got[k] - x).abs() <= bound + reference_rounding,
            "z{k} = {}",
            got[k]
        );
    }
    assert!(got[2] <= 1.0, "scaled residual {}", got[2]);
}

/// `z^3 - c z^2 + z - c = (z - c)(z^2 + 1)` with `c = 3/4`, whose only real
/// root is `c`. A scaled residual of at most 1 means `|r(z)| <= atol + rtol |z|`
/// for the computed residual, and `r(z) = r'(xi) (z - c)` for a `xi` between
/// `z` and `c`. On `[0.7, 0.8]`, `r'(xi) = 3 xi^2 - 1.5 xi + 1` is
/// increasing and at least `r'(0.7) = 1.42`. The computed residual is a sum
/// of four terms of magnitude below 0.8 in six roundings, within
/// `6 u 2.4 < 2e-15` of the exact one.
#[test]
fn a_polynomial_with_a_rational_root_is_within_its_tolerance() {
    let mut g: Graph<F64> = Graph::new();
    let f = {
        let mut s = Scope::new(&mut g, "cubic");
        let z = s.param("cubic.z", ParamRole::Free);
        let c = s.param("cubic.c", ParamRole::Param);
        let z3 = s.pow_i(z, 3);
        let z2 = s.pow_i(z, 2);
        let cz2 = s.mul(c, z2);
        let t = s.sub(z3, cz2);
        let t = s.add(t, z);
        let r = s.sub(t, c);
        s.close([(r, OutputRole::Residual { id: 0 })])
    };
    let root = g.root(f, 20).expect("one unknown, one residual");
    let (c, cs) = sym(&mut g, "c");
    let (guess, atol, rtol) = (g.konst_f64(2.0), g.konst_f64(ATOL), g.konst_f64(RTOL));
    let out = g.calls(root, &[0, 1], &[guess, c, atol, rtol]);
    let got = eval(&g, &out, &[cs], &[0.75]);
    let (z, scaled) = (got[0], got[1]);
    assert!(scaled <= 1.0, "scaled residual {scaled}");
    assert!((0.7..=0.8).contains(&z), "z = {z}");
    let evaluation = 2e-15;
    let bound = (ATOL + RTOL * z.abs() + evaluation) / 1.42;
    assert!((z - 0.75).abs() <= bound, "z = {z}, bound {bound}");
}

/// `z0^2 - z1 - 7/4` and `z0 z1 - 3/4` with the root `(3/2, 1/2)`. At the
/// root the Jacobian is `J = [[3, -1], [1/2, 3/2]]` with
/// `||J^-1||_inf = 0.7`. With `r(z) = Jbar (z - z*)` for the mean `Jbar` of
/// the Jacobian on the segment, `||z - z*|| <= ||Jbar^-1|| ||r(z)||`. Where
/// `||z - z*|| <= 1e-6`, `||Jbar - J||_inf <= 3e-6`, so
/// `||Jbar^-1|| <= 0.7 / (1 - 0.7 * 3e-6) < 0.7 (1 + 3e-6)`. The computed
/// residuals are within `4 u 4 < 2e-15` of the exact ones.
#[test]
fn a_system_of_two_equations_is_within_its_tolerance() {
    let mut g: Graph<F64> = Graph::new();
    let f = {
        let mut s = Scope::new(&mut g, "pair");
        let z0 = s.param("pair.z0", ParamRole::Free);
        let z1 = s.param("pair.z1", ParamRole::Free);
        let a = s.param("pair.a", ParamRole::Param);
        let b = s.param("pair.b", ParamRole::Param);
        let sq = s.pow_i(z0, 2);
        let t = s.sub(sq, z1);
        let r0 = s.sub(t, a);
        let p = s.mul(z0, z1);
        let r1 = s.sub(p, b);
        s.close([
            (r0, OutputRole::Residual { id: 0 }),
            (r1, OutputRole::Residual { id: 1 }),
        ])
    };
    let root = g.root(f, 20).expect("two unknowns, two residuals");
    let (a, as_) = sym(&mut g, "a");
    let (b, bs) = sym(&mut g, "b");
    let (one, atol, rtol) = (g.one(), g.konst_f64(ATOL), g.konst_f64(RTOL));
    let out = g.calls(root, &[0, 1, 2], &[one, one, a, b, atol, rtol]);
    let got = eval(&g, &out, &[as_, bs], &[1.75, 0.75]);
    assert!(got[2] <= 1.0, "scaled residual {}", got[2]);
    let (z, exact) = ([got[0], got[1]], [1.5, 0.5]);
    let distance = (0..2).map(|k| (z[k] - exact[k]).abs()).fold(0.0, f64::max);
    assert!(distance <= 1e-6, "z = {z:?}");
    let residual = (0..2)
        .map(|k| ATOL + RTOL * z[k].abs() + 2e-15)
        .fold(0.0, f64::max);
    let bound = 0.7 * (1.0 + 3e-6) * residual;
    assert!(distance <= bound, "z = {z:?}, bound {bound}");
}

#[test]
fn no_root_and_too_few_steps_give_a_scaled_residual_above_one() {
    let mut g: Graph<F64> = Graph::new();
    let (p, ps) = sym(&mut g, "p");
    let without = {
        let mut s = Scope::new(&mut g, "without");
        let z = s.param("without.z", ParamRole::Free);
        let a = s.param("without.a", ParamRole::Param);
        let z2 = s.pow_i(z, 2);
        let r = s.add(z2, a);
        s.close([(r, OutputRole::Residual { id: 0 })])
    };
    let slow = {
        let mut s = Scope::new(&mut g, "slow");
        let z = s.param("slow.z", ParamRole::Free);
        let a = s.param("slow.a", ParamRole::Param);
        let z3 = s.pow_i(z, 3);
        let r = s.sub(z3, a);
        s.close([(r, OutputRole::Residual { id: 0 })])
    };
    let (atol, rtol) = (g.konst_f64(ATOL), g.konst_f64(RTOL));
    let (half, hundred) = (g.konst_f64(0.5), g.konst_f64(100.0));
    let no_root = g.root(without, 50).unwrap();
    let few_steps = g.root(slow, 2).unwrap();
    let r1 = g.call(no_root, 1, &[half, p, atol, rtol]);
    let r2 = g.call(few_steps, 1, &[hundred, p, atol, rtol]);
    let got = eval(&g, &[r1, r2], &[ps], &[1.0]);
    assert!(!(got[0] <= 1.0), "z^2 + 1 has no real root: {}", got[0]);
    assert!(
        !(got[1] <= 1.0),
        "two steps from 100 to the root 1: {}",
        got[1]
    );
}

#[test]
fn a_function_without_a_square_system_has_no_root() {
    let mut g: Graph<F64> = Graph::new();
    let f = {
        let mut s = Scope::new(&mut g, "wide");
        let z = s.param("wide.z", ParamRole::Free);
        let w = s.param("wide.w", ParamRole::Free);
        let r = s.sub(z, w);
        s.close([(r, OutputRole::Residual { id: 0 })])
    };
    assert_eq!(
        g.root(f, 10),
        Err(RootError::Unknowns {
            unknowns: 2,
            residuals: 1
        })
    );
}

/// `dz/da = cos z / (1 + a sin z)` and its derivative
/// `d2z/da2 = (N' D - N D') / D^2` with `N = cos z`, `D = 1 + a sin z`,
/// `N' = -sin z z'` and `D' = sin z + a cos z z'`, all at the computed `z`.
fn kepler_closed_form(z: f64, a: f64) -> (f64, f64) {
    let (n, d) = (z.cos(), 1.0 + a * z.sin());
    let dz = n / d;
    let (dn, dd) = (-z.sin() * dz, z.sin() + a * z.cos() * dz);
    (dz, (dn * d - n * dd) / (d * d))
}

/// The derivatives the implicit function theorem gives, forward and
/// reverse, the second one too, against the closed form at the same `z`:
/// two evaluations of one value in different orders ([`REORDERED`]).
#[test]
fn the_derivative_is_the_implicit_function_theorem() {
    let mut g: Graph<F64> = Graph::new();
    let (a, a_s) = sym(&mut g, "a");
    let (z, _) = kepler_root(&mut g, 30, a);
    let forward = rsdag_graph::differentiate(&mut g, z, a_s);
    let reverse = rsdag_graph::gradient(&mut g, z, &[a_s])[0];
    let second = rsdag_graph::differentiate(&mut g, forward, a_s);
    for a_value in [0.1, 0.5, 0.9] {
        let got = eval(&g, &[z, forward, reverse, second], &[a_s], &[a_value]);
        let (dz, d2z) = kepler_closed_form(got[0], a_value);
        for (what, v, want) in [
            ("forward", got[1], dz),
            ("reverse", got[2], dz),
            ("second", got[3], d2z),
        ] {
            assert!(
                (v - want).abs() <= REORDERED * (1.0 + want.abs()),
                "{what} at a = {a_value}: {v} against {want}"
            );
        }
    }
}

/// `y = x sin(z(x^2))`, the root's argument an expression and the root
/// inside a larger one: `dy/dx = sin z + x cos z z'(x^2) 2x`.
#[test]
fn the_derivative_follows_through_expressions_around_the_root() {
    let mut g: Graph<F64> = Graph::new();
    let (x, xs) = sym(&mut g, "x");
    let a = g.mul(x, x);
    let (z, _) = kepler_root(&mut g, 30, a);
    let sz = g.sin(z);
    let y = g.mul(x, sz);
    let forward = rsdag_graph::differentiate(&mut g, y, xs);
    let reverse = rsdag_graph::gradient(&mut g, y, &[xs])[0];
    for x_value in [0.3, 0.8] {
        let got = eval(&g, &[z, forward, reverse], &[xs], &[x_value]);
        let (dz, _) = kepler_closed_form(got[0], x_value * x_value);
        let want = got[0].sin() + x_value * got[0].cos() * dz * 2.0 * x_value;
        for (what, v) in [("forward", got[1]), ("reverse", got[2])] {
            assert!(
                (v - want).abs() <= REORDERED * (1.0 + want.abs()),
                "{what} at x = {x_value}: {v} against {want}"
            );
        }
    }
}

/// The guess and the tolerances do not move the root, and the scaled
/// residual has no derivative.
#[test]
fn the_guess_and_the_tolerances_have_no_derivative() {
    let mut g: Graph<F64> = Graph::new();
    let f = kepler(&mut g);
    let root = g.root(f, 30).unwrap();
    let names = ["guess", "a", "atol", "rtol"];
    let p: Vec<(ExprId, SymbolId)> = names.iter().map(|n| sym(&mut g, n)).collect();
    let args: Vec<ExprId> = p.iter().map(|&(e, _)| e).collect();
    let out = g.calls(root, &[0, 1], &args);
    let zero = g.zero();
    for k in [0, 2, 3] {
        assert_eq!(rsdag_graph::differentiate(&mut g, out[0], p[k].1), zero);
    }
    assert_eq!(rsdag_graph::differentiate(&mut g, out[1], p[1].1), zero);
}

/// Many instances of a function whose body calls the root: one body of
/// the root serves them all, in this program and in the next one compiled
/// with the same cache, and every instance arrives.
#[test]
fn a_root_inside_a_function_called_many_times_is_compiled_once() {
    let mut g: Graph<F64> = Graph::new();
    let h = {
        let (a, a_s) = sym(&mut g, "h.a");
        let (z, _) = kepler_root(&mut g, 30, a);
        let mut s = Scope::new(&mut g, "h");
        s.param(a_s, ParamRole::Param);
        s.close([(z, OutputRole::Plain)])
    };
    let n = 16;
    let p: Vec<(ExprId, SymbolId)> = (0..n).map(|i| sym(&mut g, &format!("a{i}"))).collect();
    let calls: Vec<ExprId> = p.iter().map(|&(e, _)| g.call(h, 0, &[e])).collect();
    let syms: Vec<SymbolId> = p.iter().map(|&(_, s)| s).collect();
    let cache = Cache::new();
    let first = Tape::compile(&g, &calls, &syms, &cache);
    let second = Tape::compile(&g, &calls[..n / 2], &syms, &cache);
    let bodies = |t: &Tape| -> Vec<usize> { t.bundles().iter().map(|b| b.address()).collect() };
    assert_eq!(bodies(&first).len(), 1, "{}", first.dump());
    assert_eq!(bodies(&first), bodies(&second));
    let values: Vec<f64> = (0..n).map(|i| 0.05 * i as f64).collect();
    let got = outputs(&first, &values);
    for (i, &z) in got.iter().enumerate() {
        let r = z - values[i] * z.cos();
        assert!(
            r.abs() <= ATOL + RTOL * z.abs() + 4.0 * U,
            "instance {i}: r = {r}"
        );
    }
}

/// A module keeps a root as the root of its function: loaded into a fresh
/// graph, it is the same module, and its program computes the same values
/// and derivatives bit for bit.
#[test]
fn a_root_survives_a_module() {
    let mut g: Graph<F64> = Graph::new();
    let (a, a_s) = sym(&mut g, "a");
    let (z, _) = kepler_root(&mut g, 30, a);
    let dz = rsdag_graph::differentiate(&mut g, z, a_s);
    let module = g.to_module();
    let (loaded, map) = Graph::from_module(&module).unwrap();
    assert_eq!(loaded.to_module(), module);
    let roots: Vec<ExprId> = [z, dz].iter().map(|e| map.exprs[e.0 as usize]).collect();
    let a2 = map.symbols[a_s.0 as usize];
    let before = eval(&g, &[z, dz], &[a_s], &[0.4]);
    let after = eval(&loaded, &roots, &[a2], &[0.4]);
    assert_eq!(common::bits(&before), common::bits(&after));
}

/// A program whose parameters run in a prolog calls the root in its main
/// phase with the same value as the program without a prolog.
#[test]
fn a_root_reads_parameters_of_a_prolog() {
    let mut g: Graph<F64> = Graph::new();
    let (a, a_s) = sym(&mut g, "a");
    let (x, x_s) = sym(&mut g, "x");
    let (z, scaled) = kepler_root(&mut g, 30, a);
    let y = g.mul(x, z);
    let roots = [y, scaled];
    let syms = [a_s, x_s];
    let plain = Tape::compile(&g, &roots, &syms, &Cache::new());
    let split = Tape::compile_split(&g, &roots, &syms, &[true, false], &Cache::new());
    let inputs = [0.3, 2.0];
    let (mut w, mut got) = (vec![0.0; split.work_len()], vec![0.0; split.out_len()]);
    split.eval_prolog_into(&inputs, &mut w);
    split.eval_main_into(&inputs, &mut w, &mut got);
    assert_eq!(common::bits(&got), common::bits(&outputs(&plain, &inputs)));
}
