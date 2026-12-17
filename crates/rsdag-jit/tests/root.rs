//! The root of a function's residuals under the native backend: the
//! program of the residuals inside the root runs natively, is compiled
//! once, and the native values agree with the interpreter's within the
//! tolerance, for one instance and for a batch.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::constants::{
    KEPLER_MIN_SLOPE, ROOT_ATOL as ATOL, ROOT_RESIDUAL_ROUNDING, ROOT_RTOL as RTOL,
};
use common::{kepler, sym};

use rsdag_graph::{ExprId, FuncId, Graph, OutputRole, ParamRole, Scope, SymbolId, F64};
use rsdag_jit::NativeTape;
use rsdag_tape::{Cache, Program, Tape};

fn kepler_root(g: &mut Graph<F64>) -> FuncId {
    let f = kepler(g);
    let root = g.root(f, 30).expect("kepler has a root");
    let (a, a_s) = sym(g, "h.a");
    let (zero, atol, rtol) = (g.zero(), g.konst_f64(ATOL), g.konst_f64(RTOL));
    let out = g.calls(root, &[0, 1], &[zero, a, atol, rtol]);
    let mut s = Scope::new(g, "h");
    s.param(a_s, ParamRole::Param);
    s.close([(out[0], OutputRole::Plain), (out[1], OutputRole::Plain)])
}

fn agree_within_the_tolerance(native: &[f64], interpreted: &[f64]) {
    for (k, (n, i)) in native.chunks(2).zip(interpreted.chunks(2)).enumerate() {
        assert!(n[1] <= 1.0 && i[1] <= 1.0, "instance {k}: {n:?} {i:?}");
        let residual = ATOL + RTOL * n[0].abs().max(i[0].abs()) + ROOT_RESIDUAL_ROUNDING;
        let each = residual / KEPLER_MIN_SLOPE;
        assert!(
            (n[0] - i[0]).abs() <= 2.0 * each,
            "instance {k}: {n:?} {i:?}"
        );
    }
}

fn instances(n: usize) -> (Graph<F64>, Vec<ExprId>, Vec<SymbolId>) {
    let mut g: Graph<F64> = Graph::new();
    let h = kepler_root(&mut g);
    let p: Vec<(ExprId, SymbolId)> = (0..n).map(|i| sym(&mut g, &format!("a{i}"))).collect();
    let roots: Vec<ExprId> = (p.iter())
        .flat_map(|&(a, _)| g.calls(h, &[0, 1], &[a]))
        .collect();
    (g, roots, p.iter().map(|&(_, s)| s).collect())
}

#[test]
fn native_and_interpreted_roots_agree_for_one_instance_and_a_batch() {
    for n in [1usize, 64] {
        let (g, roots, syms) = instances(n);
        let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
        let native = NativeTape::compile(&tape).expect("compile");
        let a: Vec<f64> = (0..n).map(|i| 0.5 * i as f64 / n as f64).collect();
        let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&a, &mut w1, &mut o1);
        native.eval(&a, &mut w2, &mut o2);
        agree_within_the_tolerance(&o2, &o1);
    }
}

#[test]
fn the_program_inside_a_root_is_compiled_natively_once() {
    let (g, roots, syms) = instances(8);
    let cache = Cache::new();
    let first = Tape::compile(&g, &roots, &syms, &cache);
    let second = Tape::compile(&g, &roots[..8], &syms, &cache);
    let ctx = rsprobe::Context::new();
    {
        let _on = ctx.enter();
        {
            let _s = rsprobe::scope!("first");
            NativeTape::compile(&first).expect("compile");
        }
        let _s = rsprobe::scope!("second");
        NativeTape::compile(&second).expect("compile");
    }
    let r = ctx.record();
    if r.find(&["first"]).is_none() {
        return;
    }
    assert!(r.find(&["first", "native", "bundles", "body"]).is_some());
    assert!(r.find(&["second", "native", "bundles"]).is_some());
    assert!(r.find(&["second", "native", "bundles", "body"]).is_none());
}
