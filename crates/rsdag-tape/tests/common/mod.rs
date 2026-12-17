#![allow(dead_code)]

pub mod allocs;
pub mod constants;
pub mod reference;

use std::collections::HashMap;
use std::sync::Arc;

use rsdag_graph::{ExprId, FuncId, Graph, OutputRole, ParamRole, Scope, SymbolId, F64};
use rsdag_tape::Program;
use rsdag_tape::Tape;
use rspool::Lent;

pub fn outputs(tape: &Tape, inputs: &[f64]) -> Vec<f64> {
    let (mut work, mut out) = (Vec::new(), Vec::new());
    tape.eval(inputs, &mut work, &mut out);
    out
}

pub fn sym(g: &mut Graph<F64>, name: &str) -> (ExprId, SymbolId) {
    let s = g.symbol_id(name);
    (g.symbol_expr(s), s)
}

pub fn symbol_of(g: &Graph<F64>, e: ExprId) -> SymbolId {
    g.as_symbol(e).expect("a symbol")
}

pub fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

pub fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| same_bits(x, y))
}

pub fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub fn identical(a: &[f64], b: &[f64]) -> bool {
    bits(a) == bits(b)
}

/// `f(v, p)`, `v` a state and `p` a parameter, whose parameter passes
/// through `links` rounds of `ln(c * exp(k))` that a split caller runs in
/// its prolog.
pub fn exp_ln_device(g: &mut Graph<F64>, links: usize) -> FuncId {
    let (v, vs) = sym(g, "dev.v");
    let (p, ps) = sym(g, "dev.p");
    let mut k = p;
    for i in 0..links {
        let c = g.konst_f64(1.0 + 0.01 * i as f64);
        let e = g.exp(k);
        let t = g.mul(c, e);
        k = g.ln(t);
    }
    let tv = g.tanh(v);
    let o0 = g.mul(tv, k);
    let v2 = g.mul(v, v);
    let o1 = g.add(v2, k);
    let mut s = Scope::new(g, "dev");
    s.param(vs, ParamRole::State { id: 0 });
    s.param(ps, ParamRole::Param);
    s.close([(o0, OutputRole::Plain), (o1, OutputRole::Plain)])
}

pub struct Circuit {
    pub g: Graph<F64>,
    pub roots: Vec<ExprId>,
    pub syms: Vec<SymbolId>,
    /// Per input whether it is a parameter.
    pub pure: Vec<bool>,
}

/// `n` instances of the two-output function that `device` builds, instance
/// `i` called on the state `x{i}` and on one parameter per name in `params`
/// suffixed by `i`, both outputs summed.
pub fn circuit(
    n: usize,
    device: impl FnOnce(&mut Graph<F64>) -> FuncId,
    params: &[&str],
) -> Circuit {
    let mut g: Graph<F64> = Graph::new();
    let f = device(&mut g);
    let (mut syms, mut roots, mut pure) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (x, xs) = sym(&mut g, &format!("x{i}"));
        let mut args = vec![x];
        syms.push(xs);
        pure.push(false);
        for name in params {
            let (p, ps) = sym(&mut g, &format!("{name}{i}"));
            args.push(p);
            syms.push(ps);
            pure.push(true);
        }
        let a = g.call(f, 0, &args);
        let b = g.call(f, 1, &args);
        roots.push(g.add(a, b));
    }
    Circuit {
        g,
        roots,
        syms,
        pure,
    }
}

pub fn pool(threads: usize) -> Lent {
    Lent {
        pool: Arc::new(rspool::Workers::new(threads).expect("the workers start")),
        dispatch: rspool::Dispatch::free(threads),
    }
}

pub fn sine_series(g: &mut Graph<F64>, n: usize) -> (ExprId, Vec<SymbolId>) {
    let (p, x) = (g.sym("p"), g.sym("x"));
    let mut acc = g.zero();
    let mut xp = g.one();
    for k in 0..n {
        let kk = g.konst_f64(k as f64);
        let pk = g.mul(p, kk);
        let s = g.sin(pk);
        let t = g.mul(s, xp);
        acc = g.add(acc, t);
        xp = g.mul(xp, x);
    }
    (acc, vec![symbol_of(g, p), symbol_of(g, x)])
}

pub fn assert_matches_eval(
    g: &Graph<F64>,
    roots: &[ExprId],
    syms: &[SymbolId],
    tape: &Tape,
    inputs: &[f64],
) {
    let env: HashMap<SymbolId, f64> = syms.iter().copied().zip(inputs.iter().copied()).collect();
    let want = rsdag_tape::eval(g, roots, &env);
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(inputs, &mut w, &mut o);
    for (k, (a, b)) in want.iter().zip(&o).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "output {k}: {a} vs {b}");
    }
}

/// `n` sites of a composite cell in a scatter of `entries` entries, and one
/// call of a cell beside it. The cell computes a parameter of its device
/// from its own (`w * k + 1`), calls the device twice, on the difference of
/// its states and on one of them, and combines the results.
pub fn cells(n: usize, entries: usize) -> Circuit {
    use rsdag_graph::Placement;
    let mut g: Graph<F64> = Graph::new();
    let dev = exp_ln_device(&mut g, 2);
    let mut s = Scope::new(&mut g, "cell");
    let a = s.param("cell.a", ParamRole::State { id: 0 });
    let b = s.param("cell.b", ParamRole::State { id: 1 });
    let w = s.param("cell.w", ParamRole::Param);
    let k = s.param("cell.k", ParamRole::Param);
    let wk = s.mul(w, k);
    let one = s.one();
    let p = s.add(wk, one);
    let d = s.sub(a, b);
    let through = s.call(dev, 0, &[d, p]);
    let at_b = s.call(dev, 1, &[b, w]);
    let two = s.konst_f64(2.0);
    let a2 = s.mul(two, a);
    let r0 = s.add(through, a2);
    let r1 = s.mul(at_b, through);
    let cell = s.close([
        (r0, OutputRole::Plain),
        (r1, OutputRole::Plain),
        (p, OutputRole::Plain),
    ]);
    let (mut syms, mut pure) = (Vec::new(), Vec::new());
    let mut input = |g: &mut Graph<F64>, name: String, is_param: bool| {
        let (e, s) = sym(g, &name);
        if !syms.contains(&s) {
            syms.push(s);
            pure.push(is_param);
        }
        e
    };
    let (mut args, mut at) = (Vec::new(), Vec::new());
    for i in 0..n {
        let a = input(&mut g, format!("x{}", i % (entries + 1)), false);
        let b = input(&mut g, format!("x{}", (2 * i + 1) % (entries + 1)), false);
        let w = input(&mut g, format!("w{}", i % 3), true);
        let k = input(&mut g, format!("k{i}"), true);
        args.extend([a, b, w, k]);
        at.extend([i % entries, (3 * i + 1) % entries, (i + 2) % entries].map(|t| t as u32));
    }
    let bound = g.bind(cell, &[]);
    let placement = Placement {
        bound,
        outs: &[0, 1, 2],
        args: &args,
        at: &at,
    };
    let mut roots = g.scatter(entries, &[placement]);
    roots.push(g.call(cell, 1, &args[..4]));
    Circuit {
        g,
        roots,
        syms,
        pure,
    }
}

/// `z - a cos z` with the unknown `z` and the parameter `a`, whose root
/// the root tests take.
pub fn kepler(g: &mut Graph<F64>) -> FuncId {
    let mut s = Scope::new(g, "kepler");
    let z = s.param("kepler.z", ParamRole::Free);
    let a = s.param("kepler.a", ParamRole::Param);
    let c = s.cos(z);
    let ac = s.mul(a, c);
    let r = s.sub(z, ac);
    s.close([(r, OutputRole::Residual { id: 0 })])
}
