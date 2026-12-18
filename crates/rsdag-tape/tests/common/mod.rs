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

/// Compare two values across backends: bit-exact when hardware FMA is
/// inactive (for example under `RSDAG_SSE2=1`), otherwise exact on NaN and
/// infinities and within `tol * (1 + max(|a|, |b|))` on finite values.
pub fn close_value(a: f64, b: f64, tol: f64) -> bool {
    if !rsdag_graph::semantics::fused() {
        return same_bits(a, b);
    }
    same_bits(a, b)
        || (a.is_finite() && b.is_finite() && (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())))
}

/// Element-wise [`close_value`] over equal-length slices.
pub fn close(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| close_value(x, y, tol))
}

pub fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub fn identical(a: &[f64], b: &[f64]) -> bool {
    bits(a) == bits(b)
}

/// `links` rounds of `ln((1 + 0.01 * i) * exp(k))`.
pub fn exp_ln_chain(g: &mut Graph<F64>, mut k: ExprId, links: usize) -> ExprId {
    for i in 0..links {
        let c = g.konst_f64(1.0 + 0.01 * i as f64);
        let e = g.exp(k);
        let t = g.mul(c, e);
        k = g.ln(t);
    }
    k
}

/// `f(v, p)`, `v` a state and `p` a parameter, whose parameter passes
/// through `links` rounds of `ln(c * exp(k))` that a split caller runs in
/// its prolog.
pub fn exp_ln_device(g: &mut Graph<F64>, links: usize) -> FuncId {
    let (v, vs) = sym(g, "dev.v");
    let (p, ps) = sym(g, "dev.p");
    let k = exp_ln_chain(g, p, links);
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

/// Assemble an `n`-node ring of two-output branches `[i, q]`, adding `i` at
/// node `k` and `-i` at node `(k + 1) % n`. When `include_q` is true, `q` is
/// summed into node `k`; otherwise `q` is returned as a separate reduced list.
pub fn ring_kcl(
    g: &mut Graph<F64>,
    n: usize,
    include_q: bool,
    mut branch: impl FnMut(&mut Graph<F64>, usize) -> Vec<ExprId>,
) -> (Vec<ExprId>, Vec<ExprId>) {
    let mut terms: Vec<Vec<ExprId>> = vec![Vec::new(); n];
    let mut stores: Vec<Vec<ExprId>> = if include_q {
        Vec::new()
    } else {
        vec![Vec::new(); n]
    };
    for k in 0..n {
        let out = branch(g, k);
        terms[k].push(out[0]);
        if include_q {
            terms[k].push(out[1]);
        } else {
            stores[k].push(out[1]);
        }
        let back = g.neg(out[0]);
        terms[(k + 1) % n].push(back);
    }
    let sum = |g: &mut Graph<F64>, rows: Vec<Vec<ExprId>>| -> Vec<ExprId> {
        rows.into_iter()
            .map(|t| g.reduce(rsdag_graph::ReduceOp::Sum, t))
            .collect()
    };
    let currents = sum(g, terms);
    let charges = sum(g, stores);
    (currents, charges)
}

/// Create a two-port device scope with two states (`a`, `b`) and two
/// parameters (`p0`, `p1`).
pub fn two_port_scope<'a>(
    g: &'a mut Graph<F64>,
    name: &str,
) -> (Scope<'a, F64>, ExprId, ExprId, ExprId, ExprId) {
    let mut s = Scope::new(g, name);
    let a = s.param("a", ParamRole::State { id: 0 });
    let b = s.param("b", ParamRole::State { id: 1 });
    let p0 = s.param("p0", ParamRole::Param);
    let p1 = s.param("p1", ParamRole::Param);
    (s, a, b, p0, p1)
}

/// Build an `n`-node ring circuit over `devices`, each node having one state
/// `v{k}` and two parameters `p{2k}, p{2k+1}`.
pub fn ring_network(
    n: usize,
    devices: impl FnOnce(&mut Graph<F64>) -> Vec<FuncId>,
) -> (Graph<F64>, Vec<ExprId>, Vec<SymbolId>, Vec<bool>) {
    let mut g: Graph<F64> = Graph::new();
    let fs = devices(&mut g);
    let v: Vec<(ExprId, SymbolId)> = (0..n).map(|k| sym(&mut g, &format!("v{k}"))).collect();
    let p: Vec<(ExprId, SymbolId)> = (0..2 * n).map(|k| sym(&mut g, &format!("p{k}"))).collect();
    let (roots, _) = ring_kcl(&mut g, n, true, |g, k| {
        let (a, b) = (v[k].0, v[(k + 1) % n].0);
        g.calls(
            fs[k % fs.len()],
            &[0, 1],
            &[a, b, p[2 * k].0, p[2 * k + 1].0],
        )
    });
    let syms: Vec<SymbolId> = v.iter().chain(&p).map(|&(_, s)| s).collect();
    let pure = (0..3 * n).map(|k| k >= n).collect();
    (g, roots, syms, pure)
}

/// Two-port device with 24 state-dependent `Select` regions for choice
/// specialization tests.
pub fn choice_device(g: &mut Graph<F64>, exp_second: bool) -> FuncId {
    let (v, vs) = sym(g, "dev.v");
    let (p, ps) = sym(g, "dev.p");
    let mut y = g.zero();
    for k in 0..24 {
        let th = match k {
            0..20 => 1.0 + 0.1 * k as f64,
            _ => 0.78 + 0.02 * (k - 20) as f64,
        };
        let th = g.konst_f64(th);
        let c = g.cmp(rsdag_graph::CmpOp::Gt, v, th);
        let mut heavy = g.mul(v, p);
        for i in 0..4 {
            let t = g.tanh(heavy);
            let w = g.konst_f64(0.9 + 0.01 * (k + i) as f64);
            heavy = g.mul(w, t);
        }
        let kk = g.konst_f64(0.5 + 0.1 * k as f64);
        let light = g.mul(kk, v);
        let s = g.select(c, heavy, light);
        y = g.add(y, s);
    }
    let base = if exp_second { g.exp(v) } else { g.mul(v, v) };
    let o1 = g.mul(base, p);
    let mut s = Scope::new(g, "dev");
    s.param(vs, ParamRole::State { id: 0 });
    s.param(ps, ParamRole::Param);
    s.close([(y, OutputRole::Plain), (o1, OutputRole::Plain)])
}

/// Compile `c` as a split tape configured with choice specialization `enabled`.
pub fn choice_tape(c: &Circuit, enabled: bool) -> Tape {
    let mut t = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    t.with_backend(&rsdag_tape::BodyBackend {
        variants: Some(rsdag_tape::variant::VariantPolicy {
            choices: rsdag_tape::ChoicePolicy {
                enabled,
                ..rsdag_tape::ChoicePolicy::default()
            },
            ..rsdag_tape::variant::VariantPolicy::default()
        }),
        ..rsdag_tape::BodyBackend::default()
    });
    t
}
