//! The tapes of one system over one signature are views of one lowered
//! program: a view computes what its own compilation computes, and its
//! calls run bodies of the outputs it reads only. The systems here have no
//! quotient, so a view and its own compilation run the same operations and
//! agree bit for bit.

mod common;
use common::sym;

use rsdag_graph::{
    sparse_jacobian, ExprId, FuncId, Graph, Node, OutputRole, ParamRole, ReduceOp, Scope, SymbolId,
    F64,
};
use rsdag_tape::Program;
use rsdag_tape::{tape::Op, Lowered, Tape};

fn device(g: &mut Graph<F64>, params_pure_with_a_prolog: bool) -> FuncId {
    let mut s = Scope::new(g, "d");
    let va = s.param("va", ParamRole::State { id: 0 });
    let vb = s.param("vb", ParamRole::State { id: 1 });
    let role = if params_pure_with_a_prolog {
        ParamRole::Param
    } else {
        ParamRole::State { id: 2 }
    };
    let k = s.param("k", role);
    let w = s.param("w", role);
    let dv = s.sub(va, vb);
    let kw = s.mul(k, w);
    let th = s.tanh(dv);
    let i = s.mul(kw, th);
    let e = s.exp(va);
    let i = s.add(i, e);
    let q = s.mul(kw, vb);
    let q = s.mul(q, va);
    s.close([(i, OutputRole::Plain), (q, OutputRole::Plain)])
}

struct System {
    g: Graph<F64>,
    currents: Vec<ExprId>,
    charges: Vec<ExprId>,
    jac_i: Vec<ExprId>,
    jac_q: Vec<ExprId>,
    inputs: Vec<SymbolId>,
    pure: Vec<bool>,
}

fn ring(n: usize, params_pure_with_a_prolog: bool) -> System {
    let mut g: Graph<F64> = Graph::new();
    let d = device(&mut g, params_pure_with_a_prolog);
    let (a, sa) = sym(&mut g, "cell.a");
    let (b, sb) = sym(&mut g, "cell.b");
    let (w, sw) = sym(&mut g, "cell.w");
    let (k, sk) = sym(&mut g, "k");
    let half = g.konst_f64(0.5);
    let w2 = g.mul(w, half);
    let first = g.calls(d, &[0, 1], &[a, b, k, w]);
    let second = g.calls(d, &[0, 1], &[b, a, k, w2]);
    let i = g.add(first[0], second[0]);
    let q = g.add(first[1], second[1]);
    let mut s = Scope::new(&mut g, "cell");
    s.param(sa, ParamRole::Free);
    s.param(sb, ParamRole::Free);
    s.param(sw, ParamRole::Free);
    s.global(sk);
    let cell = s.close([(i, OutputRole::Plain), (q, OutputRole::Plain)]);
    let v: Vec<(ExprId, SymbolId)> = (0..n).map(|j| sym(&mut g, &format!("v{j}"))).collect();
    let ws: Vec<(ExprId, SymbolId)> = (0..n).map(|j| sym(&mut g, &format!("w{j}"))).collect();
    let mut terms: Vec<Vec<ExprId>> = vec![Vec::new(); n];
    let mut stores: Vec<Vec<ExprId>> = vec![Vec::new(); n];
    for j in 0..n {
        let next = v[(j + 1) % n].0;
        let outs = g.calls(cell, &[0, 1], &[v[j].0, next, ws[j].0]);
        terms[j].push(outs[0]);
        stores[j].push(outs[1]);
        let back = g.neg(outs[0]);
        terms[(j + 1) % n].push(back);
    }
    let currents: Vec<ExprId> = terms
        .into_iter()
        .map(|t| g.reduce(ReduceOp::Sum, t))
        .collect();
    let charges: Vec<ExprId> = stores
        .into_iter()
        .map(|t| g.reduce(ReduceOp::Sum, t))
        .collect();
    let states: Vec<SymbolId> = v.iter().map(|&(_, s)| s).collect();
    let flat = |rows: Vec<Vec<(usize, ExprId)>>| -> Vec<ExprId> {
        rows.into_iter().flatten().map(|(_, e)| e).collect()
    };
    let jac_i = flat(sparse_jacobian(&mut g, &currents, &states));
    let jac_q = flat(sparse_jacobian(&mut g, &charges, &states));
    let Node::Symbol(sk) = *g.node(k) else {
        unreachable!()
    };
    let params: Vec<SymbolId> = ws.iter().map(|&(_, s)| s).chain([sk]).collect();
    let pure: Vec<bool> = states
        .iter()
        .map(|_| false)
        .chain(params.iter().map(|_| true))
        .collect();
    let inputs: Vec<SymbolId> = states.into_iter().chain(params).collect();
    System {
        g,
        currents,
        charges,
        jac_i,
        jac_q,
        inputs,
        pure,
    }
}

fn bits(tape: &Tape, inputs: &[f64]) -> Vec<u64> {
    let (mut work, mut out) = (Vec::new(), Vec::new());
    tape.eval(inputs, &mut work, &mut out);
    out.iter().map(|v| v.to_bits()).collect()
}

fn call_widths(tape: &Tape) -> Vec<u32> {
    let mut w: Vec<u32> = (tape.ops().iter())
        .filter_map(|op| match *op {
            Op::Call { n_out, .. } => Some(n_out),
            _ => None,
        })
        .collect();
    w.sort_unstable();
    w
}

#[test]
fn a_view_computes_what_its_own_compilation_does() {
    for params_pure_with_a_prolog in [true, false] {
        check_views(ring(7, params_pure_with_a_prolog));
    }
}

fn check_views(s: System) {
    let cache = rsdag_tape::Cache::new();
    let values: Vec<f64> = (0..s.inputs.len()).map(|j| 0.1 + 0.07 * j as f64).collect();
    let all: Vec<ExprId> = (s.currents.iter())
        .chain(&s.charges)
        .chain(&s.jac_i)
        .chain(&s.jac_q)
        .copied()
        .collect();
    let views: Vec<Vec<ExprId>> = vec![
        s.currents.clone(),
        s.currents.iter().chain(&s.jac_i).copied().collect(),
        s.currents.iter().chain(&s.charges).copied().collect(),
        all.clone(),
        s.jac_q.clone(),
    ];
    for split in [false, true] {
        let pure = split.then_some(s.pure.as_slice());
        let lowered = Lowered::new(&s.g, &all, &s.inputs, pure, &cache);
        for roots in &views {
            let view = lowered.tape(&s.g, roots, &cache);
            let own = match pure {
                Some(p) => Tape::compile_split(&s.g, roots, &s.inputs, p, &cache),
                None => Tape::compile(&s.g, roots, &s.inputs, &cache),
            };
            assert_eq!(bits(&view, &values), bits(&own, &values), "split {split}");
            assert_eq!(call_widths(&view), call_widths(&own), "split {split}");
        }
    }
}

#[test]
fn a_view_of_every_root_is_the_compilation() {
    let cache = rsdag_tape::Cache::new();
    let s = ring(5, true);
    let all: Vec<ExprId> = s.currents.iter().chain(&s.jac_i).copied().collect();
    let lowered = Lowered::new(&s.g, &all, &s.inputs, Some(&s.pure), &cache);
    let view = lowered.tape(&s.g, &all, &cache);
    let own = Tape::compile_split(&s.g, &all, &s.inputs, &s.pure, &cache);
    assert_eq!(view.dump(), own.dump());
}

#[test]
fn a_view_narrows_onto_a_body_built_before_its_function_grew() {
    let cache = rsdag_tape::Cache::new();
    let mut g: Graph<F64> = Graph::new();
    let d = device(&mut g, true);
    let v: Vec<(ExprId, SymbolId)> = (0..3).map(|j| sym(&mut g, &format!("v{j}"))).collect();
    let (k, sk) = sym(&mut g, "k");
    let (w, sw) = sym(&mut g, "w");
    let currents: Vec<ExprId> = (0..3)
        .map(|j| g.call(d, 0, &[v[j].0, v[(j + 1) % 3].0, k, w]))
        .collect();
    let states: Vec<SymbolId> = v.iter().map(|&(_, s)| s).collect();
    let inputs: Vec<SymbolId> = states.iter().copied().chain([sk, sw]).collect();
    let pure = [false, false, false, true, true];
    let first = Tape::compile_split(&g, &currents, &inputs, &pure, &cache);
    let jac: Vec<ExprId> = (sparse_jacobian(&mut g, &currents, &states).into_iter())
        .flatten()
        .map(|(_, e)| e)
        .collect();
    let all: Vec<ExprId> = currents.iter().chain(&jac).copied().collect();
    let lowered = Lowered::new(&g, &all, &inputs, Some(&pure), &cache);
    let view = lowered.tape(&g, &currents, &cache);
    let values = [0.3, 0.5, 0.7, 1.1, 1.3];
    assert_eq!(bits(&view, &values), bits(&first, &values));
    assert_eq!(
        call_widths(&view),
        call_widths(&first),
        "a view of the currents does not narrow back onto the body built before the derivatives"
    );
}
