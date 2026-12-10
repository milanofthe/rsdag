//! A scatter places the outputs of many instances at the entries of a
//! vector. An entry is defined by its expansion, the sum of the calls of its
//! terms folded from the left, and every pass gives for the entries what it
//! gives for the expansion, whether the instances run batched or inlined.

mod common;
use common::{identical, outputs as run, sym};

use std::collections::HashMap;

use rsdag_graph::{
    sparse_jacobian, ExprId, FuncId, Graph, Node, OutputRole, ParamRole, Placement, Scope,
    SymbolId, F64, NO_ENTRY,
};
use rsdag_tape::tape::Op;
use rsdag_tape::{Lowered, Tape};

const NODES: usize = 7;
const INSTANCES: usize = 20;
const OUTS: [u32; 3] = [0, 1, 2];

fn device(g: &mut Graph<F64>) -> FuncId {
    let mut s = Scope::new(g, "dev");
    let a = s.param("dev.a", ParamRole::State { id: 0 });
    let b = s.param("dev.b", ParamRole::State { id: 1 });
    let w = s.param("dev.w", ParamRole::Param);
    let tenth = s.konst_f64(0.1);
    let d = s.sub(a, b);
    let scaled = s.mul(tenth, d);
    let e = s.exp(scaled);
    let through = s.mul(w, e);
    let one = s.one();
    let a2 = s.mul(a, a);
    let a2p1 = s.add(a2, one);
    let at_a = s.mul(w, a2p1);
    let cosh_b = s.unary(rsdag_graph::UnaryOp::Cosh, b);
    let cosh = s.mul(cosh_b, b);
    s.close([
        (through, OutputRole::Plain),
        (at_a, OutputRole::Plain),
        (cosh, OutputRole::Plain),
    ])
}

struct Net {
    g: Graph<F64>,
    f: FuncId,
    entries: Vec<ExprId>,
    by_hand: Vec<ExprId>,
    x: Vec<SymbolId>,
    params: Vec<SymbolId>,
    env: HashMap<SymbolId, f64>,
    first_site: Vec<ExprId>,
}

impl Net {
    fn inputs(&self) -> (Vec<SymbolId>, Vec<bool>, Vec<f64>) {
        let syms: Vec<SymbolId> = self.x.iter().chain(&self.params).copied().collect();
        let pure = (0..syms.len()).map(|k| k >= self.x.len()).collect();
        let at = syms.iter().map(|s| self.env[s]).collect();
        (syms, pure, at)
    }
}

fn small_device(g: &mut Graph<F64>) -> FuncId {
    let mut s = Scope::new(g, "small");
    let a = s.param("small.a", ParamRole::State { id: 0 });
    let b = s.param("small.b", ParamRole::State { id: 1 });
    let w = s.param("small.w", ParamRole::Param);
    let d = s.sub(a, b);
    let through = s.mul(w, d);
    let back = s.neg(through);
    s.close([
        (through, OutputRole::Plain),
        (back, OutputRole::Plain),
        (w, OutputRole::Plain),
    ])
}

fn net() -> Net {
    net_of(device)
}

fn net_of(device: fn(&mut Graph<F64>) -> FuncId) -> Net {
    let mut g: Graph<F64> = Graph::new();
    let f = device(&mut g);
    let zero = g.zero();
    let mut env = HashMap::new();
    let (mut v, mut x) = (vec![zero], Vec::new());
    for k in 0..NODES {
        let (e, s) = sym(&mut g, &format!("x{k}"));
        env.insert(s, 0.3 + 0.17 * k as f64);
        v.push(e);
        x.push(s);
    }
    let (shared, shared_sym) = sym(&mut g, "w");
    env.insert(shared_sym, 1.25);
    let mut params = vec![shared_sym];
    let card = g.bind(f, &[(2, shared)]);
    let own = g.bind(f, &[]);
    let (mut own_args, mut own_at) = (Vec::new(), Vec::new());
    let (mut card_args, mut card_at) = (Vec::new(), Vec::new());
    let mut terms: Vec<Vec<(usize, ExprId)>> = vec![Vec::new(); NODES];
    let mut first_site = Vec::new();
    for i in 0..INSTANCES {
        let (a, b) = (i % (NODES + 1), (3 * i + 1) % (NODES + 1));
        let row = |node: usize| match node {
            0 => NO_ENTRY,
            k => k as u32 - 1,
        };
        let at = [row(a), row(b), row(a)];
        let has_own_parameter = i % 3 != 0;
        let (order, calls) = if has_own_parameter {
            let (w, ws) = sym(&mut g, &format!("w{i}"));
            env.insert(ws, 0.5 + 0.05 * i as f64);
            params.push(ws);
            own_args.extend([v[a], v[b], w]);
            own_at.extend(at);
            if first_site.is_empty() {
                first_site = vec![v[a], v[b], w];
            }
            (i, g.calls_bound(own, &OUTS, &[v[a], v[b], w]))
        } else {
            card_args.extend([v[a], v[b]]);
            card_at.extend(at);
            (INSTANCES + i, g.calls_bound(card, &OUTS, &[v[a], v[b]]))
        };
        for (k, call) in calls.into_iter().enumerate() {
            if at[k] != NO_ENTRY {
                terms[at[k] as usize].push((order * OUTS.len() + k, call));
            }
        }
    }
    let by_hand = (terms.into_iter())
        .map(|mut of_entry| {
            of_entry.sort_unstable();
            let mut calls = of_entry.into_iter().map(|(_, call)| call);
            let first = calls.next().expect("every node has a device");
            calls.fold(first, |sum, call| g.add(sum, call))
        })
        .collect();
    let entries = g.scatter(
        NODES,
        &[
            Placement {
                bound: own,
                outs: &OUTS,
                args: &own_args,
                at: &own_at,
            },
            Placement {
                bound: card,
                outs: &OUTS,
                args: &card_args,
                at: &card_at,
            },
        ],
    );
    Net {
        g,
        f,
        entries,
        by_hand,
        x,
        params,
        env,
        first_site,
    }
}

fn close(a: &[f64], b: &[f64], roundings: usize) -> bool {
    let bound = roundings as f64 * f64::EPSILON;
    a.len() == b.len() && (a.iter().zip(b)).all(|(x, y)| (x - y).abs() <= bound * x.abs())
}

#[test]
fn an_entry_is_a_node_and_its_expansion_the_fold_of_its_calls() {
    let mut g: Graph<F64> = Graph::new();
    let f = device(&mut g);
    let args: Vec<ExprId> = (0..3 * INSTANCES)
        .map(|k| g.sym(&format!("a{k}")))
        .collect();
    let at: Vec<u32> = (0..3 * INSTANCES).map(|k| (k % NODES) as u32).collect();
    let bound = g.bind(f, &[]);
    let placement = Placement {
        bound,
        outs: &OUTS,
        args: &args,
        at: &at,
    };
    let before = g.len();
    let entries = g.scatter(NODES, &[placement]);
    assert_eq!(g.len(), before + NODES, "a node per entry, none per output");
    assert!(entries
        .iter()
        .all(|&e| matches!(g.node(e), Node::Scatter(..))));
    assert_eq!(
        g.scatter(NODES, &[placement]),
        entries,
        "the same scatter is the same nodes"
    );

    let mut n = net();
    let expanded = n.g.expand(&n.entries);
    assert_eq!(
        expanded, n.by_hand,
        "the left fold in the order of the terms"
    );
    let one_by_one: Vec<ExprId> = n.entries.iter().map(|&e| n.g.expansion(e)).collect();
    assert_eq!(one_by_one, n.by_hand);
}

#[test]
fn the_entries_of_small_instances_are_sums_of_their_inlined_bodies() {
    let cache = rsdag_tape::Cache::new();
    let n = net_of(small_device);
    let at_expansion = rsdag_tape::eval(&n.g, &n.by_hand, &n.env);
    let (syms, pure, at) = n.inputs();
    for tape in [
        Tape::compile(&n.g, &n.entries, &syms, &cache),
        Tape::compile_split(&n.g, &n.entries, &syms, &pure, &cache),
    ] {
        let kernels = (tape.ops().iter())
            .filter(|op| matches!(op, Op::Sums { .. } | Op::Call { .. }))
            .count();
        assert_eq!(kernels, 0, "neither sums nor calls:\n{}", tape.dump());
        assert!(identical(&run(&tape, &at), &at_expansion));
    }
}

#[test]
fn an_entry_evaluates_as_its_expansion_in_the_arena_and_on_a_tape() {
    let cache = rsdag_tape::Cache::new();
    let n = net();
    let at_entries = rsdag_tape::eval(&n.g, &n.entries, &n.env);
    let at_expansion = rsdag_tape::eval(&n.g, &n.by_hand, &n.env);
    assert!(identical(&at_entries, &at_expansion));

    let (syms, pure, at) = n.inputs();
    let whole = run(&Tape::compile(&n.g, &n.entries, &syms, &cache), &at);
    assert!(identical(&whole, &at_expansion));
    let split = run(
        &Tape::compile_split(&n.g, &n.entries, &syms, &pure, &cache),
        &at,
    );
    assert!(identical(&split, &at_expansion));

    let lowered = Lowered::new(&n.g, &n.entries, &syms, Some(&pure), &cache);
    let some = [n.entries[4], n.entries[1]];
    let view = run(&lowered.tape(&n.g, &some, &cache), &at);
    assert!(identical(&view, &[at_expansion[4], at_expansion[1]]));
}

#[test]
fn a_view_computes_the_entries_it_reads_and_what_they_read() {
    let cache = rsdag_tape::Cache::new();
    const ENTRIES: usize = 3;
    let mut g: Graph<F64> = Graph::new();
    let f = common::exp_ln_device(&mut g, 2);
    let bound = g.bind(f, &[]);
    let (mut syms, mut args, mut at) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..INSTANCES {
        let (x, xs) = sym(&mut g, &format!("x{i}"));
        let (p, ps) = sym(&mut g, &format!("p{i}"));
        args.extend([x, p]);
        syms.extend([xs, ps]);
        let entry = (i % ENTRIES) as u32;
        at.extend([entry, ENTRIES as u32 + entry]);
    }
    let placement = Placement {
        bound,
        outs: &[0, 1],
        args: &args,
        at: &at,
    };
    let entries = g.scatter(2 * ENTRIES, &[placement]);
    let inputs: Vec<f64> = (0..syms.len()).map(|k| 0.1 + 0.01 * k as f64).collect();
    let lowered = Lowered::new(&g, &entries, &syms, None, &cache);
    let kernel = |tape: &Tape| -> (u32, u32) {
        let mut found = (0, 0);
        for op in tape.ops() {
            match *op {
                Op::Sums { n, .. } => found.0 = n,
                Op::Call { n_out, .. } => found.1 = n_out,
                _ => {}
            }
        }
        found
    };
    let all = lowered.tape(&g, &entries, &cache);
    assert_eq!(kernel(&all), (2 * ENTRIES as u32, 2));
    let of_the_first_output = lowered.tape(&g, &entries[..ENTRIES], &cache);
    assert_eq!(
        kernel(&of_the_first_output),
        (ENTRIES as u32, 1),
        "the sums of the entries read, over the one output they read"
    );
    assert!(identical(
        &run(&of_the_first_output, &inputs),
        &run(&all, &inputs)[..ENTRIES]
    ));
}

#[test]
fn an_entry_and_a_call_read_one_instance() {
    let cache = rsdag_tape::Cache::new();
    let mut n = net();
    let call = n.g.call(n.f, 2, &n.first_site);
    let (syms, _, at) = n.inputs();
    let roots: Vec<ExprId> = n.entries.iter().copied().chain([call]).collect();
    let tape = Tape::compile(&n.g, &roots, &syms, &cache);
    let instances: u32 = (tape.ops().iter())
        .map(|op| match *op {
            Op::Call { n_groups, .. } => n_groups,
            _ => 0,
        })
        .sum();
    assert_eq!(instances as usize, INSTANCES, "the call adds no instance");
    let sums = (tape.ops().iter()).filter(|op| matches!(op, Op::Sums { .. }));
    assert_eq!(sums.count(), 1, "the entries are one kernel");
    let expected = rsdag_tape::eval(&n.g, &roots, &n.env);
    assert!(identical(&run(&tape, &at), &expected));
}

#[test]
fn a_substitution_of_the_entries_is_the_one_of_the_expansion() {
    let mut n = net();
    let unchanged = rsdag_graph::substitute(&mut n.g, &n.entries, &Default::default());
    assert_eq!(unchanged, n.entries, "no site changes, so no entry does");

    let x1 = n.g.symbol_expr(n.x[1]);
    let two = n.g.konst_f64(2.0);
    let doubled = n.g.mul(two, x1);
    let map: rustc_hash::FxHashMap<SymbolId, ExprId> =
        [(n.x[4], x1), (n.x[2], doubled)].into_iter().collect();
    let entries = rsdag_graph::substitute(&mut n.g, &n.entries, &map);
    let by_hand = rsdag_graph::substitute(&mut n.g, &n.by_hand, &map);
    assert_ne!(entries, n.entries);
    assert!(entries
        .iter()
        .all(|&e| matches!(n.g.node(e), Node::Scatter(..))));
    let at_entries = rsdag_tape::eval(&n.g, &entries, &n.env);
    assert!(identical(
        &at_entries,
        &rsdag_tape::eval(&n.g, &by_hand, &n.env)
    ));
    assert_eq!(n.g.expand(&entries), by_hand);
}

#[test]
fn specialized_and_inlined_entries_are_those_of_the_expansion() {
    let mut n = net();
    let terms = 3 * INSTANCES;
    let funcs = n.g.n_funcs();
    let entries = n.g.specialize_calls(&n.entries);
    assert!(
        n.g.n_funcs() > funcs,
        "a grounded terminal specializes its instances"
    );
    assert!(entries
        .iter()
        .all(|&e| matches!(n.g.node(e), Node::Scatter(..))));
    let by_hand = n.g.specialize_calls(&n.by_hand);
    let at_entries = rsdag_tape::eval(&n.g, &entries, &n.env);
    let at_expansion = rsdag_tape::eval(&n.g, &by_hand, &n.env);
    assert!(
        close(&at_entries, &at_expansion, terms),
        "positive terms in another order: a rounding per term"
    );

    let inlined = n.g.inline_all(&n.entries);
    let inlined_by_hand = n.g.inline_all(&n.by_hand);
    assert!(n.g.free_calls_in(&inlined).is_empty());
    let at_inlined = rsdag_tape::eval(&n.g, &inlined, &n.env);
    assert!(identical(
        &at_inlined,
        &rsdag_tape::eval(&n.g, &inlined_by_hand, &n.env)
    ));
}

fn same_jacobian(n: &mut Net, entries: &[ExprId], by_hand: &[ExprId]) -> rsdag_graph::SparseRows {
    let wrt: Vec<SymbolId> = n.x.iter().chain(&n.params[..3]).copied().collect();
    let of_entries = sparse_jacobian(&mut n.g, entries, &wrt);
    let of_expansion = sparse_jacobian(&mut n.g, by_hand, &wrt);
    let pattern = |rows: &rsdag_graph::SparseRows| -> Vec<Vec<usize>> {
        (rows.iter())
            .map(|r| r.iter().map(|&(c, _)| c).collect())
            .collect()
    };
    assert_eq!(pattern(&of_entries), pattern(&of_expansion));
    let values = |g: &Graph<F64>, rows: &rsdag_graph::SparseRows| -> Vec<f64> {
        let exprs: Vec<ExprId> = rows.iter().flatten().map(|&(_, e)| e).collect();
        rsdag_tape::eval(g, &exprs, &n.env)
    };
    let (a, b) = (values(&n.g, &of_entries), values(&n.g, &of_expansion));
    let scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let terms = 3 * INSTANCES;
    let bound = terms as f64 * f64::EPSILON * scale;
    assert!(
        a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= bound),
        "the same partials summed in another order: a rounding per term"
    );
    of_entries
}

#[test]
fn the_jacobian_of_the_entries_is_a_scatter_and_the_one_of_the_expansion() {
    let mut n = net();
    let wrt: Vec<SymbolId> = n.x.iter().chain(&n.params[..3]).copied().collect();
    let before = n.g.len();
    let jacobian = sparse_jacobian(&mut n.g, &n.entries, &wrt);
    assert!(
        (jacobian.iter().flatten()).all(|&(_, e)| matches!(n.g.node(e), Node::Scatter(..))),
        "every operand is an unknown or reads none, so every entry is placed"
    );
    let made = before as u32..n.g.len() as u32;
    assert!(
        made.clone()
            .all(|k| !matches!(n.g.node(ExprId(k)), Node::Call(..))),
        "the nodes are the entries and the partials of the function, no call of an instance"
    );
    let entries = jacobian.iter().flatten().count();
    assert!(made.len() >= entries);
    let again = sparse_jacobian(&mut n.g, &n.entries, &wrt);
    assert_eq!(again, jacobian, "the same Jacobian is the same nodes");
    let (entries, by_hand) = (n.entries.clone(), n.by_hand.clone());
    assert_eq!(same_jacobian(&mut n, &entries, &by_hand), jacobian);
}

#[test]
fn a_site_over_an_expression_is_differentiated_as_its_calls() {
    let mut n = net();
    let x1 = n.g.symbol_expr(n.x[1]);
    let moved = n.g.sin(x1);
    let map: rustc_hash::FxHashMap<SymbolId, ExprId> = [(n.x[2], moved)].into_iter().collect();
    let entries = rsdag_graph::substitute(&mut n.g, &n.entries, &map);
    let by_hand = rsdag_graph::substitute(&mut n.g, &n.by_hand, &map);
    let jacobian = same_jacobian(&mut n, &entries, &by_hand);
    let kinds = |is_scatter: bool| {
        (jacobian.iter().flatten())
            .filter(|&&(_, e)| matches!(n.g.node(e), Node::Scatter(..)) == is_scatter)
            .count()
    };
    assert!(
        kinds(true) > 0 && kinds(false) > 0,
        "placed entries and chain rule sums"
    );
}

#[test]
fn a_module_carries_its_scatters() {
    let n = net();
    let module = n.g.to_module();
    let (back, map) = Graph::<F64>::from_module(&module).expect("a valid module");
    assert_eq!(back.to_module(), module, "the same layout");
    let entries: Vec<ExprId> = (n.entries.iter())
        .map(|e| map.exprs[e.0 as usize])
        .collect();
    let env: HashMap<SymbolId, f64> = (n.env.iter())
        .map(|(s, &v)| (map.symbols[s.0 as usize], v))
        .collect();
    let at_loaded = rsdag_tape::eval(&back, &entries, &env);
    assert!(identical(
        &at_loaded,
        &rsdag_tape::eval(&n.g, &n.entries, &n.env)
    ));
}
