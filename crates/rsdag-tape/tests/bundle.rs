//! Extern-function semantics: several outputs of one extern function must
//! each read the right slot, and the body must run exactly once per eval no
//! matter how many outputs share the call.

use rsdag_tape::Program;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rsdag_graph::BigRational;
use rsdag_graph::{ExternBundle, Graph, Output, OutputRole, ParamRole};
use rsdag_tape::Tape;

struct TriBundle {
    calls: Arc<AtomicUsize>,
}

impl ExternBundle for TriBundle {
    fn n_outputs(&self) -> usize {
        3
    }
    fn call_into(&self, args: &[f64], _work: &mut [f64], out: &mut [f64]) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let (a, b) = (args[0], args[1]);
        out[0] = a + b;
        out[1] = a * b;
        out[2] = a - b;
    }
}

#[test]
fn bundle_scatters_and_runs_once() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut ctx: Graph<BigRational> = Graph::new();
    let x = ctx.sym("x");
    let y = ctx.sym("y");
    let xs = match ctx.node(x) {
        rsdag_graph::Node::Symbol(s) => *s,
        _ => unreachable!(),
    };
    let ys = match ctx.node(y) {
        rsdag_graph::Node::Symbol(s) => *s,
        _ => unreachable!(),
    };

    let f = ctx.define_extern_func(
        "tri",
        &[ParamRole::Free; 2],
        Arc::new(TriBundle {
            calls: calls.clone(),
        }),
        [Output::Slot(0), Output::Slot(1), Output::Slot(2)].map(|o| (o, OutputRole::Plain)),
    );
    let o_sum = ctx.call(f, 0, &[x, y]);
    let o_prod = ctx.call(f, 1, &[x, y]);
    let o_diff = ctx.call(f, 2, &[x, y]);

    let s1 = ctx.add(o_sum, o_prod);
    let root_reading_every_output = ctx.add(s1, o_diff);

    let tape = Tape::compile(
        &ctx,
        &[o_sum, o_prod, o_diff, root_reading_every_output],
        &[xs, ys],
        &rsdag_tape::Cache::new(),
    );
    let mut work = Vec::new();
    let mut out = Vec::new();
    tape.eval(&[3.0f64, 4.0], &mut work, &mut out);

    assert_eq!(out[0], 7.0, "a+b");
    assert_eq!(out[1], 12.0, "a*b");
    assert_eq!(out[2], -1.0, "a-b");
    assert_eq!(out[3], 7.0 + 12.0 - 1.0, "root");
    assert_eq!(calls.load(Ordering::Relaxed), 1, "bundle ran once per eval");

    tape.eval(&[1.0f64, 2.0], &mut work, &mut out);
    assert_eq!(out[1], 2.0);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        2,
        "the second eval of the compiled tape runs the bundle once more"
    );
}

struct Counted {
    calls: Arc<AtomicUsize>,
    n_out: usize,
    eval: fn(&[f64], &mut [f64]),
}

impl ExternBundle for Counted {
    fn n_outputs(&self) -> usize {
        self.n_out
    }
    fn call_into(&self, args: &[f64], _work: &mut [f64], out: &mut [f64]) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        (self.eval)(args, out);
    }
}

fn counted(n_out: usize, eval: fn(&[f64], &mut [f64])) -> (Arc<Counted>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let bundle = Counted {
        calls: calls.clone(),
        n_out,
        eval,
    };
    (Arc::new(bundle), calls)
}

#[test]
fn derivatives_in_another_extern_function_run_only_where_read() {
    let (product, value_calls) = counted(1, |a, out| out[0] = a[0] * a[1]);
    let (partials, partial_calls) = counted(2, |a, out| out.copy_from_slice(&[a[1], a[0]]));
    let mut g: Graph<rsdag_graph::F64> = Graph::new();
    let roles = [ParamRole::Free; 2];
    let f = g.define_extern_func("f", &roles, product, [(Output::Slot(0), OutputRole::Plain)]);
    let df = g.define_extern_func(
        "df",
        &roles,
        partials,
        [Output::Slot(0), Output::Slot(1)].map(|o| (o, OutputRole::Plain)),
    );
    let params: Vec<_> = (g.func(f).params().to_vec().into_iter())
        .map(|s| g.symbol_expr(s))
        .collect();
    for wrt in 0..2u32 {
        let d = g.call(df, wrt, &params);
        g.declare_derivative(f, 0, wrt, Output::Expr(d));
    }
    let (xs, ys) = (g.symbol_id("x"), g.symbol_id("y"));
    let (x, y) = (g.symbol_expr(xs), g.symbol_expr(ys));
    let xx = g.mul(x, x);
    let root = g.call(f, 0, &[xx, y]);
    let cache = rsdag_tape::Cache::new();
    let values = Tape::compile(&g, &[root], &[xs, ys], &cache);
    let (mut work, mut out) = (Vec::new(), Vec::new());
    values.eval(&[3.0, 4.0], &mut work, &mut out);
    assert_eq!(out, [36.0]);
    assert_eq!(value_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        partial_calls.load(Ordering::Relaxed),
        0,
        "no derivative read"
    );

    let jac = rsdag_graph::sparse_jacobian(&mut g, &[root], &[xs, ys]);
    let entries: Vec<_> = jac[0].iter().map(|&(_, e)| e).collect();
    let derivatives = Tape::compile(&g, &entries, &[xs, ys], &cache);
    derivatives.eval(&[3.0, 4.0], &mut work, &mut out);
    assert_eq!(
        out,
        [2.0 * 3.0 * 4.0, 9.0],
        "the chain rule over the declared partials"
    );
    assert_eq!(value_calls.load(Ordering::Relaxed), 1, "no value read");
    assert_eq!(
        partial_calls.load(Ordering::Relaxed),
        1,
        "one call for both partials"
    );
}
