//! The boundary between emitted code and the host: a bundle that panics
//! raises its panic in the caller instead of aborting the process, and a
//! bundle whose output count changed after compile is refused instead of
//! being handed a write past its block.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::sym;

use rsdag_tape::Program;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rsdag_graph::{ExternBundle, Graph, Output, OutputRole, ParamRole, F64};
use rsdag_jit::NativeTape;
use rsdag_tape::Tape;

struct Touchy {
    n_out: Arc<AtomicUsize>,
}

impl ExternBundle for Touchy {
    fn n_outputs(&self) -> usize {
        self.n_out.load(Ordering::Relaxed)
    }
    fn call_into(&self, args: &[f64], _work: &mut [f64], out: &mut [f64]) {
        assert!(args[0] >= 0.0, "negative argument");
        out[0] = args[0] + args[1];
    }
}

fn program(calls: usize) -> (NativeTape, Arc<AtomicUsize>, usize) {
    let n_out = Arc::new(AtomicUsize::new(1));
    let mut g: Graph<F64> = Graph::new();
    let (x, xs) = sym(&mut g, "x");
    let f = g.define_extern_func(
        "touchy",
        &[ParamRole::Free; 2],
        Arc::new(Touchy {
            n_out: n_out.clone(),
        }),
        [(Output::Slot(0), OutputRole::Plain)],
    );
    let mut terms = Vec::new();
    for k in 0..calls {
        let c = g.konst_f64(k as f64);
        terms.push(g.call(f, 0, &[x, c]));
    }
    let root = g.reduce(rsdag_graph::ReduceOp::Sum, terms);
    let tape = Tape::compile(&g, &[root], &[xs], &rsdag_tape::Cache::new());
    (NativeTape::compile(&tape).expect("native"), n_out, calls)
}

#[test]
fn a_panicking_bundle_raises_in_the_caller() {
    for calls in [1, 40] {
        let (native, _, n) = program(calls);
        let (mut w, mut o) = (Vec::new(), Vec::new());
        native.eval(&[1.0], &mut w, &mut o);
        assert_eq!(o[0], (0..n).map(|k| 1.0 + k as f64).sum::<f64>());

        let caught = catch_unwind(AssertUnwindSafe(|| native.eval(&[-1.0], &mut w, &mut o)));
        let msg = caught.expect_err("the panic reaches the caller");
        let msg = msg
            .downcast_ref::<String>()
            .map(String::as_str)
            .or(msg.downcast_ref::<&str>().copied());
        assert!(
            msg.is_some_and(|m| m.contains("negative argument")),
            "{calls} calls: {msg:?}"
        );

        native.eval(&[2.0], &mut w, &mut o);
        assert_eq!(o[0], (0..n).map(|k| 2.0 + k as f64).sum::<f64>());
    }
}

#[test]
fn a_bundle_that_grew_its_outputs_is_refused() {
    for calls in [1, 40] {
        let (native, n_out, _) = program(calls);
        n_out.store(1 << 20, Ordering::Relaxed);
        let (mut w, mut o) = (Vec::new(), Vec::new());
        let caught = catch_unwind(AssertUnwindSafe(|| native.eval(&[1.0], &mut w, &mut o)));
        let msg = caught.expect_err("refused");
        let msg = msg.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(
            msg.contains("changed since compile"),
            "{calls} calls: {msg}"
        );
    }
}

struct Refusing {
    calls: Arc<AtomicUsize>,
}

impl ExternBundle for Refusing {
    fn n_outputs(&self) -> usize {
        1
    }
    fn call_into(&self, args: &[f64], _work: &mut [f64], out: &mut [f64]) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        assert!(args[0] >= 0.0, "negative argument");
        out[0] = args[0] + 1.0;
    }
}

#[test]
fn a_panic_ends_the_evaluation_before_the_next_call() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut g: Graph<F64> = Graph::new();
    let (x, xs) = sym(&mut g, "x");
    let mut chained = x;
    for k in 0..3 {
        let body = Arc::new(Refusing {
            calls: calls.clone(),
        });
        let f = g.define_extern_func(
            &format!("refusing{k}"),
            &[ParamRole::Free],
            body,
            [(Output::Slot(0), OutputRole::Plain)],
        );
        chained = g.call(f, 0, &[chained]);
    }
    let tape = Tape::compile(&g, &[chained], &[xs], &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).expect("native");
    let (mut w, mut o) = (Vec::new(), Vec::new());
    native.eval(&[1.0], &mut w, &mut o);
    assert_eq!((o[0], calls.swap(0, Ordering::Relaxed)), (4.0, 3));
    let caught = catch_unwind(AssertUnwindSafe(|| native.eval(&[-5.0], &mut w, &mut o)));
    assert!(caught.is_err());
    assert_eq!(
        calls.swap(0, Ordering::Relaxed),
        1,
        "no call after the panic"
    );
    native.eval(&[2.0], &mut w, &mut o);
    assert_eq!((o[0], calls.load(Ordering::Relaxed)), (5.0, 3));
}
