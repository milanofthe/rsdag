//! A bundle whose calls run in program order: on a pool on which every
//! section goes wide, its calls, made directly and in a function that the
//! program calls, run one after the other on the evaluating thread and in
//! the order of a serial evaluation, interpreted and native. Calls of other
//! bundles still run in stages.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::{bits, pool, sym};

use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

use rsdag_graph::{
    ExprId, ExternBundle, Graph, Output, OutputRole, ParamRole, ReduceOp, Scope, SymbolId, F64,
};
use rsdag_jit::{Batch, NativeTape, Options};
use rsdag_tape::{Program, Tape};

const N: usize = 48;

type Log = Arc<Mutex<Vec<(ThreadId, u64)>>>;

struct Logged {
    log: Log,
    ordered: bool,
}

impl ExternBundle for Logged {
    fn n_outputs(&self) -> usize {
        1
    }
    fn ordered(&self) -> bool {
        self.ordered
    }
    fn call_into(&self, args: &[f64], _work: &mut [f64], out: &mut [f64]) {
        let me = std::thread::current().id();
        self.log.lock().unwrap().push((me, args[0].to_bits()));
        out[0] = 2.0 * args[0];
    }
}

fn program(log: &Log) -> (Graph<F64>, Vec<ExprId>, Vec<SymbolId>) {
    let mut g: Graph<F64> = Graph::new();
    let logged = |ordered| {
        Arc::new(Logged {
            log: if ordered { log.clone() } else { Arc::default() },
            ordered,
        })
    };
    let plain = [(Output::Slot(0), OutputRole::Plain)];
    let free = [ParamRole::Free];
    let ordered = g.define_extern_func("ordered", &free, logged(true), plain);
    let unordered = g.define_extern_func("unordered", &free, logged(false), plain);
    let mut s = Scope::new(&mut g, "cell");
    let a = s.param("a", ParamRole::Free);
    let one = s.konst_f64(1.0);
    let shifted = s.add(a, one);
    let mut sine = a;
    for _ in 0..12 {
        sine = s.sin(sine);
    }
    let called = s.call(ordered, 0, &[shifted]);
    let product = s.mul(sine, called);
    let cell = s.close([(product, OutputRole::Plain)]);
    let x: Vec<(ExprId, SymbolId)> = (0..N).map(|k| sym(&mut g, &format!("x{k}"))).collect();
    let mut terms = Vec::new();
    for &(xk, _) in &x {
        terms.push(g.call(ordered, 0, &[xk]));
        terms.push(g.call(unordered, 0, &[xk]));
        terms.push(g.call(cell, 0, &[xk]));
    }
    let roots = terms
        .chunks(3)
        .map(|t| g.reduce(ReduceOp::Sum, t.to_vec()))
        .collect();
    (g, roots, x.into_iter().map(|(_, s)| s).collect())
}

fn logged_run(log: &Log, run: impl FnOnce() -> Vec<f64>) -> (Vec<u64>, Vec<u64>, bool) {
    log.lock().unwrap().clear();
    let out = run();
    let me = std::thread::current().id();
    let seen = std::mem::take(&mut *log.lock().unwrap());
    let here = seen.iter().all(|&(t, _)| t == me);
    (bits(&out), seen.into_iter().map(|(_, a)| a).collect(), here)
}

#[test]
fn ordered_calls_run_in_program_order_on_the_evaluating_thread() {
    let log: Log = Arc::default();
    let (g, roots, syms) = program(&log);
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    assert!(!tape.stages().is_empty(), "the other calls form stages");
    let opts = Options {
        batch: Batch::Always,
        ..Options::default()
    };
    let native = NativeTape::compile_opts(&tape, &opts, &[]).expect("native code");
    let x: Vec<f64> = (0..N).map(|k| 0.1 + 0.02 * k as f64).collect();
    let eval = |p: &dyn Program| {
        let (mut w, mut out) = (Vec::new(), Vec::new());
        p.eval(&x, &mut w, &mut out);
        out
    };
    let (out, order, _) = logged_run(&log, || eval(&tape));
    assert_eq!(order.len(), 2 * N, "one call per distinct argument");
    for (name, p) in [("interpreted", &tape as &dyn Program), ("native", &native)] {
        let wide = || rspool::install_lent(pool(4), || eval(p));
        let (on_pool, order_on_pool, here) = logged_run(&log, wide);
        assert_eq!(on_pool, out, "{name}");
        assert_eq!(order_on_pool, order, "{name}: the serial order");
        assert!(here, "{name}: every call on the evaluating thread");
    }
}

#[test]
fn ordered_calls_over_parameters_run_in_every_main_phase() {
    let log: Log = Arc::default();
    let mut g: Graph<F64> = Graph::new();
    let bundle = Arc::new(Logged {
        log: log.clone(),
        ordered: true,
    });
    let plain = [(Output::Slot(0), OutputRole::Plain)];
    let f = g.define_extern_func("ordered", &[ParamRole::Free], bundle, plain);
    let ((p, ps), (x, xs)) = (sym(&mut g, "p"), sym(&mut g, "x"));
    let three = g.konst_f64(3.0);
    let of_parameter = g.call(f, 0, &[p]);
    let of_constant = g.call(f, 0, &[three]);
    let scaled = g.mul(of_parameter, of_constant);
    let root = g.add(scaled, x);
    let tape = Tape::compile_split(&g, &[root], &[ps, xs], &[true, false], &Default::default());
    let native = NativeTape::compile(&tape).expect("native code");
    for p in [&tape as &dyn Program, &native] {
        let (mut w, mut out) = (Vec::new(), Vec::new());
        log.lock().unwrap().clear();
        p.eval_prolog(&[0.5, 0.0], &mut w);
        for x in [1.0, 2.0, 3.0] {
            p.eval_main(&[0.5, x], &mut w, &mut out);
            assert_eq!(out, [1.0 * 6.0 + x]);
        }
        assert_eq!(log.lock().unwrap().len(), 6, "two calls per main phase");
    }
}
