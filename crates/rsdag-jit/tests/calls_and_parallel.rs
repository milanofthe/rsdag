//! Native function calls, stateful bodies, globals and bindings, host safety
//! (panic propagation and bundle output checks), ordered bundles, and parallel
//! execution of call stages and op regions.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::constants::REORDERED;
use common::{
    bits, circuit, close, exp_ln_device, identical, pool, ring_network, same, sym, symbol_of,
    two_port_scope, Circuit,
};

use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

use rsdag_graph::node::CmpOp;
use rsdag_graph::{
    ExprId, ExternBundle, FuncId, Graph, Node, Output, OutputRole, ParamRole, ReduceOp, Scope,
    SymbolId, F64,
};
use rsdag_jit::{Batch, NativeTape, Options};
use rsdag_tape::tape::Op;
use rsdag_tape::{Program, Tape};

fn cell(g: &mut Graph<F64>) -> FuncId {
    let mut s = Scope::new(g, "cell");
    let [l, c, r] = ["l", "c", "r"].map(|n| s.param(n, ParamRole::Free));
    let d1 = s.sub(c, l);
    let d2 = s.sub(r, c);
    let e1 = s.exp(d1);
    let e2 = s.exp(d2);
    let e = s.sub(e1, e2);
    let two = s.konst_f64(2.0);
    let t = s.mul(two, c);
    let one = s.one();
    let u = s.sub(t, one);
    let out = s.add(e, u);
    s.close([(out, OutputRole::Plain)])
}

#[test]
fn batched_instances_of_a_body_match_the_interpreter() {
    for n in [3usize, 64, 5000] {
        let mut g: Graph<F64> = Graph::new();
        let f = cell(&mut g);
        let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
        let syms: Vec<SymbolId> = xs.iter().map(|&e| symbol_of(&g, e)).collect();
        let roots: Vec<ExprId> = (0..n)
            .map(|i| g.call(f, 0, &[xs[(i + n - 1) % n], xs[i], xs[(i + 1) % n]]))
            .collect();
        let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
        let native = NativeTape::compile(&tape).expect("compile");
        let row: Vec<f64> = (0..n).map(|i| 0.1 + (i % 9) as f64 * 0.07).collect();
        let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&row, &mut w1, &mut o1);
        native.eval(&row, &mut w2, &mut o2);
        assert!(same(&o1, &o2), "n = {n}: {o1:?} vs {o2:?}");
    }
}

#[test]
fn a_parallel_batch_is_the_serial_loop() {
    for n in [2usize, 64, 5000] {
        let mut g: Graph<F64> = Graph::new();
        let f = cell(&mut g);
        let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
        let syms: Vec<SymbolId> = xs.iter().map(|&e| symbol_of(&g, e)).collect();
        let roots: Vec<ExprId> = (0..n)
            .map(|i| g.call(f, 0, &[xs[(i + n - 1) % n], xs[i], xs[(i + 1) % n]]))
            .collect();
        let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
        let opts = Options {
            batch: Batch::Always,
            ..Options::default()
        };
        let par = NativeTape::compile_opts(&tape, &opts, &[]).expect("compile");
        let ser = NativeTape::compile(&tape).expect("compile");
        let row: Vec<f64> = (0..n).map(|i| 0.1 + (i % 9) as f64 * 0.07).collect();
        let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        ser.eval(&row, &mut w1, &mut o1);
        rspool::install_lent(pool(4), || par.eval(&row, &mut w2, &mut o2));
        assert!(same(&o1, &o2), "n = {n}");
    }
}

#[test]
fn a_body_called_on_expressions_and_a_body_calling_a_body() {
    let mut g: Graph<F64> = Graph::new();
    let f = cell(&mut g);
    let (a, b) = (g.sym("a"), g.sym("b"));
    let ab = g.mul(a, b);
    let c1 = g.call(f, 0, &[a, ab, b]);
    let c2 = g.call(f, 0, &[b, c1, a]);
    let (sa, sb) = (symbol_of(&g, a), symbol_of(&g, b));
    let mut s = Scope::new(&mut g, "outer");
    s.param(sa, ParamRole::Free);
    s.param(sb, ParamRole::Free);
    let outer = s.close([(c2, OutputRole::Plain)]);
    let (x, y, z) = (g.sym("x"), g.sym("y"), g.sym("z"));
    let syms = vec![symbol_of(&g, x), symbol_of(&g, y), symbol_of(&g, z)];
    let xy = g.add(x, y);
    let o1 = g.call(outer, 0, &[xy, z]);
    let o2 = g.call(f, 0, &[o1, x, xy]);
    let s = g.sin(o2);
    let tape = Tape::compile(&g, &[o1, o2, s], &syms, &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).expect("compile");
    let (mut w1, mut o1v, mut w2, mut o2v) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for row in [[0.3, 0.2, 0.5], [1.0, -0.4, 0.1], [0.0, 0.0, 0.0]] {
        tape.eval(&row, &mut w1, &mut o1v);
        native.eval(&row, &mut w2, &mut o2v);
        assert!(same(&o1v, &o2v), "{row:?}: {o1v:?} vs {o2v:?}");
    }
}

#[test]
fn stateful_calls_run_natively_and_share_the_state_layout() {
    for n in [1usize, 12] {
        let Circuit {
            g,
            roots,
            syms,
            pure,
        } = circuit(n, |g| exp_ln_device(g, 30), &["q"]);
        let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
        let native = NativeTape::compile(&tape).expect("native");
        let ins = |t: f64| -> Vec<f64> {
            (0..syms.len())
                .map(|k| {
                    if k % 2 == 1 {
                        0.2 + 0.01 * k as f64
                    } else {
                        t + 0.1 * k as f64
                    }
                })
                .collect()
        };
        let (mut w, mut want, mut nw, mut got) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        native.eval_prolog(&ins(0.0), &mut nw);
        for t in [0.0, 0.5, -1.25] {
            tape.eval(&ins(t), &mut w, &mut want);
            native.eval_main(&ins(t), &mut nw, &mut got);
            assert!(close(&got, &want, REORDERED), "{n}: native at t = {t}");
        }
        let s = tape.state_len();
        let mut iw = vec![0.0; tape.work_len()];
        tape.eval_prolog_into(&ins(0.0), &mut iw);
        let mut nw2 = vec![f64::NAN; nw.len()];
        nw2[..s].copy_from_slice(&iw[..s]);
        native.eval_main(&ins(0.75), &mut nw2, &mut got);
        tape.eval(&ins(0.75), &mut w, &mut want);
        assert!(
            close(&got, &want, REORDERED),
            "{n}: interpreter prolog, native main"
        );
        let mut iw2 = vec![f64::NAN; tape.work_len()];
        iw2[..s].copy_from_slice(&nw[..s]);
        let mut o = vec![0.0; tape.out_len()];
        tape.eval_main_into(&ins(0.75), &mut iw2, &mut o);
        assert!(identical(&o, &want), "{n}: native prolog, interpreter main");
    }
}

#[test]
fn native_calls_read_their_globals() {
    let mut g: Graph<F64> = Graph::new();
    let d = {
        let mut s = Scope::new(&mut g, "d");
        let t1 = s.global("t1");
        let t2 = s.global("t2");
        let va = s.param("va", ParamRole::State { id: 0 });
        let vb = s.param("vb", ParamRole::State { id: 1 });
        let w = s.param("w", ParamRole::Param);
        let k = s.mul(t1, w);
        let dv = s.sub(va, vb);
        let th = s.tanh(dv);
        let i = s.mul(k, th);
        let x = s.mul(t2, va);
        let e = s.exp(x);
        let i = s.add(i, e);
        s.close([(i, OutputRole::Plain)])
    };
    let n = 37;
    let v: Vec<(ExprId, SymbolId)> = (0..=n).map(|k| sym(&mut g, &format!("v{k}"))).collect();
    let w: Vec<(ExprId, SymbolId)> = (0..n).map(|k| sym(&mut g, &format!("w{k}"))).collect();
    let (_, t1) = sym(&mut g, "t1");
    let (_, t2) = sym(&mut g, "t2");
    let mut terms: Vec<Vec<ExprId>> = vec![Vec::new(); n + 1];
    for k in 0..n {
        let i = g.call(d, 0, &[v[k].0, v[k + 1].0, w[k].0]);
        terms[k].push(i);
        terms[k + 1].push(g.neg(i));
    }
    let roots: Vec<ExprId> = terms
        .into_iter()
        .map(|t| g.reduce(ReduceOp::Sum, t))
        .collect();
    let syms: Vec<SymbolId> = v
        .iter()
        .chain(&w)
        .map(|&(_, s)| s)
        .chain([t1, t2])
        .collect();
    let x: Vec<f64> = (0..syms.len())
        .map(|k| 0.05 + 0.031 * k as f64 - (k % 3) as f64 * 0.02)
        .collect();
    let pure: Vec<bool> = (0..syms.len()).map(|k| k > n).collect();
    for split in [false, true] {
        let tape = if split {
            Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new())
        } else {
            Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new())
        };
        let native = NativeTape::compile(&tape).expect("native code");
        let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval_prolog(&x, &mut w1);
        tape.eval_main(&x, &mut w1, &mut o1);
        native.eval_prolog(&x, &mut w2);
        native.eval_main(&x, &mut w2, &mut o2);
        assert!(close(&o1, &o2, REORDERED), "split {split}");
    }
}

#[test]
fn native_bound_calls_are_the_full_ones() {
    let build = |bound: bool| {
        let mut g: Graph<F64> = Graph::new();
        let d = {
            let mut s = Scope::new(&mut g, "d");
            let va = s.param("va", ParamRole::State { id: 0 });
            let vb = s.param("vb", ParamRole::State { id: 1 });
            let c0 = s.param("c0", ParamRole::Param);
            let c1 = s.param("c1", ParamRole::Param);
            let dv = s.sub(va, vb);
            let th = s.tanh(dv);
            let i = s.mul(c0, th);
            let x = s.mul(c1, va);
            let e = s.exp(x);
            let i = s.add(i, e);
            s.close([(i, OutputRole::Plain)])
        };
        let n = 29;
        let v: Vec<(ExprId, SymbolId)> = (0..n).map(|k| sym(&mut g, &format!("v{k}"))).collect();
        let card: Vec<(ExprId, SymbolId)> =
            (0..4).map(|k| sym(&mut g, &format!("card{k}"))).collect();
        let binds = [
            g.bind(d, &[(2, card[0].0), (3, card[1].0)]),
            g.bind(d, &[(2, card[2].0), (3, card[3].0)]),
        ];
        let mut terms: Vec<Vec<ExprId>> = vec![Vec::new(); n];
        for k in 0..n {
            let (a, b) = (v[k].0, v[(k + 1) % n].0);
            let c = 2 * (k % 2);
            let i = if bound {
                g.calls_bound(binds[k % 2], &[0], &[a, b])[0]
            } else {
                g.call(d, 0, &[a, b, card[c].0, card[c + 1].0])
            };
            terms[k].push(i);
            terms[(k + 1) % n].push(g.neg(i));
        }
        let roots: Vec<ExprId> = terms
            .into_iter()
            .map(|t| g.reduce(ReduceOp::Sum, t))
            .collect();
        let syms: Vec<SymbolId> = v.iter().chain(&card).map(|&(_, s)| s).collect();
        (g, roots, syms, n)
    };
    let mut outs = Vec::new();
    for bound in [false, true] {
        let (g, roots, syms, n) = build(bound);
        let x: Vec<f64> = (0..syms.len()).map(|k| 0.1 + 0.029 * k as f64).collect();
        let pure: Vec<bool> = (0..syms.len()).map(|k| k >= n).collect();
        let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
        let native = NativeTape::compile(&tape).expect("native code");
        let (mut w, mut o) = (Vec::new(), Vec::new());
        native.eval_prolog(&x, &mut w);
        native.eval_main(&x, &mut w, &mut o);
        outs.push(bits(&o));
    }
    assert_eq!(outs[0], outs[1]);
}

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

fn touchy_program(calls: usize) -> (NativeTape, Arc<AtomicUsize>, usize) {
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
    let terms: Vec<ExprId> = (0..calls)
        .map(|k| {
            let c = g.konst_f64(k as f64);
            g.call(f, 0, &[x, c])
        })
        .collect();
    let root = g.reduce(ReduceOp::Sum, terms);
    let tape = Tape::compile(&g, &[root], &[xs], &rsdag_tape::Cache::new());
    (NativeTape::compile(&tape).expect("native"), n_out, calls)
}

#[test]
fn a_panicking_bundle_raises_in_the_caller() {
    for calls in [1, 40] {
        let (native, _, n) = touchy_program(calls);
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
        let (native, n_out, _) = touchy_program(calls);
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
    const N: usize = 48;
    let log: Log = Arc::default();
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
    let cell = {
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
        s.close([(product, OutputRole::Plain)])
    };
    let x: Vec<(ExprId, SymbolId)> = (0..N).map(|k| sym(&mut g, &format!("x{k}"))).collect();
    let mut terms = Vec::new();
    for &(xk, _) in &x {
        terms.push(g.call(ordered, 0, &[xk]));
        terms.push(g.call(unordered, 0, &[xk]));
        terms.push(g.call(cell, 0, &[xk]));
    }
    let roots: Vec<ExprId> = terms
        .chunks(3)
        .map(|t| g.reduce(ReduceOp::Sum, t.to_vec()))
        .collect();
    let syms: Vec<SymbolId> = x.into_iter().map(|(_, s)| s).collect();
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
            assert_eq!(out, [6.0 + x]);
        }
        assert_eq!(log.lock().unwrap().len(), 6, "two calls per main phase");
    }
}

const RING_N: usize = 96;

fn ring_device(g: &mut Graph<F64>, name: &str, k: f64) -> FuncId {
    let (mut s, a, b, p0, p1) = two_port_scope(g, name);
    let mut pe = p0;
    for i in 0..20 {
        let c = s.konst_f64(k + 0.01 * i as f64);
        let m = s.mul(pe, c);
        let e = s.exp(m);
        pe = s.ln(e);
    }
    let d = s.sub(a, b);
    let x = s.mul(p1, d);
    let t = s.tanh(x);
    let i = s.mul(pe, t);
    let ab = s.mul(a, b);
    let q = s.sin(ab);
    let q = s.mul(pe, q);
    s.close([(i, OutputRole::Plain), (q, OutputRole::Plain)])
}

fn ring() -> (Graph<F64>, Vec<ExprId>, Vec<SymbolId>, Vec<bool>) {
    ring_network(RING_N, |g| {
        vec![
            ring_device(g, "na", 1.0),
            ring_device(g, "nb", 0.5),
            ring_device(g, "nc", 0.25),
        ]
    })
}

fn ring_inputs() -> Vec<f64> {
    (0..3 * RING_N)
        .map(|k| 0.2 + 0.013 * k as f64 - (k % 5) as f64 * 0.07)
        .collect()
}

#[test]
fn a_split_native_program_on_a_pool_is_the_serial_one() {
    let (g, roots, syms, pure) = ring();
    let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
    assert!(!tape.stages().is_empty());
    let native = NativeTape::compile(&tape).expect("native code");
    let x = ring_inputs();
    let (mut w, mut out, mut wn, mut on) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    tape.eval_prolog(&x, &mut w);
    tape.eval_main(&x, &mut w, &mut out);
    native.eval_prolog(&x, &mut wn);
    native.eval_main(&x, &mut wn, &mut on);
    assert_eq!(bits(&out), bits(&on), "native serial");
    for threads in [2, 5, 8] {
        let (mut wp, mut op) = (Vec::new(), Vec::new());
        rspool::install_lent(pool(threads), || {
            native.eval_prolog(&x, &mut wp);
            for _ in 0..3 {
                native.eval_main(&x, &mut wp, &mut op);
            }
        });
        assert_eq!(bits(&out), bits(&op), "{threads} threads");
        let n = tape.state_len();
        assert_eq!(bits(&w[..n]), bits(&wp[..n]), "{threads} threads");
    }
}

#[test]
fn native_calls_without_state_on_a_pool_are_the_serial_ones() {
    let (g, roots, syms, _) = ring();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).expect("native code");
    let x = ring_inputs();
    let (mut w, mut serial, mut wn, mut par) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    tape.eval(&x, &mut w, &mut serial);
    rspool::install_lent(pool(4), || native.eval(&x, &mut wn, &mut par));
    assert_eq!(bits(&serial), bits(&par));
}

#[test]
fn a_stage_across_chunks_is_the_serial_one() {
    let (g, roots, syms, pure) = ring();
    let tape = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
    let x = ring_inputs();
    let (mut w, mut out) = (Vec::new(), Vec::new());
    tape.eval_prolog(&x, &mut w);
    tape.eval_main(&x, &mut w, &mut out);
    for chunk in [1, 2, 3, 5] {
        let opts = Options {
            chunk_ops: chunk,
            ..Options::default()
        };
        let native = NativeTape::compile_opts(&tape, &opts, &[]).expect("native code");
        let (mut wn, mut on, mut wp, mut op) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        native.eval_prolog(&x, &mut wn);
        native.eval_main(&x, &mut wn, &mut on);
        assert_eq!(bits(&out), bits(&on), "chunks of {chunk}, serial");
        rspool::install_lent(pool(4), || {
            native.eval_prolog(&x, &mut wp);
            native.eval_main(&x, &mut wp, &mut op);
        });
        assert_eq!(bits(&out), bits(&op), "chunks of {chunk}, on a pool");
    }
}

const REGION_N: usize = 12000;
const REGION_ENTRIES: usize = 3000;

fn assembly() -> (Graph<F64>, Vec<ExprId>, Vec<SymbolId>) {
    let mut g: Graph<F64> = Graph::new();
    let (xs, syms): (Vec<ExprId>, Vec<SymbolId>) = (0..REGION_N)
        .map(|k| {
            let e = g.sym(&format!("x{k}"));
            let Node::Symbol(s) = *g.node(e) else {
                unreachable!()
            };
            (e, s)
        })
        .unzip();
    let x = |k: usize| xs[k % REGION_N];
    let shared: Vec<ExprId> = (0..40)
        .map(|k| {
            let p = g.mul(x(3 * k), x(3 * k + 1));
            g.sin(p)
        })
        .collect();
    let mut roots = Vec::new();
    for e in 0..REGION_ENTRIES {
        let a = g.mul(x(2 * e), x(2 * e + 1));
        let b = g.cos(x(3 * e + 2));
        let c = g.add(x(4 * e + 1), x(4 * e + 3));
        let lt = g.cmp(CmpOp::Lt, x(e), x(e + 9));
        let s = g.select(lt, a, c);
        let mut terms = vec![a, b, s];
        if e % 7 == 0 {
            terms.push(shared[e % shared.len()]);
        }
        if e % 1000 == 999 {
            terms.push(g.reduce(ReduceOp::Min, vec![a, b, c]));
        }
        let sum = g.reduce(ReduceOp::Sum, terms);
        roots.push(sum);
        if e % 3 == 0 {
            let chained = g.add(sum, c);
            roots.push(g.mul(chained, b));
        }
    }
    (g, roots, syms)
}

#[test]
fn the_pieces_of_a_region_share_no_slot_one_of_them_writes() {
    let (g, roots, syms) = assembly();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    assert!(!tape.regions().is_empty(), "the assembly is a region");
    for r in tape.regions() {
        assert!(r.starts.len() >= 2);
        let mut writes: Vec<HashSet<u32>> = Vec::new();
        let mut reads: Vec<HashSet<u32>> = Vec::new();
        for k in 0..r.starts.len() {
            let (mut w, mut rd) = (HashSet::new(), HashSet::new());
            for i in r.piece(k) {
                assert!(
                    !matches!(
                        tape.ops()[i],
                        Op::Call { .. }
                            | Op::CallProlog { .. }
                            | Op::Gemv { .. }
                            | Op::Gemm { .. }
                            | Op::Reduce(ReduceOp::Min | ReduceOp::Max, ..)
                    ),
                    "op {i} is no op of a region"
                );
                tape.for_each_operand(i, |s| {
                    if rsdag_tape::tape::input_index(s).is_none() {
                        rd.insert(s);
                    }
                });
                w.insert(tape.dst(i));
            }
            writes.push(w);
            reads.push(rd);
        }
        for p in 0..writes.len() {
            for q in 0..writes.len() {
                if p != q {
                    assert!(
                        writes[p].is_disjoint(&writes[q]),
                        "pieces {p}, {q} write one slot"
                    );
                    assert!(
                        writes[p].is_disjoint(&reads[q]),
                        "piece {q} reads what {p} writes"
                    );
                }
            }
        }
    }
}

#[test]
fn a_region_on_a_pool_is_the_serial_one() {
    let (g, roots, syms) = assembly();
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).expect("native code");
    for shift in [0.0, 0.37, -1.2] {
        let x: Vec<f64> = (0..REGION_N)
            .map(|k| 0.3 + shift + 0.011 * k as f64 - (k % 7) as f64 * 0.09)
            .collect();
        let (mut w, mut out, mut trace) = (Vec::new(), Vec::new(), Vec::<u8>::new());
        tape.eval_with(&x, &mut w, &mut out, &mut trace);
        let (mut wn, mut on) = (Vec::new(), Vec::new());
        native.eval(&x, &mut wn, &mut on);
        assert_eq!(bits(&out), bits(&on), "native serial");
        for threads in [2, 5, 12] {
            let (mut wp, mut op, mut wq, mut oq) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut tp = Vec::<u8>::new();
            rspool::install_lent(pool(threads), || {
                for _ in 0..3 {
                    tape.eval(&x, &mut wp, &mut op);
                    native.eval(&x, &mut wq, &mut oq);
                }
                tape.eval_with(&x, &mut wp, &mut op, &mut tp);
            });
            assert_eq!(bits(&out), bits(&op), "interpreter, {threads} threads");
            assert_eq!(bits(&out), bits(&oq), "native, {threads} threads");
            assert_eq!(trace, tp, "the select trace in op order, {threads} threads");
        }
    }
}
