//! Hierarchy, composite plans, call batching, per-instance state sharing,
//! parallel call stages, extern bundles, body caching, and graph imports.

mod common;
use common::constants::REORDERED;
use common::{
    bits, cells, circuit, exp_ln_device, identical, outputs, pool, ring_network, sym, symbol_of,
    two_port_scope, Circuit,
};

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rsdag_graph::{
    differentiate, sparse_jacobian, BigRational, ExprId, ExternBundle, FuncId, Graph, Output,
    OutputRole, ParamRole, Scope, SymbolId, F64,
};
use rsdag_tape::tape::{Op, NO_STATE};
use rsdag_tape::{Cache, Program, Tape};
use rustc_hash::FxHashMap;

#[test]
fn composite_plan_scales_independently_of_sites_keeps_state_and_matches_jacobian() {
    let inputs = |n: usize| -> Vec<f64> { (0..n).map(|k| 0.2 + 0.03 * (k % 11) as f64).collect() };
    let (few, many) = (cells(6, 5), cells(60, 5));
    let compile =
        |c: &Circuit| Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &Cache::new());
    let (t_few, t_many) = (compile(&few), compile(&many));
    assert_eq!(t_many.n_ops(), t_few.n_ops());
    let stateful = t_few
        .ops()
        .iter()
        .filter(|op| matches!(op, Op::Call { state, .. } if *state != NO_STATE))
        .count();
    let prologs = t_few.ops()[..t_few.prolog_len()]
        .iter()
        .filter(|op| matches!(op, Op::CallProlog { .. }))
        .count();
    assert!(stateful >= 1 && prologs == stateful);
    for c in [&few, &many] {
        let at = inputs(c.syms.len());
        let env: HashMap<SymbolId, f64> = c.syms.iter().copied().zip(at.iter().copied()).collect();
        let expected = rsdag_tape::eval(&c.g, &c.roots, &env);
        assert!(identical(&outputs(&compile(c), &at), &expected));
        let whole = Tape::compile(&c.g, &c.roots, &c.syms, &Cache::new());
        assert!(identical(&outputs(&whole, &at), &expected));
    }

    let mut c = cells(12, 5);
    let wrt: Vec<SymbolId> = c
        .syms
        .iter()
        .zip(&c.pure)
        .filter(|(_, &p)| !p)
        .map(|(&s, _)| s)
        .collect();
    let expanded = c.g.expand(&c.roots);
    let of_entries = sparse_jacobian(&mut c.g, &c.roots, &wrt);
    let of_expansion = sparse_jacobian(&mut c.g, &expanded, &wrt);
    let at = inputs(c.syms.len());
    let eval_rows = |rows: &rsdag_graph::SparseRows| {
        let es: Vec<ExprId> = rows.iter().flatten().map(|&(_, e)| e).collect();
        outputs(&Tape::compile(&c.g, &es, &c.syms, &Cache::new()), &at)
    };
    let (a, b) = (eval_rows(&of_entries), eval_rows(&of_expansion));
    let scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let bound = 36.0 * f64::EPSILON * scale;
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= bound));
}

#[test]
fn unread_leaf_arguments_under_plan_do_not_alias() {
    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "leaf");
    let v = s.param("leaf.v", ParamRole::State { id: 0 });
    let p = s.param("leaf.p", ParamRole::Param);
    let u = s.param("leaf.u", ParamRole::State { id: 1 });
    let ep = s.exp(p);
    let sv = s.sin(v);
    let reads_no_u = s.mul(sv, ep);
    let reads_u = s.mul(u, v);
    let leaf = s.close([
        (reads_no_u, OutputRole::Plain),
        (reads_u, OutputRole::Plain),
    ]);
    let mut s = Scope::new(&mut g, "around");
    let a = s.param("around.a", ParamRole::State { id: 0 });
    let w = s.param("around.w", ParamRole::Param);
    let c = s.param("around.c", ParamRole::State { id: 1 });
    let one = s.one();
    let w1 = s.add(w, one);
    let called = s.call(leaf, 0, &[a, w1, c]);
    let out = s.add(called, a);
    let around = s.close([(out, OutputRole::Plain)]);
    let (mut syms, mut pure, mut roots) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..4 {
        let (a, sa) = sym(&mut g, &format!("a{i}"));
        let (w, sw) = sym(&mut g, &format!("w{i}"));
        let (c, sc) = sym(&mut g, &format!("c{i}"));
        syms.extend([sa, sw, sc]);
        pure.extend([false, true, false]);
        roots.push(g.call(around, 0, &[a, w, c]));
    }
    let at: Vec<f64> = (0..syms.len()).map(|k| 0.2 + 0.03 * k as f64).collect();
    let env: HashMap<SymbolId, f64> = syms.iter().copied().zip(at.iter().copied()).collect();
    let expected = rsdag_tape::eval(&g, &roots, &env);
    let tape = Tape::compile_split(&g, &roots, &syms, &pure, &Cache::new());
    assert!(identical(&outputs(&tape, &at), &expected));
}

#[test]
fn batched_depth_layered_calls_and_small_inlined_leaves_match_arena() {
    let mut g: Graph<F64> = Graph::new();
    let f = {
        let mut s = Scope::new(&mut g, "cell");
        let (a, b) = (s.param("a", ParamRole::Free), s.param("b", ParamRole::Free));
        let e = s.exp(a);
        let bb = s.mul(b, b);
        let d = s.sub(e, bb);
        let sum = s.add(d, a);
        let scaled = s.mul(sum, b);
        let t = s.tanh(scaled);
        let u = s.mul(t, a);
        let v = s.sin(u);
        let w = s.add(v, b);
        let out = s.mul(w, scaled);
        s.close([(out, OutputRole::Plain)])
    };
    let n = 20;
    let xs: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
    let syms: Vec<SymbolId> = xs.iter().map(|&e| symbol_of(&g, e)).collect();
    let first: Vec<ExprId> = (0..n)
        .map(|i| g.call(f, 0, &[xs[i], xs[(i + 1) % n]]))
        .collect();
    let second: Vec<ExprId> = (0..n)
        .map(|i| {
            let s = g.mul(first[i], first[(i + 3) % n]);
            let h = g.konst_f64(0.5);
            let t = g.mul(h, s);
            g.call(f, 0, &[t, xs[i]])
        })
        .collect();
    let roots: Vec<ExprId> = first.iter().chain(&second).copied().collect();
    let tape = Tape::compile(&g, &roots, &syms, &Cache::new());
    let n_batches = tape
        .ops()
        .iter()
        .filter(|op| matches!(op, Op::Call { n_groups, .. } if *n_groups > 1))
        .count();
    assert_eq!(n_batches, 2, "one batch per call depth");
    let row: Vec<f64> = (0..n).map(|i| 0.05 + (i % 5) as f64 * 0.04).collect();
    common::assert_matches_eval(&g, &roots, &syms, &tape, &row);

    let small = {
        let mut s = Scope::new(&mut g, "cond");
        let (a, b, r) = (
            s.param("a", ParamRole::Free),
            s.param("b", ParamRole::Free),
            s.param("r", ParamRole::Param),
        );
        let d = s.sub(a, b);
        let out = s.div(d, r);
        s.close([(out, OutputRole::Plain)])
    };
    let small_roots: Vec<ExprId> = (0..n)
        .map(|i| {
            let r = g.konst_f64(1.0 + i as f64);
            g.call(small, 0, &[xs[i], xs[(i + 1) % n], r])
        })
        .collect();
    let small_tape = Tape::compile(&g, &small_roots, &syms, &Cache::new());
    assert!(small_tape
        .ops()
        .iter()
        .all(|op| !matches!(op, Op::Call { .. })));
    common::assert_matches_eval(&g, &small_roots, &syms, &small_tape, &row);
}

#[test]
fn call_state_prolog_sharing_blocks_and_owned_columns() {
    const PARAMS: [f64; 12] = [0.2, 0.3, 0.2, 0.2, 0.0, -0.0, 0.3, 0.7, 0.2, 0.0, 0.7, 0.3];

    for n in [1usize, 12] {
        let c = circuit(n, |g| exp_ln_device(g, 40), &["q"]);
        let split = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &Cache::new());
        let whole = Tape::compile(&c.g, &c.roots, &c.syms, &Cache::new());
        assert!(split
            .ops()
            .iter()
            .any(|op| matches!(op, Op::CallProlog { .. })));
        assert!(!whole
            .ops()
            .iter()
            .any(|op| matches!(op, Op::CallProlog { .. })));
        let ins = |t: f64| -> Vec<f64> {
            (0..c.syms.len())
                .map(|k| {
                    if k % 2 == 1 {
                        PARAMS[(k / 2) % PARAMS.len()]
                    } else {
                        t + 0.1 * k as f64
                    }
                })
                .collect()
        };
        let check = || {
            let (mut w, mut got) = (vec![0.0; split.work_len()], vec![0.0; split.out_len()]);
            let (mut ww, mut want) = (Vec::new(), Vec::new());
            split.eval_prolog_into(&ins(0.0), &mut w);
            for t in [0.0, 0.5, -1.25] {
                split.eval_main_into(&ins(t), &mut w, &mut got);
                whole.eval(&ins(t), &mut ww, &mut want);
                assert!(identical(&got, &want));
            }
        };
        check();
        if n == 12 {
            rspool::install_lent(pool(3), check);
        }
    }

    let wide = |g: &mut Graph<F64>, n_params: usize| -> FuncId {
        let (v, vs) = sym(g, "dev.v");
        let ps: Vec<_> = (0..n_params)
            .map(|j| sym(g, &format!("dev.p{j}")))
            .collect();
        let mut sum = g.zero();
        for (j, &(p, _)) in ps.iter().enumerate() {
            let a = g.konst_f64(1.0 + 0.01 * j as f64);
            let sc = g.mul(a, p);
            let e = g.exp(sc);
            sum = g.add(sum, e);
        }
        let k = g.ln(sum);
        let tv = g.tanh(v);
        let (o0, o1) = (g.mul(tv, k), g.mul(v, k));
        let mut s = Scope::new(g, "wide");
        s.param(vs, ParamRole::State { id: 0 });
        for &(_, p) in &ps {
            s.param(p, ParamRole::Param);
        }
        s.close([(o0, OutputRole::Plain), (o1, OutputRole::Plain)])
    };
    let (states, n_params) = (7, 63);
    let period = states * PARAMS.len();
    let n_args = n_params + 1;
    let names: Vec<String> = (0..n_params).map(|j| format!("p{j}_")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let run_wide = |n: usize| -> (Vec<f64>, usize) {
        let c = circuit(n, |g| wide(g, n_params), &refs);
        let ins: Vec<f64> = (0..c.syms.len())
            .map(|k| match (k / n_args % period, k % n_args) {
                (i, 0) => 0.1 * (i % states) as f64,
                (i, j) => PARAMS[(i + j) % PARAMS.len()],
            })
            .collect();
        let split = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &Cache::new());
        let (mut w, mut out) = (vec![0.0; split.work_len()], vec![0.0; split.out_len()]);
        split.eval_prolog_into(&ins, &mut w);
        split.eval_main_into(&ins, &mut w, &mut out);
        (out, split.gather_len())
    };
    let (one_block, g1) = run_wide(period);
    let n = 2 * rsdag_tape::constants::CALL_BLOCK_VALUES / n_args + 5;
    let (many_blocks, g2) = run_wide(n);
    let want: Vec<f64> = (0..n).map(|k| one_block[k % period]).collect();
    assert!(identical(&many_blocks, &want) && g1 == g2);

    for shared_q in [false, true] {
        let mut g: Graph<F64> = Graph::new();
        let f = {
            let (v, vs) = sym(&mut g, "dev.v");
            let (c, cs) = sym(&mut g, "dev.c");
            let (q, qs) = sym(&mut g, "dev.q");
            let pq = g.mul(c, q);
            let k = common::exp_ln_chain(&mut g, pq, 10);
            let tv = g.tanh(v);
            let o = g.mul(tv, k);
            let mut s = Scope::new(&mut g, "dev");
            s.param(vs, ParamRole::State { id: 0 });
            s.param(cs, ParamRole::Param);
            s.param(qs, ParamRole::Param);
            s.close([(o, OutputRole::Plain)])
        };
        let (card, cs) = sym(&mut g, "card");
        let (q_all, q_all_s) = sym(&mut g, "q");
        let (mut syms, mut roots) = (vec![cs, q_all_s], Vec::new());
        let (mut vals, mut pure) = (vec![1.5, 0.4], vec![true, true]);
        for (i, &qv) in PARAMS.iter().enumerate() {
            let (x, xs) = sym(&mut g, &format!("x{i}"));
            syms.push(xs);
            vals.push(0.1 * i as f64);
            pure.push(false);
            let q = if shared_q {
                q_all
            } else {
                let (q, qs) = sym(&mut g, &format!("q{i}"));
                syms.push(qs);
                vals.push(qv);
                pure.push(true);
                q
            };
            roots.push(g.call(f, 0, &[x, card, q]));
        }
        let split = Tape::compile_split(&g, &roots, &syms, &pure, &Cache::new());
        let whole = Tape::compile(&g, &roots, &syms, &Cache::new());
        let prolog = (0..split.ops().len())
            .find(|&i| matches!(split.ops()[i], Op::CallProlog { .. }))
            .unwrap();
        let c = split.call(prolog);
        let own: &[u32] = if shared_q { &[] } else { &[1] };
        assert_eq!(c.operands.own, own);
        let mut w = vec![0.0; split.work_len()];
        split.eval_prolog_into(&vals, &mut w);
        let rows: Vec<usize> = (0..c.n_groups)
            .map(|k| w[c.out + c.n_groups * c.n_out + k] as usize)
            .collect();
        let key = |k: usize| {
            [
                1.5f64.to_bits(),
                (if shared_q { 0.4 } else { PARAMS[k] }).to_bits(),
            ]
        };
        let want: Vec<usize> = (0..PARAMS.len())
            .map(|k| (0..=k).find(|&j| key(j) == key(k)).unwrap())
            .collect();
        assert_eq!(rows, want);
        let mut got = vec![0.0; split.out_len()];
        split.eval_main_into(&vals, &mut w, &mut got);
        assert!(identical(&got, &outputs(&whole, &vals)));
    }
}

#[test]
fn parallel_stages_match_serial_bit_for_bit_with_and_without_state() {
    const N: usize = 64;
    let dev = |g: &mut Graph<F64>, name: &str, k: f64| -> FuncId {
        let (mut s, a, b, p0, p1) = two_port_scope(g, name);
        let kk = s.konst_f64(k);
        let p1k = s.mul(p1, kk);
        let e = s.exp(p1k);
        let pe = s.mul(p0, e);
        let d = s.sub(a, b);
        let x = s.mul(p1k, d);
        let t = s.tanh(x);
        let i = s.mul(pe, t);
        let ab = s.mul(a, b);
        let nab = s.neg(ab);
        let q = s.exp(nab);
        let q = s.mul(pe, q);
        s.close([(i, OutputRole::Plain), (q, OutputRole::Plain)])
    };
    let (g, roots, syms, pure) = ring_network(N, |g| vec![dev(g, "na", 1.0), dev(g, "nb", 0.5)]);
    let x: Vec<f64> = (0..3 * N)
        .map(|k| 0.3 + 0.01 * k as f64 - (k % 7) as f64 * 0.05)
        .collect();

    let split = Tape::compile_split(&g, &roots, &syms, &pure, &Cache::new());
    let total_instances: u32 = split.stages().iter().map(|s| s.instances).sum();
    assert_eq!(total_instances, 2 * N as u32);
    let (mut w, mut out) = (Vec::new(), Vec::new());
    split.eval_prolog(&x, &mut w);
    split.eval_main(&x, &mut w, &mut out);
    for threads in [2, 3, 8] {
        let (mut wp, mut op) = (Vec::new(), Vec::new());
        rspool::install_lent(pool(threads), || {
            split.eval_prolog(&x, &mut wp);
            split.eval_main(&x, &mut wp, &mut op);
        });
        assert_eq!(bits(&out), bits(&op));
        assert_eq!(
            bits(&w[..split.state_len()]),
            bits(&wp[..split.state_len()])
        );
    }

    let whole = Tape::compile(&g, &roots, &syms, &Cache::new());
    assert!(!whole.stages().is_empty());
    let serial = outputs(&whole, &x);
    let par = rspool::install_lent(pool(4), || outputs(&whole, &x));
    assert_eq!(bits(&serial), bits(&par));
    let mut never = pool(4);
    never.dispatch = rspool::Dispatch::never();
    let r = rspool::install_lent(never, || {
        assert!(rspool::current().is_some());
        outputs(&whole, &x)
    });
    assert!(rspool::current().is_none() && bits(&r) == bits(&serial));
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

#[test]
fn extern_bundles_run_once_and_declared_derivatives_run_only_when_read() {
    let tri_calls = Arc::new(AtomicUsize::new(0));
    let mut ctx: Graph<BigRational> = Graph::new();
    let (x, y) = (ctx.sym("x"), ctx.sym("y"));
    let (xs, ys) = (ctx.symbol_id("x"), ctx.symbol_id("y"));
    let f = ctx.define_extern_func(
        "tri",
        &[ParamRole::Free; 2],
        Arc::new(Counted {
            calls: tri_calls.clone(),
            n_out: 3,
            eval: |a, out| out.copy_from_slice(&[a[0] + a[1], a[0] * a[1], a[0] - a[1]]),
        }),
        [Output::Slot(0), Output::Slot(1), Output::Slot(2)].map(|o| (o, OutputRole::Plain)),
    );
    let (o0, o1, o2) = (
        ctx.call(f, 0, &[x, y]),
        ctx.call(f, 1, &[x, y]),
        ctx.call(f, 2, &[x, y]),
    );
    let s1 = ctx.add(o0, o1);
    let root = ctx.add(s1, o2);
    let tape = Tape::compile(&ctx, &[o0, o1, o2, root], &[xs, ys], &Cache::new());
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&[3.0, 4.0], &mut w, &mut o);
    assert_eq!(o, [7.0, 12.0, -1.0, 18.0]);
    assert_eq!(tri_calls.load(Ordering::Relaxed), 1);

    let val_calls = Arc::new(AtomicUsize::new(0));
    let deriv_calls = Arc::new(AtomicUsize::new(0));
    let mut g: Graph<F64> = Graph::new();
    let roles = [ParamRole::Free; 2];
    let f = g.define_extern_func(
        "f",
        &roles,
        Arc::new(Counted {
            calls: val_calls.clone(),
            n_out: 1,
            eval: |a, out| out[0] = a[0] * a[1],
        }),
        [(Output::Slot(0), OutputRole::Plain)],
    );
    let df = g.define_extern_func(
        "df",
        &roles,
        Arc::new(Counted {
            calls: deriv_calls.clone(),
            n_out: 2,
            eval: |a, out| out.copy_from_slice(&[a[1], a[0]]),
        }),
        [Output::Slot(0), Output::Slot(1)].map(|o| (o, OutputRole::Plain)),
    );
    let params: Vec<_> = g
        .func(f)
        .params()
        .to_vec()
        .into_iter()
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
    let cache = Cache::new();
    assert_eq!(
        outputs(&Tape::compile(&g, &[root], &[xs, ys], &cache), &[3.0, 4.0]),
        [36.0]
    );
    assert_eq!(
        (
            val_calls.load(Ordering::Relaxed),
            deriv_calls.load(Ordering::Relaxed)
        ),
        (1, 0)
    );
    let entries: Vec<_> = sparse_jacobian(&mut g, &[root], &[xs, ys])[0]
        .iter()
        .map(|&(_, e)| e)
        .collect();
    assert_eq!(
        outputs(&Tape::compile(&g, &entries, &[xs, ys], &cache), &[3.0, 4.0]),
        [24.0, 9.0]
    );
    assert_eq!(
        (
            val_calls.load(Ordering::Relaxed),
            deriv_calls.load(Ordering::Relaxed)
        ),
        (1, 1)
    );
}

#[test]
fn cache_body_sharing_specialize_calls_and_graph_import() {
    let cache = Cache::new();
    let mut g: Graph<F64> = Graph::new();
    let f = {
        let mut s = Scope::new(&mut g, "f");
        let x = s.param("x", ParamRole::Free);
        let ex = s.exp(x);
        let x2 = s.mul(x, x);
        let x4 = s.mul(x2, x2);
        let x8 = s.mul(x4, x4);
        let sx = s.sin(x8);
        let cx = s.cos(x4);
        let p = s.mul(sx, cx);
        let e = s.mul(ex, p);
        let outs: Vec<ExprId> = (1..=5)
            .map(|k| {
                let c = s.konst_f64(k as f64);
                s.mul(c, e)
            })
            .collect();
        s.close(outs.into_iter().map(|e| (e, OutputRole::Plain)))
    };
    let (y, ys) = sym(&mut g, "y");
    let (c1, c3) = (g.call(f, 1, &[y]), g.call(f, 3, &[y]));
    let r = g.add(c1, c3);
    let two = g.konst_f64(2.0);
    let r2 = g.mul(two, r);
    let a = Tape::compile(&g, &[r], &[ys], &cache);
    let b = Tape::compile(&g, &[r2], &[ys], &cache);
    assert_eq!(a.bundles()[0].n_outputs(), 2);
    assert!(a.bundles()[0].same(&b.bundles()[0]));

    let mut lib: Graph<F64> = Graph::new();
    let dev = {
        let mut s = Scope::new(&mut lib, "dev");
        let a = s.param("a", ParamRole::State { id: 0 });
        let b = s.param("b", ParamRole::Param);
        let ab = s.mul(a, b);
        let sa = s.sin(a);
        s.close([(ab, OutputRole::Plain), (sa, OutputRole::Plain)])
    };
    let blk = {
        let mut s = Scope::new(&mut lib, "blk");
        let (x, y, z) = (
            s.param("x", ParamRole::Free),
            s.param("y", ParamRole::Free),
            s.param("z", ParamRole::Free),
        );
        let first = s.calls(dev, &[0, 1], &[x, y]);
        let second = s.calls(dev, &[0, 1], &[y, z]);
        let o0 = s.add(first[0], second[1]);
        s.close([(o0, OutputRole::Plain), (second[0], OutputRole::Plain)])
    };
    let (p, q, r) = (lib.sym("p"), lib.sym("q"), lib.sym("r"));
    let call = lib.call(blk, 0, &[p, q, r]);
    let qs = lib.symbol_id("q");
    differentiate(&mut lib, call, qs);

    let mut dst: Graph<F64> = Graph::new();
    let mut imported = FxHashMap::default();
    let b = dst.import(&lib, blk, &mut imported);
    assert_eq!(dst.import(&lib, blk, &mut imported), b);
    assert_eq!(dst.n_funcs(), 2);
    assert!(dst
        .func(b)
        .output_roles()
        .contains(&OutputRole::Derivative { of: 0, wrt: 1 }));
    let ins: Vec<_> = ["p", "q", "r", "s"]
        .iter()
        .map(|n| sym(&mut dst, n))
        .collect();
    let e: Vec<ExprId> = ins.iter().map(|&(e, _)| e).collect();
    let syms: Vec<SymbolId> = ins.iter().map(|&(_, s)| s).collect();
    let mut roots = dst.calls(b, &[0, 1], &[e[0], e[1], e[2]]);
    roots.extend(dst.calls(b, &[0, 1], &[e[1], e[2], e[3]]));
    let x = [0.3_f64, -0.7, 1.1, 0.4];
    let want = [
        x[0] * x[1] + x[1].sin(),
        x[1] * x[2],
        x[1] * x[2] + x[2].sin(),
        x[2] * x[3],
    ];
    assert_eq!(
        bits(&outputs(
            &Tape::compile(&dst, &roots, &syms, &Cache::new()),
            &x
        )),
        bits(&want)
    );
    let flat = dst.inline_composite(&roots);
    assert!(dst
        .free_calls_in(&flat)
        .iter()
        .all(|&(f, _)| f == imported[&dev]));

    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "f");
    let vx = s.param("x", ParamRole::State { id: 0 });
    let pc = s.param("c", ParamRole::Param);
    let ex = s.exp(vx);
    let o = s.mul(pc, ex);
    let sf = s.close([(o, OutputRole::Plain)]);
    let (y, ys) = sym(&mut g, "y");
    let (zero, one, two) = (g.zero(), g.one(), g.konst_f64(2.0));
    let ca = g.call(sf, 0, &[y, one]);
    let cb = g.call(sf, 0, &[y, two]);
    let root = g.add(ca, cb);
    let n0 = g.n_funcs();
    assert_eq!(
        g.specialize_calls(&[root])[0],
        root,
        "params stay arguments"
    );
    let at_zero = g.call(sf, 0, &[zero, two]);
    let spec = g.specialize_calls(&[at_zero])[0];
    assert_eq!(g.n_funcs(), n0 + 1, "constant state specializes");
    let full_v = outputs(&Tape::compile(&g, &[at_zero], &[ys], &Cache::new()), &[0.5]);
    let spec_v = outputs(&Tape::compile(&g, &[spec], &[ys], &Cache::new()), &[0.5]);
    assert!(
        (full_v[0] - spec_v[0]).abs() <= REORDERED * (1.0 + full_v[0].abs()),
        "{full_v:?} vs {spec_v:?}"
    );
}
