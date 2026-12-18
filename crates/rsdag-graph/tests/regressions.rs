use std::collections::BTreeSet;

use rsdag_graph::semantics::{dot_slice, gemm, gemm_fold, gemv, gemv_fold, reduce_slice, Fold};
use rsdag_graph::*;
use rustc_hash::FxHashMap as HashMap;

#[test]
fn simd_folds_handle_empty_dimensions_and_odd_columns() {
    gemm_fold(&[], &[], 0, 4, 3, None, &[], &mut []);
    gemm_fold(&[], &[], 3, 4, 0, None, &[], &mut []);
    gemm_fold(&[], &[], 0, 0, 0, None, &[], &mut []);
    gemv_fold(&[], &[1.0, 2.0], 0, 2, None, &[], &mut []);

    for n in 0..70 {
        let a: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.37 - 12.1) * 10.0_f64.powi((i % 7) - 3))
            .collect();
        let b: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.61 - 9.3) * 10.0_f64.powi((i % 5) - 2))
            .collect();
        let got = dot_slice(&a, &b);
        if !rsdag_graph::semantics::fused() {
            let products: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
            assert_eq!(
                got.to_bits(),
                reduce_slice(ReduceOp::Sum, &products).to_bits(),
                "dot_slice vs reduce_slice n={n}"
            );
        } else {
            let mut exact = BigRational::zero();
            let mut abs_sum = BigRational::zero();
            for (&x, &y) in a.iter().zip(&b) {
                let p = BigRational::from_f64(x).unwrap() * BigRational::from_f64(y).unwrap();
                let ap = if p < BigRational::zero() {
                    p.neg()
                } else {
                    p.clone()
                };
                abs_sum += ap;
                exact += p;
            }
            let nu = BigRational::from_i64(n as i64) * BigRational::from_ratio(1, 1 << 53);
            let bound = (nu.clone() / (BigRational::one() - nu)) * abs_sum;
            let diff = BigRational::from_f64(got).unwrap() - exact;
            let err = if diff < BigRational::zero() {
                diff.neg()
            } else {
                diff
            };
            assert!(err <= bound, "dot_slice n={n}: got={got:e}");
        }
    }

    for (m, n) in [(1, 1), (4, 5), (7, 13), (9, 17)] {
        let a: Vec<f64> = (0..m * n).map(|i| ((i % 11) as f64 - 5.0) * 0.25).collect();
        let x: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 - 3.0) * 0.5).collect();
        let c: Vec<f64> = (0..m).map(|i| (i as f64) * 1.25 - 2.0).collect();
        let mut base = vec![0.0; m];
        gemv(&a, &x, m, n, &mut base);

        for code in [Fold::PLAIN.0, Fold::NEG.0, Fold::SUB.0, Fold::ADD.0] {
            let codes = vec![code; m];
            let mut got = vec![0.0; m];
            gemv_fold(&a, &x, m, n, Some(&c), &codes, &mut got);
            let want: Vec<f64> = (0..m).map(|i| Fold(code).fold(c[i], base[i])).collect();
            for i in 0..m {
                assert_eq!(
                    got[i].to_bits(),
                    want[i].to_bits(),
                    "m={m} n={n} code={code} i={i}"
                );
            }
        }

        let mixed: Vec<u32> = (0..m)
            .map(|i| match i % 4 {
                0 => Fold::PLAIN.0,
                1 => Fold::SUB.0,
                2 => Fold::ADD.0,
                _ => Fold::NEG.0,
            })
            .collect();
        let mut got = vec![0.0; m];
        gemv_fold(&a, &x, m, n, Some(&c), &mixed, &mut got);
        for i in 0..m {
            let want = Fold(mixed[i]).fold(c[i], base[i]);
            assert_eq!(got[i].to_bits(), want.to_bits(), "mixed m={m} n={n} i={i}");
        }

        if m >= 2 {
            let mut self_codes = vec![Fold::PLAIN.0; m];
            self_codes[1] = Fold::ADD.0 | Fold::SELF;
            let mut got = vec![0.0; m];
            gemv_fold(&a, &x, m, n, Some(&c), &self_codes, &mut got);
            assert_eq!(got[0].to_bits(), base[0].to_bits());
            assert_eq!(got[1].to_bits(), (base[0] + base[1]).to_bits());
        }
    }

    for (m, k, n) in [(4, 9, 1), (4, 17, 3), (8, 13, 5), (9, 21, 7)] {
        let a: Vec<f64> = (0..m * k).map(|i| ((i % 13) as f64 - 6.0) * 0.3).collect();
        let b: Vec<f64> = (0..n * k).map(|i| ((i % 9) as f64 - 4.0) * 0.7).collect();
        let mut out = vec![0.0; m * n];
        gemm(&a, &b, m, k, n, &mut out);
        for i in 0..m {
            for j in 0..n {
                let want = dot_slice(&a[i * k..(i + 1) * k], &b[j * k..(j + 1) * k]);
                assert_eq!(
                    out[i * n + j].to_bits(),
                    want.to_bits(),
                    "m={m} k={k} n={n} i={i} j={j}"
                );
            }
        }
    }
}

#[test]
fn display_renders_zero_arity_call_without_panicking() {
    let mut g: Graph<F64> = Graph::new();
    let f = {
        let mut sc = Scope::new(&mut g, "nullary");
        let global = sc.global("g_var");
        sc.close([(global, OutputRole::Plain)])
    };
    let c = g.call(f, 0, &[]);

    let short = to_string(&g, c);
    assert_eq!(short, "nullary#0()");

    let mut big = c;
    for i in 0..40 {
        let s = g.sym(&format!("long_symbol_name_{i}"));
        let term = g.mul(s, c);
        big = g.add(big, term);
    }
    let listing = to_string(&g, big);
    assert!(listing.contains("nullary#0()"), "listing was:\n{listing}");
}

#[test]
fn nonlinearity_propagates_globals_inside_functions_matching_inlining() {
    let mut g: Graph<F64> = Graph::new();
    let xs = g.symbol_id("x");

    let f = {
        let mut sc = Scope::new(&mut g, "f");
        let a = sc.param("a", ParamRole::Free);
        let x = sc.global(xs);
        let x2 = sc.mul(x, x);
        let body = sc.add(a, x2);
        sc.close([(body, OutputRole::Plain)])
    };

    let one = g.one();
    let call_f = g.call(f, 0, &[one]);
    let inlined_f = g.inline_all(&[call_f]);

    let vars: BTreeSet<SymbolId> = [xs].into_iter().collect();
    let nl_call = nonlinearity_of(&g, &[call_f], &vars);
    let nl_inlined = nonlinearity_of(&g, &inlined_f, &vars);
    assert_eq!(nl_call, nl_inlined);
    assert_eq!(nl_call.degree, Degree::Finite(2));

    let inner = {
        let mut sc = Scope::new(&mut g, "inner");
        let x = sc.global(xs);
        let exp_x = sc.exp(x);
        sc.close([(exp_x, OutputRole::Plain)])
    };
    let inner_call = g.call(inner, 0, &[]);
    let outer = {
        let mut sc = Scope::new(&mut g, "outer");
        let _x = sc.param(xs, ParamRole::Free);
        sc.close([(inner_call, OutputRole::Plain)])
    };

    let two = g.konst_int(2);
    let call_outer = g.call(outer, 0, &[two]);
    let inlined_outer = g.inline_all(&[call_outer]);
    assert_eq!(
        nonlinearity_of(&g, &[call_outer], &vars),
        nonlinearity_of(&g, &inlined_outer, &vars)
    );
    assert_eq!(
        nonlinearity_of(&g, &[call_outer], &vars).degree,
        Degree::Finite(0)
    );

    let direct_nl = nonlinearity_of(&g, &[inner_call], &vars);
    assert_eq!(direct_nl.degree, Degree::Unbounded);
    assert!(direct_nl.transcendental.contains(&UnaryOp::Exp));

    let bound_f = g.bind(f, &[]);
    let entries = g.scatter(
        1,
        &[Placement {
            bound: bound_f,
            outs: &[0],
            args: &[one],
            at: &[0],
        }],
    );
    let expanded = g.expand(&entries);
    let expanded_inlined = g.inline_all(&expanded);
    assert_eq!(
        nonlinearity_of(&g, &entries, &vars),
        nonlinearity_of(&g, &expanded_inlined, &vars)
    );
}

#[test]
fn module_validate_rejects_u32_overflow_arg_list() {
    let mut g: Graph<F64> = Graph::new();
    let x = g.sym("x");
    let f = Scope::new(&mut g, "f").close([(x, OutputRole::Plain)]);
    let b = g.bind(f, &[(0, x)]);
    let _c = g.calls_bound(b, &[0], &[]);

    let mut m = g.to_module();
    m.call_contexts[0] = Some((
        vec![0],
        ArgList {
            start: u32::MAX,
            len: 1,
        },
    ));
    assert!(matches!(
        Graph::from_module(&m),
        Err(ModuleError::Function { .. })
    ));

    let mut m2 = g.to_module();
    m2.nodes.push(Node::Reduce(
        ReduceOp::Sum,
        ArgList {
            start: u32::MAX,
            len: 1,
        },
    ));
    assert!(matches!(
        Graph::from_module(&m2),
        Err(ModuleError::Dangling { .. })
    ));
}

#[test]
fn module_round_trip_preserves_multi_function_bound_calls_and_scatters() {
    let mut g: Graph<F64> = Graph::new();
    let x = g.sym("x");
    let y = g.sym("y");
    let c2 = g.konst_int(2);
    let f0 = {
        let mut sc = Scope::new(&mut g, "f0");
        let a = sc.param("a", ParamRole::Free);
        let b = sc.param("b", ParamRole::Free);
        let s = sc.add(a, b);
        let p = sc.mul(a, b);
        sc.close([(s, OutputRole::Plain), (p, OutputRole::Plain)])
    };
    let f1 = {
        let mut sc = Scope::new(&mut g, "f1");
        let a = sc.param("a", ParamRole::Free);
        let b = sc.param("b", ParamRole::Free);
        let d = sc.sub(a, b);
        sc.close([(d, OutputRole::Plain)])
    };
    let b0 = g.bind(f0, &[(1, c2)]);
    let _c0 = g.calls_bound(b0, &[0, 1], &[x]);
    let _c1 = g.calls_bound(b0, &[0, 1], &[y]);
    let _c2 = g.call(f1, 0, &[x, y]);
    let _entries = g.scatter(
        2,
        &[Placement {
            bound: b0,
            outs: &[0, 1],
            args: &[x, y],
            at: &[0, 1, 1, 0],
        }],
    );
    let m = g.to_module();
    let (back, _) = Graph::from_module(&m).expect("valid module loads");
    assert_eq!(back.to_module(), m);
}

#[test]
fn reduce_folds_min_and_max_constants() {
    let mut g: Graph<F64> = Graph::new();
    let a = g.konst_f64(5.0);
    let b = g.konst_f64(2.0);
    let c = g.konst_f64(8.0);
    let x = g.sym("x");

    assert_eq!(g.reduce(ReduceOp::Min, vec![a, b, c]), b);
    assert_eq!(g.reduce(ReduceOp::Max, vec![a, b, c]), c);

    let min_x = g.reduce(ReduceOp::Min, vec![x, a, b]);
    assert_eq!(min_x, g.reduce(ReduceOp::Min, vec![x, b]));
    let max_x = g.reduce(ReduceOp::Max, vec![x, a, c]);
    assert_eq!(max_x, g.reduce(ReduceOp::Max, vec![x, c]));

    let nan = g.konst_f64(f64::NAN);
    assert_eq!(g.reduce(ReduceOp::Min, vec![nan, b]), b);
    assert_eq!(g.reduce(ReduceOp::Min, vec![b, nan]), b);
    assert_eq!(g.reduce(ReduceOp::Max, vec![nan, c]), c);
    assert_eq!(g.reduce(ReduceOp::Max, vec![c, nan]), c);
}

#[test]
fn pin_specializes_in_one_pass_and_handles_chained_calls() {
    let mut g: Graph<F64> = Graph::new();
    let xs = g.symbol_id("x");
    let x = g.symbol_expr(xs);
    let y = g.sym("y");
    let f = {
        let mut sc = Scope::new(&mut g, "f");
        let p = sc.param(xs, ParamRole::Free);
        let one = sc.one();
        let xp1 = sc.add(p, one);
        sc.close([(xp1, OutputRole::Plain)])
    };
    let h = {
        let mut sc = Scope::new(&mut g, "h");
        let a = sc.param("a", ParamRole::Free);
        let b = sc.param("b", ParamRole::Free);
        let prod = sc.mul(a, b);
        sc.close([(prod, OutputRole::Plain)])
    };

    let fx = g.call(f, 0, &[x]);
    let root = g.call(h, 0, &[fx, y]);

    let two = g.konst_int(2);
    let map: HashMap<SymbolId, ExprId> = [(xs, two)].into_iter().collect();
    let pinned = pin(&mut g, &[root], &map)[0];
    let inlined_pinned = g.inline_all(&[pinned])[0];
    let three = g.konst_int(3);
    let expected = g.mul(three, y);
    assert_eq!(inlined_pinned, expected);
}

#[test]
fn autodiff_min_max_product_and_direct_scatter_jacobian() {
    let mut g: Graph<F64> = Graph::new();
    let syms: Vec<SymbolId> = (0..40).map(|i| g.symbol_id(&format!("v{i}"))).collect();
    let exprs: Vec<ExprId> = syms.iter().map(|&s| g.symbol_expr(s)).collect();

    let prod = g.reduce(ReduceOp::Product, exprs[..4].to_vec());
    let mn = g.reduce(ReduceOp::Min, exprs[4..8].to_vec());
    let sum = g.reduce(ReduceOp::Sum, exprs[8..].to_vec());
    let p_m = g.add(prod, mn);
    let total = g.add(p_m, sum);
    let one = g.one();
    let grad = gradient(&mut g, total, &syms);
    for (&s, &dg) in syms.iter().zip(&grad) {
        let df = differentiate(&mut g, total, s);
        if df == one {
            assert_eq!(dg, df);
        }
    }

    let dev = {
        let mut sc = Scope::new(&mut g, "dev");
        let a = sc.param("pa", ParamRole::Free);
        let b = sc.param("pb", ParamRole::Free);
        let out0 = sc.mul(a, b);
        let out1 = sc.add(a, b);
        sc.close([(out0, OutputRole::Plain), (out1, OutputRole::Plain)])
    };
    let bound = g.bind(dev, &[]);
    let entries = g.scatter(
        2,
        &[Placement {
            bound,
            outs: &[0, 1],
            args: &[exprs[0], exprs[1], exprs[1], exprs[2]],
            at: &[0, 1, 1, 0],
        }],
    );
    let jac = sparse_jacobian(&mut g, &entries, &syms[..3]);
    assert_eq!(jac.len(), 2);
    assert_eq!(jac[0].len(), 3);
    assert_eq!(jac[1].len(), 3);
}

#[test]
fn reduce_constant_folding_is_bit_identical_under_all_permutations() {
    let perms = [
        [0.1_f64, 0.2, 0.3],
        [0.1, 0.3, 0.2],
        [0.2, 0.1, 0.3],
        [0.2, 0.3, 0.1],
        [0.3, 0.1, 0.2],
        [0.3, 0.2, 0.1],
    ];
    for op in [ReduceOp::Sum, ReduceOp::Product] {
        let mut expected_bits: Option<u64> = None;
        for perm in perms {
            let mut g: Graph<F64> = Graph::new();
            let args: Vec<ExprId> = perm.iter().map(|&v| g.konst_f64(v)).collect();
            let folded = g.reduce(op, args);
            let bits = g
                .const_f64(folded)
                .expect("reduce over constants folds to a constant")
                .to_bits();
            match expected_bits {
                None => expected_bits = Some(bits),
                Some(want) => assert_eq!(bits, want, "op={op:?} perm={perm:?}"),
            }
        }
    }
}

#[test]
fn gradient_of_weighted_sum_is_bit_identical_across_build_permutations() {
    let perms = [
        [0.1_f64, 0.2, 0.3],
        [0.1, 0.3, 0.2],
        [0.2, 0.1, 0.3],
        [0.2, 0.3, 0.1],
        [0.3, 0.1, 0.2],
        [0.3, 0.2, 0.1],
    ];
    let mut expected_bits: Option<u64> = None;
    for perm in perms {
        let mut g: Graph<F64> = Graph::new();
        let xs = g.symbol_id("x");
        let x = g.symbol_expr(xs);
        let terms: Vec<ExprId> = perm
            .iter()
            .map(|&c| {
                let k = g.konst_f64(c);
                g.mul(k, x)
            })
            .collect();
        let sum = g.reduce(ReduceOp::Sum, terms);
        let grad = gradient(&mut g, sum, &[xs])[0];
        let bits = g
            .const_f64(grad)
            .expect("gradient of linear combination folds to a constant")
            .to_bits();
        match expected_bits {
            None => expected_bits = Some(bits),
            Some(want) => assert_eq!(bits, want, "perm={perm:?}"),
        }
    }
}

#[test]
fn vjp_function_name_and_cotangent_symbols_are_order_independent() {
    let n = rsdag_graph::autodiff::REVERSE_MIN_TOUCHED;
    let build_dev = |g: &mut Graph<F64>| {
        let mut sc = Scope::new(g, "dev");
        let ps: Vec<ExprId> = (0..n)
            .map(|i| sc.param(&format!("p{i}"), ParamRole::Free))
            .collect();
        let sq: Vec<ExprId> = ps.iter().map(|&p| sc.mul(p, p)).collect();
        let out0 = sc.reduce(ReduceOp::Sum, sq);
        let lin: Vec<ExprId> = ps
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let c = sc.konst_int((i + 1) as i64);
                sc.mul(c, p)
            })
            .collect();
        let out1 = sc.reduce(ReduceOp::Sum, lin);
        sc.close([(out0, OutputRole::Plain), (out1, OutputRole::Plain)])
    };

    let vjp_signature =
        |g: &Graph<F64>, prefix: &str, n_cotangents: usize| -> (String, Vec<String>) {
            let f = (0..g.n_funcs())
                .map(|i| g.func(FuncId(i as u32)))
                .find(|f| f.name().starts_with(prefix) && f.params().len() == n + n_cotangents)
                .expect("expected VJP function");
            let cotangents: Vec<String> = f.params()[n..]
                .iter()
                .map(|&s| g.symbol_name(s).to_string())
                .collect();
            (f.name().to_string(), cotangents)
        };

    let mut ga: Graph<F64> = Graph::new();
    let dev_a = build_dev(&mut ga);
    let syms_a: Vec<SymbolId> = (0..n).map(|i| ga.symbol_id(&format!("x{i}"))).collect();
    let args_a: Vec<ExprId> = syms_a.iter().map(|&s| ga.symbol_expr(s)).collect();
    let calls_a = ga.calls(dev_a, &[0, 1], &args_a);
    let root_a = ga.add(calls_a[0], calls_a[1]);
    let _ = gradient(&mut ga, root_a, &syms_a);
    let sig_a = vjp_signature(&ga, "dev#vjp", 2);

    let mut gb: Graph<F64> = Graph::new();
    let dev_b = build_dev(&mut gb);
    let syms_b: Vec<SymbolId> = (0..n).map(|i| gb.symbol_id(&format!("x{i}"))).collect();
    let args_b: Vec<ExprId> = syms_b.iter().map(|&s| gb.symbol_expr(s)).collect();
    let c0_b = gb.call(dev_b, 0, &args_b);
    let _ = gradient(&mut gb, c0_b, &syms_b);
    let sig_b_one = vjp_signature(&gb, "dev#vjp", 1);

    let calls_b = gb.calls(dev_b, &[0, 1], &args_b);
    let root_b = gb.add(calls_b[0], calls_b[1]);
    let _ = gradient(&mut gb, root_b, &syms_b);
    let sig_b_two = vjp_signature(&gb, "dev#vjp", 2);

    assert_eq!(sig_a, sig_b_two);
    assert_ne!(sig_b_one.0, sig_b_two.0);
}

#[test]
fn sparse_jacobian_of_linear_and_nonlinear_calls_avoids_vjp_explosion() {
    let n = 32usize;
    let build_linear = |g: &mut Graph<F64>, as_call: bool| {
        let a_syms: Vec<SymbolId> = (0..n * n).map(|k| g.symbol_id(&format!("a{k}"))).collect();
        let x_syms: Vec<SymbolId> = (0..n).map(|k| g.symbol_id(&format!("x{k}"))).collect();
        let a_exprs: Vec<ExprId> = a_syms.iter().map(|&s| g.symbol_expr(s)).collect();
        let x_exprs: Vec<ExprId> = x_syms.iter().map(|&s| g.symbol_expr(s)).collect();
        let y = if as_call {
            let mut sc = Scope::new(g, "matvec");
            let pa: Vec<ExprId> = (0..n * n)
                .map(|k| sc.param(&format!("pa{k}"), ParamRole::Param))
                .collect();
            let px: Vec<ExprId> = (0..n)
                .map(|k| sc.param(&format!("px{k}"), ParamRole::State { id: k as u32 }))
                .collect();
            let outs: Vec<(ExprId, OutputRole)> = (0..n)
                .map(|i| {
                    let mut acc = sc.zero();
                    for j in 0..n {
                        let prod = sc.mul(pa[i * n + j], px[j]);
                        acc = sc.add(acc, prod);
                    }
                    (acc, OutputRole::Plain)
                })
                .collect();
            let f = sc.close(outs);
            let mut args = a_exprs.clone();
            args.extend_from_slice(&x_exprs);
            let out_ids: Vec<u32> = (0..n as u32).collect();
            g.calls(f, &out_ids, &args)
        } else {
            (0..n)
                .map(|i| {
                    let mut acc = g.zero();
                    for j in 0..n {
                        let prod = g.mul(a_exprs[i * n + j], x_exprs[j]);
                        acc = g.add(acc, prod);
                    }
                    acc
                })
                .collect()
        };
        (y, a_exprs, x_syms)
    };

    let mut gw: Graph<F64> = Graph::new();
    let (yw, aw, xw) = build_linear(&mut gw, false);
    let jac_w = sparse_jacobian(&mut gw, &yw, &xw);

    let mut gc: Graph<F64> = Graph::new();
    let (yc, ac, xc) = build_linear(&mut gc, true);
    let jac_c = sparse_jacobian(&mut gc, &yc, &xc);

    assert_eq!(
        gc.n_funcs(),
        1,
        "linear call Jacobian must create no VJP functions"
    );
    assert_eq!(jac_w.len(), n);
    assert_eq!(jac_c.len(), n);
    for i in 0..n {
        assert_eq!(jac_c[i].len(), n);
        for j in 0..n {
            assert_eq!(jac_c[i][j].0, j);
            assert_eq!(
                jac_c[i][j].1,
                ac[i * n + j],
                "linear derivative entry ({i}, {j}) must resolve directly to A symbol"
            );
            assert_eq!(jac_w[i][j].0, j);
            assert_eq!(jac_w[i][j].1, aw[i * n + j]);
        }
    }

    let build_nonlinear = |g: &mut Graph<F64>, as_call: bool| {
        let a_syms: Vec<SymbolId> = (0..n * n).map(|k| g.symbol_id(&format!("a{k}"))).collect();
        let x_syms: Vec<SymbolId> = (0..n).map(|k| g.symbol_id(&format!("x{k}"))).collect();
        let a_exprs: Vec<ExprId> = a_syms.iter().map(|&s| g.symbol_expr(s)).collect();
        let x_exprs: Vec<ExprId> = x_syms.iter().map(|&s| g.symbol_expr(s)).collect();
        let y = if as_call {
            let mut sc = Scope::new(g, "sin_matvec");
            let pa: Vec<ExprId> = (0..n * n)
                .map(|k| sc.param(&format!("pa{k}"), ParamRole::Param))
                .collect();
            let px: Vec<ExprId> = (0..n)
                .map(|k| sc.param(&format!("px{k}"), ParamRole::State { id: k as u32 }))
                .collect();
            let outs: Vec<(ExprId, OutputRole)> = (0..n)
                .map(|i| {
                    let mut acc = sc.zero();
                    for j in 0..n {
                        let prod = sc.mul(pa[i * n + j], px[j]);
                        acc = sc.add(acc, prod);
                    }
                    let s = sc.sin(acc);
                    (s, OutputRole::Plain)
                })
                .collect();
            let f = sc.close(outs);
            let mut args = a_exprs.clone();
            args.extend_from_slice(&x_exprs);
            let out_ids: Vec<u32> = (0..n as u32).collect();
            g.calls(f, &out_ids, &args)
        } else {
            (0..n)
                .map(|i| {
                    let mut acc = g.zero();
                    for j in 0..n {
                        let prod = g.mul(a_exprs[i * n + j], x_exprs[j]);
                        acc = g.add(acc, prod);
                    }
                    g.sin(acc)
                })
                .collect()
        };
        (y, x_syms)
    };

    let mut gnw: Graph<F64> = Graph::new();
    let (ynw, xnw) = build_nonlinear(&mut gnw, false);
    let jac_nw = sparse_jacobian(&mut gnw, &ynw, &xnw);

    let mut gnc: Graph<F64> = Graph::new();
    let (ync, xnc) = build_nonlinear(&mut gnc, true);
    let jac_nc = sparse_jacobian(&mut gnc, &ync, &xnc);

    assert_eq!(
        gnc.n_funcs(),
        1,
        "nonlinear call Jacobian must stay on the single FuncId with no VJP functions"
    );
    let f0 = FuncId(0);
    let mut flat_nc_entries = Vec::with_capacity(n * n);
    let mut flat_nw_entries = Vec::with_capacity(n * n);
    for i in 0..n {
        assert_eq!(jac_nc[i].len(), n);
        assert_eq!(jac_nw[i].len(), n);
        for j in 0..n {
            assert_eq!(jac_nc[i][j].0, j);
            assert_eq!(jac_nw[i][j].0, j);
            match *gnc.node(jac_nc[i][j].1) {
                Node::Call(o, _) => assert_eq!(gnc.output(o).0, f0),
                other => panic!("expected call onto single FuncId, got {other:?}"),
            }
            flat_nc_entries.push(jac_nc[i][j].1);
            flat_nw_entries.push(jac_nw[i][j].1);
        }
    }
    let inlined_nc = gnc.inline_all(&flat_nc_entries);
    for (k, (&a, &b)) in inlined_nc.iter().zip(&flat_nw_entries).enumerate() {
        assert_eq!(
            to_string(&gnc, a),
            to_string(&gnw, b),
            "inlined nonlinear Jacobian entry {k} differs from written-out form"
        );
    }
}

#[test]
fn call_passthrough_shortcuts_formal_params_but_not_globals() {
    let mut g: Graph<F64> = Graph::new();
    let a = g.sym("a");
    let x = g.sym("x");
    let xs = g.symbol_id("x");
    let global_s = g.symbol_id("g_ext");
    let f = {
        let mut sc = Scope::new(&mut g, "pass");
        let pa = sc.param("pa", ParamRole::Param);
        let px = sc.param("px", ParamRole::Free);
        let gl = sc.global(global_s);
        let out_param = sc.mul(pa, px);
        let out_global = sc.mul(gl, px);
        sc.close([
            (out_param, OutputRole::Plain),
            (out_global, OutputRole::Plain),
        ])
    };
    let calls = g.calls(f, &[0, 1], &[a, x]);
    let jac = sparse_jacobian(&mut g, &calls, &[xs]);
    assert_eq!(
        jac[0],
        vec![(0, a)],
        "derivative returning a formal parameter should resolve directly to the argument"
    );
    assert_eq!(jac[1].len(), 1);
    assert!(
        matches!(*g.node(jac[1][0].1), Node::Call(..)),
        "derivative returning a global symbol must not be shortcut as a formal parameter"
    );
}

#[test]
fn sparse_jacobian_nested_function_calls_avoid_vjp_explosion() {
    let n = 20usize;
    for nonlinear in [false, true] {
        let build_depth = |g: &mut Graph<F64>, depth: usize| -> (Vec<ExprId>, Vec<SymbolId>) {
            let a_syms: Vec<SymbolId> = (0..n * n).map(|k| g.symbol_id(&format!("a{k}"))).collect();
            let x_syms: Vec<SymbolId> = (0..n).map(|k| g.symbol_id(&format!("x{k}"))).collect();
            let a_exprs: Vec<ExprId> = a_syms.iter().map(|&s| g.symbol_expr(s)).collect();
            let x_exprs: Vec<ExprId> = x_syms.iter().map(|&s| g.symbol_expr(s)).collect();
            if depth == 0 {
                let y = (0..n)
                    .map(|i| {
                        let mut acc = g.zero();
                        for j in 0..n {
                            let prod = g.mul(a_exprs[i * n + j], x_exprs[j]);
                            acc = g.add(acc, prod);
                        }
                        if nonlinear {
                            g.sin(acc)
                        } else {
                            acc
                        }
                    })
                    .collect();
                return (y, x_syms);
            }
            let mut f = {
                let mut sc = Scope::new(g, "d1");
                let pa: Vec<ExprId> = (0..n * n)
                    .map(|k| sc.param(&format!("a{k}"), ParamRole::Param))
                    .collect();
                let px: Vec<ExprId> = (0..n)
                    .map(|k| sc.param(&format!("x{k}"), ParamRole::State { id: k as u32 }))
                    .collect();
                let outs: Vec<(ExprId, OutputRole)> = (0..n)
                    .map(|i| {
                        let mut acc = sc.zero();
                        for j in 0..n {
                            let prod = sc.mul(pa[i * n + j], px[j]);
                            acc = sc.add(acc, prod);
                        }
                        let val = if nonlinear { sc.sin(acc) } else { acc };
                        (val, OutputRole::Plain)
                    })
                    .collect();
                sc.close(outs)
            };
            for d in 2..=depth {
                let mut sc = Scope::new(g, &format!("d{d}"));
                let pa: Vec<ExprId> = (0..n * n)
                    .map(|k| sc.param(&format!("a{k}"), ParamRole::Param))
                    .collect();
                let px: Vec<ExprId> = (0..n)
                    .map(|k| sc.param(&format!("x{k}"), ParamRole::State { id: k as u32 }))
                    .collect();
                let mut inner_args = pa;
                inner_args.extend_from_slice(&px);
                let out_ids: Vec<u32> = (0..n as u32).collect();
                let vals = sc.calls(f, &out_ids, &inner_args);
                let outs: Vec<(ExprId, OutputRole)> =
                    vals.into_iter().map(|e| (e, OutputRole::Plain)).collect();
                f = sc.close(outs);
            }
            let mut call_args = a_exprs;
            call_args.extend_from_slice(&x_exprs);
            let out_ids: Vec<u32> = (0..n as u32).collect();
            let y = g.calls(f, &out_ids, &call_args);
            (y, x_syms)
        };

        let mut g0: Graph<F64> = Graph::new();
        let (y0, x0) = build_depth(&mut g0, 0);
        let jac0 = sparse_jacobian(&mut g0, &y0, &x0);

        for depth in [2, 3] {
            let mut gd: Graph<F64> = Graph::new();
            let (yd, xd) = build_depth(&mut gd, depth);
            let jacd = sparse_jacobian(&mut gd, &yd, &xd);
            assert_eq!(
                gd.n_funcs(),
                depth,
                "depth={depth} nonlinear={nonlinear} must not create per-row VJP functions"
            );
            let mut flat_d = Vec::with_capacity(n * n);
            let mut flat_0 = Vec::with_capacity(n * n);
            for i in 0..n {
                assert_eq!(jacd[i].len(), n);
                for j in 0..n {
                    assert_eq!(jacd[i][j].0, j);
                    flat_d.push(jacd[i][j].1);
                    flat_0.push(jac0[i][j].1);
                }
            }
            let inlined = gd.inline_all(&flat_d);
            for (k, (&a, &b)) in inlined.iter().zip(&flat_0).enumerate() {
                assert_eq!(
                    to_string(&gd, a),
                    to_string(&g0, b),
                    "depth={depth} nonlinear={nonlinear} entry {k} differs from written-out form"
                );
            }
        }
    }
}
