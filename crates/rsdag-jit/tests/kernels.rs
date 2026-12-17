//! The native backend's kernels: the matrix-vector and matrix-matrix
//! products and the sums of a scatter, inputs read in place
//! and gathered slots, bit-identical to the interpreter.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::identical;

use rsdag_graph::{ExprId, Graph, Placement, SymbolId, F64};
use rsdag_jit::NativeTape;
use rsdag_tape::Program;
use rsdag_tape::Tape;

#[test]
fn the_gemv_kernel_matches_the_interpreter() {
    const INPUT_RUNS: u8 = 0;
    const BOTH_COMPUTED_AND_GATHERED: u8 = 1;
    const ONLY_THE_VECTOR_GATHERED: u8 = 2;
    for (n, m, computed) in [
        (8usize, 2usize, INPUT_RUNS),
        (40, 3, INPUT_RUNS),
        (12, 1, BOTH_COMPUTED_AND_GATHERED),
        (16, 2, ONLY_THE_VECTOR_GATHERED),
    ] {
        let mut g: Graph<F64> = Graph::new();
        let a: Vec<ExprId> = (0..n * n).map(|k| g.sym(&format!("a{k}"))).collect();
        let x: Vec<ExprId> = (0..n).map(|i| g.sym(&format!("x{i}"))).collect();
        let b: Vec<ExprId> = (0..n * m).map(|k| g.sym(&format!("b{k}"))).collect();
        let u: Vec<ExprId> = (0..m).map(|i| g.sym(&format!("u{i}"))).collect();
        let syms: Vec<SymbolId> = (0..(n * n + n + n * m + m) as u32).map(SymbolId).collect();
        let (a, x) = match computed {
            BOTH_COMPUTED_AND_GATHERED => {
                let a2 = a.iter().map(|&e| g.exp(e)).collect();
                let x2 = x.iter().map(|&e| g.sin(e)).collect();
                (a2, x2)
            }
            ONLY_THE_VECTOR_GATHERED => (a, x.iter().map(|&e| g.sin(e)).collect()),
            _ => (a, x),
        };
        let roots: Vec<ExprId> = (0..n)
            .map(|i| {
                let ax = g.dot(a[i * n..(i + 1) * n].to_vec(), x.clone());
                let bu = g.dot(b[i * m..(i + 1) * m].to_vec(), u.clone());
                g.add(ax, bu)
            })
            .collect();
        let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
        assert!(tape.dump().contains("Gemv"));
        let native = NativeTape::compile(&tape).expect("compile");
        let inputs: Vec<f64> = (0..syms.len())
            .map(|k| 0.03 * (k % 17) as f64 - 0.2)
            .collect();
        let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&inputs, &mut w1, &mut o1);
        native.eval(&inputs, &mut w2, &mut o2);
        assert!(identical(&o1, &o2), "n {n} computed {computed}");
    }
}

#[test]
fn the_gemm_kernel_matches_the_interpreter() {
    for (m, k, n, computed) in [
        (8usize, 5usize, 3usize, false),
        (33, 17, 6, false),
        (9, 4, 2, true),
    ] {
        let mut g: Graph<F64> = Graph::new();
        let a: Vec<ExprId> = (0..m * k).map(|i| g.sym(&format!("a{i}"))).collect();
        let b: Vec<ExprId> = (0..k * n).map(|i| g.sym(&format!("b{i}"))).collect();
        let syms: Vec<SymbolId> = (0..(m * k + k * n) as u32).map(SymbolId).collect();
        let (a, b) = if computed {
            let a2 = a.iter().map(|&e| g.exp(e)).collect();
            let b2 = b.iter().map(|&e| g.sin(e)).collect();
            (a2, b2)
        } else {
            (a, b)
        };
        let mut roots = Vec::new();
        for i in 0..m {
            for j in 0..n {
                let col: Vec<ExprId> = (0..k).map(|l| b[l * n + j]).collect();
                roots.push(g.dot(a[i * k..(i + 1) * k].to_vec(), col));
            }
        }
        let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
        assert!(tape.dump().contains("Gemm"), "{}", tape.dump());
        let native = NativeTape::compile(&tape).expect("compile");
        let inputs: Vec<f64> = (0..syms.len())
            .map(|i| 0.03 * (i % 17) as f64 - 0.2)
            .collect();
        let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        tape.eval(&inputs, &mut w1, &mut o1);
        native.eval(&inputs, &mut w2, &mut o2);
        assert!(identical(&o1, &o2), "m {m} k {k} n {n} computed {computed}");
    }
}

#[test]
fn the_sums_of_a_scatter_match_the_interpreter() {
    const ENTRIES: usize = 5;
    for instances in [3usize, 40] {
        let mut g: Graph<F64> = Graph::new();
        let f = common::exp_ln_device(&mut g, 2);
        let bound = g.bind(f, &[]);
        let (mut syms, mut pure, mut args, mut at) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..instances {
            let (x, xs) = common::sym(&mut g, &format!("x{}", i % 7));
            let (p, ps) = common::sym(&mut g, &format!("p{i}"));
            let moved = g.sin(x);
            args.extend([moved, p]);
            at.extend([(i % ENTRIES) as u32, ((3 * i + 1) % ENTRIES) as u32]);
            for (s, is_param) in [(xs, false), (ps, true)] {
                if !syms.contains(&s) {
                    syms.push(s);
                    pure.push(is_param);
                }
            }
        }
        let placement = Placement {
            bound,
            outs: &[0, 1],
            args: &args,
            at: &at,
        };
        let entries = g.scatter(ENTRIES, &[placement]);
        let doubled: Vec<ExprId> = entries.iter().map(|&e| g.add(e, e)).collect();
        let roots: Vec<ExprId> = entries.iter().chain(&doubled).copied().collect();
        let inputs: Vec<f64> = (0..syms.len())
            .map(|k| 0.03 * (k % 17) as f64 + 0.2)
            .collect();
        for tape in [
            Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new()),
            Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new()),
        ] {
            assert!(tape.dump().contains("Sums"));
            let native = NativeTape::compile(&tape).expect("compile");
            let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            tape.eval(&inputs, &mut w1, &mut o1);
            native.eval(&inputs, &mut w2, &mut o2);
            assert!(identical(&o1, &o2), "instances {instances}");
        }
    }
}

#[test]
fn the_plan_of_a_composite_function_matches_the_interpreter() {
    for sites in [2usize, 30] {
        let c = common::cells(sites, 5);
        let inputs: Vec<f64> = (0..c.syms.len())
            .map(|k| 0.2 + 0.03 * (k % 11) as f64)
            .collect();
        for tape in [
            Tape::compile(&c.g, &c.roots, &c.syms, &rsdag_tape::Cache::new()),
            Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new()),
        ] {
            let native = NativeTape::compile(&tape).expect("compile");
            let (mut w1, mut o1, mut w2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            tape.eval(&inputs, &mut w1, &mut o1);
            native.eval(&inputs, &mut w2, &mut o2);
            assert!(identical(&o1, &o2), "sites {sites}");
        }
    }
}
