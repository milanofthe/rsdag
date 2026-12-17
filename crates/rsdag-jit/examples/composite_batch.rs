//! Evaluation time of batched calls of a composite function that calls a leaf
//! function, compared against the same body written out at every instance
//! (issue #318).
//!
//!     cargo run --release -p rsdag-jit --example composite_batch

mod common;
use common::per_call;
use rsdag_graph::{ExprId, Graph, OutputRole, ParamRole, Scope, SymbolId, F64};
use rsdag_jit::NativeTape;
use rsdag_tape::{Cache, Program, Tape};

fn build(instances: usize, units: usize, called: bool) -> Tape {
    let mut g: Graph<F64> = Graph::new();
    let leaf = {
        let mut s = Scope::new(&mut g, "leaf");
        let v = s.param("v", ParamRole::State { id: 0 });
        let x = s.param("x", ParamRole::State { id: 1 });
        let c = s.param("c", ParamRole::State { id: 2 });
        let k = s.param("k", ParamRole::State { id: 3 });
        let cv = s.mul(c, v);
        let kx = s.mul(k, x);
        let sum = s.add(cv, kx);
        s.close([(sum, OutputRole::Plain)])
    };

    let f = called.then(|| {
        let mut s = Scope::new(&mut g, "body");
        let q: Vec<ExprId> = (0..4 * units)
            .map(|j| s.param(&format!("q{j}"), ParamRole::State { id: j as u32 }))
            .collect();
        let outs: Vec<(ExprId, OutputRole)> = (0..units)
            .map(|j| {
                let r = s.call(leaf, 0, &q[4 * j..4 * j + 4]);
                (r, OutputRole::Plain)
            })
            .collect();
        s.close(outs)
    });

    let n_in = 4 * units * instances;
    let mut xs = Vec::with_capacity(n_in);
    let mut syms: Vec<SymbolId> = Vec::with_capacity(n_in);
    for i in 0..n_in {
        let e = g.sym(&format!("x{i}"));
        let s = g.as_symbol(e).expect("a symbol");
        xs.push(e);
        syms.push(s);
    }

    let mut outs = Vec::with_capacity(units * instances);
    let out_indices: Vec<u32> = (0..units as u32).collect();
    for i in 0..instances {
        let q = &xs[4 * units * i..4 * units * (i + 1)];
        if let Some(f) = f {
            outs.extend(g.calls(f, &out_indices, q));
        } else {
            for j in 0..units {
                outs.push(g.call(leaf, 0, &q[4 * j..4 * j + 4]));
            }
        }
    }

    Tape::compile(&g, &outs, &syms, &Cache::new())
}

fn eval_inputs(n_in: usize) -> Vec<f64> {
    (0..n_in)
        .map(|i| ((i.wrapping_mul(2654435761) & 0xffff) as f64 + 1.0) / 65536.0)
        .collect()
}

fn check_equal(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: output length mismatch");
    if let Some((i, (x, y))) = a
        .iter()
        .zip(b)
        .enumerate()
        .find(|(_, (x, y))| x.to_bits() != y.to_bits())
    {
        panic!("{label}: mismatch at output {i}: {x:e} vs {y:e}");
    }
}

fn main() {
    let _run = common::Run::new("composite_batch");
    println!(
        "{:<9} {:>5}  {:>11} {:>11} {:>6} {:>7}  {:>11} {:>11} {:>6} {:>7}  {:>5}/{:<5}",
        "instances",
        "units",
        "int_flat_ns",
        "int_call_ns",
        "int_x",
        "int/ins",
        "nat_flat_ns",
        "nat_call_ns",
        "nat_x",
        "nat/ins",
        "ops_f",
        "ops_c"
    );

    for (instances, units) in [(1000, 1), (100, 10), (10, 100), (2, 500), (1, 1000)] {
        let flat = build(instances, units, false);
        let called = build(instances, units, true);
        let nat_flat = NativeTape::compile(&flat).expect("native flat");
        let nat_called = NativeTape::compile(&called).expect("native called");

        let ins = eval_inputs(4 * units * instances);
        let n_out = units * instances;
        let (mut wf, mut wc) = (vec![0.0; flat.work_len()], vec![0.0; called.work_len()]);
        let (mut of, mut oc) = (vec![0.0; n_out], vec![0.0; n_out]);
        let (mut nwf, mut nwc) = (
            vec![0.0; nat_flat.work_len()],
            vec![0.0; nat_called.work_len()],
        );
        let (mut nof, mut noc) = (vec![0.0; n_out], vec![0.0; n_out]);

        let t_if = per_call(|| flat.eval_into(&ins, &mut wf, &mut of)) * 1e9;
        let t_ic = per_call(|| called.eval_into(&ins, &mut wc, &mut oc)) * 1e9;
        let t_nf = per_call(|| nat_flat.eval_into(&ins, &mut nwf, &mut nof)) * 1e9;
        let t_nc = per_call(|| nat_called.eval_into(&ins, &mut nwc, &mut noc)) * 1e9;

        check_equal("interp", &of, &oc);
        check_equal("native_flat", &of, &nof);
        check_equal("native_called", &of, &noc);

        println!(
            "{instances:<9} {units:>5}  {t_if:>11.0} {t_ic:>11.0} {:>6.2} {:>7.1}  {t_nf:>11.0} {t_nc:>11.0} {:>6.2} {:>7.1}  {:>5}/{:<5}",
            t_ic / t_if,
            t_ic / instances as f64,
            t_nc / t_nf,
            t_nc / instances as f64,
            flat.n_ops(),
            called.n_ops()
        );
    }
}
