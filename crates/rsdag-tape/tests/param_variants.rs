//! A body that branches on its parameters runs each binding's variant: the
//! selects the binding decides resolved to their arms, the outputs and the
//! derivatives bit for bit the full body's, through bindings that flip the
//! branches.

#[path = "common/mod.rs"]
pub mod common;
use common::{identical, sym, Circuit};

use rsdag_graph::{CmpOp, ExprId, FuncId, Graph, OutputRole, ParamRole, Scope, F64};
use rsdag_tape::variant::VariantPolicy;
use rsdag_tape::Program;
use rsdag_tape::{BodyBackend, Tape};

fn transcendental_chain(g: &mut Graph<F64>, x: ExprId, n: usize, c: f64) -> ExprId {
    let mut y = x;
    for i in 0..n {
        let k = g.konst_f64(c + 0.01 * i as f64);
        let t = g.tanh(y);
        y = g.mul(k, t);
    }
    y
}

/// `f(v, p, q)`, `p` and `q` parameters: a polarity switch between two
/// heavy arms, a level switch on `q`, and a select whose condition reads
/// the state (no binding decides it).
pub fn device(g: &mut Graph<F64>) -> FuncId {
    let (v, vs) = sym(g, "dev.v");
    let (p, ps) = sym(g, "dev.p");
    let (q, qs) = sym(g, "dev.q");
    let zero = g.zero();
    let one = g.one();
    let pos = g.cmp(CmpOp::Gt, p, zero);
    let a = transcendental_chain(g, v, 30, 0.9);
    let b = transcendental_chain(g, v, 30, 1.1);
    let pa = g.mul(p, a);
    let arm = g.select(pos, pa, b);
    let lvl = g.cmp(CmpOp::Gt, q, one);
    let vp = g.mul(v, p);
    let lev = g.select(lvl, vp, v);
    let on = g.cmp(CmpOp::Gt, v, zero);
    let vv = g.mul(v, v);
    let st = g.select(on, vv, zero);
    let s0 = g.add(arm, lev);
    let o0 = g.add(s0, st);
    let tv = g.tanh(v);
    let pv = g.mul(vv, p);
    let o1 = g.select(pos, pv, tv);
    let mut s = Scope::new(g, "dev");
    s.param(vs, ParamRole::State { id: 0 });
    s.param(ps, ParamRole::Param);
    s.param(qs, ParamRole::Param);
    s.close([(o0, OutputRole::Plain), (o1, OutputRole::Plain)])
}

/// `n` instances, each `f(x_i, p_i, q_i)`, both outputs summed.
pub fn circuit(n: usize) -> Circuit {
    common::circuit(n, device, &["p", "q"])
}

/// The inputs: states `t`-shifted, parameters by `binding` (one sign per
/// instance flips its polarity, the level alternates).
pub fn inputs(n: usize, t: f64, binding: u32) -> Vec<f64> {
    (0..n)
        .flat_map(|i| {
            let flip = (binding >> (i % 8)) & 1 == 1;
            let p = if flip { -0.7 } else { 0.4 + 0.01 * i as f64 };
            let q = if (i + binding as usize).is_multiple_of(3) {
                2.0
            } else {
                0.5
            };
            [t + 0.1 * i as f64 - 0.3, p, q]
        })
        .collect()
}

/// Whether `body` runs per-binding variants: only such a body has tapes
/// of its own for a backend to make.
pub fn runs_variants(body: &rsdag_tape::Bundle) -> bool {
    (body.body()).is_some_and(|b| b.with_backend(&BodyBackend::default()).is_some())
}

/// The variant an instance of `body` runs once its prolog ran on `pure`:
/// the last value of its state.
pub fn variant_of(body: &dyn rsdag_graph::ExternBundle, pure: &[f64]) -> f64 {
    let mut state = vec![f64::NAN; body.state_len()];
    let mut work = vec![0.0; body.work_len()];
    body.prolog_into(pure, &mut work, &mut state);
    state[body.state_len() - 1]
}

#[test]
fn a_parameter_branching_body_runs_its_variants() {
    for n in [1usize, 12] {
        let c = circuit(n);
        let split =
            Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
        let whole = Tape::compile(&c.g, &c.roots, &c.syms, &rsdag_tape::Cache::new());
        assert!(runs_variants(&split.bundles()[0]), "the body runs variants");
        let mut w = vec![0.0; split.work_len()];
        let mut got = vec![0.0; split.out_len()];
        let (mut ww, mut want) = (Vec::new(), Vec::new());
        for binding in [0u32, 0b1010_0101, 0xff, 0] {
            split.eval_prolog_into(&inputs(n, 0.0, binding), &mut w);
            for t in [0.0, 0.5, -1.25] {
                let ins = inputs(n, t, binding);
                split.eval_main_into(&ins, &mut w, &mut got);
                whole.eval(&ins, &mut ww, &mut want);
                assert!(identical(&got, &want), "{n} at {binding:#x}, t = {t}");
            }
        }
    }
}

#[test]
fn a_prolog_builds_its_variant_where_nothing_runs_in_the_background() {
    let c = circuit(1);
    let tape = Tape::compile_split(&c.g, &c.roots, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let body = tape.bundles()[0].clone();
    let off = (body.body().expect("a tape body"))
        .with_backend(&BodyBackend {
            variants: Some(VariantPolicy {
                enabled: false,
                ..VariantPolicy::default()
            }),
            ..BodyBackend::default()
        })
        .expect("a body with variants");
    for pure_p_and_q in [[0.4, 2.0], [-0.7, 0.5]] {
        assert_ne!(variant_of(&*body, &pure_p_and_q), 0.0, "built at once");
        assert_eq!(variant_of(&*off, &pure_p_and_q), 0.0, "off, the full body");
    }
}

#[test]
fn derivatives_through_the_variants_are_the_full_bodys() {
    let n = 12;
    let mut c = circuit(n);
    let jac = rsdag_graph::sparse_jacobian(&mut c.g, &c.roots, &c.syms);
    let entries: Vec<ExprId> = jac.iter().flat_map(|r| r.iter().map(|&(_, e)| e)).collect();
    let split = Tape::compile_split(&c.g, &entries, &c.syms, &c.pure, &rsdag_tape::Cache::new());
    let whole = Tape::compile(&c.g, &entries, &c.syms, &rsdag_tape::Cache::new());
    let mut w = vec![0.0; split.work_len()];
    let mut got = vec![0.0; split.out_len()];
    let (mut ww, mut want) = (Vec::new(), Vec::new());
    for binding in [0u32, 0x5a, 0] {
        split.eval_prolog_into(&inputs(n, 0.0, binding), &mut w);
        let ins = inputs(n, 0.25, binding);
        split.eval_main_into(&ins, &mut w, &mut got);
        whole.eval(&ins, &mut ww, &mut want);
        assert!(identical(&got, &want), "at {binding:#x}");
    }
}

#[test]
fn a_decided_prolog_select_stays_in_the_state() {
    let mut g: Graph<F64> = Graph::new();
    let (v, vs) = sym(&mut g, "dev.v");
    let (p, ps) = sym(&mut g, "dev.p");
    let (q, qs) = sym(&mut g, "dev.q");
    let zero = g.zero();
    let pos = g.cmp(CmpOp::Gt, p, zero);
    let s = g.select(pos, q, p);
    let heavy = transcendental_chain(&mut g, v, 40, 0.9);
    let o = g.mul(heavy, s);
    let mut s = Scope::new(&mut g, "dev");
    s.param(vs, ParamRole::State { id: 0 });
    s.param(ps, ParamRole::Param);
    s.param(qs, ParamRole::Param);
    let f = s.close([(o, OutputRole::Plain)]);
    let (mut roots, mut syms, mut pure) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..4 {
        let (x, xs) = sym(&mut g, &format!("x{i}"));
        let (pp, pps) = sym(&mut g, &format!("p{i}"));
        let (qq, qqs) = sym(&mut g, &format!("q{i}"));
        syms.extend([xs, pps, qqs]);
        pure.extend([false, true, true]);
        roots.push(g.call(f, 0, &[x, pp, qq]));
    }
    let split = Tape::compile_split(&g, &roots, &syms, &pure, &rsdag_tape::Cache::new());
    let whole = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    let reads = split.bundles()[0].main_reads().expect("reads some");
    assert_eq!(
        reads,
        vec![0],
        "the body reads the state v alone per evaluation, not p or q"
    );
    let body = split.bundles()[0].body().expect("a tape body").body();
    let ps = body
        .param_selects(&[false, true, true])
        .expect("a decided select");
    for pattern in [[true], [false]] {
        let variant = body.decide(&ps, &pattern);
        assert_eq!(variant.main_reads(), vec![0], "{pattern:?}");
    }
    let ins = |t: f64| -> Vec<f64> {
        (0..4)
            .flat_map(|i| {
                [
                    t + 0.1 * i as f64,
                    if i % 2 == 0 { 0.5 } else { -0.5 },
                    2.0 + i as f64,
                ]
            })
            .collect()
    };
    let mut w = vec![0.0; split.work_len()];
    let mut got = vec![0.0; split.out_len()];
    let (mut ww, mut want) = (Vec::new(), Vec::new());
    split.eval_prolog_into(&ins(0.0), &mut w);
    for t in [0.0, 0.3] {
        split.eval_main_into(&ins(t), &mut w, &mut got);
        whole.eval(&ins(t), &mut ww, &mut want);
        assert!(identical(&got, &want), "t = {t}: {got:?} vs {want:?}");
    }
}

/// The allocations of main phases of a binding on the program `backend`
/// makes of the circuit's tape, once a prolog ran, `settle` ran what it
/// sent to the background, and a second prolog took that up.
pub fn main_phase_allocations(
    backend: impl FnOnce(Tape) -> Box<dyn Program>,
    settle: impl Fn(),
) -> usize {
    let n = 12;
    let c = circuit(n);
    let program = backend(Tape::compile_split(
        &c.g,
        &c.roots,
        &c.syms,
        &c.pure,
        &rsdag_tape::Cache::new(),
    ));
    let ins = inputs(n, 0.5, 0b1010_0101);
    let mut w = vec![0.0; program.work_len()];
    let mut out = vec![0.0; program.out_len()];
    program.eval_prolog_into(&ins, &mut w);
    settle();
    program.eval_prolog_into(&ins, &mut w);
    common::allocs::after_a_warm_up(5, || program.eval_main_into(&ins, &mut w, &mut out))
}

#[test]
fn the_main_phase_of_a_binding_does_not_allocate() {
    assert_eq!(main_phase_allocations(|t| Box::new(t), || ()), 0);
}
