//! A product `a * b^-k` whose power nothing else reads is the IEEE
//! quotient `a / b^k`, rounded once, in every backend: the interpreter, the
//! native code, and a body called by several instances (the interpreter's
//! blocks, the native lanes). The reference is the division itself, so a
//! quotient by `y^2` is the one by `y * y`. Two constants fold to their
//! quotient.

#[path = "../../rsdag-tape/tests/common/mod.rs"]
mod common;
use common::{same_bits, sym};

use rsdag_graph::{Graph, OutputRole, ParamRole, Scope, F64};
use rsdag_jit::{Lanes, NativeTape, Options};
use rsdag_tape::Program;
use rsdag_tape::Tape;

const PAIRS: [(f64, f64); 12] = [
    (3.0, 10.0),
    (-7.0, 3.0),
    (1e300, 1e-10),
    (1e-300, 1e10),
    (0.0, -2.0),
    (-0.0, 0.0),
    (1.5, 0.0),
    (f64::INFINITY, 3.0),
    (2.0, f64::INFINITY),
    (f64::NAN, 1.0),
    (5e-324, 0.5),
    (0.1, 0.7),
];

fn sample() -> Vec<(f64, f64)> {
    let (a, b) = PAIRS[0];
    assert_ne!(
        (a * (1.0 / b)).to_bits(),
        (a / b).to_bits(),
        "the first pair rounds differently as a product"
    );
    let mut s: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        f64::from_bits((s >> 12) | 0x3FF0_0000_0000_0000) - 1.5
    };
    let mut pairs = PAIRS.to_vec();
    pairs.extend((0..500).map(|_| (next() * 1e3, next())));
    pairs
}

#[test]
fn a_quotient_rounds_once_however_its_divisor_was_built() {
    let mut g: Graph<F64> = Graph::new();
    let (x, sx) = sym(&mut g, "x");
    let (y, sy) = sym(&mut g, "y");
    let q = g.div(x, y);
    let y2 = g.pow_i(y, 2);
    let by_power = g.div(x, y2);
    let yy = g.mul(y, y);
    let by_product = g.div(x, yy);
    let roots = [q, by_power, by_product];
    let tape = Tape::compile(&g, &roots, &[sx, sy], &rsdag_tape::Cache::new());
    let native = NativeTape::compile(&tape).expect("native code");
    let (mut w, mut o) = (Vec::new(), Vec::new());
    for (a, b) in sample() {
        let want = [a / b, a / (b * b), a / (b * b)];
        tape.eval(&[a, b], &mut w, &mut o);
        for (k, &v) in want.iter().enumerate() {
            assert!(same_bits(o[k], v), "interpreter, root {k} at {a:e}, {b:e}");
        }
        native.eval(&[a, b], &mut w, &mut o);
        for (k, &v) in want.iter().enumerate() {
            assert!(same_bits(o[k], v), "native, root {k} at {a:e}, {b:e}");
        }
    }
}

#[test]
fn a_quotient_in_a_body_rounds_once_in_blocks_and_lanes() {
    let mut g: Graph<F64> = Graph::new();
    let mut s = Scope::new(&mut g, "quotient");
    let a = s.param("a", ParamRole::State { id: 0 });
    let b = s.param("b", ParamRole::State { id: 1 });
    let q = s.div(a, b);
    let mut long = a;
    let longer_than_an_inlined_leaf = 16;
    for _ in 0..longer_than_an_inlined_leaf {
        let t = s.mul(long, b);
        long = s.add(t, a);
    }
    let f = s.close([(q, OutputRole::Plain), (long, OutputRole::Plain)]);
    let pairs = sample();
    let (mut roots, mut syms, mut x) = (Vec::new(), Vec::new(), Vec::new());
    for (k, &(va, vb)) in pairs.iter().enumerate() {
        let (ea, sa) = sym(&mut g, &format!("a{k}"));
        let (eb, sb) = sym(&mut g, &format!("b{k}"));
        roots.push(g.call(f, 0, &[ea, eb]));
        syms.extend([sa, sb]);
        x.extend([va, vb]);
    }
    let tape = Tape::compile(&g, &roots, &syms, &rsdag_tape::Cache::new());
    assert!(!tape.bundles().is_empty(), "the instances call the body");
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&x, &mut w, &mut o);
    for lanes in [Lanes::Never, Lanes::Always] {
        let opts = Options {
            lanes,
            ..Options::default()
        };
        let native = NativeTape::compile_opts(&tape, &opts, &[]).expect("native code");
        let (mut wn, mut on) = (Vec::new(), Vec::new());
        native.eval(&x, &mut wn, &mut on);
        for (k, &(va, vb)) in pairs.iter().enumerate() {
            let want = va / vb;
            assert!(same_bits(o[k], want), "interpreter {va:e} / {vb:e}");
            assert!(same_bits(on[k], want), "{lanes:?} {va:e} / {vb:e}");
        }
    }
}

#[test]
fn two_constants_fold_to_their_quotient() {
    let mut g: Graph<F64> = Graph::new();
    for (a, b) in sample() {
        if a == 0.0 || b == 0.0 || !a.is_finite() || !(a / b).is_finite() {
            continue;
        }
        let (ca, cb) = (g.konst_f64(a), g.konst_f64(b));
        let q = g.div(ca, cb);
        let got = g.const_f64(q).expect("a constant");
        assert!(same_bits(got, a / b), "{a:e} / {b:e}: {got:e}");
    }
}
