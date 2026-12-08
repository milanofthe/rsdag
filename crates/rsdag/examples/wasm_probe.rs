//! Everything the crate does on one path, built for `wasm32-unknown-unknown`
//! by CI, which then checks the module imports nothing: a browser supplies
//! no host functions to a plain wasm module, so any import (a clock, a
//! random source) fails instantiation. The path runs under an rsprobe
//! context, which records with `--features rsprobe/on`.
//!
//!     cargo build --release -p rsdag --example wasm_probe --target wasm32-unknown-unknown --features exact,serde[,rsprobe/on]
//!     python3 scripts/wasm_imports.py target/wasm32-unknown-unknown/release/examples/wasm_probe.wasm

use rsdag::Program;
use std::hint::black_box;

use rsdag::{sparse_jacobian, Graph, Node, Tape, F64};

fn main() {
    let ctx = rsprobe::Context::new();
    let on = ctx.enter();
    let mut g: Graph<F64> = Graph::new();
    let x = g.sym("x");
    let Node::Symbol(xs) = *g.node(x) else {
        unreachable!()
    };
    let e = g.exp(x);
    let s = g.sin(e);
    let r = g.add(s, x);
    let jac = sparse_jacobian(&mut g, &[r], &[xs]);
    let tape = Tape::compile(&g, &[r, jac[0][0].1], &[xs], &rsdag::Cache::new());
    let (mut w, mut o) = (Vec::new(), Vec::new());
    tape.eval(&[black_box(0.5)], &mut w, &mut o);
    black_box(&o);
    #[cfg(feature = "serde")]
    black_box(g.to_module());
    drop(on);
    black_box(ctx.record().to_string());
}
