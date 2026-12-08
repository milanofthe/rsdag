//! The passes over a graph and the tape compiler keep their tables on the
//! thread between runs, as large as the largest graph they ran on.
//! [`rsdag_graph::scratch::release`] gives them back.

mod common;
use common::allocs::live_bytes;

use rsdag_graph::{Graph, SymbolId, F64};
use rsdag_tape::Tape;

#[test]
fn a_thread_gives_back_the_tables_of_its_passes() {
    const TERMS: usize = 20_000;
    const BYTES_OF_A_TABLE_PER_NODE: usize = 2 * std::mem::size_of::<u32>();
    let nodes = {
        let mut g: Graph<F64> = Graph::new();
        let x = g.sym("x");
        let mut sum = g.zero();
        for k in 0..TERMS {
            let c = g.konst_f64(1.0 + k as f64);
            let term = g.mul(c, x);
            let moved = g.sin(term);
            sum = g.add(sum, moved);
        }
        let s = SymbolId(0);
        let d = rsdag_graph::differentiate(&mut g, sum, s);
        let tape = Tape::compile(&g, &[sum, d], &[s], &rsdag_tape::Cache::new());
        assert!(tape.n_ops() > TERMS);
        g.len()
    };
    let kept = live_bytes();
    rsdag_graph::scratch::release();
    let released = kept - live_bytes();
    assert!(
        released >= (nodes * BYTES_OF_A_TABLE_PER_NODE) as isize,
        "a table of the passes holds two words per node of the graph: {released} bytes of {nodes} nodes"
    );
}
