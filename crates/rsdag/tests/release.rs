//! The passes over a graph and the tape compiler keep their tables on the
//! thread between runs, as large as the largest graph they ran on.
//! [`rsdag::scratch::release`] gives them back.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rsdag::{Graph, SymbolId, Tape, F64};

thread_local!(static LIVE: Cell<isize> = const { Cell::new(0) });

fn moved(by: isize) {
    let _ = LIVE.try_with(|c| c.set(c.get() + by));
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        moved(l.size() as isize);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        moved(-(l.size() as isize));
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        moved(new as isize - l.size() as isize);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static A: Counting = Counting;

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
        let d = rsdag::differentiate(&mut g, sum, s);
        let tape = Tape::compile(&g, &[sum, d], &[s]);
        assert!(tape.n_ops() > TERMS);
        g.len()
    };
    let kept = LIVE.with(Cell::get);
    rsdag::scratch::release();
    let released = kept - LIVE.with(Cell::get);
    assert!(
        released >= (nodes * BYTES_OF_A_TABLE_PER_NODE) as isize,
        "a table of the passes holds two words per node of the graph: {released} bytes of {nodes} nodes"
    );
}
