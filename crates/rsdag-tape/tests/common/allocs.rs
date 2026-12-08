//! The allocator of every test that includes `common`: the system's,
//! counting the calling thread's allocations and live bytes. The counts are
//! the thread's because idle workers of a pool tidy their queues on their
//! own threads now and then, which a process-wide count would pick up.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

fn moved(calls: usize, bytes: isize) {
    let _ = CALLS.try_with(|c| c.set(c.get() + calls));
    let _ = LIVE.try_with(|c| c.set(c.get() + bytes));
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        moved(1, l.size() as isize);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        moved(0, -(l.size() as isize));
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        moved(1, new as isize - l.size() as isize);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static A: Counting = Counting;

pub fn live_bytes() -> isize {
    LIVE.with(Cell::get)
}

/// The allocations of `runs` calls of `f` after one call that warms its
/// buffers and caches up.
pub fn after_a_warm_up(runs: usize, mut f: impl FnMut()) -> usize {
    f();
    let before = CALLS.with(Cell::get);
    for _ in 0..runs {
        f();
    }
    CALLS.with(Cell::get) - before
}
