//! Every number the bindings' behavior depends on, in one place. Time and
//! text only: what a traced program computes is rsdag's.

/// Node budget of a tracer's `repr`: an expression written out as a tree
/// past this prints as its id and the bound instead.
pub const REPR_NODES: usize = 200;

/// Programs from this many ops on release the GIL while they run; below,
/// releasing and retaking it costs more than the evaluation.
pub const DETACH_OPS: usize = 256;

/// Worker threads of the pool the bindings lend to the evaluations until
/// `rsdag.set_threads` sets another count, `0` for one per logical core:
/// a stage or a batch runs on as many of them as its work is worth, so
/// small programs stay on the calling thread whatever the count.
pub const DEFAULT_THREADS: usize = 0;
