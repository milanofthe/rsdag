//! The kernels of the reference semantics ([`crate::semantics`]): their
//! blocking, and what an op of interpreted code costs. Time only: the
//! blocking changes neither the fold orders nor any result.

/// The ns an op of interpreted code costs ([`rspool::Rate`]): a tape's own
/// ops, an interpreted body, and an extern bundle without a rate of its
/// own. Machine: an estimate, nothing measured at run time.
pub const INTERPRETED_NS_PER_OP: f32 = 5.0;

/// The rows that a dense matrix-vector product takes at a time, each with
/// its own [`FOLD_LANES`](crate::constants::FOLD_LANES) accumulators. This
/// gives the core sixteen independent chains. Every row folds as its dot
/// product does.
pub const GEMV_ROW_BLOCK: usize = 4;

/// The rows of the left factor that a dense matrix-matrix product takes at
/// a time, against [`GEMM_COL_BLOCK`] columns of the right factor. This
/// gives thirty-two independent accumulators and keeps six operand rows in
/// the near cache. Every entry folds as its dot product does.
pub const GEMM_ROW_BLOCK: usize = 4;

/// See [`GEMM_ROW_BLOCK`]. The kernels are written out for two.
pub const GEMM_COL_BLOCK: usize = 2;

/// The rows of the trailing matrix that the blocked elimination updates at
/// a time, as one product against the rows of the panel. Each entry is the
/// same dot product whatever the block.
pub const LU_TRAILING_ROWS: usize = 4;

/// Systems of at most this many unknowns and right-hand sides solve side
/// by side in a batch, four to a vector
/// ([`solve_batch_into`](crate::semantics::solve_batch_into) in `f64`);
/// the tape batches solves of these shapes only, larger ones gain nothing
/// from it.
pub const SOLVE_BATCH_MAX_N: usize = 16;

/// See [`SOLVE_BATCH_MAX_N`].
pub const SOLVE_BATCH_MAX_K: usize = 4;

/// Calls a macro with the sizes that the fixed eliminations are
/// instantiated for, `1` to [`SOLVE_BATCH_MAX_N`].
macro_rules! for_each_fixed_solve_size {
    ($m:ident) => {
        $m!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16)
    };
}
pub(crate) use for_each_fixed_solve_size;

macro_rules! count_sizes {
    ($($n:literal)*) => {
        [$($n),*].len()
    };
}
const _: () = assert!(for_each_fixed_solve_size!(count_sizes) == SOLVE_BATCH_MAX_N);
