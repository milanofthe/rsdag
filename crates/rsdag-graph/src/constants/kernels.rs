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
