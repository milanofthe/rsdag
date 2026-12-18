//! The kernels of the reference semantics ([`crate::semantics`]): their
//! blocking. Time only: the blocking changes neither the fold orders nor any
//! result.

/// The rows that a dense matrix-vector product takes at a time, each with
/// its own [`FOLD_LANES`](crate::constants::FOLD_LANES) accumulators. This
/// gives the core sixteen independent chains. Every row folds as its dot
/// product does.
pub const GEMV_ROW_BLOCK: usize = 4;

/// The rows of the left factor that a dense matrix-matrix product takes at
/// a time, against [`GEMM_COL_BLOCK`] columns of the right factor. This
/// gives twelve four-lane accumulators (48 scalar chains) that stay in the
/// 16 vector registers on x86-64 without spilling.
pub const GEMM_ROW_BLOCK: usize = 4;

/// See [`GEMM_ROW_BLOCK`].
pub const GEMM_COL_BLOCK: usize = 3;

/// Number of right-factor rows (columns of the right matrix) processed per
/// outer panel in [`gemm`](crate::semantics::gemm), keeping the active
/// panel of the right factor in L2 cache for large `n`.
pub const GEMM_COL_PANEL: usize = 96;
