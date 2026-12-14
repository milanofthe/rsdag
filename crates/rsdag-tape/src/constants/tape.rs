//! The tape compiler's and the dense kernels' thresholds ([`crate::tape`],
//! [`rsdag_graph::semantics`]): what fuses, batches or runs as a region. Time
//! only: a fused or batched form computes its parts' bits.

/// Row dots against one vector fuse into a `Gemv` from this many rows on.
pub(crate) const GEMV_MIN_ROWS: usize = 2;

/// Ops per function a native backend emits (`rsdag-jit` re-exports it as
/// its `CHUNK_OPS`). A chunk boundary costs nothing but the call, so the
/// size is a matter of parallel build granularity.
pub const CHUNK_OPS: u32 = 1024;

/// The ops that a piece of a region takes on, approximately. A piece is a
/// set of whole connected parts of the run, and its size is that of a
/// native chunk.
pub(crate) const PIECE_OPS: usize = CHUNK_OPS as usize;

/// A run of ops without a call becomes a region (see
/// [`Region`](crate::Region)) from this many ops on, which is two pieces.
pub(crate) const REGION_MIN_OPS: usize = 2 * PIECE_OPS;

/// The ops that a call of a bundle without a body
/// ([`ExternBundle::body`](crate::ExternBundle::body)) counts as, per
/// instance.
pub(crate) const OPAQUE_OPS: u64 = 1000;

/// A stretch of a dense kernel's operands of this many single values or
/// more, none of them placed yet, gets consecutive slots, so that the kernel
/// reads it in place. A shorter stretch is read where its values are.
pub(crate) const PLACE_MIN_RUN: usize = 4;

/// The parameter `T` of the order maintenance of the scheduler
/// (`tape::topo`), which follows Bender et al.
const ORDER_MAINTENANCE_T: f64 = 1.5;
/// The order maintenance relabels a range of `2^i` labels once the range
/// holds fewer elements than this constant to the power `i`. The constant
/// is `2 / T` with [`ORDER_MAINTENANCE_T`], so the allowed share of
/// occupied labels, `T^-i`, shrinks with the size of the range. The order
/// is the same whatever the labels are.
pub(crate) const ORDER_RELABEL_GROWTH: f64 = 2.0 / ORDER_MAINTENANCE_T;

/// The most operations a leaf function's body may have, counted in the graph
/// over its outputs other than derivatives, for its calls to be inlined into
/// their callers instead of batched. A batched call gathers the arguments of
/// each instance whatever its body, which costs more than a body of a few
/// operations. Measured on a Ryzen 9 5950X with 10000 instances of a
/// two-terminal body whose second output is the negated first, as the serial
/// main evaluation batched against inlined: bodies of 4 to 8 operations run
/// 5 to 9 times faster inlined in native code and 1.3 to 3.1 times faster in
/// the interpreter. A body of 10 operations runs 5.7 times faster inlined in
/// native code but 1.7 times slower in the interpreter, whose batched body
/// runs the instances side by side in its lanes.
pub(crate) const INLINE_MAX_OPS: usize = 8;

/// The argument values that one block of a batched call holds. The host
/// gathers the arguments of as many instances as fit (at least the
/// instances that the bundle runs side by side) into scratch of the thread,
/// runs them and takes the next block, so a call keeps no argument row per
/// instance. The results are those of all instances in one block.
/// Measured on a transient of 2400 instances of a PSP103 body of 340
/// arguments, as the time relative to all instances in one block, blocks
/// of 256 values take 1.05, blocks of 4096 values take 1.02 and blocks of
/// 65536 values take 1.00.
pub const CALL_BLOCK_VALUES: usize = 65536;

/// The outputs that one block of
/// [`write_outputs`](crate::tape::write_outputs) copies. A program with more
/// outputs than this copies them in blocks on the installed pool.
pub(crate) const OUTPUT_BLOCK: usize = 8192;

/// The instances that a batched call of an interpreted body runs side by
/// side in the lanes of one pass over its ops (`Tape::main_batch`). The
/// call runs blocks of sixteen while more than eight instances are left,
/// and the spare lanes of the last such block stay idle. Fewer instances
/// run in a block of eight, four or two, and a single one runs alone. A
/// pass costs the dispatch of each op once for the whole block, and the
/// narrower blocks keep the slots of the lanes in the near caches.
/// Measured on a Ryzen 9 9900X as the time per instance in the main phases
/// relative to one instance at a time, a PSP103 body of nine instances
/// takes 0.15 in one block of sixteen, a BSIM4 body of four instances takes
/// 0.17 in a block of four, and of two instances 0.31 in a block of two. A
/// block of sixty-four is slower than a block of sixteen. `eval_many` of a
/// tape without a call or a kernel runs its instances in the same blocks.
/// Measured on an EPYC-Milan virtual machine on one thread with 1024
/// instances of the `rsdag_synth` programs of 123 to 61208 ops and of a
/// device body of 115 ops, the blocks take 0.25 to 0.81 of the time per
/// instance of one instance at a time. Fixed blocks of thirty-two take 0.91
/// to 1.06 of the time of blocks of sixteen, and blocks of sixty-four take
/// 0.78 to 0.91 on the synthetic programs but 1.28 on the device body.
pub(crate) const LANES_WIDE: usize = 16;
/// See [`LANES_WIDE`].
pub(crate) const LANES_MID: usize = 8;
/// See [`LANES_WIDE`].
pub(crate) const LANES_NARROW: usize = 4;
/// See [`LANES_WIDE`].
pub(crate) const LANES_PAIR: usize = 2;
