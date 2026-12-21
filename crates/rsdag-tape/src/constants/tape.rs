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
/// ([`Bundle::body`](crate::Bundle::body)) counts as, per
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
/// call runs blocks of sixteen while more than eight instances are left.
/// Fewer instances run in a block of eight, four or two, and a single one
/// runs alone. A pass costs the dispatch of each op once for the whole
/// block, and the narrower blocks keep the slots of the lanes in the near
/// caches. The spare lanes of a block that is not full hold copies of its
/// last instance. `eval_many` runs the same blocks, but in a block that is
/// not full a function call, a reduction and a dot product run over the
/// instances only, and only the inputs of the spare lanes are copied; the
/// ops whose lanes vectorise, integer powers and the inline unary ops run
/// over all lanes. The copies keep the values the vectorised ops compute
/// on, and with them the time of a batch, independent of what the thread's
/// scratch held before: on the Threadripper pinned to one core (21 to 31
/// rounds), spare lanes left holding subnormals made a BJT body take 1.29
/// to 1.40 times as long at 5 of 8 and 9 of 16 instances, a 115-op program
/// 1.06 to 1.11 and a PSP103 body 1.00; with the copies every such ratio is
/// 1.00. Batched bodies do not bound their lane-by-lane ops: compiled
/// apart, the bounded block took 1.04 to 1.05 of main on the BSIM4 bodies
/// at 9 of 16 instances and 1.02 to 1.03 at 3 of 4 (21 rounds), while the
/// same blocks through the unbounded code took 0.96, with the cause in the
/// generated code not found.
///
/// The rule rests on the cost of a pass, measured on a Threadripper 9980X
/// pinned to a preferred core at 4.65 to 5.3 GHz, three rounds. Per op, a
/// pass costs a part that does not depend on the block size (0.6 to 0.7 ns
/// on chains of additions and multiplications) and a part per lane: 0.22 to
/// 0.25 ns for an addition or a multiplication, 1.1 for an exponential, 1.3
/// for a logarithm, which vectorise, and 6.7 for a sine, 5.0 for a
/// hyperbolic tangent, 6.9 for a sum of four and 3.4 for a dot product of
/// two, which run lane by lane. Moving an instance's values in and out of a
/// block takes about 0.6 ns per value. A spare lane of a lane-by-lane op
/// therefore costs about as much as the op once more in a second pass, and
/// a spare lane of a vectorised op a fraction of it. Relative to blocks of
/// the next size whose spare lanes compute every op, exact blocks of
/// sixteen, eight, four, two and one take a median of 1.91 times as long
/// (up to 3.5) on the PSP103, BSIM4 and BJT bodies at three to fifteen
/// odd instances, where the last instance runs alone at the full cost of a
/// pass, but 0.56 to 0.88 times on programs dominated by sums and dot
/// products at nine and eleven instances. Blocks of the next size whose
/// spare lanes skip the lane-by-lane ops take a median of 1.00 times the
/// better of the two over 741 rows of 57 programs from two to twenty-four
/// instances (10 to 90 percent of the rows 0.90 to 1.08, which is the
/// spread of full blocks, where the code is the same).
/// Measured on a Ryzen 9 9900X as the time per instance in the main phases
/// relative to one instance at a time, a PSP103 body of nine instances
/// takes 0.15 in one block of sixteen, a BSIM4 body of four instances takes
/// 0.17 in a block of four, and of two instances 0.31 in a block of two. A
/// block of sixty-four is slower than a block of sixteen. `eval_many` of a
/// tape without a call or a kernel runs its instances in the same blocks
/// where its ops outnumber the inputs it reads and the outputs it writes.
/// On one thread of the Threadripper pinned to one core (seven interleaved
/// rounds with a byte copy of the binary, the median of the per-round
/// ratios), the blocks take 0.64 to 0.85 of the time per instance of one
/// instance at a time at two to 1024 instances of the `rsdag_synth`
/// programs of 123 to 558 ops, 0.30 to 0.61 from 2913 ops on, and 0.12 to
/// 0.55 on the BJT, BSIM4 and PSP103 bodies of SANE's circuits. A program
/// of 7 ops that reads 8 inputs and writes 4 outputs took 1.21 and 1.10 in
/// blocks at two and three instances and runs one instance at a time; one
/// of 17 ops took 0.96. On an EPYC-Milan virtual machine with 1024
/// instances, fixed blocks of thirty-two take 0.91 to 1.06 of the time of blocks of sixteen, and
/// blocks of sixty-four take 0.78 to 0.91 on the synthetic programs but
/// 1.28 on a device body.
pub(crate) const LANES_WIDE: usize = 16;
/// See [`LANES_WIDE`].
pub(crate) const LANES_MID: usize = 8;
/// See [`LANES_WIDE`].
pub(crate) const LANES_NARROW: usize = 4;
/// See [`LANES_WIDE`].
pub(crate) const LANES_PAIR: usize = 2;

/// Maximum byte size of a flat interpreter instruction (`Code`, `u8` subcode,
/// and four `u32` fields).
pub(crate) const INS_MAX_BYTES: usize = 20;

/// Operand count of the inlined three-operand sum and product opcodes (`Sum3`
/// and `Prod3`) in the flat interpreter stream.
pub(crate) const TRIPLE_ARITY: u32 = 3;

/// Scalar operations (multiply and add) counted per multiply-accumulate in
/// `Gemv`, `Gemm` and `Dot`.
pub(crate) const OPS_PER_MAC: usize = 2;
