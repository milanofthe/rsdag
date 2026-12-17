//! The graph's analyses and differentiation ([`crate::graph`],
//! [`crate::autodiff`]).

/// The widest universe for which a set of the graph's data-flow analyses
/// is a bitset. A set over a wider universe is a sorted list. The value
/// affects time and memory only.
pub(crate) const BITS_MAX: usize = 4096;

/// Minimum cardinality at which a data-flow set promotes from a sorted list
/// to a bitset when all elements lie below [`BITS_MAX`]. Sparse sets stay
/// compact; denser sets switch to word-wise bit operations. The value
/// affects time and memory only.
pub(crate) const BITS_MIN_LEN: usize = 32;

/// Rows of this many touched unknowns and more are differentiated in
/// reverse mode, one adjoint sweep for the whole row; below it, forward
/// sweeps per unknown, shared by every row that touches it, are cheaper.
/// The two modes build a derivative as different expressions, so moving
/// the threshold can move a derivative's value by rounding.
pub const REVERSE_MIN_TOUCHED: usize = 16;

/// The factor 3 in the derivative of the cube root,
/// `d cbrt(a) = 1 / (3 cbrt(a)^2)`.
pub(crate) const CBRT_DEGREE: i64 = 3;

/// The size of a [`Node`](crate::node::Node) in bytes, which `node.rs`
/// asserts.
pub(crate) const NODE_BYTES: usize = 16;

/// Initial power-of-two bucket count for open-addressed arena index tables
/// ([`crate::graph::table::IndexTable`]). The value affects time and memory
/// only.
pub(crate) const INDEX_TABLE_MIN_CAP: usize = 16;

/// Numerator and denominator of the maximum load factor (`7 / 8 = 0.875`) for
/// open-addressed arena index tables before doubling. The values affect time
/// and memory only.
pub(crate) const INDEX_TABLE_LOAD_NUM: usize = 7;
pub(crate) const INDEX_TABLE_LOAD_DEN: usize = 8;

/// Minimum parameter count at which [`crate::Function`] builds a hash map for
/// formal-parameter lookup instead of scanning its parameter slice linearly.
/// The value affects time and memory only.
pub(crate) const PARAM_INDEX_MIN_LEN: usize = 16;
