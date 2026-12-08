//! Every number the tape's behavior depends on, in one place: the tuning
//! values, thresholds and limits, which decide how a program runs but not
//! what it computes. The contract every backend reproduces to the bit is
//! the graph's ([`rsdag_graph::constants::contract`]).

mod parallel;
mod specialize;
mod tape;

pub use parallel::*;
pub(crate) use specialize::*;
pub use tape::*;
