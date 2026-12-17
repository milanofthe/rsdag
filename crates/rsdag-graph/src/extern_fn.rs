//! External multi-output bodies behind extern functions.
//!
//! An extern function (see [`Graph::define_extern_func`](crate::graph::Graph::define_extern_func))
//! has no expressions for its outputs: each output is a slot of an
//! [`ExternBundle`], and a [`Node::Call`](crate::node::Node::Call) to it is
//! evaluated by calling the bundle. A tape of `rsdag-tape` does that, so a
//! device template body or an externally compiled model plugs in here.
//!
//! The trait is object-safe and shared as `Arc<dyn ExternBundle>`, so an
//! external body survives `Graph` mutation and crosses thread boundaries with
//! the per-thread tapes that evaluate it.

/// A multi-output body shared by several opaque operators.
///
/// A multi-output body typically produces many correlated outputs at once: a
/// device's terminal currents and the entries of its Jacobian. Computing them
/// in one call (the shared interior runs once) is the whole point of
/// compilation, so the outputs of one extern function are slots of a single
/// `ExternBundle`. The compiled tape calls the bundle once per distinct
/// argument list and scatters its outputs to every call that reads one.
pub trait ExternBundle: Send + Sync {
    /// Number of outputs this bundle writes.
    fn n_outputs(&self) -> usize;

    /// Scratch values [`call_into`](Self::call_into) needs; `0` for a bundle
    /// that keeps none (an opaque body with its own state, a native one).
    fn work_len(&self) -> usize {
        0
    }

    /// Whether the calls of this bundle run one at a time, in the order of
    /// the program that calls them, on the thread that evaluates it: a body
    /// whose result depends on the calls before it (a random number, a
    /// state of its own) or that runs code that two threads may not enter
    /// at once needs this. A tape runs such a call on its own and never in
    /// a stage, and in the main phase also where its arguments are
    /// parameters, so that every evaluation calls it. The body of a
    /// function has no calls, because a function that calls others is
    /// compiled into the program that calls it.
    fn ordered(&self) -> bool {
        false
    }

    /// Evaluate all outputs from the arguments (`args`, one value per
    /// boundary input, in input order) into `out` ([`n_outputs`](Self::n_outputs)
    /// values), over a work buffer the caller owns: nothing allocated and
    /// nothing hidden in a thread-local.
    fn call_into(&self, args: &[f64], work: &mut [f64], out: &mut [f64]);
}
