//! Every number the bindings' behavior depends on, in one place. Time and
//! text only: what a traced program computes is rsdag's.

/// Node budget of a tracer's `repr`: an expression written out as a tree
/// past this prints as its id and the bound instead.
pub const REPR_NODES: usize = 200;

/// Most paths through the branches of a function that `Scope.trace` runs,
/// and with it the most conditions on one path, because every condition
/// that a run takes adds a path. A loop whose count depends on a traced
/// value has no finite number of paths, and `n` independent branches have
/// `2^n`, so the bound is what ends such a trace. Ten independent branches
/// are within it, and their trace takes 13 ms (measured: 1024 runs of
/// 1.1 us each and 1023 joins of ten values of 12 us each).
pub const TRACE_PATHS: usize = 1024;

/// Programs from this many ops on release the GIL while they run; below,
/// releasing and retaking it costs more than the evaluation.
pub const DETACH_OPS: usize = 256;

/// Worker threads of the pool the bindings lend to the evaluations until
/// `rsdag.set_threads` sets another count, `0` for one per logical core:
/// a stage or a batch runs on as many of them as its work is worth, so
/// small programs stay on the calling thread whatever the count.
pub const DEFAULT_THREADS: usize = 0;

/// Relative step of the central differences that give the derivatives of
/// an extern function made without a Jacobian: argument `x` moves by
/// `h = FINITE_DIFFERENCE_STEP * max(|x|, 1)` up and down, and a derivative
/// is the difference of the two values over the distance
/// `(x + h) - (x - h)` that the rounded arguments have. Its error is the
/// truncation `h^2 |f'''| / 6` plus the rounding `eps |f| / h` of two values
/// that are each within `eps |f|`. The sum is least at
/// `h = (3 eps |f| / |f'''|)^(1/3)`, which is `(3 eps)^(1/3)` for a function
/// on the scale of its argument, and its least value is
/// `1.04 eps^(2/3) |f|^(2/3) |f'''|^(1/3)`, 3.8e-11 at unit scale. Measured
/// over 601 points in [-3, 3] for sin, exp, log(1 + x^2), x^3, tanh and
/// 1 / (1 + x^2), the error is at most 1.1e-10 of 1 + |f'| (exp at 3, where
/// the step grows with the argument) and has a median of 6e-12.
pub const FINITE_DIFFERENCE_STEP: f64 = 8.733476581980381e-6;
