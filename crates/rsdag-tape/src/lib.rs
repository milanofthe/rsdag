//! The tape compiler and interpreter of `rsdag-graph` graphs: a flat
//! instruction stream with its kernels, function bodies run per instance in
//! batches, the prolog split, specialization over choices and parameter
//! bindings, the adaptive program, and stages on a lent pool.
//!
//! A tape groups consecutive calls that read nothing another one of them
//! writes into stages (see [`Tape::stages`]); every instance of every call
//! in a stage is a piece of work of its own. Where a pool is lent on the
//! calling thread ([`rspool::install`]), a stage runs on as many of its
//! threads as its work is worth: its ops at what an op of its bodies costs
//! (each body's [`Rate`](RuntimeBundle::rate)) against what a
//! section costs the pool. Either way an instance computes exactly what the
//! serial loop computes, so the results are the same bit for bit, whatever
//! the thread count. Both backends, the interpreter and the native code,
//! run stages so.

pub mod adaptive;
pub mod choices;
pub mod constants;
pub mod eval;
pub mod tape;
pub mod variant;

pub use adaptive::{Adaptive, Compiler, Episode, Policy, Session, Stats};
pub use choices::ChoicePolicy;
pub use eval::eval;
pub use tape::{
    spread_pure, BackendCache, BodyBackend, BodyCompiler, Bundle, Cache, Guards, Instances,
    Lowered, NoTrace, ParamSelects, Program, Region, Rows, RuntimeBundle, SpecializedTape, Submit,
    Tape, TapeBody, TraceSink,
};
