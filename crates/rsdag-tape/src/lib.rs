//! The tape compiler and interpreter of `rsdag-graph` graphs: a flat
//! instruction stream with its kernels, function bodies run per instance in
//! batches, the prolog split, specialization over choices and parameter
//! bindings, the adaptive program, and stages on a lent pool.

pub mod adaptive;
pub mod choices;
pub mod constants;
pub mod eval;
pub mod parallel;
pub mod tape;
pub mod variant;

pub use adaptive::{Adaptive, Compiler, Episode, Policy, Session, Stats};
pub use choices::ChoicePolicy;
pub use eval::eval;
pub use tape::{
    BackendCache, BodyBackend, BodyCompiler, Bundle, Cache, Guards, Lowered, NoTrace, ParamSelects,
    Program, Region, SpecializedTape, Submit, Tape, TapeBody, TraceSink,
};
