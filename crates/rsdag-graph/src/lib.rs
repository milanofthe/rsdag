//! A hash-consed expression DAG over free symbols and exact or floating
//! constants: functions and their calls, scatters, symbolic differentiation,
//! roles and modules, and the reference semantics of every op. The tape
//! compiler that evaluates a graph is `rsdag-tape`.

pub mod autodiff;
pub mod constants;
pub mod coo;
pub mod display;
pub mod dot;
pub mod extern_fn;
pub mod field;
pub mod func;
pub mod graph;
pub mod module;
pub mod node;
pub mod nonlinearity;
pub mod role;
pub mod scope;
pub mod scratch;
pub mod semantics;
mod simd;
pub(crate) mod transform;

pub use autodiff::{affine_in, differentiate, gradient, sparse_jacobian, vjp, SparseRows};
pub use coo::{transpose_rows, Coo};
pub use display::to_string;
pub use extern_fn::{ExternBundle, Instances, Rows};
pub use field::{Field, F64};
pub use func::{FuncId, Function, Output, OutputId, Root};
pub use graph::{Arg, Bound, Graph, Placement, RootError, NO_ENTRY};
pub use module::{IdMap, Module, ModuleError, ScatterData, ScatterPart, MODULE_VERSION};
pub use node::{
    ArgList, BinOp, CmpOp, ConstId, Elementary, ExprId, Node, Operands, ReduceOp, ScatterId,
    SymbolId, UnaryOp,
};
pub use nonlinearity::{nonlinearity_of, Degree, Nonlinearity, UnarySet};
/// The exact constant field (feature `exact`).
#[cfg(feature = "exact")]
pub use num_rational::BigRational;
pub use role::{Crossing, OutputRole, ParamRole, Signature};
pub use scope::Scope;
pub use transform::{pin, substitute, substitute_with};
