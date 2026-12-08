//! Numeric evaluation of expressions under symbol bindings: the roots
//! compiled to a [`Tape`] over the bound symbols and run once, so a value
//! cannot depend on which evaluator computed it. An unbound symbol is `NaN`,
//! as a missing input is for a tape.

use std::collections::HashMap;

use crate::tape::{Program, Tape};
use rsdag_graph::field::Field;
use rsdag_graph::graph::Graph;
use rsdag_graph::node::{ExprId, SymbolId};

/// The values of `roots` under the symbol bindings `env`; a symbol absent
/// from `env` is `NaN`. To see every node's value (a diagnostic locating the
/// first non-finite node, say), pass every id as a root: the lowest-index
/// non-finite value is the origin, since a node's operands have smaller ids.
pub fn eval<K: Field>(ctx: &Graph<K>, roots: &[ExprId], env: &HashMap<SymbolId, f64>) -> Vec<f64> {
    let (syms, inputs): (Vec<SymbolId>, Vec<f64>) = env.iter().map(|(&s, &v)| (s, v)).unzip();
    let tape = Tape::compile(ctx, roots, &syms, &crate::tape::Cache::new());
    let mut work = vec![0.0; tape.work_len()];
    let mut out = vec![0.0; tape.out_len()];
    tape.eval_into(&inputs, &mut work, &mut out);
    out
}
