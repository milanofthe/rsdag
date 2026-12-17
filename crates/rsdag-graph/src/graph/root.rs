//! The root of a function's residuals as a function of the graph: a
//! quantity a model defines implicitly (the signals of an algebraic loop,
//! the internal node of a device), computed inside a program like any
//! other value.

use super::*;
use crate::func::Root;

/// Why a function has no root function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RootError {
    /// The function does not have as many parameters with the role `Free`
    /// as outputs with the role `Residual`, or has none.
    Unknowns { unknowns: usize, residuals: usize },
    /// The function reads symbols that are not its parameters, which a
    /// call of the root cannot pass.
    Globals,
}

impl std::fmt::Display for RootError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RootError::Unknowns {
                unknowns,
                residuals,
            } => write!(
                f,
                "a root needs as many Free parameters as Residual outputs, and at least one; \
                 the function has {unknowns} and {residuals}"
            ),
            RootError::Globals => {
                write!(f, "a root needs a function that reads only its parameters")
            }
        }
    }
}

impl std::error::Error for RootError {}

impl<K: Field> Graph<K> {
    /// The root of the residuals of `f` as a function `g` of this graph.
    ///
    /// `f` has `n` parameters with the role `Free`, the unknowns `z`, and
    /// `n` outputs with the role `Residual`. `g` takes the parameters of
    /// `f` in their order, where the argument at an unknown is its initial
    /// guess, followed by the absolute and the relative tolerance. Its
    /// outputs are the `n` unknowns, followed by the scaled residual
    /// `max_k |r_k| / (atol + rtol |z_k|)` at them.
    ///
    /// A call evaluates the residuals at the guess and, as long as the
    /// scaled residual is above 1 and fewer than `iterations` steps were
    /// taken, takes the Newton step `z <- z - (dr/dz)^-1 r` and evaluates
    /// them again. A scaled residual that is not at most 1, NaN included,
    /// says that the iteration did not arrive. The value of a call is the
    /// root up to its tolerance, so two guesses may give values that
    /// differ within it.
    ///
    /// The derivative of a call follows from the implicit function
    /// theorem, `dz/dp = -(dr/dz)^-1 dr/dp` at the root. It is zero for the
    /// guess and the tolerances, and the scaled residual has none.
    pub fn root(&mut self, f: FuncId, iterations: u32) -> Result<FuncId, RootError> {
        let func = self.func(f);
        let unknowns: Box<[u32]> = (func.param_roles().iter().enumerate())
            .filter(|(_, r)| matches!(r, ParamRole::Free))
            .map(|(k, _)| k as u32)
            .collect();
        let residuals: Box<[u32]> = (func.output_roles().iter().enumerate())
            .filter(|(_, r)| matches!(r, OutputRole::Residual { .. }))
            .map(|(k, _)| k as u32)
            .collect();
        if unknowns.len() != residuals.len() || unknowns.is_empty() {
            return Err(RootError::Unknowns {
                unknowns: unknowns.len(),
                residuals: residuals.len(),
            });
        }
        if !self.globals(f).is_empty() {
            return Err(RootError::Globals);
        }
        let func = self.func(f);
        let (m, n) = (func.params().len(), unknowns.len());
        let name = format!("{}#root{iterations}", func.name());
        let mut roles = func.param_roles().to_vec();
        roles.extend([ParamRole::Param; 2]);
        let params: Vec<SymbolId> = (0..m + 2)
            .map(|i| self.symbol_id(&format!("{name}.${i}")))
            .collect();
        let args: Vec<ExprId> = params[..m].iter().map(|&s| self.symbol_expr(s)).collect();
        let r = self.calls(f, &residuals, &args);
        let mut program = r.clone();
        for &rk in &r {
            for &u in unknowns.iter() {
                program.push(crate::autodiff::differentiate(self, rk, params[u as usize]));
            }
        }
        let root = Root {
            f,
            iterations,
            unknowns,
            residuals,
            program: program.into(),
        };
        let outputs = (0..=n as u32).map(|k| (Output::Slot(k), OutputRole::Plain));
        Ok(self.define(&name, params, &roles, Body::Root(root), outputs))
    }

    /// The point a call of the root function `g` stands for: the unknowns
    /// it computes, calls of `g` over the call's arguments, and the
    /// argument list of a call of its function there, the call's arguments
    /// with the unknowns in place of their guesses.
    pub(crate) fn root_point(&mut self, g: FuncId, ctx: u32, l: ArgList) -> (Vec<ExprId>, ArgList) {
        let root = self.func(g).root().expect("a root function");
        let (f, unknowns) = (root.f, root.unknowns.clone());
        let z: Vec<ExprId> = (0..unknowns.len() as u32)
            .map(|k| self.call_list_in(g, k, ctx, l))
            .collect();
        let mut args = self.site_args(ctx, l).into_owned();
        args.truncate(self.func(f).params().len());
        for (&u, &zk) in unknowns.iter().zip(&z) {
            args[u as usize] = zk;
        }
        (z, self.intern_args(&args))
    }
}
