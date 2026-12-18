//! Python frontend: operator-overloading trace of a Python function into an
//! rsdag graph, then differentiation and compilation.
//!
//! A `Scope` owns a `Graph<F64>`; `Tracer` values are expression handles
//! into it and overload Python arithmetic, comparisons and the numpy ufunc
//! method protocol (an object array of tracers under `np.sin` calls each
//! element's `sin`), so plain numpy code traces without changes. A closed
//! trace is a `Program`: a tape run by the interpreter or, once compiled,
//! by native code. Derivatives are programs of their own
//! (`Scope::jacobian`, `Scope::gradient`). A program keeps its symbolic
//! form, so it composes: called with tracers inside another trace it is a
//! function of that trace's graph, called as one instance, and the program
//! traced around it is compiled as one (`Tape::compile`). `Dispatch` keeps a traced
//! function's programs by argument shapes; a call reads numpy arrays
//! through the buffer protocol and evaluates on per-thread buffers without
//! leaving Rust.
//!
//! The function layer is the Rust one: a parameter of a scope carries a
//! [`ParamRole`], `Scope::close` gives a `Function` whose outputs carry an
//! [`OutputRole`], and a function is called with tracers inside another
//! scope. A program's symbolic form is such a function. `Scope::extern_fn`
//! makes a Python callable that cannot be traced an extern function of the
//! graph, which every evaluation calls (see [`callable`]).
//!
//! A Python branch on a traced value is a select of the graph:
//! `Scope::trace` calls a function once per path through its branches and
//! joins the values of the runs with selects on the conditions. A run is a
//! `Path`: the conditions whose truth value it took, in their order, each
//! with the value it got. The first `next` of them are behind the run, the
//! others are given by the runs before it and still ahead. The scope keeps
//! the runs that are under way, the innermost last.

mod callable;
mod constants;

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use constants::{DEFAULT_THREADS, DETACH_OPS, REPR_NODES, TRACE_PATHS};
use pyo3::basic::CompareOp;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyAttributeError, PyBufferError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple};

use rsdag_graph::{
    BinOp, CmpOp, Crossing, Elementary, ExprId, FuncId, Graph, OutputRole, ParamRole, ReduceOp,
    SymbolId, UnaryOp, F64,
};
use rsdag_tape::{Program as _, Tape};

struct Traced {
    graph: RefCell<Graph<F64>>,
    cache: rsdag_tape::Cache,
    func_by_program_id: RefCell<HashMap<u64, FuncId>>,
    paths: RefCell<Vec<Path>>,
}

struct Path {
    taken: Vec<(ExprId, bool)>,
    next: usize,
}

impl Path {
    fn decided(&self, cond: ExprId) -> Option<bool> {
        (self.taken[..self.next].iter())
            .find(|&&(c, _)| c == cond)
            .map(|&(_, value)| value)
    }
}

type Shared = Rc<Traced>;

/// An open graph: hands out parameters as tracers and closes into functions
/// and programs.
#[pyclass(unsendable)]
pub struct Scope {
    g: Shared,
    inputs: Vec<SymbolId>,
    roles: Vec<ParamRole>,
}

/// [`Crossing`] under its name.
#[pyclass(name = "Crossing", eq, eq_int, frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PyCrossing {
    Either,
    Rising,
    Falling,
}

impl From<PyCrossing> for Crossing {
    fn from(c: PyCrossing) -> Crossing {
        match c {
            PyCrossing::Either => Crossing::Either,
            PyCrossing::Rising => Crossing::Rising,
            PyCrossing::Falling => Crossing::Falling,
        }
    }
}

impl From<Crossing> for PyCrossing {
    fn from(c: Crossing) -> PyCrossing {
        match c {
            Crossing::Either => PyCrossing::Either,
            Crossing::Rising => PyCrossing::Rising,
            Crossing::Falling => PyCrossing::Falling,
        }
    }
}

macro_rules! role_class {
    ($py:ident, $name:literal, $role:ident { $($variant:ident { $($field:ident: $t:ty),* }),* $(,)? }) => {
        #[doc = concat!("[`", stringify!($role), "`] under its name, variant by variant.")]
        #[pyclass(name = $name, eq, frozen, from_py_object)]
        #[derive(Clone, Copy, PartialEq)]
        pub enum $py {
            $($variant { $($field: $t),* }),*
        }

        impl From<$py> for $role {
            fn from(r: $py) -> $role {
                match r {
                    $($py::$variant { $($field),* } => $role::$variant { $($field: $field.into()),* }),*
                }
            }
        }

        impl From<$role> for $py {
            fn from(r: $role) -> $py {
                match r {
                    $($role::$variant { $($field),* } => $py::$variant { $($field: $field.into()),* }),*
                }
            }
        }

        #[pymethods]
        impl $py {
            fn __repr__(&self) -> String {
                format!(concat!($name, ".{:?}"), $role::from(*self))
            }
        }
    };
}

role_class!(PyParamRole, "ParamRole", ParamRole {
    Free {},
    Input { port: u32, elem: u32 },
    Param {},
    State { id: u32 },
    StateDot { id: u32 },
    Time {},
    Memory { slot: u32, offset: u32 },
    History { id: u32 },
    Noise { id: u32 },
    Rate { id: u32 },
});

role_class!(PyOutputRole, "OutputRole", OutputRole {
    Plain {},
    Output { port: u32, elem: u32 },
    StateDeriv { id: u32 },
    Residual { id: u32 },
    Charge { id: u32 },
    StateWrite { id: u32 },
    MemoryWrite { slot: u32, offset: u32 },
    Guard { id: u32, dir: PyCrossing },
    DelaySource { id: u32 },
    DelayTime { id: u32 },
    NoiseLevel { id: u32, elem: u32 },
    NoiseGain { id: u32, row: u32 },
    Rate { id: u32 },
    Observer { id: u32 },
    Limit { id: u32, elem: u32 },
    Derivative { of: u32, wrt: u32 },
});

/// An expression handle into a scope's graph.
#[pyclass(unsendable, skip_from_py_object)]
#[derive(Clone)]
pub struct Tracer {
    g: Shared,
    id: ExprId,
}

enum BinOut {
    Value(Tracer),
    NotImplemented,
}

impl<'py> IntoPyObject<'py> for BinOut {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            BinOut::Value(t) => Ok(Bound::new(py, t)?.into_any()),
            BinOut::NotImplemented => Ok(py.NotImplemented().into_bound(py)),
        }
    }
}

impl Tracer {
    fn wrap(&self, id: ExprId) -> Tracer {
        Tracer {
            g: self.g.clone(),
            id,
        }
    }
    fn operand_opt(&self, other: &Bound<'_, PyAny>) -> PyResult<Option<ExprId>> {
        if let Ok(t) = other.cast::<Tracer>() {
            let t = t.borrow();
            if !Rc::ptr_eq(&t.g, &self.g) {
                return Err(PyValueError::new_err("tracers from different scopes"));
            }
            return Ok(Some(t.id));
        }
        if let Ok(v) = other.extract::<f64>() {
            return Ok(Some(self.g.graph.borrow_mut().konst_f64(v)));
        }
        Ok(None)
    }
    fn operand(&self, other: &Bound<'_, PyAny>) -> PyResult<ExprId> {
        self.operand_opt(other)?.ok_or_else(|| unsupported(other))
    }
    fn unary(&self, op: UnaryOp) -> Tracer {
        let id = self.g.graph.borrow_mut().unary(op, self.id);
        self.wrap(id)
    }
    fn binary(
        &self,
        other: &Bound<'_, PyAny>,
        reflected: bool,
        f: impl FnOnce(&mut Graph<F64>, ExprId, ExprId) -> ExprId,
    ) -> PyResult<BinOut> {
        let Some(o) = self.operand_opt(other)? else {
            return Ok(BinOut::NotImplemented);
        };
        let (a, b) = if reflected {
            (o, self.id)
        } else {
            (self.id, o)
        };
        let id = f(&mut self.g.graph.borrow_mut(), a, b);
        Ok(BinOut::Value(self.wrap(id)))
    }
}

fn unsupported(other: &Bound<'_, PyAny>) -> PyErr {
    PyTypeError::new_err(format!(
        "unsupported operand for a traced value: {}",
        other
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_default()
    ))
}

fn too_many_paths() -> PyErr {
    PyValueError::new_err(format!(
        "the function has more than {TRACE_PATHS} paths through its branches, a loop whose count depends on a traced value is not traceable"
    ))
}

fn selected<'py>(
    join: &Bound<'py, PyAny>,
    cond: &Bound<'py, Tracer>,
    then: &Bound<'py, PyAny>,
    other: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if then.is(other) {
        return Ok(then.clone());
    }
    let sequence = then.get_type();
    let elementwise = (then.is_exact_instance_of::<PyList>()
        || then.is_exact_instance_of::<PyTuple>())
        && other.get_type().is(&sequence)
        && then.len()? == other.len()?;
    if !elementwise {
        return join.call1((cond, then, other));
    }
    let elements = (then.try_iter()?.zip(other.try_iter()?))
        .map(|(x, y)| selected(join, cond, &x?, &y?))
        .collect::<PyResult<Vec<_>>>()?;
    sequence.call1((elements,))
}

fn powf(g: &mut Graph<F64>, a: ExprId, b: ExprId) -> ExprId {
    g.binary(BinOp::Powf, a, b)
}

fn tree_fits_budget(g: &Graph<F64>, id: ExprId, budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    g.operands(id)
        .iter()
        .all(|&c| tree_fits_budget(g, c, budget))
}

const NUMPY_NAMES_DIFFERING_FROM_RSDAG: &[(&str, Elementary)] = &[
    ("arcsin", Elementary::Unary(UnaryOp::Asin)),
    ("arccos", Elementary::Unary(UnaryOp::Acos)),
    ("arctan", Elementary::Unary(UnaryOp::Atan)),
    ("arcsinh", Elementary::Unary(UnaryOp::Asinh)),
    ("arccosh", Elementary::Unary(UnaryOp::Acosh)),
    ("arctanh", Elementary::Unary(UnaryOp::Atanh)),
    ("log", Elementary::Unary(UnaryOp::Ln)),
    ("fabs", Elementary::Unary(UnaryOp::Abs)),
    ("absolute", Elementary::Unary(UnaryOp::Abs)),
    ("rint", Elementary::Unary(UnaryOp::Round)),
    ("gammaln", Elementary::Unary(UnaryOp::Lgamma)),
    ("gamma", Elementary::Unary(UnaryOp::Tgamma)),
    ("arctan2", Elementary::Binary(BinOp::Atan2)),
    ("fmod", Elementary::Binary(BinOp::Mod)),
    ("power", Elementary::Binary(BinOp::Powf)),
    ("maximum", Elementary::Max),
    ("minimum", Elementary::Min),
];

fn elementary_by_name(name: &str) -> Option<Elementary> {
    NUMPY_NAMES_DIFFERING_FROM_RSDAG
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, f)| f)
        .or_else(|| Elementary::from_name(name))
}

#[pyclass(unsendable)]
pub struct Method {
    t: Tracer,
    f: Elementary,
}

#[pymethods]
impl Method {
    #[pyo3(signature = (*args))]
    fn __call__(&self, args: &Bound<'_, PyTuple>) -> PyResult<Tracer> {
        let t = &self.t;
        let out = match (self.f, args.len()) {
            (Elementary::Unary(op), 0) => return Ok(t.unary(op)),
            (Elementary::Binary(BinOp::Powf), 1) => t.__pow__(&args.get_item(0)?, None)?,
            (Elementary::Binary(op), 1) => {
                t.binary(&args.get_item(0)?, false, |g, x, y| g.binary(op, x, y))?
            }
            (f @ (Elementary::Min | Elementary::Max), 1) => {
                let o = t.operand(&args.get_item(0)?)?;
                let id = t.g.graph.borrow_mut().elementary(f, &[t.id, o]);
                BinOut::Value(t.wrap(id))
            }
            (_, n) => {
                return Err(PyTypeError::new_err(format!(
                    "wrong number of arguments: {n}"
                )))
            }
        };
        match out {
            BinOut::Value(v) => Ok(v),
            BinOut::NotImplemented => Err(unsupported(&args.get_item(0)?)),
        }
    }
}

#[pymethods]
impl Tracer {
    /// The elementwise functions by name, under rsdag's and numpy's names.
    pub fn __getattr__(&self, name: &str) -> PyResult<Method> {
        let f = elementary_by_name(name).ok_or_else(|| {
            PyAttributeError::new_err(format!("'Tracer' object has no attribute '{name}'"))
        })?;
        Ok(Method { t: self.clone(), f })
    }
    /// The expression as text, or a summary when written out as a tree it
    /// would exceed [`REPR_NODES`] nodes (a shared subexpression is written
    /// once per use, so the text of a DAG can be exponential in its size).
    pub fn __repr__(&self) -> String {
        let g = self.g.graph.borrow();
        let mut budget = REPR_NODES;
        if tree_fits_budget(&g, self.id, &mut budget) {
            format!("Tracer({})", rsdag_graph::to_string(&g, self.id))
        } else {
            format!("Tracer(#{}, over {REPR_NODES} nodes)", self.id.0)
        }
    }
    fn __add__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, false, Graph::add)
    }
    fn __radd__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, true, Graph::add)
    }
    fn __sub__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, false, Graph::sub)
    }
    fn __rsub__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, true, Graph::sub)
    }
    fn __mul__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, false, Graph::mul)
    }
    fn __rmul__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, true, Graph::mul)
    }
    fn __truediv__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, false, Graph::div)
    }
    fn __rtruediv__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, true, Graph::div)
    }
    fn __floordiv__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, false, Graph::floordiv)
    }
    fn __rfloordiv__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, true, Graph::floordiv)
    }
    fn __mod__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, false, Graph::floormod)
    }
    fn __rmod__(&self, o: &Bound<'_, PyAny>) -> PyResult<BinOut> {
        self.binary(o, true, Graph::floormod)
    }
    fn __pow__(
        &self,
        o: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<BinOut> {
        match o.extract::<i64>() {
            Ok(n) => {
                let id = self.g.graph.borrow_mut().pow_i(self.id, n);
                Ok(BinOut::Value(self.wrap(id)))
            }
            Err(_) => self.binary(o, false, powf),
        }
    }
    fn __rpow__(
        &self,
        o: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<BinOut> {
        self.binary(o, true, powf)
    }
    fn __richcmp__(&self, o: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<BinOut> {
        let Some(o) = self.operand_opt(o)? else {
            return Ok(BinOut::NotImplemented);
        };
        let c = match op {
            CompareOp::Lt => CmpOp::Lt,
            CompareOp::Le => CmpOp::Le,
            CompareOp::Gt => CmpOp::Gt,
            CompareOp::Ge => CmpOp::Ge,
            CompareOp::Eq => CmpOp::Eq,
            CompareOp::Ne => CmpOp::Ne,
        };
        let id = self.g.graph.borrow_mut().cmp(c, self.id, o);
        Ok(BinOut::Value(self.wrap(id)))
    }
    fn __neg__(&self) -> Tracer {
        let id = self.g.graph.borrow_mut().neg(self.id);
        self.wrap(id)
    }
    fn __pos__(&self) -> Tracer {
        self.clone()
    }
    fn __abs__(&self) -> Tracer {
        self.unary(UnaryOp::Abs)
    }
    fn __floor__(&self) -> Tracer {
        self.unary(UnaryOp::Floor)
    }
    fn __ceil__(&self) -> Tracer {
        self.unary(UnaryOp::Ceil)
    }
    fn __trunc__(&self) -> Tracer {
        self.unary(UnaryOp::Trunc)
    }
    /// The truth value of a condition is the decision of the run of
    /// `Scope::trace` that takes it: the value that the path gives, or true
    /// for a condition that no run has taken at this place. A constant has
    /// its own truth value, and a condition that the run or a run around it
    /// decided before keeps that value.
    fn __bool__(&self) -> PyResult<bool> {
        if let Some(value) = self.g.graph.borrow().const_f64(self.id) {
            return Ok(value != 0.0);
        }
        let mut paths = self.g.paths.borrow_mut();
        if let Some(value) = paths.iter().rev().find_map(|path| path.decided(self.id)) {
            return Ok(value);
        }
        let Some(path) = paths.last_mut() else {
            return Err(PyTypeError::new_err(
                "a traced value has a truth value only in a function that Scope.trace calls, use rsdag.where",
            ));
        };
        let value =
            match path.taken.get(path.next) {
                Some(&(cond, value)) if cond == self.id => value,
                Some(_) => return Err(PyValueError::new_err(
                    "the function takes other branches in a second run with the same truth values",
                )),
                None if path.taken.len() == TRACE_PATHS => return Err(too_many_paths()),
                None => {
                    path.taken.push((self.id, true));
                    true
                }
            };
        path.next += 1;
        Ok(value)
    }
    fn __float__(&self) -> PyResult<f64> {
        Err(PyTypeError::new_err(
            "a traced value cannot be converted to float during tracing",
        ))
    }
    /// numpy's ufuncs with a tracer among their arguments (NEP 13). The
    /// package answers with its own functions for `sign`, `heaviside`, the
    /// extrema and the comparisons, for which numpy's loops over objects
    /// take the truth value of a comparison, which a traced value does not
    /// have. Every other ufunc runs numpy's loop over objects, which calls
    /// the operators and the methods of the tracers.
    #[pyo3(signature = (ufunc, method, *inputs, **kwargs))]
    fn __array_ufunc__<'py>(
        &self,
        py: Python<'py>,
        ufunc: &Bound<'py, PyAny>,
        method: &Bound<'py, PyAny>,
        inputs: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        py.import("rsdag")?
            .getattr("_array_ufunc")?
            .call1((ufunc, method, inputs, kwargs))
    }
    /// numpy's functions with a tracer among their arguments (NEP 18):
    /// `where` and `clip` are the functions of the package, every other one
    /// is numpy's own implementation.
    fn __array_function__<'py>(
        &self,
        py: Python<'py>,
        func: &Bound<'py, PyAny>,
        _types: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyAny>> {
        py.import("rsdag")?
            .getattr("_array_function")?
            .call1((func, args, kwargs))
    }
    /// `cond != 0 ? self : other` (the select node).
    pub fn select(&self, cond: &Bound<'_, PyAny>, other: &Bound<'_, PyAny>) -> PyResult<Tracer> {
        let c = self.operand(cond)?;
        let o = self.operand(other)?;
        let id = self.g.graph.borrow_mut().select(c, self.id, o);
        Ok(self.wrap(id))
    }
    /// The index of the expression in the graph of its scope. The graph holds
    /// every expression once, so two tracers of one scope have the same index
    /// exactly if they are the same expression.
    #[getter]
    pub fn id(&self) -> u32 {
        self.id.0
    }
    /// The expression as text.
    pub fn expr(&self) -> String {
        rsdag_graph::to_string(&self.g.graph.borrow(), self.id)
    }
}

#[pymethods]
impl Scope {
    #[new]
    fn new() -> Self {
        Scope {
            g: Rc::new(Traced {
                graph: RefCell::new(Graph::new()),
                cache: rsdag_tape::Cache::new(),
                func_by_program_id: RefCell::default(),
                paths: RefCell::default(),
            }),
            inputs: Vec::new(),
            roles: Vec::new(),
        }
    }
    /// A new positional input: a parameter with the role `Free`.
    #[pyo3(signature = (name = None))]
    pub fn input(&mut self, name: Option<&str>) -> Tracer {
        self.param(PyParamRole::Free {}, name)
    }
    /// A new parameter with its role. The parameters keep the order they
    /// were asked for, which is the order of a program's inputs and of a
    /// call's arguments.
    #[pyo3(signature = (role, name = None))]
    pub fn param(&mut self, role: PyParamRole, name: Option<&str>) -> Tracer {
        let k = self.inputs.len();
        let mut g = self.g.graph.borrow_mut();
        let name = name
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("in{k}"));
        let s = g.symbol_id(&name);
        let e = g.symbol_expr(s);
        self.inputs.push(s);
        self.roles.push(role.into());
        drop(g);
        Tracer {
            g: self.g.clone(),
            id: e,
        }
    }
    /// Close a function over `outputs`, each a tracer or a number, alone
    /// (the role `Plain`) or in a pair with its `OutputRole`. The function
    /// takes the parameters `params` of this scope in the order given, all
    /// of them when omitted; an output may read only those.
    #[pyo3(signature = (outputs, params = None, name = None))]
    pub fn close(
        &self,
        outputs: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
        name: Option<&str>,
    ) -> PyResult<Function> {
        let mut closed = Vec::new();
        for o in outputs.try_iter()? {
            let o = o?;
            closed.push(match o.extract::<(Bound<'_, PyAny>, PyOutputRole)>() {
                Ok((value, role)) => (self.output_id(&value)?, role.into()),
                Err(_) => (self.output_id(&o)?, OutputRole::Plain),
            });
        }
        let params = match params {
            None => self.params(),
            Some(given) => {
                let g = self.g.graph.borrow();
                let mut params = Vec::new();
                for p in given.try_iter()? {
                    let p = p?;
                    let declared = (p.cast::<Tracer>().ok())
                        .filter(|t| Rc::ptr_eq(&t.borrow().g, &self.g))
                        .and_then(|t| g.as_symbol(t.borrow().id))
                        .and_then(|s| self.inputs.iter().position(|&x| x == s));
                    let k = declared.ok_or_else(|| {
                        PyValueError::new_err("params takes parameters of this scope")
                    })?;
                    params.push((self.inputs[k], self.roles[k]));
                }
                params
            }
        };
        Ok(Function {
            sym: self.define(name.unwrap_or("function"), &params, &closed)?,
        })
    }
    /// `func` as a function of this scope that is not traced: a call with
    /// tracers or numbers is one tracer, or a list of `n_outputs` tracers,
    /// and every evaluation of a program that reads one calls
    /// `func(*floats)`, which returns a float or a sequence of `n_outputs`
    /// floats. The derivatives come from `jacobian(*floats)`, an
    /// `n_outputs` by `n_inputs` matrix, or from central differences of
    /// `func` without it, and only a program that reads one computes them.
    /// With `wrt`, a list of input indices, the Jacobian has one column for
    /// each of these inputs in their order, and the derivatives with respect
    /// to the other inputs come from central differences.
    /// A program that reads a second derivative is refused.
    #[pyo3(name = "extern", signature = (func, n_inputs, n_outputs = 1, jacobian = None, wrt = None))]
    pub fn extern_fn(
        &self,
        func: &Bound<'_, PyAny>,
        n_inputs: usize,
        n_outputs: usize,
        jacobian: Option<&Bound<'_, PyAny>>,
        wrt: Option<Vec<usize>>,
    ) -> PyResult<Extern> {
        if n_outputs == 0 {
            return Err(PyValueError::new_err("an extern function has an output"));
        }
        let mut g = self.g.graph.borrow_mut();
        let f = callable::define(&mut g, func, jacobian, wrt, n_inputs, n_outputs)?;
        Ok(Extern {
            g: self.g.clone(),
            f,
            n_out: n_outputs,
        })
    }
    /// The value of `func(*args)` with the branches of the function as
    /// selects. The function is called once per path through its branches:
    /// the truth value of a traced value is true in the first run that
    /// takes it, and each later run repeats the decisions of the run before
    /// it up to the last one that was true and takes that one as false. The
    /// values of the runs are joined with selects on the conditions in the
    /// order in which the runs took them, lists and tuples of one length
    /// element by element, arrays and scalars with `rsdag.where`. A function with more than [`TRACE_PATHS`] paths, such
    /// as one with a loop whose count depends on a traced value, is refused.
    #[pyo3(signature = (func, *args))]
    pub fn trace<'py>(
        &self,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let wrap = func.py().import("rsdag")?.getattr("_wrap_trace_arg")?;
        let wrapped = PyTuple::new(
            func.py(),
            args.iter()
                .map(|arg| wrap.call1((arg,)))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        let mut runs = Vec::new();
        let mut taken = Vec::new();
        loop {
            if runs.len() == TRACE_PATHS {
                return Err(too_many_paths());
            }
            self.g.paths.borrow_mut().push(Path { taken, next: 0 });
            let value = func.call1(&wrapped);
            let path = (self.g.paths.borrow_mut().pop()).expect("the path pushed before the call");
            let value = value?;
            if path.next < path.taken.len() {
                return Err(PyValueError::new_err(
                    "the function takes fewer branches in a second run with the same truth values",
                ));
            }
            taken = path.taken.clone();
            runs.push((path.taken, value));
            while taken.last().is_some_and(|&(_, value)| !value) {
                taken.pop();
            }
            match taken.last_mut() {
                Some(last) => last.1 = false,
                None => break,
            }
        }
        let join = func.py().import("rsdag")?.getattr("where")?;
        self.joined(&join, &runs, 0)
    }
    /// A constant of this scope.
    pub fn constant(&self, v: f64) -> Tracer {
        let id = self.g.graph.borrow_mut().konst_f64(v);
        Tracer {
            g: self.g.clone(),
            id,
        }
    }
    /// Number of inputs handed out.
    pub fn n_inputs(&self) -> usize {
        self.inputs.len()
    }
    /// Close the scope over `outputs` into a program. With `pure`, an
    /// iterable of pure input indices or a boolean mask of length `n_inputs`,
    /// operations that depend only on pure inputs are scheduled into a prolog
    /// prefix evaluated by `Evaluation.prolog()`.
    #[pyo3(signature = (outputs, pure = None))]
    pub fn compile(
        &self,
        outputs: &Bound<'_, PyAny>,
        pure: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Program> {
        let ids = self.output_ids(outputs)?;
        let pure = self.parse_pure_mask(pure)?;
        self.program(&ids, pure.as_deref())
    }
    /// The Jacobian `d outputs / d inputs[wrt]` as a program with
    /// `len(outputs) * len(wrt)` outputs (row-major); `wrt` are input
    /// indices (all inputs when empty). With `pure`, parameter-pure
    /// operations are scheduled into the prolog prefix.
    #[pyo3(signature = (outputs, wrt = vec![], pure = None))]
    pub fn jacobian(
        &self,
        outputs: &Bound<'_, PyAny>,
        wrt: Vec<usize>,
        pure: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Program> {
        let ids = self.output_ids(outputs)?;
        let wrt = self.wrt_symbols(&wrt)?;
        let pure = self.parse_pure_mask(pure)?;
        let mut g = self.g.graph.borrow_mut();
        let zero = g.zero();
        let rows = rsdag_graph::sparse_jacobian(&mut g, &ids, &wrt);
        let cols = wrt.len();
        let mut flat = vec![zero; ids.len() * cols];
        for (i, row) in rows.into_iter().enumerate() {
            let dst = &mut flat[i * cols..(i + 1) * cols];
            for (j, e) in row {
                dst[j] = e;
            }
        }
        drop(g);
        self.program(&flat, pure.as_deref())
    }
    /// The Jacobian `d outputs / d inputs[wrt]` in its nonzeros: a program
    /// whose outputs are the structurally nonzero entries, row by row in
    /// ascending columns, with that pattern (`Program.pattern`).
    /// With `include_values=True`, the function values precede the Jacobian
    /// entries on the same tape. The pattern describes only the Jacobian.
    /// With `pure`, parameter-pure operations are scheduled into the prolog
    /// prefix.
    #[pyo3(signature = (outputs, wrt = vec![], *, include_values = false, pure = None))]
    pub fn sparse_jacobian(
        &self,
        outputs: &Bound<'_, PyAny>,
        wrt: Vec<usize>,
        include_values: bool,
        pure: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Program> {
        let ids = self.output_ids(outputs)?;
        let wrt = self.wrt_symbols(&wrt)?;
        let pure = self.parse_pure_mask(pure)?;
        let jac = rsdag_graph::Coo::jacobian(&mut self.g.graph.borrow_mut(), &ids, &wrt);
        let roots = if include_values {
            let mut roots = ids;
            roots.extend(jac.vals);
            roots
        } else {
            jac.vals
        };
        let mut p = self.program(&roots, pure.as_deref())?;
        p.sparse_jacobian_pattern = Some((jac.rows, jac.cols));
        Ok(p)
    }
    /// The gradient of one scalar output with respect to `inputs[wrt]`
    /// (reverse mode; all inputs when empty). With `pure`, parameter-pure
    /// operations are scheduled into the prolog prefix.
    #[pyo3(signature = (output, wrt = vec![], pure = None))]
    pub fn gradient(
        &self,
        output: &Tracer,
        wrt: Vec<usize>,
        pure: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Program> {
        if !Rc::ptr_eq(&output.g, &self.g) {
            return Err(PyValueError::new_err("tracer from another scope"));
        }
        let wrt = self.wrt_symbols(&wrt)?;
        let pure = self.parse_pure_mask(pure)?;
        let mut g = self.g.graph.borrow_mut();
        let grad = rsdag_graph::gradient(&mut g, output.id, &wrt);
        drop(g);
        self.program(&grad, pure.as_deref())
    }
    /// Number of nodes in the graph.
    pub fn n_nodes(&self) -> usize {
        self.g.graph.borrow().len()
    }
}

impl Scope {
    fn params(&self) -> Vec<(SymbolId, ParamRole)> {
        (self.inputs.iter().copied())
            .zip(self.roles.iter().copied())
            .collect()
    }

    fn define(
        &self,
        name: &str,
        params: &[(SymbolId, ParamRole)],
        outputs: &[(ExprId, OutputRole)],
    ) -> PyResult<Arc<Symbolic>> {
        let mut g = self.g.graph.borrow_mut();
        let mut s = rsdag_graph::Scope::new(&mut g, name);
        for &(x, role) in params {
            s.param(x, role);
        }
        let f = s.close(outputs.iter().copied());
        if g.func(f).params().len() != params.len() {
            return Err(PyValueError::new_err(
                "an output reads a parameter that params does not list",
            ));
        }
        let mut graph = Graph::new();
        let func = graph.import(&g, f, &mut Default::default());
        Ok(Arc::new(Symbolic {
            graph,
            func,
            program_id: NEXT_PROGRAM.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }))
    }

    fn parse_pure_mask(&self, pure: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<bool>>> {
        let Some(pure) = pure else {
            return Ok(None);
        };
        let items = items(pure)?;
        if items.is_empty() {
            return Ok(None);
        }
        let n_in = self.inputs.len();
        let all_bool = items.iter().all(is_bool_item);
        if all_bool {
            if items.len() != n_in {
                return Err(PyValueError::new_err(format!(
                    "pure mask has length {}, expected {n_in}",
                    items.len()
                )));
            }
            let mask: Vec<bool> = items
                .iter()
                .map(|item| item.is_truthy())
                .collect::<PyResult<_>>()?;
            return Ok(mask.iter().any(|&p| p).then_some(mask));
        }
        if items.iter().any(is_bool_item) {
            return Err(PyTypeError::new_err(
                "pure takes either a boolean mask or integer input indices, not both",
            ));
        }
        let mut mask = vec![false; n_in];
        for item in &items {
            let idx: isize = item.extract()?;
            if idx < 0 || (idx as usize) >= n_in {
                return Err(PyValueError::new_err(format!(
                    "pure input index {idx} out of range for {n_in} inputs"
                )));
            }
            mask[idx as usize] = true;
        }
        Ok(Some(mask))
    }

    fn program(&self, roots: &[ExprId], pure: Option<&[bool]>) -> PyResult<Program> {
        if callable::reads_a_second_derivative(&self.g.graph.borrow(), roots) {
            return Err(PyValueError::new_err(
                "the program reads a second derivative of an extern function, which has first derivatives only",
            ));
        }
        let outputs: Vec<(ExprId, OutputRole)> =
            roots.iter().map(|&e| (e, OutputRole::Plain)).collect();
        let symbolic = self
            .define("program", &self.params(), &outputs)
            .expect("a program takes every parameter of its scope");
        let g = self.g.graph.borrow();
        let tape = match pure {
            Some(mask) => Tape::compile_split(&g, roots, &self.inputs, mask, &self.g.cache),
            None => Tape::compile(&g, roots, &self.inputs, &self.g.cache),
        };
        Ok(Program::new(tape, self.inputs.len(), roots.len(), symbolic))
    }

    fn joined<'py>(
        &self,
        join: &Bound<'py, PyAny>,
        runs: &[(Vec<(ExprId, bool)>, Bound<'py, PyAny>)],
        depth: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (taken, value) = &runs[0];
        if runs.len() == 1 {
            return Ok(value.clone());
        }
        let cond = Tracer {
            g: self.g.clone(),
            id: taken[depth].0,
        };
        let split = runs.partition_point(|(taken, _)| taken[depth].1);
        let then = self.joined(join, &runs[..split], depth + 1)?;
        let other = self.joined(join, &runs[split..], depth + 1)?;
        selected(join, &Bound::new(join.py(), cond)?, &then, &other)
    }

    fn wrt_symbols(&self, wrt: &[usize]) -> PyResult<Vec<SymbolId>> {
        if wrt.is_empty() {
            return Ok(self.inputs.clone());
        }
        wrt.iter()
            .map(|&k| {
                self.inputs
                    .get(k)
                    .copied()
                    .ok_or_else(|| PyValueError::new_err(format!("input index {k} out of range")))
            })
            .collect()
    }
    fn output_ids(&self, outputs: &Bound<'_, PyAny>) -> PyResult<Vec<ExprId>> {
        outputs.try_iter()?.map(|o| self.output_id(&o?)).collect()
    }
    fn output_id(&self, o: &Bound<'_, PyAny>) -> PyResult<ExprId> {
        if let Ok(t) = o.cast::<Tracer>() {
            let t = t.borrow();
            if !Rc::ptr_eq(&t.g, &self.g) {
                return Err(PyValueError::new_err("tracer from another scope"));
            }
            Ok(t.id)
        } else if let Ok(v) = o.extract::<f64>() {
            Ok(self.g.graph.borrow_mut().konst_f64(v))
        } else {
            Err(PyTypeError::new_err("outputs must be tracers or numbers"))
        }
    }
}

/// A function of the graph: parameters with roles, outputs with roles,
/// called with tracers inside a scope.
#[pyclass(frozen)]
pub struct Function {
    sym: Arc<Symbolic>,
}

#[pymethods]
impl Function {
    /// One instance of the function inside a trace: `args` are its
    /// parameters in order, tracers of that trace or numbers; the result is
    /// one tracer per output. The function comes into a graph once, however
    /// often it is called there; a function it calls comes along.
    #[pyo3(signature = (*args))]
    fn __call__(&self, args: &Bound<'_, PyTuple>) -> PyResult<Vec<Tracer>> {
        self.sym.call(args)
    }
    #[getter]
    fn name(&self) -> String {
        self.sym.function().name().to_string()
    }
    #[getter]
    fn param_roles(&self) -> Vec<PyParamRole> {
        let roles = self.sym.function().param_roles().iter();
        roles.map(|&r| r.into()).collect()
    }
    #[getter]
    fn output_roles(&self) -> Vec<PyOutputRole> {
        let roles = self.sym.function().output_roles().iter();
        roles.map(|&r| r.into()).collect()
    }
    /// For each output, the indices of the parameters it reads.
    fn reads(&self) -> Vec<Vec<u32>> {
        let all: Vec<u32> = (0..self.sym.function().params().len() as u32).collect();
        let reads = (self.sym.graph).reads(self.sym.func, rsdag_graph::graph::Through::Reads, &all);
        reads.iter().map(|r| r.to_vec()).collect()
    }
}

/// A compiled function: the tape, evaluated by the interpreter or, after
/// `compile_native()`, by the native backend.
#[pyclass(frozen)]
pub struct Program {
    tape: Tape,
    native: std::sync::OnceLock<rsdag_jit::NativeTape>,
    n_in: usize,
    n_out: usize,
    effective_ops: usize,
    prolog_ops: usize,
    main_ops: usize,
    has_extern: bool,
    sparse_jacobian_pattern: Option<(Vec<usize>, Vec<usize>)>,
    symbolic: Arc<Symbolic>,
}

struct Symbolic {
    graph: Graph<F64>,
    func: FuncId,
    program_id: u64,
}

static NEXT_PROGRAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Symbolic {
    fn function(&self) -> &rsdag_graph::Function {
        self.graph.func(self.func)
    }

    fn call(&self, args: &Bound<'_, PyTuple>) -> PyResult<Vec<Tracer>> {
        let (n_in, n_out) = (
            self.function().params().len(),
            self.function().outputs().len(),
        );
        let (g, ids) = call_arguments(args, n_in, None)?;
        let f = *g
            .func_by_program_id
            .borrow_mut()
            .entry(self.program_id)
            .or_insert_with(|| {
                g.graph
                    .borrow_mut()
                    .import(&self.graph, self.func, &mut Default::default())
            });
        Ok(calls_of(&g, f, n_out, &ids))
    }
}

fn calls_of(g: &Shared, f: FuncId, n_out: usize, args: &[ExprId]) -> Vec<Tracer> {
    let outs: Vec<u32> = (0..n_out as u32).collect();
    let calls = g.graph.borrow_mut().calls(f, &outs, args);
    let tracer = |id| Tracer { g: g.clone(), id };
    calls.into_iter().map(tracer).collect()
}

fn call_arguments(
    args: &Bound<'_, PyTuple>,
    n_in: usize,
    scope: Option<&Shared>,
) -> PyResult<(Shared, Vec<ExprId>)> {
    if args.len() != n_in {
        return Err(PyValueError::new_err(format!(
            "expected {n_in} inputs, got {}",
            args.len()
        )));
    }
    let mut shared: Option<Shared> = scope.cloned();
    for a in args.iter() {
        if let Ok(t) = a.cast::<Tracer>() {
            let g = t.borrow().g.clone();
            match &shared {
                Some(s) if !Rc::ptr_eq(s, &g) => {
                    return Err(PyValueError::new_err("inputs from different traces"))
                }
                _ => shared = Some(g),
            }
        }
    }
    let g = shared.ok_or_else(|| PyTypeError::new_err("a call takes the tracers of a trace"))?;
    let mut ids = Vec::with_capacity(args.len());
    for a in args.iter() {
        if let Ok(t) = a.cast::<Tracer>() {
            ids.push(t.borrow().id);
        } else {
            let v: f64 = a
                .extract()
                .map_err(|_| PyTypeError::new_err("inputs must be tracers or numbers"))?;
            ids.push(g.graph.borrow_mut().konst_f64(v));
        }
    }
    Ok((g, ids))
}

/// A Python callable as a function of a scope (see `Scope.extern`).
#[pyclass(unsendable)]
pub struct Extern {
    g: Shared,
    f: FuncId,
    n_out: usize,
}

#[pymethods]
impl Extern {
    /// One call inside the scope: `args` are tracers of the scope or
    /// numbers; the result is one tracer, or a list of one per output.
    #[pyo3(signature = (*args))]
    fn __call__<'py>(&self, args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
        let py = args.py();
        let n_in = self.g.graph.borrow().func(self.f).params().len();
        let (g, ids) = call_arguments(args, n_in, Some(&self.g))?;
        let mut calls = calls_of(&g, self.f, self.n_out, &ids);
        match self.n_out {
            1 => Ok(Bound::new(py, calls.remove(0))?.into_any()),
            _ => Ok(PyList::new(py, calls)?.into_any()),
        }
    }
}

#[derive(Default)]
struct Scratch {
    ins: Vec<f64>,
    arg_shapes: Vec<usize>,
    work: Vec<f64>,
    out: Vec<f64>,
}

fn buffers_disjoint(a: &PyBuffer<f64>, b: &PyBuffer<f64>) -> bool {
    let (a_len, b_len) = (a.len_bytes(), b.len_bytes());
    if a_len == 0 || b_len == 0 {
        return true;
    }
    let a_start = a.buf_ptr() as usize;
    let b_start = b.buf_ptr() as usize;
    a_start
        .checked_add(a_len)
        .is_some_and(|a_end| a_end <= b_start)
        || b_start
            .checked_add(b_len)
            .is_some_and(|b_end| b_end <= a_start)
}

fn buffer_aligned(buf: &PyBuffer<f64>) -> bool {
    buf.item_count() == 0 || buf.buf_ptr().cast::<f64>().is_aligned()
}

unsafe fn buffer_slice(buf: &PyBuffer<f64>, len: usize) -> &[f64] {
    if len == 0 {
        return &[];
    }
    // SAFETY: caller ensures `buf` is a C-contiguous, aligned, native-endian
    // `f64` buffer of length at least `len` with no concurrent mutation.
    unsafe { std::slice::from_raw_parts(buf.buf_ptr().cast::<f64>(), len) }
}

unsafe fn buffer_slice_mut(buf: &mut PyBuffer<f64>, len: usize) -> &mut [f64] {
    if len == 0 {
        return &mut [];
    }
    // SAFETY: caller ensures `buf` is a writable, C-contiguous, aligned,
    // native-endian `f64` buffer of length at least `len` with exclusive access.
    unsafe { std::slice::from_raw_parts_mut(buf.buf_ptr().cast::<f64>(), len) }
}

#[pyclass]
struct Evaluation {
    program: Py<Program>,
    inputs: PyBuffer<f64>,
    out: PyBuffer<f64>,
    count: usize,
    direct: bool,
    prolog_direct: bool,
    has_prolog: bool,
    prolog_ready: bool,
    work: Vec<f64>,
    prolog_states: Vec<f64>,
    ins: Vec<f64>,
    out_buf: Vec<f64>,
}

fn grow_work(work: &mut Vec<f64>, backend: &dyn rsdag_tape::Program) {
    let needed = backend.work_len();
    if work.len() < needed {
        work.resize(needed, 0.0);
    }
}

#[pymethods]
impl Evaluation {
    /// Evaluate the parameter-pure prolog on the bound input buffer and retain
    /// its state for subsequent calls. No-op when the program has no prolog.
    fn prolog(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.count == 0 || !self.has_prolog {
            return Ok(());
        }
        self.prolog_ready = false;
        let program = self.program.get();
        let backend = program.backend();
        grow_work(&mut self.work, backend);
        if self.prolog_direct {
            if self.count == 1 {
                // SAFETY: `bind` verified a C-contiguous native-endian aligned
                // `f64` input buffer, the program has no Python extern callbacks,
                // and the GIL is held throughout. `eval_prolog_into` reads only
                // `ins` and writes only `self.work`.
                let ins = unsafe { buffer_slice(&self.inputs, program.n_in) };
                backend.eval_prolog_into(ins, &mut self.work);
            } else {
                // SAFETY: same guarantees as the single-vector path above.
                let ins = unsafe { buffer_slice(&self.inputs, self.count * program.n_in) };
                program.run_prolog_batch(
                    backend,
                    self.count,
                    ins,
                    &mut self.work,
                    &mut self.prolog_states,
                );
            }
        } else {
            if program.n_in > 0 {
                self.inputs.copy_to_slice(py, &mut self.ins)?;
            }
            let total_ops = self.count.saturating_mul(program.prolog_ops);
            let ins = &self.ins;
            let work = &mut self.work;
            let states = &mut self.prolog_states;
            if self.count == 1 {
                program.run_phase(py, total_ops, || backend.eval_prolog_into(ins, work))?;
            } else {
                program.run_phase(py, total_ops, || {
                    program.run_prolog_batch(backend, self.count, ins, work, states);
                })?;
            }
        }
        self.prolog_ready = true;
        Ok(())
    }

    fn __call__(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.count == 0 {
            return Ok(());
        }
        if self.has_prolog && !self.prolog_ready {
            self.prolog(py)?;
        }
        let program = self.program.get();
        if self.direct {
            let backend = program.backend();
            grow_work(&mut self.work, backend);
            if self.count == 1 {
                // SAFETY: `bind` verified C-contiguous native-endian aligned `f64`
                // buffers that do not overlap in memory, `out` is writable, the
                // program has no Python extern callbacks, and the GIL is held
                // throughout so no other Python code accesses these buffers.
                let ins = unsafe { buffer_slice(&self.inputs, program.n_in) };
                let out = unsafe { buffer_slice_mut(&mut self.out, program.n_out) };
                if self.has_prolog {
                    backend.eval_main_into(ins, &mut self.work, out);
                } else {
                    backend.eval_into(ins, &mut self.work, out);
                }
            } else if self.has_prolog {
                // SAFETY: same guarantees as the single-vector path above.
                let ins = unsafe { buffer_slice(&self.inputs, self.count * program.n_in) };
                let out = unsafe { buffer_slice_mut(&mut self.out, self.count * program.n_out) };
                program.run_main_batch(
                    backend,
                    self.count,
                    ins,
                    &mut self.work,
                    &self.prolog_states,
                    out,
                );
            } else {
                // SAFETY: same guarantees as the single-vector path above.
                let out = unsafe { buffer_slice_mut(&mut self.out, self.count * program.n_out) };
                if program.n_in == 0 {
                    backend.eval_many_into(&self.ins, 1, &mut self.work, out);
                } else {
                    let ins = unsafe { buffer_slice(&self.inputs, self.count * program.n_in) };
                    backend.eval_many_into(ins, program.n_in, &mut self.work, out);
                }
            }
            return Ok(());
        }
        if program.n_in > 0 {
            self.inputs.copy_to_slice(py, &mut self.ins)?;
        }
        if self.has_prolog {
            let backend = program.backend();
            grow_work(&mut self.work, backend);
            let total_ops = self.count.saturating_mul(program.main_ops);
            let ins = &self.ins;
            let work = &mut self.work;
            let out_buf = &mut self.out_buf;
            if self.count == 1 {
                program.run_phase(py, total_ops, || {
                    backend.eval_main_into(ins, work, out_buf);
                })?;
            } else {
                let states = &self.prolog_states;
                program.run_phase(py, total_ops, || {
                    program.run_main_batch(backend, self.count, ins, work, states, out_buf);
                })?;
            }
        } else if self.count == 1 {
            program.eval_single(py, &self.ins, &mut self.work, &mut self.out_buf)?;
        } else {
            program.eval_batch(py, self.count, &self.ins, &mut self.work, &mut self.out_buf)?;
        }
        if program.n_out > 0 {
            self.out.copy_from_slice(py, &self.out_buf)?;
        }
        Ok(())
    }
}

fn is_traced(arg: &Bound<'_, PyAny>) -> PyResult<bool> {
    if arg.is_instance_of::<Tracer>() {
        return Ok(true);
    }
    if arg.is_instance_of::<PyFloat>() || arg.is_instance_of::<PyInt>() {
        return Ok(false);
    }
    if let Ok(list) = arg.cast::<PyList>() {
        for item in list.iter() {
            if is_traced(&item)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if let Ok(tuple) = arg.cast::<PyTuple>() {
        for item in tuple.iter() {
            if is_traced(&item)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if let Ok(dtype) = arg.getattr("dtype") {
        if let Ok(kind) = dtype.getattr("kind") {
            if kind.extract::<&str>().ok() == Some("O") {
                if let Ok(flat) = arg.getattr("flat") {
                    for item in flat.try_iter()? {
                        if item?.is_instance_of::<Tracer>() {
                            return Ok(true);
                        }
                    }
                }
            }
        }
    }
    Ok(false)
}

fn gather_seq<'py>(
    items: impl Iterator<Item = Bound<'py, PyAny>>,
    len: usize,
    arg: &Bound<'py, PyAny>,
    s: &mut Scratch,
) -> PyResult<bool> {
    let start = s.ins.len();
    s.ins.reserve(len);
    for item in items {
        if item.is_instance_of::<Tracer>() {
            s.ins.truncate(start);
            return Ok(false);
        }
        if let Ok(x) = item.cast::<PyFloat>() {
            s.ins.push(x.value());
        } else if let Ok(x) = item.extract::<f64>() {
            s.ins.push(x);
        } else {
            s.ins.truncate(start);
            if is_traced(&item)? || is_traced(arg)? {
                return Ok(false);
            }
            let float64_array = arg
                .py()
                .import("numpy")?
                .call_method1("asarray", (arg, "float64"))?;
            gather(&float64_array, s)?;
            return Ok(true);
        }
    }
    s.arg_shapes.extend([1, len]);
    Ok(true)
}

fn gather_or_traced(arg: &Bound<'_, PyAny>, s: &mut Scratch) -> PyResult<bool> {
    let py = arg.py();
    if arg.is_instance_of::<Tracer>() {
        return Ok(false);
    }
    if let Ok(x) = arg.cast::<PyFloat>() {
        s.ins.push(x.value());
        s.arg_shapes.push(0);
        return Ok(true);
    }
    if let Ok(list) = arg.cast::<PyList>() {
        return gather_seq(list.iter(), list.len(), arg, s);
    }
    if let Ok(tuple) = arg.cast::<PyTuple>() {
        return gather_seq(tuple.iter(), tuple.len(), arg, s);
    }
    if let Some(buf) = doubles_in_host_byte_order(arg) {
        s.arg_shapes.push(buf.dimensions());
        s.arg_shapes.extend(buf.shape());
        let n = s.ins.len();
        s.ins.resize(n + buf.item_count(), 0.0);
        buf.copy_to_slice(py, &mut s.ins[n..])?;
        return Ok(true);
    }
    if is_traced(arg)? {
        return Ok(false);
    }
    if let Ok(x) = arg.extract::<f64>() {
        s.ins.push(x);
        s.arg_shapes.push(0);
        return Ok(true);
    }
    let float64_array = py
        .import("numpy")?
        .call_method1("asarray", (arg, "float64"))?;
    gather(&float64_array, s)?;
    Ok(true)
}

fn gather(arg: &Bound<'_, PyAny>, s: &mut Scratch) -> PyResult<()> {
    if !gather_or_traced(arg, s)? {
        return Err(PyTypeError::new_err(
            "a traced value cannot be converted to float during evaluation",
        ));
    }
    Ok(())
}

fn is_scalar_item(item: &Bound<'_, PyAny>) -> bool {
    item.is_instance_of::<PyFloat>()
        || item.is_instance_of::<PyInt>()
        || item.is_instance_of::<Tracer>()
}

fn push_shape_tuple(shape: &Bound<'_, PyAny>, out: &mut Vec<usize>) -> PyResult<()> {
    let dims: Vec<usize> = shape.extract()?;
    out.push(dims.len());
    out.extend(dims);
    Ok(())
}

fn encode_shape(arg: &Bound<'_, PyAny>, out: &mut Vec<usize>) -> PyResult<()> {
    if is_scalar_item(arg) {
        out.push(0);
        return Ok(());
    }
    if let Ok(list) = arg.cast::<PyList>() {
        if list.iter().all(|item| is_scalar_item(&item)) {
            out.extend([1, list.len()]);
            return Ok(());
        }
    } else if let Ok(tuple) = arg.cast::<PyTuple>() {
        if tuple.iter().all(|item| is_scalar_item(&item)) {
            out.extend([1, tuple.len()]);
            return Ok(());
        }
    } else if let Some(buf) = doubles_in_host_byte_order(arg) {
        out.push(buf.dimensions());
        out.extend(buf.shape());
        return Ok(());
    } else if let Ok(shape) = arg.getattr("shape") {
        if push_shape_tuple(&shape, out).is_ok() {
            return Ok(());
        }
    } else if arg.extract::<f64>().is_ok() {
        out.push(0);
        return Ok(());
    }
    let arr = arg
        .py()
        .import("numpy")?
        .call_method1("asarray", (arg, arg.py().get_type::<pyo3::types::PyAny>()))?;
    push_shape_tuple(&arr.getattr("shape")?, out)
}

fn contiguous(arg: &Bound<'_, PyAny>) -> PyResult<PyBuffer<f64>> {
    let buf = doubles_in_host_byte_order(arg)
        .ok_or_else(|| PyTypeError::new_err("expected a float64 buffer"))?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a C-contiguous buffer"));
    }
    Ok(buf)
}

fn doubles_in_host_byte_order(arg: &Bound<'_, PyAny>) -> Option<PyBuffer<f64>> {
    let buf = PyBuffer::<f64>::get(arg).ok()?;
    let host = if cfg!(target_endian = "little") {
        b'<'
    } else {
        b'>'
    };
    match buf.format().to_bytes() {
        [b'd'] | [b'@' | b'=', b'd'] => Some(buf),
        [c, b'd'] if *c == host => Some(buf),
        _ => None,
    }
}

fn python_shapes<'py>(py: Python<'py>, key: &[usize]) -> PyResult<Bound<'py, PyTuple>> {
    let mut out = Vec::new();
    let mut rest = key;
    while let Some((&nd, tail)) = rest.split_first() {
        let (dims, tail) = tail.split_at(nd);
        out.push(match nd {
            0 => py.None().into_bound(py),
            _ => PyTuple::new(py, dims)?.into_any(),
        });
        rest = tail;
    }
    PyTuple::new(py, out)
}

fn is_bool_item(item: &Bound<'_, PyAny>) -> bool {
    if item.is_instance_of::<PyBool>() {
        return true;
    }
    if item.is_instance_of::<PyInt>() {
        return false;
    }
    item.getattr("dtype")
        .and_then(|d| d.getattr("kind"))
        .and_then(|k| k.extract::<String>())
        .is_ok_and(|k| k == "b")
}

fn matches_batch_shape(buf: &PyBuffer<f64>, count: usize, width: usize) -> bool {
    let flat = buf.dimensions() == 1 && count.checked_mul(width) == Some(buf.item_count());
    flat || buf.shape() == [count, width]
}

fn validate_out(
    out: &Bound<'_, PyAny>,
    count: Option<usize>,
    width: usize,
) -> PyResult<PyBuffer<f64>> {
    let buf = doubles_in_host_byte_order(out)
        .ok_or_else(|| PyTypeError::new_err("out takes a buffer of float64"))?;
    if buf.readonly() {
        return Err(PyBufferError::new_err("out buffer is not writable"));
    }
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("out must be C-contiguous"));
    }
    match count {
        None => {
            if buf.item_count() != width {
                return Err(PyValueError::new_err(format!(
                    "out has {} elements, expected {width}",
                    buf.item_count()
                )));
            }
        }
        Some(n) => {
            if !matches_batch_shape(&buf, n, width) {
                return Err(PyValueError::new_err(format!(
                    "expected {n} vectors of length {width}"
                )));
            }
        }
    }
    Ok(buf)
}

fn emit_into<'py>(
    py: Python<'py>,
    vals: &[f64],
    out: Option<Bound<'py, PyAny>>,
    out_buf: Option<PyBuffer<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    match (out, out_buf) {
        (Some(o), Some(buf)) => {
            if !vals.is_empty() {
                buf.copy_from_slice(py, vals)?;
            }
            Ok(o)
        }
        _ => Ok(PyList::new(py, vals)?.into_any()),
    }
}

fn effective_ops_split(tape: &Tape) -> (usize, usize, usize) {
    let split = tape.prolog_len();
    let prolog = effective_ops_range(tape, 0..split);
    let main_body = effective_ops_range(tape, split..tape.n_ops());
    let total = prolog.saturating_add(main_body).max(tape.n_outputs());
    let main = main_body.max(tape.n_outputs());
    (total, prolog, main)
}

fn effective_ops_range(tape: &Tape, range: std::ops::Range<usize>) -> usize {
    use rsdag_tape::tape::{Op, NO_STATE};
    let bundles = tape.bundles();
    let mut total = 0usize;
    for op in &tape.ops()[range] {
        let cost = match *op {
            Op::Call {
                bundle,
                n_groups,
                state,
                ..
            } => {
                let b = &bundles[bundle as usize];
                let per = match b.body() {
                    Some(tb) => {
                        let body = tb.body();
                        let start = if state == NO_STATE {
                            0
                        } else {
                            body.prolog_len()
                        };
                        effective_ops_range(body, start..body.n_ops()).max(1)
                    }
                    None if b.ordered() => 1,
                    None => rsdag_tape::tape::call_ops(b, op) as usize,
                };
                (n_groups as usize).saturating_mul(per)
            }
            Op::CallProlog {
                bundle, n_groups, ..
            } => {
                let b = &bundles[bundle as usize];
                let per = match b.body() {
                    Some(tb) => {
                        let body = tb.body();
                        effective_ops_range(body, 0..body.prolog_len()).max(1)
                    }
                    None if b.ordered() => 1,
                    None => rsdag_tape::tape::call_ops(b, op) as usize,
                };
                (n_groups as usize).saturating_mul(per)
            }
            Op::Gemv { m, n, .. } => 2usize.saturating_mul(m as usize).saturating_mul(n as usize),
            Op::Gemm { m, k, n, .. } => 2usize
                .saturating_mul(m as usize)
                .saturating_mul(k as usize)
                .saturating_mul(n as usize),
            Op::Dot(_, len) => 2usize.saturating_mul(len as usize),
            Op::Reduce(_, _, len) => len as usize,
            Op::Sums { counts, n, .. } => {
                let n = n as usize;
                let terms = tape.pool(counts, n as u32 + 1)[n] as usize;
                terms.max(n)
            }
            _ => 1,
        };
        total = total.saturating_add(cost);
    }
    total
}

fn tape_has_extern(tape: &Tape) -> bool {
    tape.bundles().iter().any(|b| match b.body() {
        Some(tb) => tape_has_extern(tb.body()),
        None => true,
    })
}

impl Program {
    fn new(tape: Tape, n_in: usize, n_out: usize, symbolic: Arc<Symbolic>) -> Self {
        let (effective_ops, prolog_ops, main_ops) = effective_ops_split(&tape);
        let has_extern = tape_has_extern(&tape);
        Program {
            tape,
            native: std::sync::OnceLock::new(),
            n_in,
            n_out,
            effective_ops,
            prolog_ops,
            main_ops,
            has_extern,
            sparse_jacobian_pattern: None,
            symbolic,
        }
    }
    fn backend(&self) -> &dyn rsdag_tape::Program {
        match self.native.get() {
            Some(n) => n,
            None => &self.tape,
        }
    }
    fn run_phase(&self, py: Python<'_>, ops: usize, run: impl FnOnce() + Send) -> PyResult<()> {
        callable::raising(|| {
            if ops >= DETACH_OPS {
                if self.tape.may_use_pool() {
                    lent(py, run)?;
                } else {
                    py.detach(run);
                }
            } else {
                run();
            }
            Ok(())
        })
    }
    fn run_prolog_batch(
        &self,
        backend: &dyn rsdag_tape::Program,
        count: usize,
        ins: &[f64],
        work: &mut [f64],
        states: &mut [f64],
    ) {
        let state_len = self.tape.state_len();
        for i in 0..count {
            let row_in = if self.n_in == 0 {
                &[]
            } else {
                &ins[i * self.n_in..(i + 1) * self.n_in]
            };
            backend.eval_prolog_into(row_in, work);
            if state_len > 0 {
                states[i * state_len..(i + 1) * state_len].copy_from_slice(&work[..state_len]);
            }
        }
    }
    fn run_main_batch(
        &self,
        backend: &dyn rsdag_tape::Program,
        count: usize,
        ins: &[f64],
        work: &mut [f64],
        states: &[f64],
        out: &mut [f64],
    ) {
        let state_len = self.tape.state_len();
        for i in 0..count {
            if state_len > 0 {
                work[..state_len].copy_from_slice(&states[i * state_len..(i + 1) * state_len]);
            }
            let row_in = if self.n_in == 0 {
                &[]
            } else {
                &ins[i * self.n_in..(i + 1) * self.n_in]
            };
            let row_out = if self.n_out == 0 {
                &mut []
            } else {
                &mut out[i * self.n_out..(i + 1) * self.n_out]
            };
            backend.eval_main_into(row_in, work, row_out);
        }
    }
    fn batch_size(&self, len: usize) -> PyResult<usize> {
        let stride = self.n_in.max(1);
        if !len.is_multiple_of(stride) {
            return Err(PyValueError::new_err(format!(
                "{len} inputs are not a whole number of vectors of {stride}"
            )));
        }
        Ok(len / stride)
    }
    fn bound_count(&self, inputs: &PyBuffer<f64>, out: &PyBuffer<f64>) -> PyResult<usize> {
        if self.n_in > 0 {
            return self.batch_size(inputs.item_count());
        }
        match inputs.dimensions() {
            2 => Ok(inputs.shape()[0]),
            1 if inputs.item_count() == 0 => {
                if out.dimensions() == 2 {
                    Ok(out.shape()[0])
                } else if self.n_out == 0 {
                    Ok(1)
                } else if out.item_count().is_multiple_of(self.n_out) {
                    Ok(out.item_count() / self.n_out)
                } else {
                    Err(PyValueError::new_err(format!(
                        "{} outputs are not a whole number of vectors of {}",
                        out.item_count(),
                        self.n_out
                    )))
                }
            }
            _ => Err(PyValueError::new_err(format!(
                "expected vectors of length {}, got shape {:?}",
                self.n_in,
                inputs.shape()
            ))),
        }
    }
    fn eval_batch(
        &self,
        py: Python<'_>,
        count: usize,
        ins: &[f64],
        work: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) -> PyResult<()> {
        if count == 0 {
            out.clear();
            return Ok(());
        }
        let stride = self.n_in.max(1);
        let p = self.backend();
        let total_work = count.saturating_mul(self.effective_ops);
        callable::raising(|| {
            if total_work >= DETACH_OPS {
                lent(py, || p.eval_many(ins, stride, out))?;
            } else {
                let needed_work = p.work_len();
                if work.len() < needed_work {
                    work.resize(needed_work, 0.0);
                }
                out.resize(count * self.n_out, 0.0);
                p.eval_many_into(ins, stride, work, out);
            }
            Ok(())
        })
    }
    fn eval_single(
        &self,
        py: Python<'_>,
        ins: &[f64],
        work: &mut Vec<f64>,
        out: &mut Vec<f64>,
    ) -> PyResult<()> {
        if ins.len() != self.n_in {
            return Err(PyValueError::new_err(format!(
                "expected {} inputs, got {}",
                self.n_in,
                ins.len()
            )));
        }
        let p = self.backend();
        self.run_phase(py, self.effective_ops, || p.eval(ins, work, out))
    }
    fn run(&self, py: Python<'_>, s: &mut Scratch) -> PyResult<()> {
        self.eval_single(py, &s.ins, &mut s.work, &mut s.out)
    }
}

fn gather_all_or_traced(args: &Bound<'_, PyTuple>, s: &mut Scratch) -> PyResult<bool> {
    s.ins.clear();
    s.arg_shapes.clear();
    for a in args.iter() {
        if !gather_or_traced(&a, s)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn gather_all(args: &Bound<'_, PyTuple>, s: &mut Scratch) -> PyResult<()> {
    s.ins.clear();
    s.arg_shapes.clear();
    args.iter().try_for_each(|a| gather(&a, s))
}

#[pyclass(subclass, frozen)]
struct Dispatch {
    programs_by_arg_shapes: Mutex<HashMap<Box<[usize]>, Entry>>,
    numpy_empty: Py<PyAny>,
}

struct Entry {
    program: Py<Program>,
    shape: Option<Py<PyTuple>>,
}

impl Dispatch {
    fn entry_for_arg_shapes(
        slf: &Bound<'_, Self>,
        arg_shapes: &[usize],
    ) -> PyResult<(Py<Program>, Option<Py<PyTuple>>)> {
        let py = slf.py();
        let copy = |e: &Entry| {
            (
                e.program.clone_ref(py),
                e.shape.as_ref().map(|t| t.clone_ref(py)),
            )
        };
        let this = slf.get();
        if let Some(e) = this.programs_by_arg_shapes.lock().unwrap().get(arg_shapes) {
            return Ok(copy(e));
        }
        let (program, shape) = slf
            .call_method1("_trace", (python_shapes(py, arg_shapes)?,))?
            .extract::<(Py<Program>, Option<Py<PyTuple>>)>()?;
        let e = Entry { program, shape };
        let out = copy(&e);
        this.programs_by_arg_shapes
            .lock()
            .unwrap()
            .insert(arg_shapes.into(), e);
        Ok(out)
    }

    fn entry_for_args(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<(Py<Program>, Option<Py<PyTuple>>)> {
        let mut arg_shapes = Vec::new();
        for a in args.iter() {
            encode_shape(&a, &mut arg_shapes)?;
        }
        Self::entry_for_arg_shapes(slf, &arg_shapes)
    }
}

#[pymethods]
impl Dispatch {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Dispatch {
            programs_by_arg_shapes: Mutex::default(),
            numpy_empty: py.import("numpy")?.getattr("empty")?.unbind(),
        })
    }
    #[pyo3(signature = (*args))]
    fn __call__<'py>(
        slf: &Bound<'py, Self>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let evaluated =
            rsdag_graph::scratch::with(|s: &mut Scratch| -> PyResult<Option<Bound<'py, PyAny>>> {
                if !gather_all_or_traced(args, s)? {
                    return Ok(None);
                }
                let (program, shape) = Self::entry_for_arg_shapes(slf, &s.arg_shapes)?;
                program.get().run(py, s)?;
                match shape {
                    None => Ok(Some(PyFloat::new(py, s.out[0]).into_any())),
                    Some(shape) => {
                        let o = slf.get().numpy_empty.bind(py).call1((shape,))?;
                        if !s.out.is_empty() {
                            PyBuffer::<f64>::get(&o)?.copy_from_slice(py, &s.out)?;
                        }
                        Ok(Some(o))
                    }
                }
            })?;
        match evaluated {
            Some(result) => Ok(result),
            None => slf.call_method1("_compose", args),
        }
    }
    #[pyo3(signature = (*args))]
    fn _entry(
        slf: &Bound<'_, Self>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<(Py<Program>, Option<Py<PyTuple>>)> {
        Self::entry_for_args(slf, args)
    }
    #[pyo3(signature = (*args))]
    fn program(slf: &Bound<'_, Self>, args: &Bound<'_, PyTuple>) -> PyResult<Py<Program>> {
        Ok(Self::entry_for_args(slf, args)?.0)
    }
}

#[pymethods]
impl Program {
    /// This program called inside another trace: `args` are its inputs in
    /// order, tracers of that trace or numbers; the result is one tracer per
    /// output, the outputs of one instance of the program in the trace's
    /// graph. The program comes into a graph once, however often it is
    /// called there; a program it calls comes along.
    #[pyo3(signature = (*args))]
    pub fn compose(&self, args: &Bound<'_, PyTuple>) -> PyResult<Vec<Tracer>> {
        self.symbolic.call(args)
    }

    /// Bind one vector or a batch of vectors to a reusable no-argument call.
    /// Both buffers must be C-contiguous float64. Non-overlapping aligned
    /// buffers for small programs evaluate in place; overlapping buffers and
    /// evaluations that release the GIL snapshot inputs before writing to out.
    /// Each concurrent call needs its own binding.
    fn bind(
        slf: Py<Self>,
        inputs: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Evaluation> {
        let program = slf.get();
        let inputs = contiguous(inputs)?;
        let out = contiguous(out)?;
        if out.readonly() {
            return Err(PyValueError::new_err("out must be writable"));
        }
        let count = program.bound_count(&inputs, &out)?;
        for (buf, width) in [(&inputs, program.n_in), (&out, program.n_out)] {
            if !matches_batch_shape(buf, count, width) {
                return Err(PyValueError::new_err(format!(
                    "expected {count} vectors of length {width}"
                )));
            }
        }
        let has_prolog = program.tape.prolog_len() > 0;
        let disjoint = buffers_disjoint(&inputs, &out);
        let inputs_aligned = buffer_aligned(&inputs);
        let aligned = inputs_aligned && buffer_aligned(&out);
        let main_ops = if has_prolog {
            program.main_ops
        } else {
            program.effective_ops
        };
        let detaches = count.saturating_mul(main_ops) >= DETACH_OPS;
        let direct = disjoint && aligned && !program.has_extern && !detaches;
        let prolog_detaches = count.saturating_mul(program.prolog_ops) >= DETACH_OPS;
        let prolog_direct = inputs_aligned && !program.has_extern && !prolog_detaches;
        let work = vec![0.0; program.backend().work_len()];
        let prolog_states = if has_prolog && count > 1 {
            vec![0.0; count * program.tape.state_len()]
        } else {
            Vec::new()
        };
        let need_ins = if program.n_in == 0 {
            !has_prolog && count > 1
        } else {
            !direct || (has_prolog && !prolog_direct)
        };
        let ins_len = if !need_ins {
            0
        } else if program.n_in == 0 {
            count
        } else {
            count * program.n_in
        };
        let out_len = if direct { 0 } else { count * program.n_out };
        Ok(Evaluation {
            program: slf,
            inputs,
            out,
            count,
            direct,
            prolog_direct,
            has_prolog,
            prolog_ready: false,
            work,
            prolog_states,
            ins: vec![0.0; ins_len],
            out_buf: vec![0.0; out_len],
        })
    }
    /// Evaluate on the inputs `args` hold back to back (numbers, float64
    /// arrays, anything numpy converts). The outputs go into `out` when
    /// given, a writable float64 buffer of `n_outputs` values that is
    /// returned, else into a new list. A program is shared, not borrowed:
    /// threads evaluate it at once, each on its own buffers, and a large one
    /// releases the GIL while it runs.
    #[pyo3(signature = (*args, out = None))]
    pub fn eval<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        out: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let out_buf = out
            .as_ref()
            .map(|o| validate_out(o, None, self.n_out))
            .transpose()?;
        rsdag_graph::scratch::with(|s: &mut Scratch| {
            gather_all(args, s)?;
            self.run(py, s)?;
            emit_into(py, &s.out, out, out_buf)
        })
    }
    /// Evaluate `len(inputs) / n_inputs` input vectors laid back to back;
    /// their outputs back to back go into `out` or a new list, as in
    /// [`Self::eval`]. Large batches run in parallel on either backend with
    /// the GIL released.
    #[pyo3(signature = (inputs, out = None))]
    pub fn eval_many<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<'py, PyAny>,
        out: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        rsdag_graph::scratch::with(|s: &mut Scratch| {
            s.ins.clear();
            s.arg_shapes.clear();
            gather(inputs, s)?;
            let count = self.batch_size(s.ins.len())?;
            let out_buf = out
                .as_ref()
                .map(|o| validate_out(o, Some(count), self.n_out))
                .transpose()?;
            self.eval_batch(py, count, &s.ins, &mut s.work, &mut s.out)?;
            emit_into(py, &s.out, out, out_buf)
        })
    }
    /// Compile the tape to native code; evaluation switches over. A large
    /// batch of function-body calls runs on the thread pool.
    pub fn compile_native(&self, py: Python<'_>) -> PyResult<()> {
        if self.native.get().is_some() {
            return Ok(());
        }
        let opts = rsdag_jit::Options {
            batch: rsdag_jit::Batch::Parallel,
            ..rsdag_jit::Options::default()
        };
        let c = py
            .detach(|| rsdag_jit::NativeTape::compile_opts(&self.tape, &opts, &[]))
            .map_err(|e| PyValueError::new_err(format!("native compile failed: {e:?}")))?;
        let _ = self.native.set(c);
        Ok(())
    }
    #[getter]
    fn n_inputs(&self) -> usize {
        self.n_in
    }
    #[getter]
    fn n_outputs(&self) -> usize {
        self.n_out
    }
    /// `(rows, cols)` of a sparse Jacobian's outputs, `None` for any other
    /// program.
    #[getter]
    pub fn pattern(&self) -> Option<(Vec<usize>, Vec<usize>)> {
        self.sparse_jacobian_pattern.clone()
    }
    #[getter]
    fn n_ops(&self) -> usize {
        self.tape.n_ops()
    }
    /// Instruction count of the parameter-pure prolog (0 when compiled without
    /// `pure`).
    #[getter]
    fn prolog_len(&self) -> usize {
        self.tape.prolog_len()
    }
    /// Number of work slots the prolog leaves for the main phase (0 when
    /// compiled without `pure`).
    #[getter]
    fn state_len(&self) -> usize {
        self.tape.state_len()
    }
    #[cfg(feature = "bench")]
    fn _time_scalar(&self, x: Vec<f64>, repeats: usize) -> PyResult<(u128, Vec<f64>)> {
        let count = self.batch_size(x.len())?;
        let program = self.backend();
        let mut work = vec![0.0; program.work_len()];
        let mut out = vec![0.0; count * self.n_out];
        let start = std::time::Instant::now();
        for _ in 0..repeats {
            for (input, dest) in x
                .chunks_exact(self.n_in.max(1))
                .zip(out.chunks_exact_mut(self.n_out.max(1)))
            {
                program.eval_into(input, &mut work, dest);
                std::hint::black_box(dest);
            }
        }
        Ok((start.elapsed().as_nanos(), out))
    }

    fn dump(&self) -> String {
        self.tape.dump()
    }
}

fn items<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    obj.try_iter()?.collect()
}

fn first_tracer<'a, 'py: 'a>(
    mut items: impl Iterator<Item = &'a Bound<'py, PyAny>>,
) -> PyResult<Tracer> {
    items
        .find_map(|x| x.cast::<Tracer>().ok().map(|t| t.borrow().clone()))
        .ok_or_else(|| PyTypeError::new_err("a traced operand is needed"))
}

fn exprs(t: &Tracer, items: &[Bound<'_, PyAny>]) -> PyResult<Vec<ExprId>> {
    items.iter().map(|x| t.operand(x)).collect()
}

#[pyfunction]
fn rand_uniform<'py>(py: Python<'py>, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(t) = key.cast::<Tracer>() {
        let t = t.borrow().unary(UnaryOp::RandUniform);
        return Ok(Bound::new(py, t)?.into_any());
    }
    let v: f64 = key.extract().map_err(|_| unsupported(key))?;
    Ok(PyFloat::new(py, rsdag_graph::semantics::rand_uniform(v)).into_any())
}

#[pyfunction]
fn rand_stream<'py>(
    py: Python<'py>,
    stream: &Bound<'py, PyAny>,
    counter: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(t) = first_tracer([stream, counter].into_iter()) {
        let (s, c) = (t.operand(stream)?, t.operand(counter)?);
        let id = t.g.graph.borrow_mut().binary(BinOp::RandStream, s, c);
        return Ok(Bound::new(py, t.wrap(id))?.into_any());
    }
    let s: f64 = stream.extract().map_err(|_| unsupported(stream))?;
    let c: f64 = counter.extract().map_err(|_| unsupported(counter))?;
    Ok(PyFloat::new(py, rsdag_graph::semantics::rand_stream(s, c)).into_any())
}

#[pyfunction]
fn select(cond: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Tracer> {
    let t = first_tracer([cond, a, b].into_iter())?;
    let (c, x, y) = (t.operand(cond)?, t.operand(a)?, t.operand(b)?);
    let id = t.g.graph.borrow_mut().select(c, x, y);
    Ok(t.wrap(id))
}

#[pyfunction]
fn matmul(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<Tracer>> {
    let (a, b) = (items(a)?, items(b)?);
    let t = first_tracer(a.iter().chain(&b))?;
    let (a, b) = (exprs(&t, &a)?, exprs(&t, &b)?);
    let k = b.len().checked_div(n).unwrap_or(0);
    if k == 0 || b.len() != k * n || !a.len().is_multiple_of(k) {
        return Err(PyValueError::new_err(
            "matmul takes the m*k entries of a and the k*n of b",
        ));
    }
    let m = a.len() / k;
    let mut g = t.g.graph.borrow_mut();
    let mut out = Vec::with_capacity(m * n);
    if m == 1 && n == 1 {
        out.push(g.dot(a, b));
    } else if k == 1 {
        for &ai in &a {
            for &bj in &b {
                out.push(g.mul(ai, bj));
            }
        }
    } else {
        let mut b_cols = Vec::new();
        let cols: &[ExprId] = if n == 1 {
            &b
        } else {
            b_cols.reserve(b.len());
            for j in 0..n {
                b_cols.extend(b[j..].iter().step_by(n).copied());
            }
            &b_cols
        };
        for row in a.chunks_exact(k) {
            for col in cols.chunks_exact(k) {
                let mut lhs = Vec::with_capacity(2 * k);
                lhs.extend_from_slice(row);
                out.push(g.dot(lhs, col.to_vec()));
            }
        }
    }
    drop(g);
    Ok(out.into_iter().map(|id| t.wrap(id)).collect())
}

#[pyfunction]
fn reduce(op: &str, xs: &Bound<'_, PyAny>) -> PyResult<Tracer> {
    let rop = match op {
        "sum" => ReduceOp::Sum,
        "product" => ReduceOp::Product,
        "min" => ReduceOp::Min,
        "max" => ReduceOp::Max,
        _ => return Err(PyValueError::new_err(format!("unknown reduction '{op}'"))),
    };
    let xs = items(xs)?;
    let t = first_tracer(xs.iter())?;
    let ids = exprs(&t, &xs)?;
    let id = t.g.graph.borrow_mut().reduce(rop, ids);
    Ok(t.wrap(id))
}

fn lent<R: Send>(py: Python<'_>, f: impl FnOnce() -> R + Send) -> PyResult<R> {
    let pool = rspool::held(DEFAULT_THREADS)?;
    Ok(py.detach(|| rspool::install(pool, f)))
}

/// Set the number of worker threads every later evaluation runs on (`0`:
/// one per logical core). The results do not depend on it.
#[pyfunction]
fn set_threads(threads: usize) -> PyResult<()> {
    Ok(rspool::hold(threads)?)
}

/// The number of worker threads the evaluations run on.
#[pyfunction]
fn threads() -> PyResult<usize> {
    Ok(rspool::held(DEFAULT_THREADS)?.threads())
}

#[pymodule]
fn _rsdag(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scope>()?;
    m.add_class::<Tracer>()?;
    m.add_class::<Program>()?;
    m.add_class::<Function>()?;
    m.add_class::<Extern>()?;
    m.add_class::<PyParamRole>()?;
    m.add_class::<PyOutputRole>()?;
    m.add_class::<PyCrossing>()?;
    m.add_class::<Dispatch>()?;
    m.add_function(wrap_pyfunction!(rand_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(rand_stream, m)?)?;
    m.add_function(wrap_pyfunction!(select, m)?)?;
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_function(wrap_pyfunction!(reduce, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(threads, m)?)?;
    Ok(())
}
