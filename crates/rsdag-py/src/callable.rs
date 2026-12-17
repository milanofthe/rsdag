//! Python callables as functions of the graph. A callable becomes an extern
//! function whose outputs are the slots of an [`ExternBundle`]: a call of it
//! in a trace is a node like any other, and every evaluation of a program
//! that reads one of its outputs calls the callable with the values of its
//! arguments, holding the GIL for the call.
//!
//! The derivatives are a second extern function over the same arguments,
//! whose calls are the derivative outputs of the first (an expression
//! output of an extern function, see [`Output::Expr`]), so a program that
//! reads no derivative computes none. That function calls the Jacobian
//! callable for the arguments that it covers, and the callable itself at
//! the points of central differences ([`FINITE_DIFFERENCE_STEP`]) for the
//! other arguments. Its own derivatives are a call of a third
//! function that no program may read, so that a second derivative is an
//! error when the program is built and not a silent zero.
//!
//! A result that exports its floats as a buffer of the expected shape, as
//! a numpy array does, is copied from the buffer. Every other result is
//! read item by item, which makes a Python object of every float.
//!
//! The bundles are ordered ([`ExternBundle::ordered`]): their calls run one
//! after the other in program order on the evaluating thread and in every
//! evaluation. An exception of the callable ends the evaluation as a panic
//! that carries it out of the tape, its stages and the native code, and
//! [`raising`] returns it to the caller of the program.

use std::sync::{Arc, LazyLock};

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyTuple};
use rsdag_graph::{ExprId, ExternBundle, FuncId, Graph, Output, OutputRole, ParamRole, F64};

use crate::constants::FINITE_DIFFERENCE_STEP;

struct Raised(PyErr);

pub(crate) fn raising<R>(f: impl FnOnce() -> PyResult<R>) -> PyResult<R> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => match payload.downcast::<Raised>() {
            Ok(raised) => Err(raised.0),
            Err(other) => std::panic::resume_unwind(other),
        },
    }
}

fn end_evaluation_on_error(r: PyResult<()>) {
    if let Err(e) = r {
        std::panic::resume_unwind(Box::new(Raised(e)));
    }
}

struct Callable {
    func: Py<PyAny>,
    name: String,
    n_in: usize,
    n_out: usize,
}

impl Callable {
    fn call<'py>(&self, py: Python<'py>, args: &[f64]) -> PyResult<Bound<'py, PyAny>> {
        let args = PyTuple::new(py, args.iter().map(|&a| PyFloat::new(py, a)))?;
        self.func.bind(py).call1(args)
    }

    fn values(&self, py: Python<'_>, args: &[f64], out: &mut [f64]) -> PyResult<()> {
        let r = self.call(py, args)?;
        let wrong_type = || {
            PyTypeError::new_err(format!(
                "extern function '{}' returned {}, expected a float or a sequence of {} floats",
                self.name,
                type_name(&r),
                self.n_out
            ))
        };
        if let Ok(x) = r.cast::<PyFloat>() {
            if self.n_out != 1 {
                return Err(wrong_type());
            }
            out[0] = x.value();
            return Ok(());
        }
        if let Some(to) = out.get_mut(..self.n_out) {
            if buffer_into(&r, &[self.n_out], to)? {
                return Ok(());
            }
        }
        let items = match r.try_iter() {
            Ok(items) => items,
            Err(_) if self.n_out == 1 => {
                out[0] = r.extract::<f64>().map_err(|_| wrong_type())?;
                return Ok(());
            }
            Err(_) => return Err(wrong_type()),
        };
        let n = floats_into(items, out).map_err(|_| wrong_type())?;
        match n == self.n_out {
            true => Ok(()),
            false => Err(PyValueError::new_err(format!(
                "extern function '{}' returned {n} values, expected {}",
                self.name, self.n_out
            ))),
        }
    }

    fn jacobian(
        &self,
        py: Python<'_>,
        args: &[f64],
        n_cols: usize,
        out: &mut [f64],
    ) -> PyResult<()> {
        let n_out = self.n_out;
        let r = self.call(py, args)?;
        let wrong = || {
            PyValueError::new_err(format!(
                "the jacobian of extern function '{}' returned {}, expected {n_out} rows of {n_cols} floats",
                self.name,
                type_name(&r)
            ))
        };
        if let Some(to) = out.get_mut(..n_out * n_cols) {
            if buffer_into(&r, &[n_out, n_cols], to)? {
                return Ok(());
            }
        }
        let mut rows = 0;
        for row in r.try_iter().map_err(|_| wrong())? {
            let to = out
                .get_mut(rows * n_cols..(rows + 1) * n_cols)
                .ok_or_else(wrong)?;
            let items = row?.try_iter().map_err(|_| wrong())?;
            if floats_into(items, to).map_err(|_| wrong())? != n_cols {
                return Err(wrong());
            }
            rows += 1;
        }
        match rows == n_out {
            true => Ok(()),
            false => Err(wrong()),
        }
    }
}

fn type_name(v: &Bound<'_, PyAny>) -> String {
    v.get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_default()
}

fn buffer_into(r: &Bound<'_, PyAny>, shape: &[usize], out: &mut [f64]) -> PyResult<bool> {
    // SAFETY: `r` is a live object, and the check only reads its type.
    if unsafe { pyo3::ffi::PyObject_CheckBuffer(r.as_ptr()) } == 0 {
        return Ok(false);
    }
    match PyBuffer::<f64>::get(r) {
        Ok(buffer) if buffer.shape() == shape => {
            buffer.copy_to_slice(r.py(), out)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn floats_into(items: Bound<'_, pyo3::types::PyIterator>, out: &mut [f64]) -> PyResult<usize> {
    let mut n = 0;
    for v in items {
        let v = v?.extract::<f64>()?;
        if let Some(o) = out.get_mut(n) {
            *o = v;
        }
        n += 1;
    }
    Ok(n)
}

struct Values(Arc<Callable>);

impl ExternBundle for Values {
    fn n_outputs(&self) -> usize {
        self.0.n_out
    }
    fn ordered(&self) -> bool {
        true
    }
    fn call_into(&self, args: &[f64], _work: &mut [f64], out: &mut [f64]) {
        end_evaluation_on_error(Python::attach(|py| self.0.values(py, args, out)));
    }
}

struct Derivatives {
    values: Arc<Callable>,
    jacobian: Option<Callable>,
    given: Vec<usize>,
    differenced: Vec<usize>,
}

impl Derivatives {
    fn given(
        &self,
        py: Python<'_>,
        args: &[f64],
        work: &mut [f64],
        out: &mut [f64],
    ) -> PyResult<()> {
        let (n_in, n_cols) = (self.values.n_in, self.given.len());
        let (Some(jacobian), true) = (&self.jacobian, n_cols > 0) else {
            return Ok(());
        };
        jacobian.jacobian(py, args, n_cols, work)?;
        for (row, to) in work.chunks(n_cols).zip(out.chunks_mut(n_in)) {
            for (&d, &i) in row.iter().zip(&self.given) {
                to[i] = d;
            }
        }
        Ok(())
    }

    fn central_differences(
        &self,
        py: Python<'_>,
        args: &[f64],
        work: &mut [f64],
        out: &mut [f64],
    ) -> PyResult<()> {
        let (n_in, n_out) = (self.values.n_in, self.values.n_out);
        let (x, values) = work.split_at_mut(n_in);
        let (up, down) = values.split_at_mut(n_out);
        x.copy_from_slice(args);
        for &i in &self.differenced {
            let h = FINITE_DIFFERENCE_STEP * args[i].abs().max(1.0);
            let (above, below) = (args[i] + h, args[i] - h);
            x[i] = above;
            self.values.values(py, x, up)?;
            x[i] = below;
            self.values.values(py, x, down)?;
            x[i] = args[i];
            for j in 0..n_out {
                out[j * n_in + i] = (up[j] - down[j]) / (above - below);
            }
        }
        Ok(())
    }
}

impl ExternBundle for Derivatives {
    fn n_outputs(&self) -> usize {
        self.values.n_out * self.values.n_in
    }
    fn work_len(&self) -> usize {
        self.values.n_out * self.given.len() + self.values.n_in + 2 * self.values.n_out
    }
    fn ordered(&self) -> bool {
        true
    }
    fn call_into(&self, args: &[f64], work: &mut [f64], out: &mut [f64]) {
        let (given, differenced) = work.split_at_mut(self.values.n_out * self.given.len());
        end_evaluation_on_error(Python::attach(|py| {
            self.given(py, args, given, out)?;
            self.central_differences(py, args, differenced, out)
        }));
    }
}

struct NoSecondDerivative;

impl ExternBundle for NoSecondDerivative {
    fn n_outputs(&self) -> usize {
        1
    }
    fn call_into(&self, _args: &[f64], _work: &mut [f64], _out: &mut [f64]) {
        unreachable!("a program that reads a second derivative is refused when it is built")
    }
}

static NO_SECOND_DERIVATIVE: LazyLock<Arc<dyn ExternBundle>> =
    LazyLock::new(|| Arc::new(NoSecondDerivative));

pub(crate) fn define(
    g: &mut Graph<F64>,
    func: &Bound<'_, PyAny>,
    jacobian: Option<&Bound<'_, PyAny>>,
    wrt: Option<Vec<usize>>,
    n_in: usize,
    n_out: usize,
) -> PyResult<FuncId> {
    let given = match (jacobian, wrt) {
        (None, None) => Vec::new(),
        (Some(_), None) => (0..n_in).collect(),
        (None, Some(_)) => {
            return Err(PyValueError::new_err("wrt names the inputs of a jacobian"));
        }
        (Some(_), Some(wrt)) => {
            let mut distinct = wrt.clone();
            distinct.sort_unstable();
            distinct.dedup();
            if distinct.len() != wrt.len() || distinct.last().is_some_and(|&i| i >= n_in) {
                return Err(PyValueError::new_err(format!(
                    "wrt takes distinct indices of the {n_in} inputs"
                )));
            }
            wrt
        }
    };
    let differenced = (0..n_in).filter(|i| !given.contains(i)).collect();
    let name = match func.getattr("__qualname__") {
        Ok(n) => n.extract::<String>()?,
        Err(_) => type_name(func),
    };
    let callable = |f: &Bound<'_, PyAny>, what: &str| match f.is_callable() {
        true => Ok(Callable {
            func: f.clone().unbind(),
            name: name.clone(),
            n_in,
            n_out,
        }),
        false => Err(PyTypeError::new_err(format!("{what} must be callable"))),
    };
    let values = Arc::new(callable(func, "func")?);
    let jacobian = jacobian.map(|j| callable(j, "jacobian")).transpose()?;
    let roles = vec![ParamRole::Free; n_in];
    let slots = |n: usize| (0..n as u32).map(|k| (Output::Slot(k), OutputRole::Plain));
    let derivatives = Derivatives {
        values: values.clone(),
        jacobian,
        given,
        differenced,
    };
    let f = g.define_extern_func(&name, &roles, Arc::new(Values(values)), slots(n_out));
    let jac_name = format!("{name}.jacobian");
    let jac = g.define_extern_func(
        &jac_name,
        &roles,
        Arc::new(derivatives),
        slots(n_out * n_in),
    );
    let none = NO_SECOND_DERIVATIVE.clone();
    let unavailable = g.define_extern_func("no second derivative", &[], none, slots(1));
    let unavailable = g.call(unavailable, 0, &[]);
    for k in 0..(n_out * n_in) as u32 {
        for i in 0..n_in as u32 {
            g.declare_derivative(jac, k, i, Output::Expr(unavailable));
        }
    }
    let params: Vec<ExprId> = (g.func(f).params().to_vec().into_iter())
        .map(|s| g.symbol_expr(s))
        .collect();
    for j in 0..n_out as u32 {
        for i in 0..n_in as u32 {
            let d = g.call(jac, j * n_in as u32 + i, &params);
            g.declare_derivative(f, j, i, Output::Expr(d));
        }
    }
    Ok(f)
}

pub(crate) fn reads_a_second_derivative(g: &Graph<F64>, roots: &[ExprId]) -> bool {
    let unavailable = Arc::as_ptr(&NO_SECOND_DERIVATIVE) as *const ();
    let mut seen = std::collections::HashSet::new();
    let mut called: Vec<(FuncId, u32)> = g.free_calls_in(roots).into_iter().collect();
    while let Some((f, out)) = called.pop() {
        if !seen.insert((f, out)) {
            continue;
        }
        let func = g.func(f);
        if (func.extern_body()).is_some_and(|b| Arc::as_ptr(b) as *const () == unavailable) {
            return true;
        }
        if let Output::Expr(e) = func.outputs()[out as usize] {
            called.extend(g.free_calls_in(&[e]));
        }
    }
    false
}
