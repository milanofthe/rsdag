"""rsdag: trace Python functions into a symbolic graph, differentiate, compile.

    from rsdag import jit, jacobian, grad
    f = jit(lambda x, t: [x[1], -x[0] * t])
    y = f([1.0, 2.0], 0.5)             # numpy array
    J = jacobian(lambda x, t: ...)([1.0, 2.0], 0.5)   # (n_out, n_in) array

Tracing is operator overloading: the function is called with tracer values
(scalars and numpy object arrays of tracers), every arithmetic operation and
numpy ufunc records a node. numpy's `where`, `clip`, `sign`, `heaviside`,
`maximum`, `minimum` and comparisons with a tracer among their arguments are
the functions of this package.

A Python branch on a traced value is a select: the function is called once
per path through its branches, and the values of the runs are joined on the
conditions (`Scope.trace`). The trace of

    def step(t):
        return 1.0 if t > 1.0 else 0.0

is the expression of `where(t > 1.0, 1.0, 0.0)`. The number of paths has a
bound, and `n` independent branches have `2^n` paths, so an elementwise
condition over an array is `rsdag.where(cond, a, b)`, and a loop whose count
depends on a traced value is not traceable.

Programs compose: a traced function called with tracers inside another
trace is recorded as a call to its program rather than unrolled. The outer
program compiles as one: calls to the same inner program at a given depth
are batched into stages, while single call sites and small leaf bodies are
inlined directly:

    cell = jit(lambda a, b: [a * b, np.sin(a)])
    chain = jit(lambda x: [cell(x[k], x[k + 1])[0] for k in range(3)])

A system states what its parameters and outputs stand for with roles: a
`Scope` hands out parameters with a `ParamRole` and closes a `Function` over
outputs with an `OutputRole`, and a function is called with tracers inside
another scope:

    s = Scope()
    x, u, tau = s.param(ParamRole.State(0)), s.param(ParamRole.Input(0, 0)), s.param(ParamRole.Param())
    lag = s.close([((u - x) / tau, OutputRole.StateDeriv(0))])

A Python function that cannot be traced, because it converts its arguments
to float or calls compiled code, is an extern function of a scope. Every evaluation of a program that reads a call of it
calls the function with the values of the arguments. The derivatives come
from `jacobian`, which returns the `n_outputs` by `n_inputs` matrix, or
from central differences without it, and only a program that reads a
derivative computes them. With `wrt`, the matrix has one column for each of
the inputs that `wrt` lists, and central differences give the others:

    table = s.extern(lambda v: float(np.interp(v, grid, values)), 1)
    y = table(x) * tau

When some inputs are constant across repeated evaluations, pass their indices
or a boolean mask as `pure` to `Scope.compile`, `Scope.jacobian`,
`Scope.sparse_jacobian` or `Scope.gradient`. Operations depending only on pure
inputs are scheduled into a prolog prefix (`Program.prolog_len`,
`Program.state_len`). On a bound `Program.bind(inputs, out)`, call `prolog()`
when pure inputs change and call the binding at each step to run only the main
phase.
"""

import builtins
import math

import numpy as np

from ._rsdag import (
    Crossing, Dispatch, Extern, Function, OutputRole, ParamRole, Program, Scope, Tracer,
    rand_stream as _rand_stream, rand_uniform as _rand_uniform,
    select as _select, matmul as _matmul, reduce as _reduce, set_threads, threads,
)

__all__ = [
    "Scope", "Tracer", "Program", "Function", "Extern", "ParamRole", "OutputRole", "Crossing",
    "trace", "jit", "jacobian", "grad", "where", "maximum", "minimum", "clip",
    "sign", "heaviside", "gt", "ge", "lt", "le", "eq", "ne",
    "rand_uniform", "rand_stream",
    "dot", "matmul", "sum", "set_threads", "threads",
]


def _flat(v):
    return np.asarray(v, dtype=object).ravel()


def dot(a, b):
    """Inner product of two vectors; traced, one `Dot` node (rows of one
    vector fuse into a matrix-vector kernel)."""
    if _is_traced(a) or _is_traced(b):
        a, b = _flat(a), _flat(b)
        if a.size != b.size:
            raise ValueError("dot takes two vectors of one length")
        return _matmul(a, b, 1)[0]
    return np.dot(a, b)


def matmul(a, b):
    """`a @ b` over tracers, vectors and matrices: one `Dot` per entry of
    the product, fused into one kernel (`Gemv`, `Gemm`) once compiled."""
    if not (_is_traced(a) or _is_traced(b)):
        return np.matmul(a, b)
    a = np.asarray(a, dtype=object)
    b = np.asarray(b, dtype=object)
    if not (a.ndim in (1, 2) and b.ndim in (1, 2) and a.shape[-1] == b.shape[0]):
        raise ValueError("matmul over tracers takes vectors and matrices of matching sizes")
    entries = _matmul(a.ravel(), b.ravel(), b.shape[1] if b.ndim == 2 else 1)
    out = np.empty(len(entries), dtype=object)
    out[:] = entries
    out = out.reshape(a.shape[:-1] + b.shape[1:])
    return out if out.ndim else out[()]


def sum(x):
    """The sum of a vector, one `Reduce` node in the reference fold order."""
    if _is_traced(x):
        return _reduce("sum", _flat(x))
    return np.sum(x)


def where(cond, a, b):
    """Elementwise select over tracers, numbers and arrays of them."""
    if _is_traced(cond) or _is_traced(a) or _is_traced(b):
        c, x, y = np.broadcast_arrays(*(np.asarray(v, dtype=object) for v in (cond, a, b)))
        out = np.empty(c.shape, dtype=object)
        for idx in np.ndindex(c.shape):
            ci, xi, yi = c[idx], x[idx], y[idx]
            if isinstance(ci, Tracer) or isinstance(xi, Tracer) or isinstance(yi, Tracer):
                out[idx] = _select(ci, xi, yi)
            else:
                out[idx] = xi if ci else yi
        return out if out.shape else out[()]
    return np.where(cond, a, b)


def _compare_as_objects(ufunc, a, b):
    if _is_traced(a) or _is_traced(b):
        return ufunc(np.asarray(a, dtype=object), np.asarray(b, dtype=object), dtype=object)
    return ufunc(a, b)


def gt(a, b):
    return _compare_as_objects(np.greater, a, b)


def ge(a, b):
    return _compare_as_objects(np.greater_equal, a, b)


def lt(a, b):
    return _compare_as_objects(np.less, a, b)


def le(a, b):
    return _compare_as_objects(np.less_equal, a, b)


def eq(a, b):
    return _compare_as_objects(np.equal, a, b)


def ne(a, b):
    return _compare_as_objects(np.not_equal, a, b)


def _elementwise_symmetric(ufunc, method, *args):
    if not builtins.any(_is_traced(a) for a in args):
        return ufunc(*args)
    arrays = np.broadcast_arrays(*(np.asarray(a, dtype=object) for a in args))
    out = np.empty(arrays[0].shape, dtype=object)
    for idx in np.ndindex(out.shape):
        elements = [a[idx] for a in arrays]
        traced = next((k for k, e in enumerate(elements) if isinstance(e, Tracer)), None)
        if traced is None:
            out[idx] = ufunc(*elements)
        else:
            out[idx] = getattr(elements.pop(traced), method)(*elements)
    return out if out.shape else out[()]


def maximum(a, b):
    """Elementwise maximum over tracers, numbers and arrays of them. A NaN
    is passed over, as by numpy's `fmax`."""
    return _elementwise_symmetric(np.maximum, "maximum", a, b)


def minimum(a, b):
    """Elementwise minimum over tracers, numbers and arrays of them. A NaN
    is passed over, as by numpy's `fmin`."""
    return _elementwise_symmetric(np.minimum, "minimum", a, b)


def clip(x, lo, hi):
    """Elementwise clamp through `maximum` and `minimum`, without a bound
    that is None as in numpy."""
    if lo is not None:
        x = maximum(x, lo)
    if hi is not None:
        x = minimum(x, hi)
    return x


def sign(x):
    """Elementwise sign over tracers, numbers and arrays of them."""
    return _elementwise_symmetric(np.sign, "sign", x)


def heaviside(x, h0):
    """The step function over tracers, numbers and arrays of them: 0 for a
    negative `x`, 1 for a positive one and `h0` at zero."""
    return where(gt(x, 0.0), 1.0, where(lt(x, 0.0), 0.0, where(eq(x, 0.0), h0, x)))


def rand_uniform(key):
    """Counter-based uniform sample in `[0, 1)` keyed by the IEEE-754 bits of `key`."""
    if isinstance(key, Tracer) or np.isscalar(key):
        return _rand_uniform(key)
    arr = np.asarray(key, dtype=object)
    out = np.empty(arr.shape, dtype=object if _is_traced(arr) else float)
    for idx in np.ndindex(arr.shape):
        out[idx] = _rand_uniform(arr[idx])
    return out if out.shape else out[()]


def rand_stream(stream, counter):
    """Counter-based uniform sample in `[0, 1)` for a `(stream, counter)` pair."""
    if (isinstance(stream, Tracer) or np.isscalar(stream)) and (
        isinstance(counter, Tracer) or np.isscalar(counter)
    ):
        return _rand_stream(stream, counter)
    s, c = np.broadcast_arrays(np.asarray(stream, dtype=object), np.asarray(counter, dtype=object))
    out = np.empty(s.shape, dtype=object if (_is_traced(s) or _is_traced(c)) else float)
    for idx in np.ndindex(s.shape):
        out[idx] = _rand_stream(s[idx], c[idx])
    return out if out.shape else out[()]


_UFUNCS = {
    np.maximum: maximum, np.minimum: minimum, np.fmax: maximum, np.fmin: minimum,
    np.sign: sign, np.heaviside: heaviside,
    np.greater: gt, np.greater_equal: ge, np.less: lt, np.less_equal: le,
    np.equal: eq, np.not_equal: ne,
}


def _array_ufunc(ufunc, method, inputs, kwargs):
    record = _UFUNCS.get(ufunc)
    if record is not None and method == "__call__" and not kwargs:
        return record(*inputs)
    numpy_loop_over_objects = getattr(ufunc, method)
    out = numpy_loop_over_objects(
        *(np.asarray(v, dtype=object) if isinstance(v, Tracer) else v for v in inputs),
        **(kwargs or {}),
    )
    return out[()] if isinstance(out, np.ndarray) and not out.shape else out


def _clip(a, a_min=None, a_max=None):
    return clip(a, a_min, a_max)


_FUNCTIONS = {np.where: where, np.clip: _clip}


def _array_function(func, args, kwargs):
    record = _FUNCTIONS.get(func)
    if record is not None:
        return record(*args, **kwargs)
    return func._implementation(*args, **kwargs)


def _is_traced(v):
    if isinstance(v, Tracer):
        return True
    if isinstance(v, np.ndarray) and v.dtype == object:
        return any(isinstance(e, Tracer) for e in v.flat)
    if isinstance(v, (list, tuple)):
        return any(_is_traced(e) for e in v)
    return False


def _elements(v):
    if isinstance(v, Tracer) or np.isscalar(v):
        return [v]
    return list(np.asarray(v, dtype=object).reshape(-1))


def _size(shape):
    return 1 if shape is None else math.prod(shape)


def _fresh_inputs(scope, shape):
    if shape is None:
        return scope.input()
    arr = np.empty(_size(shape), dtype=object)
    for k in range(arr.size):
        arr[k] = scope.input()
    return arr.reshape(shape)


def _flatten_outputs(result):
    if isinstance(result, Tracer) or np.isscalar(result):
        return [result], None
    arr = np.asarray(result, dtype=object)
    return list(arr.reshape(-1)), arr.shape


class Compiled(Dispatch):
    """A traced function: shape-specialized programs per argument shapes,
    traced on first use for each. Calls and `program(*args)` run in
    `Dispatch`, which asks `_trace` for the program of a new shape."""

    def __init__(self, func, mode="value", native=False, wrt=0):
        self.func = func
        self.mode = mode
        self.native = native
        self.wrt = wrt

    def _trace(self, arg_shapes):
        scope = Scope()
        outputs, shape = _flatten_outputs(
            scope.trace(self.func, *(_fresh_inputs(scope, s) for s in arg_shapes))
        )
        if self.mode == "value":
            program = scope.compile(outputs)
        else:
            start = builtins.sum(map(_size, arg_shapes[:self.wrt]))
            wrt = list(range(start, start + _size(arg_shapes[self.wrt])))
            if self.mode == "jacobian":
                program = scope.jacobian(outputs, wrt)
                shape = (len(outputs), len(wrt))
            elif self.mode == "sparse_jacobian":
                program = scope.sparse_jacobian(outputs, wrt)
                shape = (program.n_outputs,)
            elif self.mode == "grad":
                if len(outputs) != 1:
                    raise ValueError("grad needs a scalar-valued function")
                program = scope.gradient(outputs[0], wrt)
                shape = (len(wrt),)
            else:
                raise ValueError(self.mode)
        if self.native:
            program.compile_native()
        return program, shape

    def _compose(self, *args):
        program, shape = self._entry(*args)
        flat = [e for a in args for e in _elements(a)]
        outs = program.compose(*flat)
        if shape is None:
            return outs[0]
        return np.array(outs, dtype=object).reshape(shape)

    def pattern(self, *args):
        """`(rows, cols)` of a sparse Jacobian's values for arguments of the
        shapes of `args`, as numpy index arrays."""
        rows, cols = self.program(*args).pattern
        return np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp)


def trace(func, *example_args, native=False):
    """Trace `func` on the shapes of `example_args` and return the compiled
    callable (eager form of `jit`)."""
    c = Compiled(func, "value", native)
    c.program(*example_args)
    return c


def jit(func, native=False):
    """Trace lazily on first call; a new argument shape traces again."""
    return Compiled(func, "value", native)


def jacobian(func, wrt=0, native=False, sparse=False):
    """The Jacobian of `func` with respect to its argument `wrt` (the first
    by default) by symbolic differentiation: a dense `(n_out, n_in)` array,
    or with `sparse` the structurally nonzero values, row by row in
    ascending columns, whose indices `pattern(*args)` returns."""
    return Compiled(func, "sparse_jacobian" if sparse else "jacobian", native, wrt)


def grad(func, wrt=0, native=False):
    """The gradient `(n_in,)` of a scalar-valued `func` with respect to its
    argument `wrt` by reverse mode."""
    return Compiled(func, "grad", native, wrt)
