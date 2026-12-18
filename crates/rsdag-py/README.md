# rsdag

Python bindings for [rsdag](https://github.com/milanofthe/rsdag), an
expression graph backend written in Rust. A Python function is traced into
a hash-consed graph, differentiated symbolically and evaluated by an
interpreter or as native machine code (x86-64 and AArch64).

```
pip install rsdag
```

Wheels for Linux (x86-64, aarch64), macOS (arm64 and x86-64) and Windows
(x86-64), CPython 3.11 and newer.

## Example

```python
import numpy as np
from rsdag import jit, jacobian

def lorenz(x, t):
    s, r, b = 10.0, 28.0, 8.0 / 3.0
    return [s * (x[1] - x[0]), x[0] * (r - x[2]) - x[1], x[0] * x[1] - b * x[2]]

f = jit(lorenz, native=True)              # traces on first call, then native
y = f(np.array([1.0, 2.0, 3.0]), 0.0)
J = jacobian(lorenz)(np.array([1.0, 2.0, 3.0]), 0.0)   # (3, 3), symbolic
Js = jacobian(lorenz, sparse=True)       # the nonzeros; Js.pattern(x, t): rows, cols
```

`jit`, `jacobian` and `grad` trace on the first call and reuse the compiled
program afterwards.

## Branches

A Python branch on a traced value is a select of the graph. The function is
called once per path through its branches, and the values of the runs are
joined on the conditions:

```python
def friction(v):
    return 0.3 if v > 0.0 else -0.3 if v < 0.0 else 0.0

f = jit(friction)                         # three runs, two selects
```

`Scope.trace(func, *args)` gives the value of such a function for tracers of
a scope. Array arguments passed through `jit`, `trace`, `jacobian`, `grad` and
`Scope.trace` have type `TracerArray` (an `object` subclass of `numpy.ndarray`),
so numpy's elementwise `where`, `clip`, `sign`, `heaviside`, `maximum`,
`minimum` and all six comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`) record
graph select and comparison nodes directly without branching per element. A
plain `numpy.ndarray` constructed inside a traced function (for example with
`np.array([...])`) is not a `TracerArray`; wrap it with `TracerArray(...)` or
call `rsdag.where`, `rsdag.maximum`, ... directly. `n` independent Python
branches have `2^n` paths and the number of paths has a bound, and a loop whose
count depends on a traced value is not traceable.

## Values and sparse derivatives

Use one scope for the equations and their derivatives when both are
needed at the same point. With `include_values=True`, the first entries
are the function values. The rest follow the row and column indices in
`program.pattern`.

```python
from rsdag import Scope

scope = Scope()
x, y = scope.input(), scope.input()
program = scope.sparse_jacobian([x * y, x + 1], include_values=True)
program.compile_native()
values = program.eval([2.0, 3.0])  # [6.0, 3.0, 3.0, 2.0, 1.0]
```

## Repeated evaluation

When the same arrays hold the inputs and results at each step, bind
them once. Each call reads the current inputs and writes the result
into `out`. The program above returns two values and three derivatives.

```python
inputs = np.array([2.0, 3.0])
out = np.empty(program.n_outputs)
evaluate = program.bind(inputs, out)
evaluate()
inputs[0] = 4.0
evaluate()
assert out.tolist() == [12.0, 5.0, 3.0, 4.0, 1.0]
```

Use C-contiguous float64 buffers, either flat or with one vector per
row. The binding holds both buffers and reuses its own workspace.
Input and output may overlap; overlapping buffers and evaluations that
release the GIL snapshot the inputs before writing to `out`, while
non-overlapping small evaluations read and write in place.
Keep the storage and layout fixed while bound. For concurrent evaluations
use separate bindings with independent output buffers and leave the
inputs unchanged during each call.

When some inputs are solve-constant parameters, pass their indices or a
boolean mask of length `n_inputs` as `pure` to `Scope.compile`,
`Scope.jacobian`, `Scope.sparse_jacobian` or `Scope.gradient`. Operations
that depend only on pure inputs are scheduled into a prolog prefix
(`program.prolog_len` instructions leaving `program.state_len` work slots).
Call `evaluate.prolog()` once whenever the parameter values change, and
call `evaluate()` at each step to run only the main phase over that saved
state. If `evaluate()` runs before `evaluate.prolog()`, the binding runs
the prolog once automatically.

```python
s = Scope()
x, p = s.input(), s.input()
prog = s.compile([np.sin(p) * np.exp(p) + x * x], pure=[1])
inputs = np.array([1.0, 2.0])
out = np.empty(1)
evaluate = prog.bind(inputs, out)
evaluate.prolog()
for v in (1.0, 2.0, 3.0):
    inputs[0] = v
    evaluate()
```

## Functions with roles

A system states what its parameters and outputs stand for. A scope hands
out a parameter with a `ParamRole` and closes a function over outputs
with an `OutputRole`. A function is called with tracers inside another
scope, and the program around the calls is compiled as one.

```python
from rsdag import OutputRole, ParamRole, Scope

s = Scope()
x = s.param(ParamRole.State(0))
u = s.param(ParamRole.Input(0, 0))
tau = s.param(ParamRole.Param())
output = s.close([(x, OutputRole.Output(0, 0))], params=[x])
dynamics = s.close([((u - x) / tau, OutputRole.StateDeriv(0))])

loop = Scope()
x, tau = loop.param(ParamRole.State(0)), loop.param(ParamRole.Param())
y = output(x)[0]
program = loop.compile([dynamics(x, -y, tau)[0]])
assert program.eval(1.0, 0.5) == [-4.0]
```

`params` lists the parameters that a function takes. The output function
above does not take the input, so the feedback from the output to the
input of the same instance is not a cycle. `dynamics.reads()` returns for
each output the indices of the parameters that it reads.

## Functions that are not traced

A Python function that cannot be traced, for example because it converts
its arguments to float or calls compiled code, becomes an extern function
of a scope. A call of it with tracers or numbers is a
tracer, or a list of tracers for several outputs. Every evaluation of a
program that reads the call calls the function with the values of the
arguments.

```python
import math
import numpy as np
from rsdag import Scope

speeds, forces = np.linspace(-1.0, 1.0, 5), np.array([-0.3, -0.2, 0.0, 0.2, 0.3])

def friction(v):
    return float(np.interp(v, speeds, forces))

def pair(a, b):
    return [math.sin(a) * b, math.exp(a - b)]

s = Scope()
x, y = s.input(), s.input()
u, v = s.extern(pair, 2, n_outputs=2)(x, y)
force = s.extern(friction, 1)(y) * u
values = s.compile([force, v])
jacobian = s.jacobian([u, v])  # central differences of pair
```

The derivatives of the outputs come from `jacobian`, a function that
returns the `n_outputs` by `n_inputs` matrix, or from central differences
of the function without it. With `wrt`, a list of input indices, the
matrix has one column for each of these inputs, and the derivatives with
respect to the other inputs come from central differences. Only a program
that reads a derivative
computes it, and a program that reads a second derivative is refused when
it is built. The calls of one evaluation run one after the other in the
order of the program, also on the thread pool, so a function may keep
state or draw random numbers. An exception that the function raises ends
the evaluation and reaches the caller of the program.

## Counter-based random numbers

`rsdag.rand_uniform(key)` and `rsdag.rand_stream(stream, counter)` trace
pure counter-based uniform draws in `[0, 1)` keyed by the IEEE-754 bits
of their operands, and evaluate identically on plain numbers and arrays.
Their derivatives are zero.

## License

GNU Affero General Public License v3.0. The copyright holder licenses rsdag
on other terms as well; for a commercial license contact
info@milanrother.com.
