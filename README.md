# rsdag

Expression graph backend for hybrid event and continuous ODE and DAE
simulators: a hash-consed expression graph with functions and calls,
forward and reverse differentiation, a flat instruction tape split into a
per-parameter prolog and a per-iteration main phase, an interpreter, and
a native code backend for AArch64 and x86-64.

For a diode, the prolog computes `k` when the model parameters change.
At each voltage, the current and its derivative share one exponential.

![The diode current and its derivative share the exponential and the prolog result.](docs/diagrams/diode.svg)

<details>
<summary>Compiler pipeline and solver loop</summary>

![Pipeline](docs/diagrams/pipeline.svg)

A simulator's model through rsdag: roles order the inputs, the residuals
and their Jacobian compile into one program whose prolog runs once per
parameter binding and whose main phase runs per iteration; the consumer's
loop factors the Jacobian with a sparse LU library, drives the program and
handles the events its guards report.

![Solver path](docs/diagrams/solver_path.svg)

</details>

Licensed under the [GNU Affero General Public License v3.0](LICENSE): free to
use, modify and distribute, including commercially, as long as the source of
the combined work stays available under the same license, network use
included. The copyright holder licenses rsdag on other terms as well (see
NOTICE); for a commercial license contact info@milanrother.com.

## Crates

- `rsdag-graph`: `Graph<K: Field>` (exact rationals or `f64`), functions
  with calls and roles, bindings (`Graph::bind`), composition
  (`Graph::import`), scatters, `Scope`, `Module` (serialization),
  `differentiate`, `gradient` (reverse mode), `vjp`, `sparse_jacobian` (and
  its coordinate form `Coo`), `affine_in`, `substitute`, `Elementary` (the
  functions a frontend calls by name), `ExternBundle` (the body of an extern
  function), `semantics` (the reference arithmetic and its kernels), `dot`
  (a graph's DAG as data for a viewer).
- `rsdag-tape`: `Tape` (compiler and interpreter, hierarchies compiled
  through templates, choice specialization, instance batching, `Gemv`,
  `Gemm` and dense `Solve` kernels, prolog/main split), `Cache` (the
  compiled bodies of a graph's functions, which its tapes share),
  `Adaptive`, `parallel` (a program's independent calls on the lent pool),
  `Program` (what every backend implements; `eval_many` runs many input
  sets on the lent pool).
- `rsdag-jit`: `NativeTape`, machine code for AArch64 and x86-64 on Linux,
  macOS and Windows; function bodies compiled once and batched over
  instances, on x86-64 in vector lanes.
  `rsdag_jit::compiler()` is the native `Compiler` for `Adaptive`.
- `rsdag-py`: Python package `rsdag` (`trace`, `jit`, `jacobian`, `grad`,
  `where`, `matmul`, `solve`; traced programs compose), built with maturin.
- `rsdag-synth`, not published: synthetic programs for the tests and
  benchmarks of the workspace.

Dependencies of `rsdag-graph` and `rsdag-tape`: `rustc-hash`, `libm`,
`rspool` (threads, section costs, the clock of the policies), `rsprobe`
(scopes, measures and messages). `Graph` is `Graph<F64>`.
Features of `rsdag-graph`:

| feature | adds | dependencies |
|---|---|---|
| `exact` | `Graph<BigRational>`, folding without rounding | num-bigint, num-rational |
| `serde` | `Module` serialization | serde |

`rsdag-graph` and `rsdag-tape` build for `wasm32-unknown-unknown` with
every feature. A clock is read only where an rsprobe context records or a policy
times its work (`rspool::Instant`, zero on wasm32).

The compile pipeline (lowering, differentiation, tape passes, native code,
specialization, variants, background jobs) runs in rsprobe scopes with the
counts it is tuned by (`ops`, `instances`, `bodies`, `stages`, `regions`,
`code bytes`, ...), its messages are events at those nodes, and evaluations
are scopes at DEBUG and finer. A binary that enables `rsprobe/on` and enters
an `rsprobe::Context` gets one record per run; without the feature all of it
compiles to nothing.

## Architecture

![Architecture](docs/diagrams/architecture.svg)

The layers, each built on the ones below. The core does not depend on the
native backend: `rsdag-jit` implements `Compiler`, `Adaptive` takes one.
Every backend computes through `semantics`, the one reference arithmetic.

![Lowering](docs/diagrams/lowering.svg)

The representations a program passes through and the passes between them.
`Tape::specialize` lifts a tape back to a program, pins its choices and
schedules and emits it again.

## Graph

Nodes are hash-consed; ascending ids are a topological order. Constructors
fold constants in `K` and apply the algebraic identities. Each node
carries a structural hash, the same in any graph, on any platform and in
any build order; the terms of a sum or product are ordered by it. A
function is a graph over positional parameters with named outputs; `Call` applies it;
derivative outputs are derived from the body on first demand. Parameters
and outputs carry roles (state, input, parameter, time, delay history,
noise generator; residual, charge, derivative, guard with its crossing
direction, state write, delay source and time, noise level, observer).

![Derivative](docs/diagrams/derivative.svg)

`f = sin(x y)` and `differentiate(f, x)` in one graph: the derivative
reuses the product `x y`; its own nodes are dashed.

## Tape

`Tape::compile` lowers a set of roots into an instruction IR, schedules it
for register pressure, allocates slots by liveness and emits the
instruction list. Row dots against one vector lower to `Gemv`, against
several vectors to `Gemm`, a dense system to a pivoting `Solve`; calls of
one function on distinct argument lists lower to one batched call. A
kernel output whose one consumer subtracts it, adds it or negates it is
folded by the kernel (`Fold`): the consumer vanishes and the kernel writes
`c - d`, `c + d` or `-d`, the accumulator `c` an operand or another
output of the same kernel.
`Tape::compile_split` marks parameter-pure inputs; the tape then has a
prolog evaluated once per parameter binding and a main part evaluated per
iteration. The prolog's results are `work[..Program::state_len()]`, the same
layout in every backend.

![Prolog and main split](docs/diagrams/split.svg)

A diode current and its derivative in `v` with parameters `is`, `n`, `vt`,
compiled with `compile_split`: `1/(n vt)` is the prolog, the dashed edges
are the state the main phase reads.

`Adaptive` serves a tape by the interpreter, its choice specialization or
native code (with a `Compiler`, compiled in the background), chosen per
call; `Policy` sets the thresholds. `Adaptive::eval_prolog` returns the
`Episode` its main phases run in; interpreter and native code share the
state layout, so an episode moves between them, and a specialized one
falls back to the full tape when a region flips. A `Session` owns an
episode with its inputs and work buffer: bound once, evaluated at one
point or many.

![Adaptive](docs/diagrams/adaptive.svg)

Evaluation is allocation-free once the buffers exist. `Program`, which the
tape and the native code implement, sizes them (`work_len`, `out_len`) and
writes into slices the caller owns (`eval_into`, `eval_prolog_into`,
`eval_main_into`); `eval`, `eval_prolog` and `eval_main` grow `Vec`s.
Function bodies: `ExternBundle::work_len`
and `call_into` take a caller-owned buffer; a calling tape lends its own.
`NativeTape::compile` emits the same instruction sequence as machine code
in chunked functions with a write-back register cache.

![Work array](docs/diagrams/work.svg)

The work array: the prolog's results first, then the main phase's slots,
the same layout in every backend, then a gather area where the calls (and
in native code the host routines) gather their arguments, and the scratch
of called bodies. Interpreter and native code run their calls through one
runner (`tape::calls`).

## Function bodies

![Function bodies](docs/diagrams/bodies.svg)

A multiply-instantiated model is one function and one call per instance.
The body is compiled once; calls with the same shape lower to one kernel op
that runs the body over all instances, serially or on the lent pool as
`rsdag_jit::Options::batch` says.

On x86-64 a batch also runs in lanes: the body compiled once more per
width over several instances at once, one in each lane of every vector
register (four with AVX, two with SSE2), bit for bit the scalar code. Per
phase, a cost estimate decides whether lanes pay and how a batch splits
into blocks of each width and single instances; `rsdag_jit::Options::lanes`
forces or disables them. The interpreter runs a batch in blocks of up
to sixteen instances: one pass over the body's ops per block, each op
over the block's lanes, bit for bit the instances one by one.
`Program::eval_many` runs the instances of a program without calls or
dense kernels in the same blocks; in a block that is not full there, an
op that calls a function per lane runs over the instances only.

Parameters with the `Param` role are a body's pure arguments; its tape is
split over them. A caller compiled with `compile_split` whose prolog has
those arguments runs the body's prolog per instance in its own prolog and
keeps the result in its work buffer (`ExternBundle::state_len`,
`prolog_into`, `main_into`); per evaluation only the rest of the body runs.

![Function bodies as a tape](docs/diagrams/bodies_tape.svg)

Three instances of a `diode(a, b, is, n)` body in a ring, `is` and `n`
with the `Param` role: the prolog runs the body's parameter part for all
three instances, the main phase one batched call.

A body that branches on its parameters (a polarity, a model level, a
switch that shorts a resistance) runs per binding: the conditions of the
selects a binding decides are prolog values, and each instance's main
phase runs the body those conditions decide, the untaken arms dropped
(`rsdag_tape::variant`, `Tape::decide`). A variant is built when its pattern of
conditions first turns up, natively like the full body, and is shared by
every instance that takes it; a binding that flips a condition moves its
instances to another variant at their next prolog. The outputs and the
derivatives are bit for bit the full body's, so a frontend lowers every
branch exactly and leaves the specialization here
(`rsdag-jit/examples/variants.rs`). How bodies specialize is the
program's to say (`VariantPolicy`, set through `Tape::with_backend` or
`Policy::variants`), and whether the variants are built in the background
or by the prolog that first needs them is the backend's
(`rsdag_jit::Options::background`).

## Composition

Programs built apart compose. A function of one graph comes into another
with `Graph::import`, the functions it calls along (a structurally equal
function already there is reused), and calls into it build the
composition. A hierarchy (blocks of blocks, subcircuits of devices) stays
functions for the symbolic work: a derivative through a call follows only
what the called output reads, and specialization (`Graph::specialize_calls`)
makes one copy per pattern of constant arguments. A model card is a
binding: `Graph::bind` binds parameters of a function once, a call through
it (`Graph::calls_bound`) carries only the instance's own arguments, and
every analysis, derivative and program takes it as the call with all its
arguments. The program over a hierarchy compiles as it stands
(`Tape::compile`): a function whose body calls others is lowered once into
a template, a call of it appends the template, the leaves stay calls, so
the calls of one leaf from every instance anywhere in the hierarchy run as
one batch; after its prolog, such a batch gathers per evaluation only the
arguments its main phase reads, not the bound card. The calls of one
instance share one argument list, and every stage works on it once per
instance, so a body of n nodes called once costs O(n), whatever its number
of outputs (see Benchmarks).

In Python, a traced program called with tracers inside another trace is
one instance of it there, not unrolled:

```python
cell = jit(lambda a, b: [a * b, np.sin(a)])
chain = jit(lambda x: [cell(x[k], x[k + 1])[0] for k in range(len(x) - 1)])
J = jacobian(chain)(np.linspace(0.0, 1.0, 100))   # cell's calls: one batched kernel
```

## Parallel

A tape groups consecutive calls that read nothing another of them writes
into stages (`Tape::stages`): the device instances of a circuit, the blocks
of a model. With a pool installed (`parallel::install`), every instance of
every call in a stage is a piece of work of its own, on the interpreter and
in native code alike; a stage too small to be worth it runs serially. Each
piece computes what the serial loop computes, so the results are the same
bit for bit whatever the thread count, and a call inside a stage runs its
own stages serially.

`parallel::Workers` is the pool for it: its workers keep waiting for the
next stage for a few hundred microseconds before they sleep, and the
calling thread takes pieces too, so the stages of a solve, a factorization
or a step decision apart, reach awake workers. Any `parallel::Pool` serves.

```rust
use std::sync::Arc;
use rsdag_tape::parallel::{self, Workers};
use rsdag_tape::Program;

let workers = Arc::new(Workers::new(4).expect("the workers start"));
parallel::install(workers, || {
    tape.eval_prolog(&x, &mut work);
    for _ in 0..iterations {
        tape.eval_main(&x, &mut work, &mut out);   // stages on 4 threads
    }
});
```

On SANE's circuits (the modules of the Benchmarks), the Jacobian takes 7
to 12 microseconds on 4 threads instead of 11 to 18 on one, the residual
3 to 6 instead of 6 to 9 (`rsdag-jit/examples/modules.rs --threads`).

## Choice specialization

![Choice specialization](docs/diagrams/specialize.svg)

`Tape::eval_with` records the arm taken by each `Select`. `Tape::specialize`
pins the recorded arms and shortens the tape to that region; the pinned
conditions remain as guards. A failed guard means the region changed: the
full tape is retraced and the specialization rebuilt. Guards that depend
only on parameters are in the prolog and checked once per parameter
binding.

![Choice specialization of a graph](docs/diagrams/specialize_graph.svg)

A piecewise model at `v = 1` (on, linear region): the arms taken and the
conditions that guard them are kept; the faded arms are not in the
specialized tape.

## Diagrams

`dot::GraphView` gives a graph under some roots as data for a viewer that
lays it out itself: one node per expression with its kind, a shared
subexpression once, and with `inline` every call as its body, once per
instance, in nested frames. The operators are labelled in the notation
`Ascii` or `Math`.

## Rounding

The value of a program is the value of its expression up to rounding.
Two compilations, two backends, two vector widths, two thread counts, two
machines and two runs may differ in the last bits. A program compiled
alone or with other roots, or split into a prolog or not, is another
compilation: a quotient `a * b^-1` is one division where nothing else
reads the reciprocal and the product runs in the phase of the reciprocal,
and a product by the reciprocal otherwise. The meaning of an operation is
fixed, including its domain guards and its results at NaN and infinity,
and no rewrite relies on an assumption about the values (no fast-math).

Paths that run the same operation sequence agree bit for bit: the
interpreter and the native code of one tape, lanes and the scalar code,
blocks and single instances, a pool and the serial loop. They share one
reference routine per elementary function, one four-accumulator order
for reductions and dot products and the same domain guards. The
multiply-adds of the exponential and the logarithm round once where the
CPU fuses them (x86-64 with FMA, AArch64) and twice elsewhere, so
machines may differ in the last bits. A NaN is the exception: where both
operands of an addition or a multiplication are NaN, the result carries
the sign and payload of either, by the operand order of the machine
instruction, so the native code, the interpreter one instance at a time
and the interpreter in blocks may return NaNs that differ in these bits.

The workspace crate `rsdag-synth` generates random programs over the
whole op vocabulary. The tests compare two forms bit for bit only where
both run the same operation sequence. Otherwise a test takes its bound
from a reference, which is the exact arithmetic of `Graph<BigRational>` or
the error bound of the operation.

## Benchmarks

### Five models with 32 states

One call returns 32 function values and every structurally nonzero entry
of the Jacobian. Two diode networks have the same number of branches and
Jacobian entries. One connects the nodes in a chain, the other in a binary
tree. The other models are a ring of 16 masses with nonlinear springs, a
Brusselator reaction on a periodic 4 by 4 grid and 32 globally coupled
Kuramoto oscillators.

All measurements ran on one logical CPU of a Threadripper 9980X under
Linux.

#### Direct calls from Rust and C

A solver usually evaluates one operating point at a time. Here the Rust
and C loops cycle through 32 inputs, calling the interpreter or the
compiled function once per input. The loops reuse their work buffers.
Each marker shows the median of seven process medians, each based on 30
rounds. The lines span the full range of the seven medians.

![Direct Rust and C calls for interpreted and compiled models in nanoseconds per state vector](docs/bench/direct.svg)

#### Calls from Python

The left column measures one state vector per Python call. The right
column gives the time per vector when a single call evaluates 512
independent inputs. The markers show the median of 60 rounds and the
lines span the middle 50 percent.

![RSDAG Tape and CasADi SX from Python in nanoseconds per vector](docs/bench/interpreters.svg)

![Compiled RSDAG, CasADi C, JAX and OpenVAF from Python in nanoseconds per vector](docs/bench/compare.svg)

#### Time to first result

The timer starts before graph construction in Python and stops when the
first result is available. It includes differentiation, tape construction
and, for the compiled versions, code generation and loading. Each marker
shows the median of eight fresh builds after imports.

![Time to first result for the interpreters and native backends in milliseconds](docs/bench/setup.svg)

<details>
<summary>Methods, checks and reproduction</summary>

The [models](docs/bench/models.py) use fixed parameters and float64.
RSDAG (4079b8b) puts the values and Jacobian on one tape with
`Scope.sparse_jacobian(..., include_values=True)`. The interpreter runs
that tape directly. The native backend emits machine code from it.
CasADi 3.8.2 uses one SX function with common subexpression elimination.
The SX interpreter runs it directly or GCC 13.3 compiles the generated C
with `-O3`. JAX 0.12.1 uses `jit` and `vmap`. Columns with disjoint row sets
share a forward derivative direction. For the two circuits,
OpenVAF-Reloaded (5ed9e63a) compiles each network as a single Verilog-A
device. The [OSDI driver](docs/bench/osdi.c) evaluates it and loads its
DC residual and Jacobian.

The [direct benchmark](docs/bench/direct.py) builds the same programs
as the Python benchmark. The Rust loop calls `Program::eval_into`.
The [C loop](docs/bench/direct.c) calls the CasADi C API for SX and the
generated function for compiled code. Python supplies the inputs and
checks the outputs outside both timers.

For repeated Python calls, RSDAG, CasADi and OpenVAF bind the input
and output buffers before timing. In RSDAG, [`program.bind(inputs, out)`](crates/rsdag-py/README.md#repeated-evaluation)
reuses the workspace for input and output copies. JAX takes a CPU array
and returns the result to NumPy before the timer stops. Dispatch and
internal copies contribute to these times, particularly for single vectors.

The [runner](docs/bench/compare.py) pins the process before importing
the numerical libraries. It changes the inputs and rotates the order of
the methods each round. Each round uses the same inputs for all methods.
NumPy supplies the reference values and a complex-step derivative for
each column, including the zeros outside the sparse pattern. Each loop
ends with a check of the values and derivatives. The [raw data](docs/bench/data/)
include separate build and first-result times as well as the repeated calls.

To repeat the measurements on Linux with Python 3.12 and NumPy 2.5.5,
install CasADi, JAX for CPU and maturin in a virtual environment.
Set `OPENVAF` to the compiler executable and `C_INCLUDE_PATH`
to the directory containing the [OSDI 0.4 header](https://github.com/OpenVAF/OpenVAF-Reloaded/blob/5ed9e63afe70ac95129a78af7b3732e7d431b1e5/openvaf/osdi/header/osdi_0_4.h).
Matplotlib draws the figures. The optional `bench` feature adds the
Rust timing loop to the local Python extension.

```sh
maturin develop --release --locked -m crates/rsdag-py/Cargo.toml
for seed in 42 43; do
    python docs/bench/compare.py "$seed" "docs/bench/data/setup-$seed.csv" > "docs/bench/data/compare-$seed.csv"
done
maturin develop --release --locked --features bench -m crates/rsdag-py/Cargo.toml
for seed in 42 43 44 45 46 47 48; do
    python docs/bench/direct.py "$seed" > "docs/bench/data/direct-$seed.csv"
done
python docs/bench/plot.py
```

</details>

### Compiler and evaluation costs

The next four figures use the Rust examples in [bench.sh](scripts/bench.sh)
at 4079b8b. Each example ran three times on one logical CPU of the same
Threadripper 9980X. Each point shows the median of the three runs.

The first example varies the program size and the set of operations.
It measures evaluation and compilation time per operation. Each run
uses the fastest of five compilations on the calling thread.

![Evaluation and compile cost per op](docs/bench/ops.svg)

The second example measures throughput for dense square matrices.

![Dense kernels](docs/bench/dense.svg)

Small matrices as models have them (controllers, filters, state space,
macromodels): `A x`, `A B` and `A \ b` of n by n inputs through a tape,
one instance and sixteen of one shape, per instance. The products fuse into
one kernel from two rows on; native code writes a product of fewer than
eight rows out as its entries' dots, and a solve of up to sixteen unknowns
runs with its size a constant. Solves of one shape that do not read each
other's solutions run as one batch, four systems side by side in a vector,
each bit-identical to its own solve.

![Small matrices](docs/bench/matrices.svg)

A hierarchy's symbolic work over the size of one body: a body of n circuit
nodes (a ring of n devices, a capacitor per node, every node's current an
output) called once, its calls (`calls`), the
Jacobian through it, the residual specialized to `x' = 0` and the program
compiled from it (`Tape::compile`). Each grows linearly with the body, not
with the body times its outputs (`rsdag-tape/examples/hierarchy.rs`).

![A wide body, called once](docs/bench/hierarchy.svg)

The [earlier circuit measurements](docs/bench/modules.svg) at 8d5ac4b
used SANE exports of the uA741, a PSP103 ring oscillator and twelve BSIM4
amplifiers on a Ryzen 9 9900X. They used different interfaces and output
formats. RSDAG ran from Rust, CasADi used the SX interpreter and JAX
formed a dense Jacobian. The one-minute limit applied to the entire JAX
process per circuit, including imports and residual timings. It does
not measure Jacobian compilation time.

## Rust

```rust
use rsdag_graph::{differentiate, Graph, SymbolId};
use rsdag_tape::{Cache, Program, Tape};

let mut g: Graph = Graph::new();          // f64 constants; Graph<BigRational> with `exact`
let (x, y) = (g.sym("x"), g.sym("y"));
let e = { let s = g.sin(x); g.mul(s, y) };
let dx = differentiate(&mut g, e, SymbolId(0));
let cache = Cache::new();                 // the compiled bodies of g's functions
let tape = Tape::compile(&g, &[e, dx], &[SymbolId(0), SymbolId(1)], &cache);
let (mut work, mut out) = (Vec::new(), Vec::new());
tape.eval(&[0.5, 2.0], &mut work, &mut out);
```

## Python

```python
import numpy as np
from rsdag import jit, jacobian, matmul, solve

def lorenz(x, t):
    s, r, b = 10.0, 28.0, 8.0 / 3.0
    return [s * (x[1] - x[0]), x[0] * (r - x[2]) - x[1], x[0] * x[1] - b * x[2]]

f = jit(lorenz, native=True)              # traces on first call, then native
y = f(np.array([1.0, 2.0, 3.0]), 0.0)
J = jacobian(lorenz)(np.array([1.0, 2.0, 3.0]), 0.0)   # (3, 3), symbolic
Js = jacobian(lorenz, sparse=True)       # the nonzeros; Js.pattern(x, t): rows, cols
g = jit(lambda A, x: solve(A, matmul(A, x)))            # one Gemv, one Solve
```

Data-dependent Python control flow is not traceable; `where(cond, a, b)`
with `gt`, `lt`, ... expresses elementwise conditions.

## Build

```
cargo test --workspace
scripts/ci.sh                                            # the full gate, locally
scripts/diagrams.sh                                      # the README diagrams (needs TeX Live or MiKTeX)
scripts/bench.sh                                         # the Rust benchmarks and plots (needs matplotlib)
scripts/social.sh                                        # the cards in docs/social (needs matplotlib)
maturin build --release -m crates/rsdag-py/Cargo.toml   # the Python wheel
```
