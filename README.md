# rsdag

Expression graph backend for hybrid event and continuous ODE and DAE
simulators. It provides a hash-consed expression graph with functions and
calls, forward and reverse differentiation, a flat instruction tape split into
a per-parameter prolog and a per-iteration main phase, an interpreter, and a
native code backend for AArch64 and x86-64.

For a diode, the prolog computes `k` when the model parameters change. At each
voltage, the current and its derivative share one exponential.

![The diode current and its derivative share the exponential and the prolog result.](docs/diagrams/diode.svg)

Licensed under the [GNU Affero General Public License v3.0](LICENSE). The
copyright holder licenses rsdag on other terms as well (see `NOTICE`); for a
commercial license contact info@milanrother.com.

## Crates

- `rsdag-graph`: `Graph<K: Field>` (`f64` or exact `BigRational` with
  `exact`), functions with calls, roles and parameter bindings, forward and
  reverse differentiation, sparse Jacobians (`Coo`), `Module` serialization
  (`serde`), and the shared `semantics` reference arithmetic.
- `rsdag-tape`: `Tape` compiler and interpreter, prolog/main splitting,
  hierarchical template lowering, choice and parameter-variant specialization,
  fused `Gemv`/`Gemm` and `MulAdd` kernels, `Adaptive` execution, and
  deterministic `rspool` parallel stages.
- `rsdag-jit`: `NativeTape` machine-code backend for x86-64 (SSE2, AVX,
  AVX2+FMA, vectorized instance lanes) and AArch64 (scalar and 2-lane NEON) on
  Linux, macOS and Windows.
- `rsdag-py`: Python package `rsdag` (`trace`, `jit`, `jacobian`, `grad`,
  `Scope`, `Scope.trace`, `where`, `matmul`, `rand_uniform`, `rand_stream`),
  built with maturin. See [`crates/rsdag-py/README.md`](crates/rsdag-py/README.md).

`rsdag-graph` and `rsdag-tape` build for `wasm32-unknown-unknown` with every
feature and zero host imports.

<details>
<summary>Architecture and lowering diagrams</summary>

![Architecture](docs/diagrams/architecture.svg)

![Lowering](docs/diagrams/lowering.svg)

![Pipeline](docs/diagrams/pipeline.svg)

![Solver path](docs/diagrams/solver_path.svg)

</details>

## Benchmarks

### Five models with 32 states

Each call evaluates 32 function values and every structurally nonzero entry of
the Jacobian. Two diode networks share the same branch count and Jacobian
sparsity (chain and binary tree); the others are 16 masses with cubic springs
on a ring, a 4 by 4 periodic Brusselator grid and 32 globally coupled Kuramoto
oscillators.

All measurements ran on one pinned logical CPU of an AMD Ryzen 9 5950X under
Linux (`rsdag` `826e372`, CasADi 3.8.2 with GCC 13.3 `-O3`, JAX 0.12.1 CPU,
OpenVAF-Reloaded 24.0.2mob via OSDI 0.4).

#### Direct calls from Rust and C

Each loop cycles through 32 state vectors with reused work buffers. Markers
show the median of seven process medians (30 rounds each), and lines span the
full range of the seven medians.

![Direct Rust and C calls for interpreted and compiled models in nanoseconds per state vector](docs/bench/direct.svg)

#### Calls from Python

The left column measures one state vector per Python call; the right column
measures the time per vector for a batch of 512 inputs. Markers show the median
of 60 rounds and lines span the middle 50 percent.

![RSDAG Tape and CasADi SX from Python in nanoseconds per vector](docs/bench/interpreters.svg)

![Compiled RSDAG, CasADi C, JAX and OpenVAF from Python in nanoseconds per vector](docs/bench/compare.svg)

#### Time to first result

The timer covers graph construction in Python, differentiation, tape lowering
and native compilation through the first evaluated result (median of eight
fresh builds after imports).

![Time to first result for the interpreters and native backends in milliseconds](docs/bench/setup.svg)

<details>
<summary>Methods and reproduction</summary>

The [models](docs/bench/models.py) use fixed parameters and `float64`. RSDAG
places values and sparse Jacobian entries on one tape with
`Scope.sparse_jacobian(..., include_values=True)` and binds input/output
buffers with `program.bind(inputs, out)`. CasADi uses one CSE SX function and
GCC `-O3` for C generation. JAX uses `jit` and `vmap` with graph-colored
forward directions. OpenVAF compiles each diode network as one Verilog-A device
evaluated through [osdi.c](docs/bench/osdi.c). Every round verifies all values
and derivatives against a NumPy complex-step reference.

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

### Compiler and kernel costs

Measured on one core of the same AMD Ryzen 9 5950X with [scripts/bench.sh](scripts/bench.sh)
at `826e372`.

![Evaluation and compile cost per op](docs/bench/ops.svg)

![Dense kernels](docs/bench/dense.svg)

![Small matrices](docs/bench/matrices.svg)

![A wide body, called once](docs/bench/hierarchy.svg)

## Quick start

### Rust

```rust
use rsdag_graph::{differentiate, Graph, SymbolId};
use rsdag_tape::{Cache, Program, Tape};

let mut g: Graph = Graph::new();
let (x, y) = (g.sym("x"), g.sym("y"));
let e = { let s = g.sin(x); g.mul(s, y) };
let dx = differentiate(&mut g, e, SymbolId(0));
let cache = Cache::new();
let tape = Tape::compile(&g, &[e, dx], &[SymbolId(0), SymbolId(1)], &cache);
let (mut work, mut out) = (Vec::new(), Vec::new());
tape.eval(&[0.5, 2.0], &mut work, &mut out);
```

### Python

```python
import numpy as np
from rsdag import jit, jacobian

def lorenz(x, t):
    s, r, b = 10.0, 28.0, 8.0 / 3.0
    return [s * (x[1] - x[0]), x[0] * (r - x[2]) - x[1], x[0] * x[1] - b * x[2]]

f = jit(lorenz, native=True)
y = f(np.array([1.0, 2.0, 3.0]), 0.0)
J = jacobian(lorenz)(np.array([1.0, 2.0, 3.0]), 0.0)
Js = jacobian(lorenz, sparse=True)
```

Python branches on traced values trace every reachable path and join results
with selects (`Scope.trace`). Constant parameters can be split into a prolog
with `pure=...`, and pure counter-based uniform draws are exposed as
`rsdag.rand_uniform` and `rsdag.rand_stream`.

## Build

```sh
cargo test --workspace
scripts/ci.sh                                            # full local gate
scripts/bench.sh                                         # Rust benchmarks and plots
maturin build --release -m crates/rsdag-py/Cargo.toml    # Python wheel
```
