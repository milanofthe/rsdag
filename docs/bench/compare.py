"""Time the values and Jacobian of five models on one CPU."""
import csv
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from time import perf_counter_ns

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", JAX_PLATFORMS="cpu",
                  JAX_ENABLE_X64="true")

import casadi as ca
import jax
import jax.numpy as jnp
import numpy as np
import rsdag

import openvaf
from models import BATCHES, CIRCUITS, MODELS, N, ROUNDS

rsdag.set_threads(1)
TARGET_NS = 40_000_000


def ops(xp):
    if xp is ca:
        return SimpleNamespace(vertcat=ca.vertcat, sum1=ca.sum1, array=ca.DM,
                               sin=ca.sin, cos=ca.cos, exp=ca.exp)
    return SimpleNamespace(vertcat=lambda a, b: xp.concatenate((a, b)),
                           sum1=lambda v: xp.sum(v, axis=0), array=xp.asarray,
                           sin=xp.sin, cos=xp.cos, exp=xp.exp)


def rsdag_fn(model, pattern):
    def f(x):
        return model(x, ops(np))

    jac = rsdag.jacobian(f, sparse=True)
    np.testing.assert_array_equal(jac.pattern(np.zeros(N)), pattern)
    joint = rsdag.jit(lambda x: np.concatenate((f(x), jac(x))), native=True)
    program = joint.program(np.zeros(N))

    def bind(x, out):
        evaluate = program.eval if len(x) == 1 else program.eval_many
        data, target = x.ravel(), out.ravel()

        def run():
            evaluate(data, out=target)
            return out

        return run

    return bind


def casadi_fn(model, pattern):
    x = ca.SX.sym("x", N)
    f = model(x, ops(ca))
    jac = ca.jacobian(f, x)
    cols, rows = jac.T.sparsity().get_triplet()
    np.testing.assert_array_equal((rows, cols), pattern)
    y = ca.vertcat(f, *jac.T.nz)
    fun = ca.Function("joint", [x], [y], {"cse": True, "jit": True, "compiler": "shell",
                                         "jit_options": {"flags": ["-O3"]}})
    buffers = {batch: fun.map(batch, "serial").buffer() for batch in BATCHES}

    def bind(x, out):
        buf, call = buffers[len(x)]
        buf.set_arg(0, memoryview(x.ravel()))
        buf.set_res(0, memoryview(out.ravel()))

        def run():
            call()
            return out

        return run

    return bind


def jax_fn(model, pattern):
    i, j = pattern
    colors = np.full(N, -1)
    for col in range(N):
        used = set(colors[j[np.isin(i, i[j == col])]])
        colors[col] = next(k for k in range(N) if k not in used)
    seeds = jnp.eye(colors.max() + 1)[colors].T

    def joint(x):
        y, push = jax.linearize(lambda z: model(z, ops(jnp)), x)
        values = jax.vmap(push)(seeds)
        entries = values.T.ravel() if len(i) == N*N else values[colors[j], i]
        return jnp.concatenate((y, entries))

    kernel = jax.jit(jax.vmap(joint))

    def bind(x, out):
        data = jax.device_put(x).block_until_ready()
        return lambda: np.asarray(kernel(data))

    return bind


def reference(model, x):
    step = np.finfo(float).eps
    z = x.T[:, :, None] + 1j * step * np.eye(N)[:, None, :]
    values = model(z, ops(np))
    f = values.real[:, :, 0].T
    jac = values.imag.transpose(1, 0, 2) / step
    pattern = np.nonzero(np.any(jac != 0, axis=0))
    return pattern, np.column_stack((f, jac[:, pattern[0], pattern[1]]))


def measure(name, batch, methods, model, pattern, bounds, rng, writer):
    counts = {}
    for r in range(ROUNDS + 1):
        x = rng.uniform(*bounds, (batch, N))
        indices, expected = reference(model, x)
        np.testing.assert_array_equal(indices, pattern)
        start = r % len(methods)
        for tool, bind in methods[start:] + methods[:start]:
            run = bind(x, np.full(expected.shape, np.nan, order="C"))
            if r == 0:
                run()
                counts[tool] = 1
            while True:
                count = counts[tool]
                t = perf_counter_ns()
                for _ in range(count):
                    result = run()
                dt = perf_counter_ns() - t
                if r or dt >= TARGET_NS:
                    break
                counts[tool] *= 2
            if result.shape != expected.shape or result.dtype != np.float64:
                raise ValueError(f"{name} {tool} returned {result.shape} {result.dtype}")
            error = np.max(np.abs(result - expected) / (1 + np.abs(expected)))
            if not error <= 8 * N * np.finfo(float).eps:
                raise ValueError((name, tool, batch, r, error))
            if r:
                writer.writerow((name, len(pattern[0]), batch, r, tool, count, dt, error))
        if r:
            print(f"{name}, batch {batch}, round {r} checked", file=sys.stderr, flush=True)


def main():
    rng = np.random.default_rng(int(sys.argv[1]))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "nnz", "batch", "round", "method", "calls", "ns", "scaled_error"))
    with tempfile.TemporaryDirectory() as tmp:
        for name, (model, *bounds) in MODELS.items():
            print(f"Compiling {name}", file=sys.stderr, flush=True)
            pattern, _ = reference(model, np.random.default_rng(0).uniform(*bounds, (2, N)))
            methods = [("RSDAG", rsdag_fn(model, pattern)), ("CasADi", casadi_fn(model, pattern)),
                       ("JAX", jax_fn(model, pattern))]
            if name in CIRCUITS:
                methods.append(("OpenVAF", openvaf.build(N, name == "Tree", Path(tmp))))
            for batch in BATCHES:
                measure(name, batch, methods, model, pattern, bounds, rng, writer)


if __name__ == "__main__":
    main()
