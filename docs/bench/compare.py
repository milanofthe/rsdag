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
from models import BATCHES, BUILDS, CIRCUITS, MODELS, N, PAIRS, ROUNDS

rsdag.set_threads(1)
TARGET_NS = 20_000_000


def ops(xp):
    if xp is ca:
        return SimpleNamespace(vertcat=ca.vertcat, sum1=ca.sum1, array=ca.DM,
                               sin=ca.sin, cos=ca.cos, exp=ca.exp)
    return SimpleNamespace(vertcat=lambda a, b: xp.concatenate((a, b)),
                           sum1=lambda v: xp.sum(v, axis=0), array=xp.asarray,
                           sin=xp.sin, cos=xp.cos, exp=xp.exp)


def bound_call(call, out):
    def run():
        call()
        return out

    return run


def rsdag_program(model, native):
    scope = rsdag.Scope()
    x = np.array([scope.input() for _ in range(N)], dtype=object)
    f = model(x, ops(np))
    program = scope.sparse_jacobian(list(f), include_values=True)
    if native:
        program.compile_native()
    return program


def rsdag_fn(model, native):
    program = rsdag_program(model, native)

    def bind(x, out):
        return bound_call(program.bind(x, out), out)

    return bind


def casadi_program(model, native):
    x = ca.SX.sym("x", N)
    f = model(x, ops(ca))
    jac = ca.jacobian(f, x)
    y = ca.vertcat(f, jac.T.nz[:])
    options = {"cse": True}
    if native:
        options.update(jit=True, compiler="shell", jit_options={"flags": ["-O3"]})
    return ca.Function("joint", [x], [y], options)


def casadi_fn(model, native):
    fun = casadi_program(model, native)
    buffers = {}

    def bind(x, out):
        if len(x) not in buffers:
            buffers[len(x)] = fun.map(len(x), "serial").buffer()
        buf, call = buffers[len(x)]
        buf.set_arg(0, memoryview(x.ravel()))
        buf.set_res(0, memoryview(out.ravel()))

        return bound_call(call, out)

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


def check(name, tool, result, expected):
    if result.shape != expected.shape or result.dtype != np.float64:
        raise ValueError(f"{name} {tool} returned {result.shape} {result.dtype}")
    error = np.max(np.abs(result - expected) / (1 + np.abs(expected)))
    if not error <= 8 * N * np.finfo(float).eps:
        raise ValueError((name, tool, error))
    return error


def setup(name, model, bounds, rng, writer):
    builders = dict(zip(PAIRS, [(rsdag_fn, False), (casadi_fn, False),
                                (rsdag_fn, True), (casadi_fn, True)], strict=True))
    methods = {}
    for r in range(BUILDS):
        x = rng.uniform(*bounds, (1, N))
        pattern, expected = reference(model, x)
        for tool in PAIRS[r:] + PAIRS[:r]:
            build, native = builders[tool]
            target = np.full(expected.shape, np.nan)
            start = perf_counter_ns()
            bind = build(model, native)
            built = perf_counter_ns()
            result = bind(x, target)()
            end = perf_counter_ns()
            error = check(name, tool, result, expected)
            writer.writerow((name, r + 1, tool, built - start, end - start, error))
            methods[tool] = bind
        print(f"{name}, build {r + 1} checked", file=sys.stderr, flush=True)
    return pattern, [(tool, methods[tool]) for tool in PAIRS]


def python_timer(bind, x, out):
    run = bind(x, out)

    def time_calls(count):
        start = perf_counter_ns()
        for _ in range(count):
            result = run()
        return perf_counter_ns() - start, result

    return time_calls


def measure(name, batch, methods, model, pattern, bounds, rng, writer, timer=python_timer):
    counts = {}
    for r in range(ROUNDS + 1):
        x = rng.uniform(*bounds, (batch, N))
        indices, expected = reference(model, x)
        np.testing.assert_array_equal(indices, pattern)
        start = r % len(methods)
        for tool, bind in methods[start:] + methods[:start]:
            run = timer(bind, x, np.full(expected.shape, np.nan, order="C"))
            if r == 0:
                run(1)
                counts[tool] = 1
            while True:
                count = counts[tool]
                dt, result = run(count)
                if r or dt >= TARGET_NS:
                    break
                counts[tool] *= 2
            error = check(name, tool, result, expected)
            if r:
                writer.writerow((name, len(pattern[0]), batch, r, tool, count, dt, error))
        if r:
            print(f"{name}, batch {batch}, round {r} checked", file=sys.stderr, flush=True)


def measurement_writer():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "nnz", "batch", "round", "method", "calls", "ns", "scaled_error"))
    return writer


def main(setup_file):
    rng = np.random.default_rng(int(sys.argv[1]))
    builds = csv.writer(setup_file, lineterminator="\n")
    builds.writerow(("model", "round", "method", "build_ns", "total_ns", "scaled_error"))
    writer = measurement_writer()
    with tempfile.TemporaryDirectory() as tmp:
        for name, (model, *bounds) in MODELS.items():
            print(f"Compiling {name}", file=sys.stderr, flush=True)
            pattern, methods = setup(name, model, bounds, rng, builds)
            methods.append(("JAX", jax_fn(model, pattern)))
            if name in CIRCUITS:
                methods.append(("OpenVAF", openvaf.build(N, name == "Tree", Path(tmp))))
            for batch in BATCHES:
                measure(name, batch, methods, model, pattern, bounds, rng, writer)


if __name__ == "__main__":
    with open(sys.argv[2], "w", newline="") as output:
        main(output)
