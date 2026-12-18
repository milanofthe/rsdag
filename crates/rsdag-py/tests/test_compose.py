"""Programs compose: a traced function called inside another trace is one
instance of its program there, and the outer program evaluates and
differentiates as the unrolled function would."""
import numpy as np
import pytest

import rsdag
from constants import ROUND_OFF, SUM_ORDER

cell = rsdag.jit(lambda a, b: [a * b, np.sin(a)])


def unrolled(x):
    return [x[k] * x[k + 1] + np.sin(x[k + 1]) for k in range(len(x) - 1)]


def composed(x):
    return [cell(x[k], x[k + 1])[0] + cell(x[k + 1], x[k])[1] for k in range(len(x) - 1)]


X = np.array([0.3, -0.7, 1.1, 0.4, 2.0])


@pytest.mark.parametrize("native", [False, True])
def test_a_composed_program_evaluates_as_unrolled(native):
    f = rsdag.jit(composed, native=native)
    assert np.allclose(f(X), rsdag.jit(unrolled, native=native)(X), rtol=ROUND_OFF, atol=ROUND_OFF)


def test_a_composed_program_differentiates_as_unrolled():
    J = rsdag.jacobian(composed)(X)
    R = rsdag.jacobian(unrolled)(X)
    assert J.shape == R.shape
    assert np.array_equal(J, R)
    g = rsdag.grad(lambda x: sum(composed(x)))(X)
    assert np.allclose(g, R.sum(axis=0), rtol=SUM_ORDER, atol=SUM_ORDER)


def test_programs_nest_and_take_numbers():
    pair = rsdag.jit(lambda u, v: cell(u, v)[0] - cell(v, 2.0)[1])
    outer = rsdag.jit(lambda x: [pair(x[k], x[k + 1]) for k in range(len(x) - 1)])
    flat = rsdag.jit(lambda x: [x[k] * x[k + 1] - np.sin(x[k + 1]) for k in range(len(x) - 1)])
    assert np.array_equal(outer(X), flat(X))
    J = rsdag.jacobian(outer)(X)
    for k in range(len(X) - 1):
        assert J[k, k] == pytest.approx(X[k + 1])
        assert J[k, k + 1] == pytest.approx(X[k] - np.cos(X[k + 1]))


def test_a_program_of_arrays_composes_elementwise():
    norm2 = rsdag.jit(lambda v: [v[0] * v[0] + v[1] * v[1]])
    f = rsdag.jit(lambda x: [norm2(x[0:2])[0], norm2(x[2:4])[0]])
    assert np.allclose(f(X[:4]), [X[0] ** 2 + X[1] ** 2, X[2] ** 2 + X[3] ** 2])


def test_direct_and_composed_calls_share_one_compiled_program():
    traces = []

    def body(a, b):
        traces.append((a, b))
        return [a * b, np.sin(a)]

    fn = rsdag.jit(body)
    assert fn(0.5, 2.0).tolist() == [1.0, np.sin(0.5)]
    assert len(traces) == 1

    outer = rsdag.jit(lambda x: [fn(x[0], x[1])[0] + fn(x[1], x[0])[1]])
    assert outer(np.array([0.5, 2.0])).tolist() == [1.0 + np.sin(2.0)]
    assert len(traces) == 1

    traces_rev = []

    def body_rev(v):
        traces_rev.append(v)
        return v[0] * v[1] + 1.0

    fn_rev = rsdag.jit(body_rev)
    outer_rev = rsdag.jit(lambda x: fn_rev(x[:2]) + fn_rev(x[2:]))
    assert outer_rev(np.array([2.0, 3.0, 4.0, 5.0])) == 28.0
    assert len(traces_rev) == 1
    assert fn_rev(np.array([2.0, 3.0])) == 7.0
    assert len(traces_rev) == 1
    assert fn_rev.program(np.array([0.0, 0.0])) is fn_rev.program([1.0, 2.0])
