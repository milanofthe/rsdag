"""A Python branch on a traced value is a select of the graph."""

import numpy as np
import pytest

import rsdag
from rsdag import Scope, TracerArray, grad, jacobian, jit, where


def friction(v):
    return 0.3 if v > 0.0 else -0.3 if v < 0.0 else 0.0


def saturation(x, y):
    if x < -1.0:
        return -1.0
    if x > y:
        return y
    return x


def quadrant(x, y):
    if x > 0.0 and y > 0.0:
        return x * y
    if x > 0.0 or y > 0.0:
        return x + y
    return -1.0


def bounded(x, y):
    z = max(x, y, 0.5)
    if not 0.0 < y <= 2.0:
        z = z - min(x, y)
    return z


def prefix(x, y):
    total = 0.0
    for value in (x, y, x * y):
        if value < 0.0:
            break
        total = total + value
    return total


def nonzero(x, y):
    return y if x else -y


POINTS = [-np.inf, -2.0, -1.0, -0.0, 0.0, 0.5, 1.0, 2.0, 3.0, np.inf, np.nan]


@pytest.mark.parametrize("function", [saturation, quadrant, bounded, prefix, nonzero])
@pytest.mark.parametrize("native", [False, True])
def test_a_traced_function_takes_the_branches_that_python_takes(function, native):
    f = jit(function, native=native)
    for x in POINTS:
        for y in POINTS:
            got, want = f(x, y), function(x, y)
            assert got == want or (np.isnan(got) and np.isnan(want)), (x, y)


def test_a_branch_is_the_expression_of_where():
    scope = Scope()
    v = scope.input()
    assert scope.trace(friction, v).id == where(v > 0.0, 0.3, where(v < 0.0, -0.3, 0.0)).id


def test_the_function_runs_once_per_path():
    runs = []

    def signs(x):
        runs.append(None)
        return [1.0 if value > 0.0 else -1.0 for value in x]

    scope = Scope()
    x = [scope.input() for _ in range(3)]
    traced = scope.trace(signs, x)
    assert len(runs) == 2**3
    assert [value.id for value in traced] == [where(value > 0.0, 1.0, -1.0).id for value in x]


def test_a_condition_keeps_its_truth_value_within_a_run():
    runs = []

    def function(x):
        runs.append(None)
        scale = 1.0 if x > 0.0 else 2.0
        value = x if x > 0.0 else -x
        return scale * value

    scope = Scope()
    x = scope.input()
    traced = scope.trace(function, x)
    assert len(runs) == 2
    assert traced.id == where(x > 0.0, 1.0 * x, 2.0 * -x).id


def test_a_constant_condition_is_no_branch():
    scope = Scope()
    x = scope.input()
    two = scope.constant(2.0)
    runs = []

    def function(x):
        runs.append(None)
        return x if two > 1.0 else -x

    assert scope.trace(function, x).id == x.id
    assert len(runs) == 1


def test_a_trace_inside_a_branch_keeps_the_decision_of_the_branch():
    scope = Scope()
    x = scope.input()

    def function(x):
        return scope.trace(friction, x) if x > 0.0 else x

    assert scope.trace(function, x).id == where(x > 0.0, 0.3, x).id


def test_lists_and_tuples_are_joined_element_by_element():
    def function(x, y):
        if x > y:
            return [x, (y, np.array([x, y]))]
        return [y, (x, np.array([y - x, 2.0]))]

    scope = Scope()
    x, y = scope.input(), scope.input()
    first, (second, rest) = scope.trace(function, x, y)
    program = scope.compile([first, second, *rest])
    for a, b in [(2.0, 0.5), (0.5, 2.0), (1.0, 1.0)]:
        first, (second, rest) = function(a, b)
        assert program.eval(a, b) == [first, second, *rest]


def test_the_derivative_of_a_branch_is_the_derivative_of_the_arm_taken():
    def function(x):
        return [np.log(x[0]) if x[0] > 0.0 else x[0] * x[0]]

    J = jacobian(function)
    assert J(np.array([2.0])).tolist() == [[0.5]]
    assert J(np.array([-3.0])).tolist() == [[-6.0]]


def test_a_function_with_more_paths_than_the_bound_is_refused():
    def halve(x):
        while x > 1.0:
            x = x / 2.0
        return x

    def signs(x):
        return [1.0 if value > 0.0 else -1.0 for value in x]

    with pytest.raises(ValueError, match="paths"):
        jit(halve)(8.0)
    x = np.linspace(-1.0, 1.0, 10)
    assert jit(signs)(x).tolist() == signs(x)
    with pytest.raises(ValueError, match="paths"):
        jit(signs)(np.linspace(-1.0, 1.0, 11))


def test_a_function_that_branches_differently_in_a_second_run_is_refused():
    runs = []

    def function(x, y):
        runs.append(None)
        first = x if len(runs) == 1 else y
        return 1.0 if first > 0.0 else 2.0

    def shorter(x):
        runs.append(None)
        return (1.0 if x > 0.0 else 2.0) if len(runs) == 1 else 3.0

    scope = Scope()
    with pytest.raises(ValueError, match="other branches"):
        scope.trace(function, scope.input(), scope.input())
    runs.clear()
    with pytest.raises(ValueError, match="fewer branches"):
        scope.trace(shorter, scope.input())


def test_a_truth_value_outside_a_trace_is_refused():
    scope = Scope()
    x = scope.input()

    def failing(x):
        if x > 0.0:
            raise KeyError("arm")
        return x

    with pytest.raises(TypeError):
        bool(x > 0.0)
    with pytest.raises(KeyError):
        scope.trace(failing, x)
    with pytest.raises(TypeError):
        bool(x > 0.0)


ARRAY_CASES = [
    ("maximum", lambda x, y: np.maximum(x, y), lambda x, y: rsdag.maximum(x, y)),
    ("minimum", lambda x, y: np.minimum(x, y), lambda x, y: rsdag.minimum(x, y)),
    ("fmax", lambda x, y: np.fmax(x, y), lambda x, y: rsdag.maximum(x, y)),
    ("fmin", lambda x, y: np.fmin(x, y), lambda x, y: rsdag.minimum(x, y)),
    ("clip", lambda x, y: np.clip(x, -0.5, y), lambda x, y: rsdag.clip(x, -0.5, y)),
    ("clip_kw", lambda x, y: np.clip(x, a_min=-0.5, a_max=y), lambda x, y: rsdag.clip(x, -0.5, y)),
    ("clip_method", lambda x, y: x.clip(-0.5, y), lambda x, y: rsdag.clip(x, -0.5, y)),
    ("where", lambda x, y: np.where(x > 0.5, x, y), lambda x, y: rsdag.where(rsdag.gt(x, 0.5), x, y)),
    ("sign", lambda x, y: np.sign(x), lambda x, y: rsdag.sign(x)),
    ("heaviside", lambda x, y: np.heaviside(x, y), lambda x, y: rsdag.heaviside(x, y)),
    ("lt", lambda x, y: x < y, lambda x, y: rsdag.lt(x, y)),
    ("le", lambda x, y: x <= y, lambda x, y: rsdag.le(x, y)),
    ("gt", lambda x, y: x > y, lambda x, y: rsdag.gt(x, y)),
    ("ge", lambda x, y: x >= y, lambda x, y: rsdag.ge(x, y)),
    ("eq", lambda x, y: x == y, lambda x, y: rsdag.eq(x, y)),
    ("ne", lambda x, y: x != y, lambda x, y: rsdag.ne(x, y)),
    ("reflected_lt", lambda x, y: 0.5 < x, lambda x, y: rsdag.gt(x, 0.5)),
]


@pytest.mark.parametrize("name,numpy_fn,rsdag_fn", ARRAY_CASES, ids=[c[0] for c in ARRAY_CASES])
def test_numpy_array_conditions_trace_without_branching(name, numpy_fn, rsdag_fn):
    n = 1024
    scope = Scope()
    x = np.array([scope.input() for _ in range(n)], dtype=object)
    y = np.array([scope.input() for _ in range(n)], dtype=object)
    runs = []

    def traced(a, b):
        runs.append(None)
        return numpy_fn(a, b)

    out = scope.trace(traced, x, y)
    want = rsdag_fn(x, y)
    assert len(runs) == 1
    assert isinstance(out, TracerArray)
    assert [e.id for e in out] == [e.id for e in want]


@pytest.mark.parametrize("native", [False, True])
def test_numpy_only_array_function_runs_through_jit_for_1024_elements(native):
    n = 1024
    x = np.linspace(-2.0, 2.0, n)
    f = jit(lambda a: np.where(a > 0.5, a, 0.1), native=native)
    assert np.array_equal(f(x), np.where(x > 0.5, x, 0.1))

    def pipeline(a):
        z = np.zeros_like(a)
        _ = np.where(z == 0)
        z = np.maximum(z, 0.0)
        b = a.copy()
        b += 0.25
        s = np.concatenate([b[: n // 2], b[n // 2 :].reshape(-1)])
        return np.where(s > 0.5, np.clip(s, -0.5, 1.0), np.sign(s) * (s < 0.0) + z)

    g = jit(pipeline, native=native)
    assert np.array_equal(g(x), pipeline(x))


def test_tracer_array_works_with_differentiation_and_explicit_construction():
    x = np.array([-1.5, 0.25, 2.0])
    fn = lambda a: np.sum(np.where(a > 0.0, a * a, -2.0 * a))
    assert np.array_equal(grad(fn)(x), np.array([-2.0, 0.5, 4.0]))

    def built_inside(a, b):
        arr = TracerArray([a, b, a - b])
        return np.where(arr > 0.0, np.clip(arr, -1.0, 1.0), 0.0)

    f = jit(built_inside)
    assert np.array_equal(f(0.5, -0.25), np.array([0.5, 0.0, 0.75]))
