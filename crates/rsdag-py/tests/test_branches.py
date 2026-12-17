"""A Python branch on a traced value is a select of the graph."""

import numpy as np
import pytest

from rsdag import Scope, jacobian, jit, where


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
