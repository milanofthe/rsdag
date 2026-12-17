"""A Python callable is an extern function of a scope: every evaluation of
a program that reads a call of it calls it with the values of the
arguments, its derivatives come from its Jacobian or from central
differences only where a program reads them, its exceptions reach the
caller of the program, and it runs from the pool without a deadlock."""
import math
import threading

import numpy as np
import pytest

import rsdag
from rsdag import OutputRole, ParamRole, Scope
from constants import EXTERN_DIFFERENCE, EXTERN_RELATIVE_DIFFERENCE, NEWTON_ROOT

POINTS = [(0.3, -0.4), (-0.9, 0.8), (1.0, 1.0), (0.0, -1.0)]


class Counted:
    def __init__(self, f):
        self.f = f
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self.f(*args)

    def take(self):
        calls, self.calls = self.calls, []
        return calls


def pair(a, b):
    return [math.sin(a) * b, math.exp(a - b)]


def pair_jacobian(a, b):
    return [[math.cos(a) * b, math.sin(a)], [math.exp(a - b), -math.exp(a - b)]]


def compile_with(scope, outputs, native):
    program = scope.compile(outputs)
    if native:
        program.compile_native()
    return program


@pytest.mark.parametrize("native", [False, True])
def test_values_are_the_callables_bit_for_bit(native):
    s = Scope()
    x, y = s.input(), s.input()
    f = s.extern(pair, 2, 2)
    u, v = f(x, y)
    w = s.extern(lambda a: a ** 3 - 1.0 / a, 1)(x * y)
    p = compile_with(s, [u, v, 2.0 * u + y, w, f(0.25, y)[1]], native)
    for a, b in POINTS[:3]:
        out = p.eval(a, b)
        assert out == [*pair(a, b), 2.0 * pair(a, b)[0] + b, (a * b) ** 3 - 1.0 / (a * b), pair(0.25, b)[1]]


@pytest.mark.parametrize("result", [
    lambda a: a + 1.0,
    lambda a: np.float64(a + 1.0),
    lambda a: np.array(a + 1.0),
    lambda a: [a + 1.0],
    lambda a: (a + 1.0,),
    lambda a: np.array([a + 1.0]),
    lambda a: 3,
])
def test_a_float_a_sequence_or_an_array_is_a_result(result):
    s = Scope()
    x = s.input()
    p = s.compile([s.extern(result, 1)(x)])
    assert p.eval(0.5) == [float(np.ravel(result(0.5))[0])]
    s = Scope()
    x = s.input()
    two = s.extern(lambda a: np.array([a, -a]), 1, 2)
    assert s.compile(two(x)).eval(0.5) == [0.5, -0.5]


@pytest.mark.parametrize("result", [
    lambda a: np.array([a, 9.0, -a, 9.0])[::2],
    lambda a: np.array([[a, 9.0], [-a, 9.0]])[:, 0],
    lambda a: np.array([a, -a], dtype=np.float32),
    lambda a: np.array([2, -2]) * int(2.0 * a),
    lambda a: memoryview(np.array([a, -a])),
])
def test_an_array_of_any_layout_and_type_is_a_result(result):
    s = Scope()
    x = s.input()
    assert s.compile(s.extern(result, 1, 2)(x)).eval(0.5) == [float(v) for v in np.asarray(result(0.5))]


@pytest.mark.parametrize("native", [False, True])
def test_a_result_of_the_wrong_length_or_type_is_an_error(native):
    returned = {"value": [1.0, 2.0]}
    s = Scope()
    x = s.input()
    f = s.extern(lambda a: returned["value"], 1, 2)
    p = compile_with(s, f(x), native)
    assert p.eval(0.0) == [1.0, 2.0]
    for value, error, message in [
        ([1.0, 2.0, 3.0], ValueError, "returned 3 values, expected 2"),
        ([1.0], ValueError, "returned 1 values, expected 2"),
        (1.0, TypeError, "returned float, expected a float or a sequence of 2 floats"),
        ("ab", TypeError, "returned str"),
        (None, TypeError, "returned NoneType"),
        ([1.0, "b"], TypeError, "returned list"),
        (np.array([1.0, 2.0, 3.0]), ValueError, "returned 3 values, expected 2"),
        (np.array([1.0]), ValueError, "returned 1 values, expected 2"),
        (np.array([[1.0, 2.0]]), TypeError, "returned ndarray"),
        (np.array([[1.0], [2.0]]), TypeError, "returned ndarray"),
    ]:
        returned["value"] = value
        with pytest.raises(error, match=message):
            p.eval(0.0)
    returned["value"] = [3.0, 4.0]
    assert p.eval(0.0) == [3.0, 4.0]


def test_a_jacobian_of_the_wrong_shape_is_an_error():
    s = Scope()
    x, y = s.input(), s.input()
    for wrong in [
        [[1.0, 2.0]], [[1.0], [2.0]], [1.0, 2.0], [[1.0, 2.0], [3.0, "x"]],
        np.ones((1, 2)), np.ones((2, 1)), np.ones(4), np.ones((2, 2, 1)), np.ones((4, 1)),
    ]:
        f = s.extern(pair, 2, 2, jacobian=lambda a, b, j=wrong: j)
        with pytest.raises(ValueError, match="expected 2 rows of 2 floats"):
            s.jacobian(f(x, y)).eval(0.1, 0.2)


def test_a_call_takes_the_tracers_of_its_own_scope():
    s = Scope()
    f = s.extern(pair, 2, 2)
    with pytest.raises(ValueError, match="inputs from different traces"):
        f(s.input(), Scope().input())
    with pytest.raises(ValueError, match="inputs from different traces"):
        f(Scope().input(), 1.0)
    u, v = f(0.5, 2.0)
    assert s.compile([u, v]).eval(0.0) == pair(0.5, 2.0)


@pytest.mark.parametrize("function", [pair, lambda a, b: np.array(pair(a, b))])
@pytest.mark.parametrize("native", [False, True])
def test_central_differences_are_within_their_bound(native, function):
    s = Scope()
    x, y = s.input(), s.input()
    u, v = s.extern(function, 2, 2)(x, y)
    J = s.jacobian([u, v])
    S = s.sparse_jacobian([u, v])
    G = s.gradient(u * v)
    for p in (J, S, G):
        if native:
            p.compile_native()
    for a, b in POINTS:
        exact = np.array(pair_jacobian(a, b))
        assert np.max(np.abs(np.array(J.eval(a, b)).reshape(2, 2) - exact)) <= EXTERN_DIFFERENCE
        assert np.max(np.abs(np.array(S.eval(a, b)) - exact.ravel())) <= EXTERN_DIFFERENCE
        f = pair(a, b)
        gradient = f[1] * exact[0] + f[0] * exact[1]
        assert np.max(np.abs(np.array(G.eval(a, b)) - gradient)) <= 2 * 7.39 * EXTERN_DIFFERENCE


def triple(a, b, c):
    return [a * b + c, math.sin(c) * a]


def triple_jacobian(a, b, c):
    return [[b, a, 1.0], [math.sin(c), 0.0, math.cos(c) * a]]


def test_the_difference_step_scales_with_the_argument():
    s = Scope()
    x = s.input()
    J = s.jacobian([s.extern(lambda a: a * a, 1)(x)])
    for a in (1e4, -3e5, 7.5e6):
        assert abs(J.eval(a)[0] - 2 * a) <= EXTERN_RELATIVE_DIFFERENCE * 2 * abs(a)


@pytest.mark.parametrize("native", [False, True])
def test_a_jacobian_callable_gives_the_derivatives_exactly(native):
    s = Scope()
    x, y = s.input(), s.input()
    u, v = s.extern(pair, 2, 2, jacobian=pair_jacobian)(x * x, y)
    w, z = s.extern(triple, 3, 2, jacobian=triple_jacobian)(x, y, x * y)
    J = s.jacobian([u, v, w, z])
    if native:
        J.compile_native()
    for a, b in POINTS:
        j = pair_jacobian(a * a, b)
        t = triple_jacobian(a, b, a * b)
        assert J.eval(a, b) == [
            j[0][0] * (2 * a), j[0][1],
            j[1][0] * (2 * a), j[1][1],
            t[0][0] + t[0][2] * b, t[0][1] + t[0][2] * a,
            t[1][0] + t[1][2] * b, t[1][1] + t[1][2] * a,
        ]


@pytest.mark.parametrize("array", [
    lambda jacobian: np.array(jacobian),
    lambda jacobian: np.array(jacobian).T.copy().T,
    lambda jacobian: np.repeat(np.array(jacobian), 2, axis=1)[:, ::2],
    lambda jacobian: np.array(jacobian, dtype=np.longdouble),
])
def test_the_jacobian_may_be_an_array(array):
    s = Scope()
    x, y = s.input(), s.input()
    f = s.extern(pair, 2, 2, jacobian=lambda a, b: array(pair_jacobian(a, b)))
    assert s.jacobian(f(x, y)).eval(0.3, 0.4) == list(np.ravel(pair_jacobian(0.3, 0.4)))


def test_the_jacobian_of_some_inputs_may_be_an_array():
    s = Scope()
    x, y = s.input(), s.input()
    first = lambda a, b: np.array(pair_jacobian(a, b))[:, :1]
    J = s.jacobian(s.extern(pair, 2, 2, jacobian=first, wrt=[0])(x, y))
    for a, b in POINTS:
        column = np.array(J.eval(a, b)).reshape(2, 2)[:, 0]
        assert np.array_equal(column, np.array(pair_jacobian(a, b))[:, 0])
    row = s.extern(pair, 2, 2, jacobian=lambda a, b: np.ones((1, 2)), wrt=[0])
    with pytest.raises(ValueError, match="expected 2 rows of 1 floats"):
        s.jacobian(row(x, y)).eval(0.1, 0.2)


@pytest.mark.parametrize("native", [False, True])
def test_a_jacobian_of_some_inputs_leaves_the_others_to_central_differences(native):
    f = Counted(pair)
    first = Counted(lambda a, b: [[math.cos(a) * b], [math.exp(a - b)]])
    s = Scope()
    x, y = s.input(), s.input()
    J = s.jacobian(s.extern(f, 2, 2, jacobian=first, wrt=[0])(x, y))
    swapped = lambda a, b: [row[::-1] for row in pair_jacobian(a, b)]
    P = s.jacobian(s.extern(pair, 2, 2, jacobian=swapped, wrt=[1, 0])(x, y))
    if native:
        J.compile_native()
        P.compile_native()
    for a, b in POINTS:
        exact = np.array(pair_jacobian(a, b))
        partial = np.array(J.eval(a, b)).reshape(2, 2)
        assert np.array_equal(partial[:, 0], exact[:, 0])
        assert np.max(np.abs(partial[:, 1] - exact[:, 1])) <= EXTERN_DIFFERENCE
        assert (len(f.take()), len(first.take())) == (2, 1), "two calls for the other input"
        assert P.eval(a, b) == list(exact.ravel())


def test_the_inputs_of_a_jacobian_are_distinct_inputs_of_the_function():
    s = Scope()
    with pytest.raises(ValueError, match="wrt names the inputs of a jacobian"):
        s.extern(pair, 2, 2, wrt=[0])
    for wrong in ([0, 0], [2], [0, 1, 2]):
        with pytest.raises(ValueError, match="wrt takes distinct indices of the 2 inputs"):
            s.extern(pair, 2, 2, jacobian=pair_jacobian, wrt=wrong)
    x, y = s.input(), s.input()
    f = s.extern(pair, 2, 2, jacobian=pair_jacobian, wrt=[0])
    with pytest.raises(ValueError, match="expected 2 rows of 1 floats"):
        s.jacobian(f(x, y)).eval(0.1, 0.2)
    empty = s.extern(pair, 2, 2, jacobian=pair_jacobian, wrt=[])
    central = np.array(s.jacobian(empty(x, y)).eval(0.3, -0.4))
    assert np.max(np.abs(central - np.ravel(pair_jacobian(0.3, -0.4)))) <= EXTERN_DIFFERENCE


def residual(x, y):
    if x > 100.0:
        raise AssertionError("diverged")
    return [float(x) * x + y * y - 4.0, x - y]


@pytest.mark.parametrize("native", [False, True])
def test_newton_converges_to_the_root_over_an_extern_residual(native):
    s = Scope()
    x, y = s.input(), s.input()
    r = s.extern(residual, 2, 2)(x, y)
    system = s.sparse_jacobian(r, include_values=True)
    if native:
        system.compile_native()
    rows, cols = system.pattern
    z = np.array([3.0, 0.5])
    for _ in range(20):
        out = system.eval(*z)
        J = np.zeros((2, 2))
        J[rows, cols] = out[2:]
        z = z - np.linalg.solve(J, out[:2])
    assert np.max(np.abs(z - math.sqrt(2.0))) <= NEWTON_ROOT


@pytest.mark.parametrize("native", [False, True])
def test_the_callable_runs_once_per_distinct_call_and_derivatives_only_where_read(native):
    f = Counted(pair)
    jac = Counted(pair_jacobian)
    s = Scope()
    x, y = s.input(), s.input()
    e = s.extern(f, 2, 2)
    u, v = e(x, y)
    again = e(x, y)[0]
    other = e(y, x)[0]
    values = compile_with(s, [u, v, again], native)
    for _ in range(3):
        values.eval(0.3, 0.4)
    assert f.take() == [(0.3, 0.4)] * 3, "both outputs and the same call twice: one call"
    compile_with(s, [u, other], native).eval(0.3, 0.4)
    assert sorted(f.take()) == [(0.3, 0.4), (0.4, 0.3)]
    J = s.jacobian([u, v])
    if native:
        J.compile_native()
    J.eval(0.3, 0.4)
    assert len(f.take()) == 4, "two calls per argument, no call for the value"
    with_values = s.sparse_jacobian([u, v], include_values=True)
    with_values.eval(0.3, 0.4)
    assert len(f.take()) == 5

    g = Scope()
    x, y = g.input(), g.input()
    u, v = g.extern(f, 2, 2, jacobian=jac)(x, y)
    compile_with(g, [u, v], native).eval(0.3, 0.4)
    assert (len(f.take()), len(jac.take())) == (1, 0), "no derivative read"
    D = g.jacobian([u, v])
    if native:
        D.compile_native()
    D.eval(0.3, 0.4)
    assert (len(f.take()), len(jac.take())) == (0, 1), "no value read"


@pytest.mark.parametrize("native", [False, True])
def test_impure_callables_give_a_new_value_per_evaluation(native):
    counter = iter(range(1000))
    s = Scope()
    x = s.input()
    tick = s.extern(lambda: float(next(counter)), 0)
    shifted = s.extern(lambda c: float(next(counter)) + c, 1)
    p = compile_with(s, [tick(), shifted(10.0), x], native)
    for k in range(3):
        out = p.eval(0.0)
        assert sorted([out[0], out[1] - 10.0]) == [2.0 * k, 2.0 * k + 1.0]

    def draws(seed):
        rng = np.random.default_rng(seed)
        s = Scope()
        x = s.input()
        draw = s.extern(lambda a: rng.standard_normal(), 1)
        p = compile_with(s, [draw(x), draw(2.0 * x)], native)
        return np.array([p.eval(1.0) for _ in range(4)])

    drawn = draws(7)
    reference = np.random.default_rng(7).standard_normal(8).reshape(4, 2)
    assert np.array_equal(np.sort(drawn, axis=1), np.sort(reference, axis=1))
    assert np.array_equal(draws(7), drawn)


def test_two_externs_of_one_callable_are_two_functions():
    f = Counted(lambda a: 2.0 * a)
    s = Scope()
    x = s.input()
    p = s.compile([s.extern(f, 1)(x), s.extern(f, 1)(x)])
    assert p.eval(1.5) == [3.0, 3.0]
    assert f.take() == [(1.5,), (1.5,)]


def test_a_parameter_argument_is_called_in_every_evaluation():
    f = Counted(lambda a: a * a)
    inner = Scope()
    k, z = inner.param(ParamRole.Param()), inner.param(ParamRole.State(0))
    cell = inner.close([(inner.extern(f, 1)(k) * z, OutputRole.StateDeriv(0))])
    outer = Scope()
    k, z = outer.param(ParamRole.Param()), outer.param(ParamRole.State(0))
    p = outer.compile([cell(k, z)[0], cell(3.0, z)[0]])
    for _ in range(3):
        assert p.eval(2.0, 0.5) == [2.0, 4.5]
    assert sorted(f.take()) == [(2.0,)] * 3 + [(3.0,)] * 3
    out = np.empty(2)
    bound = p.bind(np.array([2.0, 0.5]), out)
    for _ in range(3):
        bound()
        assert out.tolist() == [2.0, 4.5]
    assert sorted(f.take()) == [(2.0,)] * 3 + [(3.0,)] * 3


class Refused(Exception):
    pass


@pytest.mark.parametrize("native", [False, True])
def test_an_exception_reaches_the_caller_and_the_program_stays_usable(native):
    raised = Refused("negative argument")

    def careful(a):
        if a < 0.0:
            raise raised
        return math.sqrt(a)

    s = Scope()
    x = s.input()
    root = s.extern(careful, 1)
    p = compile_with(s, [root(x) + root(x + 1.0)], native)
    batch = np.array([[4.0], [-9.0], [1.0]])
    out = np.empty(1)
    bound = p.bind(np.array([-1.0]), out)
    for run in (lambda: p.eval(-1.0), lambda: p.eval_many(batch), bound):
        with pytest.raises(Refused) as info:
            run()
        assert info.value is raised
        assert any(entry.name == "careful" for entry in info.traceback)
        assert p.eval(4.0) == [2.0 + math.sqrt(5.0)]
    assert p.eval_many(np.array([[0.0], [3.0]])) == [1.0, math.sqrt(3.0) + 2.0]


def test_an_exception_ends_the_evaluation():
    f = Counted(lambda a: a if a < 2.0 else 1.0 / 0.0)
    s = Scope()
    x = s.input()
    e = s.extern(f, 1)
    p = s.compile([e(x), e(x + 1.0), e(x + 2.0)])
    with pytest.raises(ZeroDivisionError):
        p.eval(1.0)
    calls = [a for (a,) in f.take()]
    assert calls[-1] >= 2.0 and all(a < 2.0 for a in calls[:-1])


def test_a_second_derivative_is_refused_when_the_program_is_built():
    s = Scope()
    x, y = s.input(), s.input()
    u, v = s.extern(pair, 2, 2)(x, y)
    first = s.jacobian([u])
    message = "second derivative of an extern function"
    with pytest.raises(ValueError, match=message):
        s.jacobian(first.compose(x, y))
    with pytest.raises(ValueError, match=message):
        s.gradient(s.gradient(u * v).compose(x, y)[0])
    inner = Scope()
    a = inner.input()
    slope = inner.close([inner.jacobian([inner.extern(math.sin, 1)(a)]).compose(a)[0]])
    with pytest.raises(ValueError, match=message):
        s.jacobian([slope(x)[0]])
    assert s.jacobian([u * v]).eval(0.0, 0.0)[0] == pytest.approx(0.0)
    assert s.compile([first.compose(x, y)[0]]).eval(0.0, 2.0) == pytest.approx([2.0])


def test_calls_run_inside_functions_and_composed_programs():
    f = Counted(lambda a, b: a - b)
    inner = Scope()
    a, b = inner.input(), inner.input()
    e = inner.extern(f, 2)
    cell = inner.close([e(a, b) * 2.0])
    program = inner.compile([e(a, b) + 1.0])
    outer = Scope()
    xs = [outer.input() for _ in range(4)]
    p = outer.compile([cell(xs[k], xs[k + 1])[0] + program.compose(xs[k + 1], xs[k])[0] for k in range(3)])
    x = [0.5, 1.5, -2.0, 4.0]
    assert p.eval(*x) == [(x[k] - x[k + 1]) * 2.0 + (x[k + 1] - x[k] + 1.0) for k in range(3)]
    assert len(f.take()) == 6
    J = outer.jacobian([cell(xs[0], xs[1])[0]])
    assert J.eval(*x) == pytest.approx([2.0, -2.0, 0.0, 0.0], abs=4 * EXTERN_DIFFERENCE)


def test_calls_run_in_program_order_on_the_evaluating_thread():
    order = Counted(lambda a: a)
    threads = Counted(lambda a: float(threading.get_ident()))
    n = 256
    s = Scope()
    xs = [s.input() for _ in range(n)]
    e = s.extern(order, 1)
    outputs = [e(xs[k] * xs[(k + 1) % n]) for k in range(n)]
    p = s.compile(outputs)
    native = s.compile(outputs)
    native.compile_native()
    assert p.n_ops >= 256
    x = list(np.linspace(0.5, 1.5, n))
    rsdag.set_threads(4)
    try:
        p.eval(*x)
        first = order.take()
        assert len(first) == n
        for program in (p, native, p, native):
            program.eval(*x)
            assert order.take() == first
        caller = s.extern(threads, 1)
        q = s.compile([caller(xs[k] * xs[(k + 1) % n]) for k in range(n)])
        assert set(q.eval(*x)) == {float(threading.get_ident())}
    finally:
        rsdag.set_threads(0)


def finishes(run, seconds=60.0):
    result = {}

    def target():
        result["value"] = run()

    t = threading.Thread(target=target)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), "the evaluation did not finish"
    return result["value"]


def wide(scope, e, xs):
    cell = Scope()
    a, b = cell.input(), cell.input()
    body = a
    for _ in range(12):
        body = np.sin(body) * b
    device = cell.close([body])
    outputs = []
    for k in range(len(xs) - 1):
        out = device(xs[k], e(xs[k + 1]))[0]
        for _ in range(16):
            out = np.cos(out) * xs[k] + xs[k + 1]
        outputs.append(out)
    return outputs


@pytest.mark.parametrize("native", [False, True])
def test_the_pool_runs_programs_with_extern_calls_without_a_deadlock(native):
    f = Counted(lambda a: a + 1.0)
    rsdag.set_threads(4)
    try:
        s = Scope()
        xs = [s.input() for _ in range(200)]
        e = s.extern(f, 1)
        p = compile_with(s, wide(s, e, xs), native)
        assert p.n_ops >= 256
        x = np.linspace(0.1, 0.9, 200)
        serial = p.eval(*x)
        f.take()
        assert finishes(lambda: p.eval(*x)) == serial
        assert len(f.take()) == 199
        batch = np.tile(x, (64, 1)) + np.linspace(0.0, 0.1, 64)[:, None]
        many = finishes(lambda: p.eval_many(batch))
        assert many == [v for row in batch for v in p.eval(*row)]
        out = np.empty((64, p.n_outputs))
        bound = p.bind(batch, out)
        finishes(bound)
        assert out.ravel().tolist() == many
        single = np.empty(p.n_outputs)
        finishes(p.bind(x, single))
        assert single.tolist() == serial
        threads = [threading.Thread(target=lambda: p.eval_many(batch)) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60.0)
            assert not t.is_alive()
    finally:
        rsdag.set_threads(0)
