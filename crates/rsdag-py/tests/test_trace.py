import numpy as np
import pytest

import rsdag
from rsdag import grad, gt, jacobian, jit, trace, where
from constants import FINITE_DIFFERENCE, LIBM, LINEAR_ALGEBRA, ROUND_OFF


def lorenz(x, t):
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    return [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]


def test_scalar_and_numpy_ufuncs():
    f = jit(lambda x: np.sin(x) * np.exp(-x) + x**3 / 2)
    x = 0.7
    assert f(x) == pytest.approx(np.sin(x) * np.exp(-x) + x**3 / 2, rel=LIBM, abs=LIBM)


def test_array_function_matches_numpy():
    f = jit(lorenz)
    x = np.array([1.0, 2.0, 3.0])
    y = f(x, 0.0)
    assert y.shape == (3,)
    assert np.array_equal(y, lorenz(x, 0.0))


def test_jacobian_matches_finite_differences():
    J = jacobian(lorenz)
    x = np.array([1.0, 2.0, 3.0])
    got = J(x, 0.0)
    assert got.shape == (3, 3)
    h = 1e-6
    fd = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        fd[:, j] = (np.asarray(lorenz(x + e, 0.0)) - np.asarray(lorenz(x - e, 0.0))) / (2 * h)
    assert np.allclose(got, fd, rtol=FINITE_DIFFERENCE, atol=FINITE_DIFFERENCE)


def test_gradient_reverse_mode():
    g = grad(lambda x: np.sum(x**2) + np.tanh(x[0] * x[1]))
    x = np.array([0.3, -0.4, 1.2])
    got = g(x)
    expect = 2 * x
    c = 1 - np.tanh(x[0] * x[1]) ** 2
    expect[0] += c * x[1]
    expect[1] += c * x[0]
    assert np.allclose(got, expect, rtol=LIBM, atol=LIBM)


def test_where_and_comparisons():
    f = jit(lambda x: where(x > 0.0, x, -x * 2.0))
    assert f(2.0) == 2.0
    assert f(-1.5) == 3.0
    v = jit(lambda x: where(gt(x, 1.0), x, 0.0))
    assert np.array_equal(v(np.array([0.5, 2.0])), np.array([0.0, 2.0]))


def test_maximum_minimum_and_clip_select_exactly():
    x = np.array([-2.0, -0.5, 0.25, 3.0])
    y = np.array([1.0, -1.0, 0.25, 2.0])
    f = jit(lambda a, b: [*rsdag.maximum(a, b), *rsdag.minimum(a, 0.5), *rsdag.clip(a, -1.0, b)])
    want = [*np.maximum(x, y), *np.minimum(x, 0.5), *np.clip(x, -1.0, y)]
    assert np.array_equal(f(x, y), want)
    g = jit(lambda a: rsdag.clip(a, -1.0, 1.0))
    assert [g(v) for v in (-2.0, 0.5, 2.0)] == [-1.0, 0.5, 1.0]
    assert np.array_equal(rsdag.clip(x, -1.0, 1.0), np.clip(x, -1.0, 1.0))


PAIRS = [
    (-1.5, 0.5), (2.0, -2.0), (0.3, 0.3), (0.0, -0.0), (-0.0, 0.0), (0.0, 1.0),
    (-1.0, 0.0), (np.inf, 1.0), (-np.inf, -1.0), (1e-300, -1e-300),
]

NUMPY_FUNCTIONS = [
    lambda a, b: np.sign(a),
    lambda a, b: np.maximum(a, b),
    lambda a, b: np.minimum(a, b),
    lambda a, b: np.fmax(a, 0.25),
    lambda a, b: np.fmin(0.25, a),
    lambda a, b: np.clip(a, -1.0, b),
    lambda a, b: np.clip(a, None, 0.25),
    lambda a, b: np.clip(a, -0.25, None),
    lambda a, b: np.where(a > b, a, 2.0 * b),
    lambda a, b: np.where(np.greater_equal(a, b), 1.0, -1.0),
    lambda a, b: np.where(np.less(a, b), 1.0, -1.0),
    lambda a, b: np.where(np.less_equal(a, b), 1.0, -1.0),
    lambda a, b: np.where(np.equal(a, b), 1.0, -1.0),
    lambda a, b: np.where(np.not_equal(a, b), 1.0, -1.0),
    lambda a, b: np.heaviside(a, 0.5),
    lambda a, b: np.heaviside(a, b),
]


@pytest.mark.parametrize("function", NUMPY_FUNCTIONS)
def test_numpy_functions_of_a_tracer_select_as_numpy_does(function):
    f = jit(function)
    for a, b in PAIRS:
        got, want = f(a, b), function(a, b)
        assert got == want, (a, b)


def test_numpy_functions_of_a_tracer_and_an_array_are_elementwise():
    y = np.array([-1.0, 0.0, 0.5, 2.0])
    f = jit(lambda a: [*np.maximum(a, y), *np.minimum(y, a), *np.where(a > y, a, y), *np.clip(y, a, None)])
    for a in (-2.0, 0.25, 3.0):
        want = [*np.maximum(a, y), *np.minimum(y, a), *np.where(a > y, a, y), *np.clip(y, a, None)]
        assert np.array_equal(f(a), want)


def test_numpy_loops_over_objects_call_the_operators_and_methods_of_a_tracer():
    y = np.array([1.0, -2.0, 0.5])

    def function(a, b):
        products = y * a + np.float64(2.0) * b
        return [
            *products, np.add(a, 1.0), np.multiply(b, a), np.arctan2(a, b), np.power(a, 2),
            np.add.reduce(np.stack([a, b, a])), np.hypot(a, np.float64(3.0)), *np.hstack([a, b]),
            ]

    f = jit(function)
    a, b = 0.7, -1.3
    assert np.allclose(f(a, b), function(a, b), rtol=LIBM, atol=LIBM)


def test_native_matches_the_interpreter():
    f = jit(lorenz, native=True)
    x = np.array([1.0, 2.0, 3.0])
    assert np.array_equal(f(x, 0.0), lorenz(x, 0.0))


def test_retrace_on_new_shape():
    f = jit(lambda x: np.sum(x))
    assert f(np.array([1.0, 2.0])) == 3.0
    assert f(np.array([1.0, 2.0, 3.0])) == 6.0


def test_jacobian_with_respect_to_second_argument():
    f = lambda x, t: [x[0] * t, x[1] * t * t]
    Jt = jacobian(f, wrt=1)
    got = Jt(np.array([2.0, 3.0]), 0.5)
    assert got.shape == (2, 1)
    assert np.allclose(got[:, 0], [2.0, 3.0])


def test_numpy_linear_algebra_patterns_trace():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])

    def f(x):
        y = A @ x
        z = np.dot(x, y)
        return [np.linalg.norm(x), z, np.sum(y * y)]

    x = np.array([0.3, -1.2])
    got = jit(f)(x)
    y = A @ x
    want = [np.linalg.norm(x), np.dot(x, y), np.sum(y * y)]
    assert np.allclose(got, want, rtol=ROUND_OFF, atol=ROUND_OFF)
    J = jacobian(f)(x)
    assert J.shape == (3, 2)
    assert np.allclose(J[0], x / np.linalg.norm(x), rtol=ROUND_OFF, atol=ROUND_OFF)


def test_program_reports_ops_and_dump():
    f = trace(lambda x: np.exp(x) * x, 1.0)
    p = f.program(1.0)
    assert p.n_inputs == 1 and p.n_outputs == 1 and p.n_ops >= 2
    assert "i0" in p.dump()


def test_tracer_defers_to_arrays_on_the_left():
    """A traced scalar times an array of tracers broadcasts elementwise: the
    binary operators return NotImplemented for an operand they cannot trace,
    so numpy's reflected operator runs."""
    import numpy as np
    from rsdag import Scope

    s = Scope()
    k = s.input()
    arr = np.array([s.input(), s.input()], dtype=object)
    for left, right in [(k * arr, arr * k), (k + arr, arr + k)]:
        assert isinstance(left, np.ndarray) and left.shape == (2,)
        assert [e.expr() for e in left] == [e.expr() for e in right]
    prog = s.compile(list(np.exp(arr / 4.0) * k) + list(k * arr) + list(k - arr))
    out = prog.eval([2.0, 0.5, 1.5])
    assert out == pytest.approx(
        [np.exp(0.125) * 2, np.exp(0.375) * 2, 1.0, 3.0, 1.5, 0.5]
    )

    untraceable = "no"
    with pytest.raises(TypeError):
        k * untraceable


def test_numpy_ufuncs_by_name_and_reflected_operators():
    unary = [np.sin, np.cos, np.tan, np.arcsin, np.arccos, np.arctan, np.sinh, np.cosh,
             np.tanh, np.arcsinh, np.arctanh, np.exp, np.expm1, np.log, np.log10, np.log2,
             np.log1p, np.sqrt, np.cbrt, np.fabs, np.absolute, np.floor, np.ceil, np.rint,
             np.trunc]
    x = np.array([0.3, 0.45])
    f = jit(lambda x: [u(x) for u in unary])
    assert np.allclose(f(x), [u(x) for u in unary], rtol=LIBM, atol=LIBM)
    y = np.array([1.7, 0.6])
    g = jit(lambda x, y: [np.arctan2(x, y), np.hypot(x, y), np.fmod(x, y), np.power(y, x),
                          np.power(x, 3), 2.0 // y, 2.0 % y, x // 0.2, x % 0.2, 2.0 ** x])
    want = [np.arctan2(x, y), np.hypot(x, y), np.fmod(x, y), np.power(y, x), np.power(x, 3),
            2.0 // y, 2.0 % y, x // 0.2, x % 0.2, 2.0 ** x]
    assert np.allclose(g(x, y), want, rtol=LIBM, atol=LIBM)
    t = rsdag.Scope().input()
    with pytest.raises(AttributeError):
        t.no_such_function
    assert t.arccosh().expr() == t.acosh().expr()


def test_matmul_shapes():
    from rsdag import matmul
    A0 = np.arange(6.0).reshape(2, 3)
    v0 = np.array([1.0, -2.0])
    for f, args in [(lambda v, A: matmul(v, A), (v0, A0)),
                    (lambda A, x: matmul(A, x), (A0, v0[[0, 1, 0]])),
                    (lambda a, b: matmul(a, b), (A0[0], A0[1]))]:
        assert np.array_equal(jit(f)(*args), np.matmul(*args))


def test_arguments_by_buffer_sequence_or_conversion():
    x = np.array([1.0, 2.0, 3.0])
    want = np.asarray(lorenz(x, 0.5))
    for native in (False, True):
        f = jit(lorenz, native=native)
        assert np.array_equal(f(x, 0.5), want)
        assert np.array_equal(f([1.0, 2.0, 3.0], 0.5), want)
        assert np.array_equal(f(np.array([1, 2, 3]), np.float64(0.5)), want)
        assert np.array_equal(f(np.arange(1.0, 7.0)[::2] - [0.0, 1.0, 2.0], 0.5), want)
        assert np.array_equal(f(np.array(x, dtype=">f8"), np.array(0.5)), want)
        assert f.program(x, 0.5) is f.program([4.0, 5.0, 6.0], 1.0)
    p = f.program(x, 0.5)
    assert p.eval(x, 0.5) == want.tolist()
    assert p.eval([1.0, 2.0, 3.0, 0.5]) == want.tolist()
    out = np.empty(3)
    assert p.eval(x, 0.5, out=out) is out and np.array_equal(out, want)
    with pytest.raises(ValueError):
        p.eval(x)
    ro = np.empty(3)
    ro.flags.writeable = False
    with pytest.raises(BufferError):
        p.eval(x, 0.5, out=ro)
    with pytest.raises(TypeError):
        p.eval(x, 0.5, out=np.empty(3, dtype=">f8"))
    g = jit(lambda a: a[0] * 2.0)
    assert g(np.array([1.0, 2.0])) == 2.0
    assert np.array_equal(g(np.array([[1.0, 2.0]])), [2.0, 4.0])


def test_repr_of_a_deep_shared_expression_is_bounded():
    s = rsdag.Scope()
    x = y = s.input("x")
    for _ in range(64):
        y = y * y + y
    assert "over" in repr(y)
    assert repr(x * 2.0).startswith("Tracer(")


def test_matvec_traces_to_a_kernel():
    from rsdag import matmul, dot
    n = 10
    A0 = np.eye(n) * 4.0 + 0.1 * np.arange(n * n).reshape(n, n) / n
    x0 = np.linspace(0.1, 1.0, n)

    p = trace(lambda A, x: matmul(A, x), A0, x0).program(A0, x0)
    assert "Gemv" in p.dump()
    got = np.asarray(p.eval(np.concatenate([A0.ravel(), x0])))
    assert np.allclose(got, A0 @ x0, rtol=LINEAR_ALGEBRA, atol=LINEAR_ALGEBRA)
    J = jacobian(lambda A, x: matmul(A, x), wrt=1)(A0, x0)
    assert np.allclose(J, A0)
    assert np.isclose(trace(lambda a, b: dot(a, b), x0, x0)(x0, x0), np.dot(x0, x0))


def test_matmul_traces_to_one_gemm():
    from rsdag import matmul
    A0 = 0.1 * np.arange(8 * 6).reshape(8, 6)
    B0 = np.linspace(-1.0, 1.0, 6 * 3).reshape(6, 3)
    p = trace(lambda A, B: matmul(A, B), A0, B0).program(A0, B0)
    d = p.dump()
    assert d.count("Gemm(8x6") == 1 and "Gemv" not in d
    got = np.asarray(p.eval(np.concatenate([A0.ravel(), B0.ravel()]))).reshape(8, 3)
    assert np.allclose(got, A0 @ B0, rtol=LINEAR_ALGEBRA, atol=LINEAR_ALGEBRA)


def test_a_program_runs_many_inputs_and_from_many_threads():
    from concurrent.futures import ThreadPoolExecutor

    for native in (False, True):
        f = jit(lorenz, native=native)
        program = f.program(np.zeros(3), 0.0)
        xs = np.random.default_rng(0).standard_normal((64, 3))
        flat = np.concatenate([np.append(x, 0.0) for x in xs]).tolist()
        many = np.array(program.eval_many(flat)).reshape(64, 3)
        assert np.allclose(many, np.array([lorenz(x, 0.0) for x in xs]), rtol=ROUND_OFF, atol=ROUND_OFF)
        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(lambda x: f(x, 0.0), xs))
        assert np.array_equal(np.array(got), many)
        releases_gil = jit(lambda v: np.sin(v) * v, native=native)
        vs = np.random.default_rng(1).standard_normal((16, 400))
        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(releases_gil, vs))
        assert np.array_equal(np.array(got), np.array([releases_gil(v) for v in vs]))
        assert releases_gil.program(vs[0]).n_ops >= 256


def test_sparse_jacobian_matches_the_dense_one():
    def chain(x):
        return x[:-1] * x[1:] + np.sin(x[:-1])

    x = np.linspace(0.1, 0.9, 6)
    dense = jacobian(chain)(x)
    for native in (False, True):
        J = jacobian(chain, sparse=True, native=native)
        vals = J(x)
        rows, cols = J.pattern(x)
        assert len(vals) == 10
        got = np.zeros_like(dense)
        got[rows, cols] = vals
        assert np.array_equal(got, dense)


def test_values_and_sparse_jacobian_share_the_output_buffer():
    from rsdag import Scope

    scope = Scope()
    x, y = scope.input(), scope.input()
    program = scope.sparse_jacobian([x * y, x + 1], include_values=True)
    assert program.pattern == ([0, 0, 1], [0, 1, 0])
    for native in (False, True):
        if native:
            program.compile_native()
        assert program.eval([2.0, 3.0]) == [6.0, 3.0, 3.0, 2.0, 1.0]


def test_binding_owns_the_exports_and_reads_fresh_inputs_before_writing():
    import weakref

    scope = rsdag.Scope()
    x, y = scope.input(), scope.input()
    program = scope.compile([x + y, y])
    data = np.array([2., 3., 0.])
    ref = weakref.ref(data)
    run = program.bind(data[:2], data[1:])
    run()
    assert np.array_equal(data, [2., 5., 3.])
    program.compile_native()
    data[:2] = [4., 7.]
    del data, program
    run()
    assert np.array_equal(ref(), [4., 11., 7.])


def test_binding_batches_and_independent_workers():
    from concurrent.futures import ThreadPoolExecutor

    p = jit(lambda x: x * x).program(np.zeros(4))
    xs = np.arange(1024, dtype=float).reshape(-1, 4)
    xs.flags.writeable = False
    outs = [np.empty_like(xs) for _ in range(2)]
    calls = [p.bind(xs, out) for out in outs]
    with ThreadPoolExecutor(2) as pool:
        for native in (False, True):
            if native:
                p.compile_native()
            for out in outs:
                out.fill(np.nan)
            list(pool.map(lambda run: run(), calls))
            for out in outs:
                assert np.array_equal(out, xs * xs)


def test_binding_rejects_invalid_buffers_before_evaluation():
    p = jit(lambda x: x[:1]).program(np.zeros(2))
    x = np.arange(6, dtype=float)
    out = np.empty(3)
    with pytest.raises(TypeError):
        p.bind(x.astype(np.float32), out)
    for invalid in (x[:-1], x.reshape(2, 3), np.zeros(12)[::2]):
        with pytest.raises(ValueError):
            p.bind(invalid, out)
    with pytest.raises(ValueError):
        p.bind(x, out[:2])
    out.flags.writeable = False
    with pytest.raises(ValueError):
        p.bind(x, out)


def test_the_id_of_a_tracer_identifies_its_expression():
    scope = rsdag.Scope()
    x, y = scope.input(), scope.input()

    def f(scale):
        return np.sin(x) * scale + y

    assert f(2.0).id == f(2.0).id
    assert f(2.0).id != f(3.0).id
    assert x.id != y.id


def test_cross_scope_tracers_are_rejected_everywhere():
    s1 = rsdag.Scope()
    s2 = rsdag.Scope()
    x1 = s1.input()
    x2 = s2.input()
    with pytest.raises(ValueError, match="another scope"):
        s1.compile([x2])
    with pytest.raises(ValueError, match="another scope"):
        s1.close([x2])
    with pytest.raises(ValueError, match="another scope"):
        s1.close([(x2, rsdag.OutputRole.Plain())])
    with pytest.raises(ValueError, match="another scope"):
        s1.jacobian([x2])
    with pytest.raises(ValueError, match="another scope"):
        s1.sparse_jacobian([x2])
    with pytest.raises(ValueError, match="another scope"):
        s1.gradient(x2)
    assert s1.compile([x1]).eval(3.0) == [3.0]


def test_scope_accepts_any_iterable_of_outputs():
    s = rsdag.Scope()
    x, y = s.input(), s.input()
    prog_tuple = s.compile((x + y, x * y))
    prog_gen = s.compile(v for v in (x + y, x * y))
    prog_arr = s.compile(np.array([x + y, x * y], dtype=object))
    for p in (prog_tuple, prog_gen, prog_arr):
        assert p.eval(2.0, 3.0) == [5.0, 6.0]
    assert s.jacobian((x + y, x * y)).eval(2.0, 3.0) == [1.0, 1.0, 3.0, 2.0]
    assert s.jacobian(v for v in (x + y, x * y)).eval(2.0, 3.0) == [1.0, 1.0, 3.0, 2.0]
    sp = s.sparse_jacobian((x * 2.0, y * 3.0))
    assert sp.pattern == ([0, 1], [0, 1])
    assert sp.eval(4.0, 5.0) == [2.0, 3.0]


@pytest.mark.parametrize("native", [False, True])
def test_binding_zero_input_scalar_and_batched(native):
    s = rsdag.Scope()
    p = s.compile([1.5, -2.5])
    if native:
        p.compile_native()

    out1 = np.empty(2)
    run1 = p.bind(np.empty(0), out1)
    run1()
    assert out1.tolist() == [1.5, -2.5]

    out_batch = np.empty((4, 2))
    run_batch = p.bind(np.empty((4, 0)), out_batch)
    run_batch()
    assert np.array_equal(out_batch, np.tile([1.5, -2.5], (4, 1)))

    out_flat = np.empty(6)
    run_flat = p.bind(np.empty((3, 0)), out_flat)
    run_flat()
    assert out_flat.tolist() == [1.5, -2.5] * 3

    out_from_1d = np.empty((3, 2))
    run_from_1d = p.bind(np.empty(0), out_from_1d)
    run_from_1d()
    assert np.array_equal(out_from_1d, np.tile([1.5, -2.5], (3, 1)))

    out_empty = np.empty((0, 2))
    p.bind(np.empty((0, 0)), out_empty)()

    with pytest.raises(ValueError):
        p.bind(np.empty((4, 1)), out_batch)
    with pytest.raises(ValueError):
        p.bind(np.empty((4, 0)), np.empty((3, 2)))
    with pytest.raises(ValueError):
        p.bind(np.empty(1), out1)

    counter = iter(range(100))
    se = rsdag.Scope()
    pe = se.compile([se.extern(lambda: float(next(counter)), 0)()])
    if native:
        pe.compile_native()
    out_ticks = np.empty((5, 1))
    pe.bind(np.empty((5, 0)), out_ticks)()
    assert out_ticks.ravel().tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("native", [False, True])
def test_binding_disjoint_overlapping_and_unaligned(native):
    s = rsdag.Scope()
    xs = [s.input() for _ in range(4)]
    p = s.compile([xs[3], xs[2] + xs[0], xs[1] * 2.0, xs[0] - xs[3]])
    if native:
        p.compile_native()

    inp = np.array([1.0, 2.0, 3.0, 4.0])
    out = np.empty(4)
    run = p.bind(inp, out)
    run()
    assert out.tolist() == [4.0, 4.0, 4.0, -3.0]
    inp[:] = [5.0, -1.0, 2.0, 0.5]
    run()
    assert out.tolist() == [0.5, 7.0, -2.0, 4.5]

    batch_in = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, -1.0, 2.0, 0.5]])
    batch_out = np.empty_like(batch_in)
    run_batch = p.bind(batch_in, batch_out)
    run_batch()
    assert batch_out.tolist() == [[4.0, 4.0, 4.0, -3.0], [0.5, 7.0, -2.0, 4.5]]

    aliased = np.array([1.0, 2.0, 3.0, 4.0])
    run_alias = p.bind(aliased, aliased)
    run_alias()
    assert aliased.tolist() == [4.0, 4.0, 4.0, -3.0]

    shared = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 0.0])
    p.bind(shared[1:5], shared[0:4])()
    assert shared[:4].tolist() == [4.0, 4.0, 4.0, -3.0]
    shared[:] = [0.0, 1.0, 2.0, 3.0, 4.0, 0.0]
    p.bind(shared[1:5], shared[2:6])()
    assert shared[2:6].tolist() == [4.0, 4.0, 4.0, -3.0]

    raw = bytearray(4 * 8 + 1)
    unaligned = np.frombuffer(raw, dtype=np.float64, count=4, offset=1)
    with pytest.raises(TypeError):
        p.bind(unaligned, out)


def test_eval_many_out_buffer_and_upfront_validation():
    calls = []
    s = rsdag.Scope()
    x, y = s.input(), s.input()
    e = s.extern(lambda a: (calls.append(a), a + 1.0)[1], 1)
    p = s.compile([e(x) + y, x - y])

    batch = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    expected = np.array([[4.0, -1.0], [8.0, -1.0], [12.0, -1.0]])

    out2d = np.empty((3, 2))
    assert p.eval_many(batch, out=out2d) is out2d
    assert np.array_equal(out2d, expected)

    out1d = np.empty(6)
    assert p.eval_many(batch, out=out1d) is out1d
    assert np.array_equal(out1d, expected.ravel())

    calls.clear()
    ro = np.empty((3, 2))
    ro.flags.writeable = False
    with pytest.raises(BufferError):
        p.eval_many(batch, out=ro)
    with pytest.raises(TypeError):
        p.eval_many(batch, out=np.empty((3, 2), dtype=np.float32))
    with pytest.raises(TypeError):
        p.eval_many(batch, out=np.empty((3, 2), dtype=">f8"))
    with pytest.raises(ValueError):
        p.eval_many(batch, out=np.empty((2, 3)))
    with pytest.raises(ValueError):
        p.eval_many(batch, out=np.empty(5))
    with pytest.raises(ValueError):
        p.eval_many(batch, out=np.empty(12)[::2])
    with pytest.raises(BufferError):
        p.eval(1.0, 2.0, out=ro[0])
    with pytest.raises(ValueError):
        p.eval(1.0, 2.0, out=np.empty(3))
    assert calls == []


def test_set_threads_round_trip_and_batched_call_releases_gil():
    import threading

    try:
        rsdag.set_threads(2)
        assert rsdag.threads() == 2
        rsdag.set_threads(4)
        assert rsdag.threads() == 4

        leaf_scope = rsdag.Scope()
        q = [leaf_scope.input() for _ in range(4)]
        val = q[2] * q[0] + q[3] * q[1]
        for _ in range(8):
            val = np.sin(val) + q[0]
        leaf = leaf_scope.close([val])

        n_inst = 512
        outer = rsdag.Scope()
        xs = [outer.input() for _ in range(4 * n_inst)]
        outs = [leaf(*xs[4 * i:4 * i + 4])[0] for i in range(n_inst)]
        p = outer.compile(outs)
        p.compile_native()
        assert p.n_ops == 1

        x = np.linspace(0.1, 1.0, 4 * n_inst)
        ref = p.eval(x)

        results = [None, None]
        errors = []

        def worker(idx):
            try:
                out = np.empty(n_inst)
                run = p.bind(x, out)
                for _ in range(5):
                    run()
                results[idx] = out.tolist()
            except Exception as exc:
                errors.append(exc)

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert not errors
        assert results[0] == ref
        assert results[1] == ref
    finally:
        rsdag.set_threads(0)
        assert rsdag.threads() >= 1


def _build_prolog_program(pure=None):
    s = rsdag.Scope()
    x0, x1, p0, p1 = (s.input() for _ in range(4))
    c0 = np.sin(p0) * np.exp(p1) + p0 * p1
    c1 = np.cos(p1) / (1.0 + p0 * p0)
    y0 = c0 * x0 + c1 * x1
    y1 = c1 * np.sin(x0) - c0 * x1 * x1
    y2 = c0 + c1
    return s.compile([y0, y1, y2], pure=pure)


def test_prolog_pure_mask_forms_and_validation():
    unsplit = _build_prolog_program()
    assert unsplit.prolog_len == 0
    assert unsplit.state_len == 0

    for empty_pure in ([], (), range(0), [False, False, False, False], np.zeros(4, dtype=bool)):
        p = _build_prolog_program(pure=empty_pure)
        assert p.prolog_len == 0
        assert p.state_len == 0

    forms = [
        [2, 3],
        (2, 3),
        range(2, 4),
        (i for i in (2, 3)),
        np.array([2, 3]),
        [False, False, True, True],
        np.array([False, False, True, True]),
    ]
    ref_vals = unsplit.eval([0.4, -0.7, 1.2, 0.3])
    for form in forms:
        p = _build_prolog_program(pure=form)
        assert p.prolog_len > 0
        assert p.state_len > 0
        assert p.eval([0.4, -0.7, 1.2, 0.3]) == ref_vals

    with pytest.raises(ValueError, match="out of range"):
        _build_prolog_program(pure=[4])
    with pytest.raises(ValueError, match="out of range"):
        _build_prolog_program(pure=[-1])
    with pytest.raises(ValueError, match="length"):
        _build_prolog_program(pure=[True, False])
    with pytest.raises(ValueError, match="length"):
        _build_prolog_program(pure=[True, False, True, False, True])
    with pytest.raises(TypeError):
        _build_prolog_program(pure=[True, 2])
    with pytest.raises(TypeError):
        _build_prolog_program(pure=2)
    with pytest.raises(TypeError):
        _build_prolog_program(pure=[1.5])


@pytest.mark.parametrize("mode", ["interp", "native_before_bind", "native_after_bind", "native_after_prolog"])
def test_prolog_bound_eval_parity_caching_and_refresh(mode):
    unsplit = _build_prolog_program()
    prog = _build_prolog_program(pure=[2, 3])
    assert prog.prolog_len > 0 and prog.state_len > 0
    if mode == "native_before_bind":
        unsplit.compile_native()
        prog.compile_native()

    inp = np.array([0.4, -0.7, 1.2, 0.3])
    out = np.empty(3)
    run = prog.bind(inp, out)

    if mode == "native_after_bind":
        unsplit.compile_native()
        prog.compile_native()

    run.prolog()

    if mode == "native_after_prolog":
        unsplit.compile_native()
        prog.compile_native()

    for x0, x1 in ((0.4, -0.7), (-1.1, 2.3), (0.0, 0.5)):
        inp[0], inp[1] = x0, x1
        run()
        assert out.tolist() == unsplit.eval(inp)

    old_p0, old_p1 = inp[2], inp[3]
    inp[2], inp[3] = -2.5, 1.9
    run()
    assert out.tolist() == unsplit.eval([inp[0], inp[1], old_p0, old_p1])
    assert out.tolist() != unsplit.eval(inp)

    run.prolog()
    run()
    assert out.tolist() == unsplit.eval(inp)


@pytest.mark.parametrize("native", [False, True])
def test_prolog_auto_init_and_unsplit_noop(native):
    unsplit = _build_prolog_program()
    prog = _build_prolog_program(pure=[False, False, True, True])
    if native:
        unsplit.compile_native()
        prog.compile_native()

    inp_u = np.array([0.4, -0.7, 1.2, 0.3])
    out_u = np.empty(3)
    run_u = unsplit.bind(inp_u, out_u)
    run_u.prolog()
    run_u()
    assert out_u.tolist() == unsplit.eval(inp_u)

    inp = np.array([0.4, -0.7, 1.2, 0.3])
    out = np.empty(3)
    run = prog.bind(inp, out)
    run()
    assert out.tolist() == unsplit.eval(inp)

    old_p = inp[2:].copy()
    inp[2:] = [2.4, -0.9]
    run()
    assert out.tolist() == unsplit.eval([inp[0], inp[1], old_p[0], old_p[1]])
    run.prolog()
    run()
    assert out.tolist() == unsplit.eval(inp)


@pytest.mark.parametrize("native", [False, True])
def test_prolog_overlapping_buffers_and_batched_binding(native):
    s = rsdag.Scope()
    x0, x1, p0, p1 = (s.input() for _ in range(4))
    c0 = np.sin(p0) + np.exp(p1)
    c1 = np.cos(p1) * p0
    prog = s.compile([c0 * x0 + c1, c1 * x1 - c0, c0 + c1, x0 - x1], pure=[2, 3])
    ref = s.compile([c0 * x0 + c1, c1 * x1 - c0, c0 + c1, x0 - x1])
    if native:
        prog.compile_native()
        ref.compile_native()

    buf = np.array([0.5, -1.2, 0.8, 0.3])
    expected = ref.eval(buf)
    run = prog.bind(buf, buf)
    run.prolog()
    run()
    assert buf.tolist() == expected

    shared = np.array([0.5, -1.2, 0.8, 0.3, 0.0, 0.0])
    expected = ref.eval(shared[:4])
    run_partial = prog.bind(shared[:4], shared[2:])
    run_partial()
    assert shared[2:].tolist() == expected

    batch_in = np.array([
        [0.5, -1.2, 0.8, 0.3],
        [-0.3, 1.5, -0.4, 1.1],
        [2.0, 0.1, 1.7, -0.6],
    ])
    batch_out = np.empty_like(batch_in)
    run_batch = prog.bind(batch_in, batch_out)
    run_batch.prolog()
    run_batch()
    want = np.array([ref.eval(row) for row in batch_in])
    assert np.array_equal(batch_out, want)

    old_params = batch_in[:, 2:].copy()
    batch_in[:, 0] += 0.25
    batch_in[:, 2:] = 9.0
    run_batch()
    want_cached = np.array([
        ref.eval([batch_in[i, 0], batch_in[i, 1], old_params[i, 0], old_params[i, 1]])
        for i in range(len(batch_in))
    ])
    assert np.array_equal(batch_out, want_cached)

    run_batch.prolog()
    run_batch()
    want_refreshed = np.array([ref.eval(row) for row in batch_in])
    assert np.array_equal(batch_out, want_refreshed)


@pytest.mark.parametrize("native", [False, True])
def test_prolog_heavy_prolog_tiny_main_and_derivatives(native):
    s = rsdag.Scope()
    x, p = s.input(), s.input()
    acc = np.sin(p)
    for k in range(1, 160):
        acc = acc + np.sin(p * (0.01 * k)) * np.cos(p + 0.02 * k)
    prog = s.compile([acc * x + 1.0, acc - x], pure=[1])
    ref = s.compile([acc * x + 1.0, acc - x])
    assert prog.prolog_len >= 256
    assert prog.state_len > 0
    if native:
        prog.compile_native()
        ref.compile_native()

    inp = np.array([1.5, 0.7])
    out = np.empty(2)
    run = prog.bind(inp, out)
    run.prolog()
    run()
    assert out.tolist() == ref.eval(inp)
    inp[0] = -2.25
    run()
    assert out.tolist() == ref.eval(inp)

    sd = rsdag.Scope()
    u, v, a, b = (sd.input() for _ in range(4))
    w = np.sin(a) * np.exp(b) + a * b
    f0 = w * u * u + np.cos(b) * v
    f1 = w * v - np.exp(a) * u

    sp = sd.sparse_jacobian([f0, f1], wrt=[0, 1], include_values=True, pure=[2, 3])
    sp_ref = sd.sparse_jacobian([f0, f1], wrt=[0, 1], include_values=True)
    jac = sd.jacobian([f0, f1], wrt=[0, 1], pure=[False, False, True, True])
    jac_ref = sd.jacobian([f0, f1], wrt=[0, 1])
    gr = sd.gradient(f0 + f1, wrt=[0, 1], pure=[2, 3])
    gr_ref = sd.gradient(f0 + f1, wrt=[0, 1])

    for p_split, p_base in ((sp, sp_ref), (jac, jac_ref), (gr, gr_ref)):
        assert p_split.prolog_len > 0 and p_split.state_len > 0
        if native:
            p_split.compile_native()
            p_base.compile_native()
        iv = np.array([0.6, -0.8, 1.1, 0.4])
        ov = np.empty(p_split.n_outputs)
        r = p_split.bind(iv, ov)
        r.prolog()
        r()
        assert ov.tolist() == p_base.eval(iv)
        iv[0], iv[1] = -0.3, 1.4
        r()
        assert ov.tolist() == p_base.eval(iv)


@pytest.mark.parametrize("native", [False, True])
def test_rand_uniform_and_rand_stream(native):
    s = rsdag.Scope()
    stream, counter = s.input(), s.input()
    out = [
        rsdag.rand_uniform(counter),
        rsdag.rand_stream(stream, counter),
        rsdag.rand_stream(7.0, counter),
        rsdag.rand_stream(stream, 3.0),
    ]
    prog = s.compile(out)
    jac = s.jacobian(out)
    if native:
        prog.compile_native()
        jac.compile_native()

    for st in (0.0, 1.0, 42.5):
        for k in (0.0, 1.0, 2.0, 100.0):
            got = prog.eval([st, k])
            want = [
                rsdag.rand_uniform(k),
                rsdag.rand_stream(st, k),
                rsdag.rand_stream(7.0, k),
                rsdag.rand_stream(st, 3.0),
            ]
            assert got == want
            assert all(0.0 <= v < 1.0 for v in got)
            assert jac.eval([st, k]) == [0.0] * 8

    assert rsdag.rand_stream(0.0, 1.0) != rsdag.rand_stream(0.0, 2.0)
    assert rsdag.rand_stream(0.0, 1.0) != rsdag.rand_stream(1.0, 1.0)

    arr_fn = jit(lambda a, b: rsdag.rand_stream(a, b), native=native)
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([10.0, 20.0, 30.0])
    assert np.array_equal(arr_fn(a, b), rsdag.rand_stream(a, b))
    assert np.array_equal(
        jit(lambda x: rsdag.rand_uniform(x), native=native)(a),
        rsdag.rand_uniform(a),
    )

    s1, s2 = rsdag.Scope(), rsdag.Scope()
    with pytest.raises(ValueError):
        rsdag.rand_stream(s1.input(), s2.input())

