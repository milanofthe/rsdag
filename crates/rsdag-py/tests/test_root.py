"""The root of a function's residuals as a function: `rsdag.root` gives a
function that a scope calls with tracers, whose call runs a Newton
iteration inside the program and differentiates by the implicit function
theorem."""
import numpy as np
import pytest

import rsdag
from rsdag import OutputRole, ParamRole, Scope
from constants import LIBM

ATOL, RTOL = 1e-9, 1e-9


def kepler():
    """`z - a cos z` with the unknown `z` and the parameter `a`."""
    s = Scope()
    z = s.param(ParamRole.Free())
    a = s.param(ParamRole.Param())
    return s.close([(z - a * np.cos(z), OutputRole.Residual(0))], name="kepler")


def program(native):
    s = Scope()
    a = s.input()
    z, scaled = rsdag.root(kepler(), 30)(0.0, a, ATOL, RTOL)
    p = s.compile([z, scaled])
    if native:
        p.compile_native()
    return p


@pytest.mark.parametrize("native", [False, True])
def test_a_call_arrives_at_the_root(native):
    p = program(native)
    for a in (0.0, 0.3, 0.5):
        z, scaled = p.eval(a)
        assert scaled <= 1.0
        assert abs(z - a * np.cos(z)) <= ATOL + RTOL * abs(z) + LIBM


def test_native_and_interpreted_roots_agree_within_the_tolerance():
    """Both arrive, so each is within (atol + rtol |z|) / min r' of the
    root, where r' = 1 + a sin z >= 1/2 for |a| <= 1/2, and the residuals
    are within LIBM of the exact ones."""
    a = np.linspace(0.0, 0.5, 16)
    interpreted = np.asarray(program(False).eval_many(a)).reshape(-1, 2)
    native = np.asarray(program(True).eval_many(a)).reshape(-1, 2)
    assert np.all(interpreted[:, 1] <= 1.0) and np.all(native[:, 1] <= 1.0)
    each = (ATOL + RTOL * np.abs(native[:, 0]) + LIBM) / 0.5
    assert np.all(np.abs(native[:, 0] - interpreted[:, 0]) <= 2.0 * each)


def test_the_derivative_is_the_implicit_function_theorem():
    """dz/da = cos z / (1 + a sin z) at the computed z, forward and reverse."""
    s = Scope()
    a = s.input()
    z, _ = rsdag.root(kepler(), 30)(0.0, a, ATOL, RTOL)
    value = s.compile([z])
    forward = s.jacobian([z], wrt=[0])
    reverse = s.gradient(z, wrt=[0])
    for a_value in (0.1, 0.5):
        (z_value,) = value.eval(a_value)
        want = np.cos(z_value) / (1.0 + a_value * np.sin(z_value))
        for got in (forward.eval(a_value)[0], reverse.eval(a_value)[0]):
            assert abs(got - want) <= LIBM * (1.0 + abs(want))


def test_a_function_without_a_square_system_has_no_root():
    s = Scope()
    z, w = s.input(), s.input()
    f = s.close([(z - w, OutputRole.Residual(0))])
    with pytest.raises(ValueError, match="as many Free parameters as Residual outputs"):
        rsdag.root(f, 10)


def test_a_root_states_its_signature():
    g = rsdag.root(kepler(), 30)
    assert g.param_roles == [ParamRole.Free(), ParamRole.Param(), ParamRole.Param(), ParamRole.Param()]
    assert g.output_roles == [OutputRole.Plain(), OutputRole.Plain()]
