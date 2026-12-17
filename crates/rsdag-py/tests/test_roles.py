"""Functions with roles: a scope hands out parameters with a role and closes
functions over outputs with a role, and a function called inside another
scope evaluates as the expression written out."""
import numpy as np
import pytest

import rsdag
from rsdag import Crossing, OutputRole, ParamRole, Scope
from constants import ROUND_OFF

X, K, TAU, U = 0.7, 3.0, 0.25, -1.3


def lag():
    s = Scope()
    x = s.param(ParamRole.State(0))
    u = s.param(ParamRole.Input(0, 0))
    k = s.param(ParamRole.Param())
    tau = s.param(ParamRole.Param())
    output = s.close([(x, OutputRole.Output(0, 0))], params=[x], name="lag.output")
    dynamics = s.close([((k * u - x) / tau, OutputRole.StateDeriv(0))], name="lag.dynamics")
    return output, dynamics


def test_a_function_states_its_roles():
    output, dynamics = lag()
    assert output.name == "lag.output"
    assert output.param_roles == [ParamRole.State(0)]
    assert output.output_roles == [OutputRole.Output(0, 0)]
    assert dynamics.param_roles == [
        ParamRole.State(0), ParamRole.Input(0, 0), ParamRole.Param(), ParamRole.Param(),
    ]
    assert dynamics.output_roles == [OutputRole.StateDeriv(0)]
    assert dynamics.output_roles[0].id == 0
    assert dynamics.param_roles[1] != ParamRole.Input(0, 1)


def test_a_guard_keeps_its_direction():
    s = Scope()
    h = s.param(ParamRole.State(0))
    f = s.close([(h, OutputRole.Guard(0, Crossing.Falling))])
    assert f.output_roles[0].dir == Crossing.Falling
    assert f.output_roles[0] != OutputRole.Guard(0, Crossing.Rising)


def test_reads_gives_the_parameters_of_each_output():
    s = Scope()
    x = s.param(ParamRole.State(0))
    u = s.param(ParamRole.Input(0, 0))
    k = s.param(ParamRole.Param())
    f = s.close([x, k * u, 1.0])
    assert [sorted(r) for r in f.reads()] == [[0], [1, 2], []]


def test_reads_follows_calls():
    output, dynamics = lag()
    s = Scope()
    x, u, k, tau = (s.input() for _ in range(4))
    f = s.close([output(x)[0], dynamics(x, u, k, tau)[0]])
    assert [sorted(r) for r in f.reads()] == [[0], [0, 1, 2, 3]]


@pytest.mark.parametrize("native", [False, True])
def test_a_feedback_through_the_output_function_closes(native):
    output, dynamics = lag()
    s = Scope()
    x, k, tau = s.param(ParamRole.State(0)), s.param(ParamRole.Param()), s.param(ParamRole.Param())
    y = output(x)[0]
    dx = dynamics(x, -y, k, tau)[0]
    program = s.compile([y, dx])
    if native:
        program.compile_native()
    for k_value in (K, 2.0 * K):
        y_value, dx_value = program.eval(X, k_value, TAU)
        reference = (k_value * -X - X) / TAU
        assert y_value == X
        assert abs(dx_value - reference) <= ROUND_OFF * (1.0 + abs(reference))


def test_a_function_differentiates_through_its_calls():
    _, dynamics = lag()
    s = Scope()
    x, u, k, tau = (s.input() for _ in range(4))
    jacobian = s.jacobian([dynamics(x, u, k, tau)[0]], wrt=[0, 1])
    reference = np.array([-1.0 / TAU, K / TAU])
    assert np.allclose(jacobian.eval(X, U, K, TAU), reference, rtol=ROUND_OFF, atol=ROUND_OFF)


def test_an_output_cannot_read_a_parameter_that_params_leaves_out():
    s = Scope()
    x, u = s.param(ParamRole.State(0)), s.param(ParamRole.Input(0, 0))
    with pytest.raises(ValueError, match="params does not list"):
        s.close([x + u], params=[x])
    with pytest.raises(ValueError, match="parameters of this scope"):
        s.close([x], params=[x + u])
    with pytest.raises(ValueError, match="parameters of this scope"):
        s.close([x], params=[Scope().input()])


def test_a_call_takes_one_argument_per_parameter():
    output, _ = lag()
    s = Scope()
    with pytest.raises(ValueError, match="expected 1 inputs"):
        output(s.input(), s.input())


def test_scalar_tracers_compare():
    f = rsdag.jit(lambda a, b: rsdag.where(rsdag.gt(a, b), a, b))
    assert f(1.0, 2.0) == 2.0
    assert f(3.0, 2.0) == 3.0
