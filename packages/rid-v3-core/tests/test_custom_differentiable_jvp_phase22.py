import pytest

from rid_v3 import TensorEngine, add, multiply
from rid_v3.autograd import grad, jvp
from rid_v3.custom import custom_op


def _cube(engine):
    def vjp(upstream, inputs, output):
        (value,) = inputs
        three = engine.tensor([3.0], ())
        return (multiply(multiply(three, multiply(value, value)), upstream),)

    def jvp_rule(tangents, inputs, output):
        (value,) = inputs
        (tangent,) = tangents
        if tangent is None:
            tangent = engine.tensor([0.0], ())
        three = engine.tensor([3.0], ())
        return multiply(multiply(three, multiply(value, value)), tangent)

    @custom_op(
        vjp=vjp,
        jvp=jvp_rule,
        differentiable_vjp=vjp,
        differentiable_jvp=jvp_rule,
        name="cube",
    )
    def cube(value):
        return engine.tensor(
            [value.item() ** 3], (), requires_grad=value.requires_grad
        )

    return cube


def test_custom_jvp_can_build_a_graph_and_differentiate_primal_and_tangent():
    engine = TensorEngine(1_000_000)
    value = engine.tensor([2.0], (), requires_grad=True)
    tangent = engine.tensor([1.5], (), requires_grad=True)
    output = _cube(engine)(value)

    tangent_output = jvp(
        output, (value,), (tangent,), create_graph=True
    )
    assert tangent_output.item() == pytest.approx(18.0)

    derivative_by_primal = grad(tangent_output, value, create_graph=True)
    derivative_by_tangent = grad(tangent_output, tangent, create_graph=True)
    assert derivative_by_primal.item() == pytest.approx(18.0)
    assert derivative_by_tangent.item() == pytest.approx(12.0)


def test_custom_jvp_matches_packed_first_order_path():
    engine = TensorEngine(1_000_000)
    value = engine.tensor([2.0], (), requires_grad=True)
    tangent = engine.tensor([1.5], ())
    output = _cube(engine)(value)

    packed = jvp(output, (value,), (tangent,))
    graph = jvp(output, (value,), (tangent,), create_graph=True)
    assert packed.item() == pytest.approx(graph.item())
    assert graph.item() == pytest.approx(18.0)


def test_graph_jvp_fails_closed_without_explicit_rule():
    engine = TensorEngine(1_000_000)

    @custom_op(vjp=lambda upstream, inputs, output: (upstream,))
    def identity(value):
        return engine.tensor(
            [value.item()], (), requires_grad=value.requires_grad
        )

    value = engine.tensor([2.0], (), requires_grad=True)
    tangent = engine.tensor([1.0], ())
    with pytest.raises(RuntimeError, match="no differentiable JVP"):
        jvp(identity(value), (value,), (tangent,), create_graph=True)


def test_graph_jvp_requires_boolean_flag_and_graph_leaf_primals():
    engine = TensorEngine(1_000_000)
    value = engine.tensor([2.0], (), requires_grad=True)
    tangent = engine.tensor([1.0], ())
    output = _cube(engine)(value)
    with pytest.raises(TypeError, match="create_graph"):
        jvp(output, (value,), (tangent,), create_graph=1)

    intermediate = add(value, value)
    nested_output = _cube(engine)(intermediate)
    with pytest.raises(ValueError, match="graph leaves"):
        jvp(nested_output, (intermediate,), (tangent,), create_graph=True)
