from rid_v3 import TensorEngine, multiply
from rid_v3.autograd import grad
from rid_v3.custom import custom_op


def test_custom_op_supports_second_derivative_when_graph_vjp_is_supplied():
    engine = TensorEngine(1_000_000)

    def derivative(upstream, inputs, output):
        (value,) = inputs
        three = engine.tensor([3.0], ())
        return (multiply(multiply(three, multiply(value, value)), upstream),)

    @custom_op(vjp=derivative, differentiable_vjp=derivative, name="cube")
    def cube(value):
        return engine.tensor([value.item() ** 3], (), requires_grad=value.requires_grad)

    value = engine.tensor([2.0], (), requires_grad=True)
    output = cube(value)
    first = grad(output, value, create_graph=True)
    second = grad(first, value, create_graph=True)
    assert first.item() == 12.0
    assert second.item() == 12.0


def test_custom_op_without_graph_vjp_fails_closed():
    import pytest
    from rid_v3.ops import multiply

    engine = TensorEngine(1_000_000)

    @custom_op(vjp=lambda upstream, inputs, output: (multiply(
        engine.tensor([2.0], ()), multiply(inputs[0], upstream)
    ),))
    def square(value):
        return engine.tensor([value.item() ** 2], (), requires_grad=value.requires_grad)

    value = engine.tensor([3.0], (), requires_grad=True)
    with pytest.raises(RuntimeError, match="no differentiable VJP"):
        grad(square(value), value, create_graph=True)
