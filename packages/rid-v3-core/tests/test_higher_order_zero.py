from rid_v3 import TensorEngine, add, subtract, multiply, negate
from rid_v3.autograd import grad


def test_linear_primitives_keep_zero_higher_derivatives_differentiable():
    engine = TensorEngine(1_000_000)
    constant = engine.tensor([5.0], ())
    for operation, expected in (
        (lambda x: add(x, constant), 1.0),
        (lambda x: subtract(x, constant), 1.0),
        (negate, -1.0),
    ):
        x = engine.tensor([2.0], (), requires_grad=True)
        first = grad(operation(x), x, create_graph=True)
        second = grad(first, x, create_graph=True)
        third = grad(second, x, create_graph=True)
        assert first.requires_grad
        assert first.item() == expected
        assert second.item() == 0.0
        assert third.item() == 0.0


def test_mixed_partial_derivatives_follow_other_input_and_zero_self_path():
    engine = TensorEngine(1_000_000)
    x = engine.tensor([2.0], (), requires_grad=True)
    y = engine.tensor([3.0], (), requires_grad=True)
    product = multiply(x, y)
    derivative_x = grad(product, x, create_graph=True)

    second_x = grad(derivative_x, x, create_graph=True)
    cross_xy = grad(derivative_x, y, create_graph=True)
    assert second_x.item() == 0.0
    assert cross_xy.item() == 1.0
