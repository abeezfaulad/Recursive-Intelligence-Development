from rid_v3 import TensorEngine, exp, multiply, sum, mean
from rid_v3.autograd import grad


def test_scalar_polynomial_second_and_third_derivatives():
    engine = TensorEngine(1_000_000)
    x = engine.tensor([2.0], (), requires_grad=True)
    square = multiply(x, x)
    cube = multiply(square, x)

    first = grad(cube, x, create_graph=True)
    second = grad(first, x, create_graph=True)
    third = grad(second, x, create_graph=True)

    assert abs(first.item() - 12.0) < 1e-12
    assert abs(second.item() - 12.0) < 1e-12
    assert abs(third.item() - 6.0) < 1e-12


def test_exponential_second_derivative():
    engine = TensorEngine(1_000_000)
    x = engine.tensor([0.4], (), requires_grad=True)
    value = exp(x)
    first = grad(value, x, create_graph=True)
    second = grad(first, x, create_graph=True)
    assert abs(first.item() - value.item()) < 1e-12
    assert abs(second.item() - value.item()) < 1e-12


def test_sum_and_mean_build_differentiable_first_gradients():
    engine = TensorEngine(1_000_000)
    x = engine.tensor([1.0, 2.0, 3.0], (3,), requires_grad=True)
    total = sum(multiply(x, x))
    gradient = grad(total, x, create_graph=True)
    assert gradient.to_flat_list() == [2.0, 4.0, 6.0]

    average = mean(multiply(x, x))
    average_gradient = grad(average, x, create_graph=True)
    expected = [2.0 / 3.0, 4.0 / 3.0, 2.0]
    assert all(abs(a - b) < 1e-12 for a, b in zip(average_gradient.to_flat_list(), expected))
