from rid_v3 import TensorEngine, jvp, multiply
from rid_v3.autograd import grad


def test_jvp_of_first_and_second_derivatives_matches_analytic_directional_values():
    engine = TensorEngine(1_000_000)
    x = engine.tensor([2.0], (), requires_grad=True)
    cube = multiply(multiply(x, x), x)
    first = grad(cube, x, create_graph=True)
    second = grad(first, x, create_graph=True)
    direction = engine.tensor([3.0], ())

    assert abs(jvp(first, (x,), (direction,)).item() - 36.0) < 1e-12
    assert abs(jvp(second, (x,), (direction,)).item() - 18.0) < 1e-12


def test_second_derivative_matches_central_difference_of_first_derivative():
    def first_derivative_at(point):
        engine = TensorEngine(100_000)
        x = engine.tensor([point], (), requires_grad=True)
        cube = multiply(multiply(x, x), x)
        return grad(cube, x, create_graph=True).item()

    engine = TensorEngine(1_000_000)
    x = engine.tensor([2.0], (), requires_grad=True)
    cube = multiply(multiply(x, x), x)
    first = grad(cube, x, create_graph=True)
    second = grad(first, x, create_graph=True)

    step = 1e-5
    finite_difference = (
        first_derivative_at(2.0 + step) - first_derivative_at(2.0 - step)
    ) / (2.0 * step)
    assert abs(second.item() - finite_difference) < 1e-7
