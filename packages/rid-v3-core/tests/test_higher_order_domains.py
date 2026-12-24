from rid_v3 import TensorEngine, divide, log, sqrt
from rid_v3.autograd import grad


def _derivatives(function, engine, value):
    x = engine.tensor([value], (), requires_grad=True)
    y = function(x)
    first = grad(y, x, create_graph=True)
    second = grad(first, x, create_graph=True)
    third = grad(second, x, create_graph=True)
    return first.item(), second.item(), third.item()


def test_log_second_and_third_derivatives():
    engine = TensorEngine(1_000_000)
    first, second, third = _derivatives(log, engine, 2.0)
    assert abs(first - 0.5) < 1e-12
    assert abs(second + 0.25) < 1e-12
    assert abs(third - 0.25) < 1e-12


def test_sqrt_second_and_third_derivatives():
    engine = TensorEngine(1_000_000)
    first, second, third = _derivatives(sqrt, engine, 4.0)
    assert abs(first - 0.25) < 1e-12
    assert abs(second + 1.0 / 32.0) < 1e-12
    assert abs(third - 3.0 / 256.0) < 1e-12


def test_division_second_and_third_derivatives():
    engine = TensorEngine(1_000_000)
    one = engine.tensor([1.0], ())
    first, second, third = _derivatives(lambda x: divide(one, x), engine, 2.0)
    assert abs(first + 0.25) < 1e-12
    assert abs(second - 0.25) < 1e-12
    assert abs(third + 0.375) < 1e-12
