from rid_v3 import TensorEngine, multiply
from rid_v3.nn import Parameter
from rid_v3.optim import Adam, SGD


def test_adam_updates_parameter_and_advances_state():
    engine = TensorEngine(100_000)
    parameter = Parameter(engine.tensor([2.0], (), requires_grad=True))
    optimizer = Adam([parameter], learning_rate=0.05)

    loss = multiply(parameter.tensor, parameter.tensor)
    loss.backward()
    before = parameter.tensor.item()
    optimizer.step()

    assert parameter.tensor.item() < before
    assert optimizer.step_count == 1


def test_adam_rejects_non_finite_gradient_without_partial_update():
    engine = TensorEngine(100_000)
    parameter = Parameter(engine.tensor([2.0], (), requires_grad=True))
    nan = engine.tensor([float("nan")], ())
    loss = multiply(parameter.tensor, nan)
    loss.backward()
    before = parameter.tensor.item()
    optimizer = Adam([parameter])

    try:
        optimizer.step()
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Adam must reject non-finite gradients")

    assert parameter.tensor.item() == before
    assert optimizer.step_count == 0



def test_parameter_gradient_remains_available_until_zero_grad():
    engine = TensorEngine(100_000)
    parameter = Parameter(engine.tensor([2.0], (), requires_grad=True))
    optimizer = SGD([parameter], learning_rate=0.1)
    multiply(parameter.tensor, parameter.tensor).backward()
    gradient = parameter.grad

    optimizer.step()
    assert parameter.grad is gradient

    optimizer.zero_grad()
    assert parameter.grad is None
