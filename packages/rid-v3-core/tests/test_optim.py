from rid_v3 import DType, TensorEngine, add, multiply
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



def test_parameter_and_sgd_validate_floating_and_finite_inputs_atomically():
    engine = TensorEngine(200_000)
    try:
        Parameter(engine.tensor([1], (), dtype=DType.INT64))
    except TypeError:
        pass
    else:
        raise AssertionError("integer parameters must be rejected")

    try:
        SGD([Parameter(engine.tensor([1.0], ()))], learning_rate=float("nan"))
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite learning rates must be rejected")

    first = Parameter(engine.tensor([2.0], (), requires_grad=True))
    second = Parameter(engine.tensor([3.0], (), requires_grad=True))
    nan = engine.tensor([float("nan")], ())
    loss = add(multiply(first.tensor, first.tensor), multiply(second.tensor, nan))
    loss.backward()
    optimizer = SGD([first, second], learning_rate=0.1)
    before = (first.tensor.item(), second.tensor.item())

    try:
        optimizer.step()
    except FloatingPointError:
        pass
    else:
        raise AssertionError("SGD must reject non-finite gradients")

    assert (first.tensor.item(), second.tensor.item()) == before
