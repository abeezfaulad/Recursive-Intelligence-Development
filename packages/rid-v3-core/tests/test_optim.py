from rid_v3 import TensorEngine, multiply
from rid_v3.nn import Parameter
from rid_v3.optim import Adam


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
