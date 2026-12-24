from rid_v3 import TensorEngine, multiply
from rid_v3.autograd import no_grad, is_grad_enabled


def test_no_grad_suppresses_operation_graphs_and_restores_state():
    engine = TensorEngine(100_000)
    value = engine.tensor([2.0, 3.0], (2,), requires_grad=True)

    assert is_grad_enabled()
    with no_grad():
        assert not is_grad_enabled()
        prediction = multiply(value, value)
        assert not prediction.requires_grad
        with no_grad():
            nested = multiply(prediction, value)
            assert not nested.requires_grad

    assert is_grad_enabled()
    tracked = multiply(value, value)
    assert tracked.requires_grad
    tracked_sum = tracked
    assert tracked_sum is not None


def test_no_grad_restores_state_after_exception():
    try:
        with no_grad():
            raise RuntimeError("injected")
    except RuntimeError:
        pass
    assert is_grad_enabled()
