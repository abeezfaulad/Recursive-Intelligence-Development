"""Phase 35 optimizer and schedule qualification."""
import pytest

from rid_v3 import TensorEngine, mean, multiply
from rid_v3.nn import Parameter
from rid_v3.optim import Adagrad, AdamW, SGD
from rid_v3.training_system import (
    WarmupCosineLR, load_checkpoint, save_checkpoint,
)


def make_parameter(value=2.0):
    engine = TensorEngine(8 * 1024 * 1024)
    return Parameter(engine.tensor([value], (1,)))


def backward_square(parameter):
    mean(multiply(parameter.tensor, parameter.tensor)).backward()


def test_adamw_applies_decoupled_weight_decay_and_updates_state():
    parameter = make_parameter()
    optimizer = AdamW((parameter,), learning_rate=0.1, weight_decay=0.2)
    backward_square(parameter)
    optimizer.step()
    # Adam's normalized update is 0.1; decoupled decay is 2 * 0.02.
    assert parameter.tensor.item() == pytest.approx(1.86)
    assert optimizer.step_count == 1


def test_adagrad_accumulates_squared_gradients_and_decays_step_size():
    parameter = make_parameter()
    optimizer = Adagrad((parameter,), learning_rate=0.1)
    backward_square(parameter)
    optimizer.step()
    first = parameter.tensor.item()
    assert first < 2.0
    backward_square(parameter)
    optimizer.step()
    assert parameter.tensor.item() < first
    assert optimizer._accumulator[id(parameter)] == pytest.approx([32.0])


@pytest.mark.parametrize("optimizer_factory", [
    lambda p: AdamW((p,), learning_rate=0.01, weight_decay=0.03),
    lambda p: Adagrad((p,), learning_rate=0.01, initial_accumulator_value=0.2),
])
def test_optimizer_checkpoint_roundtrip_restores_state(optimizer_factory):
    parameter = make_parameter()
    optimizer = optimizer_factory(parameter)
    backward_square(parameter)
    optimizer.step()
    checkpoint = save_checkpoint(
        _SingleParameterModule(parameter), optimizer, epoch=1, step=1
    )
    clone = make_parameter()
    clone_optimizer = optimizer_factory(clone)
    progress = load_checkpoint(
        checkpoint, _SingleParameterModule(clone), clone_optimizer
    )
    assert progress == {"epoch": 1, "step": 1}
    assert clone.tensor.to_flat_list() == pytest.approx(parameter.tensor.to_flat_list())
    if isinstance(optimizer, Adagrad):
        assert clone_optimizer._accumulator[id(clone)] == optimizer._accumulator[id(parameter)]
    else:
        assert clone_optimizer.step_count == optimizer.step_count


class _SingleParameterModule:
    def __init__(self, parameter):
        self.parameter = parameter
        self.training = True

    def parameters(self):
        return (self.parameter,)

    def modules(self):
        return (self,)


def test_warmup_cosine_schedule_has_exact_endpoints_and_state():
    parameter = make_parameter()
    optimizer = SGD((parameter,), 0.1)
    schedule = WarmupCosineLR(optimizer, warmup_steps=2, total_steps=6, min_rate=0.01)
    rates = [schedule.step() for _ in range(6)]
    assert rates == pytest.approx([0.05, 0.1, 0.086819805, 0.055, 0.023180195, 0.01])
    state = schedule.state_dict()
    clone_optimizer = SGD((make_parameter(),), 0.1)
    restored = WarmupCosineLR(clone_optimizer, 2, 6, 0.01)
    restored.load_state_dict(state)
    assert clone_optimizer.learning_rate == pytest.approx(0.01)


def test_advanced_optimizers_reject_nonfinite_gradients_atomically():
    parameter = make_parameter()
    optimizer = Adagrad((parameter,), learning_rate=0.1)
    before = parameter.tensor.to_flat_list()
    from rid_v3 import TensorEngine
    bad = parameter.tensor.engine.tensor([float("nan")], (1,))
    from rid_v3.autograd import _GRADIENTS
    _GRADIENTS[parameter.tensor] = bad
    with pytest.raises(FloatingPointError):
        optimizer.step()
    assert parameter.tensor.to_flat_list() == before
    assert optimizer._accumulator[id(parameter)] == [0.0]
