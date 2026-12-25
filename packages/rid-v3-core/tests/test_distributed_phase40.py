"""Phase 40 synchronous replica reduction qualification."""
from __future__ import annotations

import pytest

from rid_v3 import SynchronousGradientReducer, TensorEngine
from rid_v3.nn import Module, Parameter
from rid_v3.optim import SGD


class ScalarReplica(Module):
    def __init__(self, engine, value=2.0):
        super().__init__()
        self.weight = Parameter(engine.tensor([value, value + 1.0], (2,)))

    def forward(self, inputs):
        return inputs


def replica(engine, gradient=None, value=2.0):
    model = ScalarReplica(engine, value)
    if gradient is not None:
        model.weight._grad = engine.tensor(gradient, (2,))
    return model


def test_reducer_uses_sample_weighted_mean_across_distinct_engines():
    replicas = (
        replica(TensorEngine(1024), [1.0, 3.0]),
        replica(TensorEngine(1024), [5.0, 7.0]),
        replica(TensorEngine(1024), [-1.0, 1.0]),
    )
    result = SynchronousGradientReducer().reduce(replicas, (1, 3, 2))
    assert result[0].to_flat_list() == pytest.approx([14.0 / 6.0, 26.0 / 6.0])
    assert replicas[0].weight.grad.to_flat_list() == pytest.approx([14.0 / 6.0, 26.0 / 6.0])
    assert result[0].engine is replicas[0].weight.tensor.engine


def test_reducer_rejects_missing_gradient_without_mutating_primary():
    primary = replica(TensorEngine(1024), [9.0, 9.0])
    secondary = replica(TensorEngine(1024))
    before = primary.weight.grad.to_flat_list()
    with pytest.raises(ValueError, match="no valid gradient"):
        SynchronousGradientReducer().reduce((primary, secondary), (2, 2))
    assert primary.weight.grad.to_flat_list() == before


def test_reducer_rejects_diverged_parameters_before_reduction():
    primary = replica(TensorEngine(1024), [1.0, 1.0])
    secondary = replica(TensorEngine(1024), [3.0, 3.0], value=8.0)
    with pytest.raises(ValueError, match="diverged"):
        SynchronousGradientReducer().reduce((primary, secondary), (1, 1))


def test_parameter_synchronization_broadcasts_source_and_clears_stale_gradients():
    primary = replica(TensorEngine(1024), [4.0, 5.0])
    secondary = replica(TensorEngine(1024), [1.0, 2.0])
    SynchronousGradientReducer().synchronize_parameters((primary, secondary))
    assert secondary.weight.tensor.to_flat_list() == [2.0, 3.0]
    assert secondary.weight.grad is None


def test_reduced_gradients_drive_one_optimizer_step_and_can_be_broadcast():
    primary = replica(TensorEngine(1024), [2.0, 4.0])
    secondary = replica(TensorEngine(1024), [4.0, 6.0])
    optimizer = SGD(primary.parameters(), learning_rate=0.1)
    reducer = SynchronousGradientReducer()
    reducer.reduce((primary, secondary), (1, 1))
    optimizer.step()
    reducer.synchronize_parameters((primary, secondary))
    expected = [1.7, 2.5]
    assert primary.weight.tensor.to_flat_list() == pytest.approx(expected)
    assert secondary.weight.tensor.to_flat_list() == pytest.approx(expected)
