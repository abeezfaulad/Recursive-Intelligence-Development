"""Phase 40 synchronous data-parallel trainer qualification."""
from __future__ import annotations

import math

import pytest

from rid_v3 import SynchronousDataParallelTrainer, TensorEngine
from rid_v3.nn import MSELoss, Module, Parameter
from rid_v3.ops import multiply
from rid_v3.optim import SGD


class ScaleModel(Module):
    def __init__(self, engine):
        super().__init__()
        self.scale = Parameter(engine.tensor([1.0], (1,)))

    def forward(self, inputs):
        return multiply(inputs, self.scale.tensor)


def test_data_parallel_step_matches_single_global_batch_update():
    first_engine, second_engine = TensorEngine(4096), TensorEngine(4096)
    first, second = ScaleModel(first_engine), ScaleModel(second_engine)
    optimizer = SGD(first.parameters(), learning_rate=0.01)
    trainer = SynchronousDataParallelTrainer((first, second), optimizer, MSELoss())

    first_batch = (
        first_engine.tensor([1.0, 2.0], (2, 1)),
        first_engine.tensor([2.0, 4.0], (2, 1)),
    )
    second_batch = (
        second_engine.tensor([3.0], (1, 1)),
        second_engine.tensor([6.0], (1, 1)),
    )
    reported_loss = trainer.train_batch((first_batch, second_batch))

    reference_engine = TensorEngine(4096)
    reference = ScaleModel(reference_engine)
    reference_optimizer = SGD(reference.parameters(), learning_rate=0.01)
    inputs = reference_engine.tensor([1.0, 2.0, 3.0], (3, 1))
    targets = reference_engine.tensor([2.0, 4.0, 6.0], (3, 1))
    MSELoss()(reference(inputs), targets).backward()
    reference_optimizer.step()

    assert math.isfinite(reported_loss)
    assert trainer.steps == 1
    assert first.scale.tensor.to_flat_list() == pytest.approx(
        reference.scale.tensor.to_flat_list(), rel=0, abs=1e-12
    )
    assert second.scale.tensor.to_flat_list() == pytest.approx(
        reference.scale.tensor.to_flat_list(), rel=0, abs=1e-12
    )
    assert first.scale.grad is None and second.scale.grad is None


def test_data_parallel_trainer_rejects_parameter_divergence_at_construction():
    first_engine, second_engine = TensorEngine(4096), TensorEngine(4096)
    first, second = ScaleModel(first_engine), ScaleModel(second_engine)
    second.scale._tensor = second_engine.tensor([2.0], (1,))
    optimizer = SGD(first.parameters(), learning_rate=0.01)
    with pytest.raises(ValueError, match="diverged"):
        SynchronousDataParallelTrainer((first, second), optimizer, MSELoss())
