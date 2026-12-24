"""Phase 28 orchestration, evaluation, early-stop, and resume tests."""
from __future__ import annotations

import json
import math

import pytest

from rid_v3 import TensorEngine
from rid_v3.nn import Linear, MSELoss, Module
from rid_v3.optim import Adam, SGD
from rid_v3.training_system import DataLoader, StepLR, TensorDataset, NativeTrainer
from rid_v3.training_orchestration import (
    EarlyStopping, ExperimentConfig, NativeTrainingLoop, evaluate,
    load_training_checkpoint, save_training_checkpoint,
)


def make_data(e):
    x = e.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], (6, 1))
    y = e.tensor([1.0, 3.0, 5.0, 7.0, 9.0, 11.0], (6, 1))
    return TensorDataset(x, y)


class Regressor(Module):
    def __init__(self, e):
        super().__init__()
        self.layer = Linear(1, 1, engine=e, seed=2026)

    def forward(self, x):
        return self.layer(x)


def make_loop(e, *, epochs=4, callbacks=(), patience=None, restore=False):
    model = Regressor(e)
    optimizer = Adam(model.parameters(), learning_rate=0.01)
    trainer = NativeTrainer(model, optimizer, MSELoss())
    scheduler = StepLR(optimizer, step_size=2, gamma=0.8)
    config = ExperimentConfig(
        epochs=epochs, monitor="val_loss", patience=patience,
        restore_best_weights=restore,
    )
    loop = NativeTrainingLoop(trainer, config, scheduler=scheduler, callbacks=callbacks)
    return model, optimizer, trainer, loop


def loaders(e):
    dataset = make_data(e)
    return (DataLoader(dataset, 2, shuffle=True, seed=44),
            DataLoader(dataset, 3, shuffle=False))


def test_fit_runs_validation_metrics_history_and_ordered_hooks():
    e = TensorEngine(64 * 1024 * 1024)
    events = []
    train, validation = loaders(e)
    model, optimizer, trainer, loop = make_loop(
        e, callbacks=(lambda event, run, epoch, logs: events.append((event, epoch)),)
    )
    history = loop.fit(train, validation)
    assert len(history.epochs) == 4
    assert history.steps == 12
    assert all(math.isfinite(row["train_loss"]) and math.isfinite(row["val_loss"])
               for row in history.epochs)
    assert events[0] == ("on_train_begin", 0)
    assert events[-1] == ("on_train_end", 4)
    assert [event for event, _ in events].count("on_epoch_end") == 4
    assert trainer.history.steps == 12 and optimizer._step == 12


def test_evaluate_disables_graphs_and_restores_mixed_module_modes():
    e = TensorEngine(64 * 1024 * 1024)
    train, validation = loaders(e)
    model = Regressor(e)
    model.train(True)
    model.layer.eval()
    modes = [module.training for module in model.modules()]
    observed = []
    def metric(prediction, target):
        observed.append(prediction.requires_grad)
        return 1.0
    result = evaluate(model, validation, MSELoss(), {"constant": metric})
    assert result["loss"] >= 0
    assert result["constant"] == 1.0
    assert observed and not any(observed)
    assert [module.training for module in model.modules()] == modes


def test_early_stopping_patience_and_state_roundtrip():
    stopper = EarlyStopping(1, mode="min", min_delta=0.01)
    assert stopper.update(1.0)
    assert not stopper.update(0.995)
    assert not stopper.stopped
    stopper.update(0.996)
    assert stopper.stopped
    restored = EarlyStopping(1, mode="min", min_delta=0.01)
    restored.load_state_dict(stopper.state_dict())
    assert restored.stopped and restored.bad_epochs == 2


def test_early_stop_and_best_checkpoint_restore_weights_only():
    e = TensorEngine(64 * 1024 * 1024)
    train, validation = loaders(e)
    model, optimizer, trainer, loop = make_loop(e, epochs=10, patience=0, restore=True)
    # Constant metric makes epoch zero the best and forces stopping after epoch one.
    loop.metrics = {"constant": lambda prediction, target: 1.0}
    loop.config = ExperimentConfig(epochs=10, monitor="val_constant",
                                  patience=0, restore_best_weights=True)
    best_records = []
    def capture(event, run, epoch, logs):
        if event == "on_epoch_end" and epoch == 0:
            best_records.extend(json.loads(run.best_checkpoint)["model"])
    loop.callbacks = (capture,)
    loop.fit(train, validation)
    assert loop.completed_epochs == 2
    assert loop.early_stopping.stopped
    assert [p.tensor.to_flat_list() for p in model.parameters()] == [
        record["values"] for record in best_records
    ]
    assert optimizer._step == 6  # two epochs × three batches; restore did not rewind optimizer


def test_epoch_boundary_resume_matches_uninterrupted_training():
    e = TensorEngine(64 * 1024 * 1024)
    full_train, full_validation = loaders(e)
    full_model, _, _, full_loop = make_loop(e)
    full_loop.fit(full_train, full_validation)

    split_train, split_validation = loaders(e)
    checkpoint_holder = {}
    def save_after_second_epoch(event, run, epoch, logs):
        if event == "on_epoch_end" and epoch == 1:
            checkpoint_holder["data"] = save_training_checkpoint(run, split_train)
    split_model, _, _, split_loop = make_loop(
        e, callbacks=(save_after_second_epoch,)
    )
    split_loop.fit(split_train, split_validation)
    assert checkpoint_holder["data"]

    resumed_train, resumed_validation = loaders(e)
    resumed_model, _, _, resumed_loop = make_loop(e)
    progress = load_training_checkpoint(checkpoint_holder["data"], resumed_loop, resumed_train)
    assert progress == {"epoch": 2, "step": 6}
    resumed_loop.fit(resumed_train, resumed_validation)
    assert [v for p in full_model.parameters() for v in p.tensor.to_flat_list()] == pytest.approx(
        [v for p in resumed_model.parameters() for v in p.tensor.to_flat_list()],
        rel=0, abs=0,
    )
    assert full_loop.history.epochs == resumed_loop.history.epochs
    assert full_loop.scheduler.state_dict() == resumed_loop.scheduler.state_dict()


def test_resume_rejects_different_experiment_configuration():
    e = TensorEngine(64 * 1024 * 1024)
    train, validation = loaders(e)
    _, _, _, loop = make_loop(e, epochs=4)
    loop.fit(train, validation)
    saved = save_training_checkpoint(loop, train)
    other_train, _ = loaders(e)
    incompatible_model, _, _, incompatible = make_loop(e, epochs=5)
    before = [parameter.tensor.to_flat_list() for parameter in incompatible_model.parameters()]
    with pytest.raises(ValueError, match="configuration"):
        load_training_checkpoint(saved, incompatible, other_train)
    assert before == [parameter.tensor.to_flat_list() for parameter in incompatible_model.parameters()]


def test_long_fit_keeps_losses_finite_and_memory_bounded():
    e = TensorEngine(64 * 1024 * 1024)
    train, validation = loaders(e)
    model, _, _, loop = make_loop(e, epochs=12, restore=False)
    loop.fit(train, validation)
    assert len(loop.history.epochs) == 12
    assert all(math.isfinite(value) for row in loop.history.epochs for value in row.values())
    assert e.memory_snapshot()["total"] < 64 * 1024 * 1024


def test_experiment_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        ExperimentConfig(epochs=0)
    with pytest.raises(ValueError):
        ExperimentConfig(epochs=2, mode="sideways")
    with pytest.raises(ValueError):
        ExperimentConfig(epochs=2, patience=-1)



def test_fit_integrates_accumulation_and_handles_final_partial_group():
    e = TensorEngine(64 * 1024 * 1024)
    dataset = make_data(e)
    train = DataLoader(dataset, 2, shuffle=False)
    validation = DataLoader(dataset, 3, shuffle=False)
    model = Regressor(e)
    optimizer = SGD(model.parameters(), 0.001)
    trainer = NativeTrainer(model, optimizer, MSELoss(), accumulation_steps=2)
    loop = NativeTrainingLoop(
        trainer, ExperimentConfig(epochs=2, monitor="val_loss", restore_best_weights=False)
    )
    history = loop.fit(train, validation)
    # Three micro-batches per epoch -> one pair plus a final single micro-batch.
    assert loop.global_step == 4
    assert history.steps == 4
    assert all(math.isfinite(row["val_loss"]) for row in history.epochs)
