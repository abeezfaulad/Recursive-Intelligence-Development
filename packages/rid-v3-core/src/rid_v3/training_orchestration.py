"""Native training orchestration, evaluation, and resume qualification."""
from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Mapping

from .autograd import no_grad
from .nn import Module
from .optim import Optimizer
from .tensor import Tensor
from .training_system import (
    DataLoader, LRScheduler, NativeTrainer, load_checkpoint, save_checkpoint,
)


@dataclass(frozen=True)
class ExperimentConfig:
    epochs: int
    monitor: str = "val_loss"
    mode: str = "min"
    patience: int | None = None
    min_delta: float = 0.0
    restore_best_weights: bool = True

    def __post_init__(self):
        if type(self.epochs) is not int or self.epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if not isinstance(self.monitor, str) or not self.monitor:
            raise ValueError("monitor must be a non-empty metric name")
        if self.mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        if self.patience is not None and (type(self.patience) is not int or self.patience < 0):
            raise ValueError("patience must be a non-negative integer or None")
        if not isinstance(self.min_delta, (int, float)) or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and non-negative")
        if type(self.restore_best_weights) is not bool:
            raise TypeError("restore_best_weights must be a boolean")


@dataclass
class MetricHistory:
    epochs: list[dict[str, float]] = field(default_factory=list)
    steps: int = 0

    def state_dict(self) -> dict:
        return {"epochs": [dict(item) for item in self.epochs], "steps": self.steps}

    @classmethod
    def from_state_dict(cls, state: dict) -> "MetricHistory":
        epochs = state.get("epochs")
        steps = state.get("steps")
        if not isinstance(epochs, list) or type(steps) is not int or steps < 0:
            raise ValueError("invalid metric history checkpoint")
        clean = []
        for record in epochs:
            if not isinstance(record, dict) or any(
                not isinstance(k, str) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for k, v in record.items()
            ):
                raise ValueError("invalid metric history values")
            clean.append({k: float(v) for k, v in record.items()})
        return cls(clean, steps)


class EarlyStopping:
    """Deterministic patience/min-delta monitor with serializable state."""
    def __init__(self, patience: int | None, *, mode: str = "min",
                 min_delta: float = 0.0) -> None:
        if patience is not None and (type(patience) is not int or patience < 0):
            raise ValueError("patience must be a non-negative integer or None")
        if mode not in ("min", "max") or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("invalid early-stopping mode or min_delta")
        self.patience, self.mode, self.min_delta = patience, mode, float(min_delta)
        self.best: float | None = None
        self.bad_epochs = 0
        self.stopped = False

    def update(self, value: float) -> bool:
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise FloatingPointError("early-stopping metric must be finite")
        improved = self.best is None or (
            value < self.best - self.min_delta if self.mode == "min"
            else value > self.best + self.min_delta
        )
        if improved:
            self.best, self.bad_epochs = float(value), 0
        else:
            self.bad_epochs += 1
        self.stopped = self.patience is not None and self.bad_epochs > self.patience
        return improved

    def state_dict(self) -> dict:
        return {"patience": self.patience, "mode": self.mode,
                "min_delta": self.min_delta, "best": self.best,
                "bad_epochs": self.bad_epochs, "stopped": self.stopped}

    def load_state_dict(self, state: dict) -> None:
        expected = (self.patience, self.mode, self.min_delta)
        actual = (state.get("patience"), state.get("mode"), state.get("min_delta"))
        if actual != expected:
            raise ValueError("early-stopping configuration mismatch")
        best, bad, stopped = state.get("best"), state.get("bad_epochs"), state.get("stopped")
        if (best is not None and (not isinstance(best, (int, float)) or not math.isfinite(best))
                or type(bad) is not int or bad < 0 or type(stopped) is not bool):
            raise ValueError("invalid early-stopping state")
        self.best, self.bad_epochs, self.stopped = best, bad, stopped


def evaluate(model: Module, data: DataLoader, loss_fn: Callable,
             metrics: Mapping[str, Callable] | None = None) -> dict[str, float]:
    """Evaluate without graph construction and restore every module's mode exactly."""
    if not isinstance(model, Module) or not isinstance(data, DataLoader) or not callable(loss_fn):
        raise TypeError("evaluate requires a Module, DataLoader, and loss callable")
    metric_functions = dict(metrics or {})
    if any(not isinstance(name, str) or not name or not callable(fn)
           for name, fn in metric_functions.items()) or "loss" in metric_functions:
        raise ValueError("metrics must be named callables and cannot override 'loss'")
    modules = model.modules()
    modes = tuple(module.training for module in modules)
    totals = {"loss": 0.0, **{name: 0.0 for name in metric_functions}}
    samples = 0
    try:
        model.eval()
        with no_grad():
            for batch in data:
                if len(batch) < 2:
                    raise ValueError("evaluation batches must contain inputs and targets")
                inputs, targets = batch[0], batch[1]
                prediction = model(inputs)
                loss = loss_fn(prediction, targets)
                if not isinstance(loss, Tensor) or loss.rank != 0:
                    raise ValueError("evaluation loss must be a scalar RID Tensor")
                count = inputs.shape[0]
                values = {"loss": float(loss.item())}
                for name, function in metric_functions.items():
                    result = function(prediction, targets)
                    values[name] = float(result.item()) if isinstance(result, Tensor) else float(result)
                if any(not math.isfinite(value) for value in values.values()):
                    raise FloatingPointError("evaluation produced a non-finite metric")
                for name, value in values.items():
                    totals[name] += value * count
                samples += count
    finally:
        for module, training in zip(modules, modes, strict=True):
            module.training = training
    if samples == 0:
        raise ValueError("evaluation dataset produced no samples")
    return {name: value / samples for name, value in totals.items()}


class NativeTrainingLoop:
    """Epoch-level fit/evaluate orchestration with deterministic hooks and resume."""
    EVENTS = ("on_train_begin", "on_epoch_begin", "on_batch_end",
              "on_epoch_end", "on_train_end")

    def __init__(self, trainer: NativeTrainer, config: ExperimentConfig, *,
                 scheduler: LRScheduler | None = None,
                 metrics: Mapping[str, Callable] | None = None,
                 callbacks=()) -> None:
        if not isinstance(trainer, NativeTrainer) or not isinstance(config, ExperimentConfig):
            raise TypeError("loop requires NativeTrainer and ExperimentConfig")
        if scheduler is not None and scheduler.optimizer is not trainer.optimizer:
            raise ValueError("scheduler must control the trainer optimizer")
        self.trainer, self.config, self.scheduler = trainer, config, scheduler
        self.metrics = dict(metrics or {})
        if any(not isinstance(name, str) or not name or not callable(fn)
               for name, fn in self.metrics.items()) or "loss" in self.metrics:
            raise ValueError("metrics must be named callables and cannot override 'loss'")
        self.callbacks = tuple(callbacks)
        if any(not callable(callback) for callback in self.callbacks):
            raise TypeError("callbacks must be callable")
        self.history = MetricHistory()
        self.early_stopping = EarlyStopping(config.patience, mode=config.mode,
                                             min_delta=config.min_delta)
        self.best_checkpoint: bytes | None = None
        self.completed_epochs = 0
        self.global_step = trainer.history.steps

    def _emit(self, event: str, *, epoch: int, logs: dict | None = None) -> None:
        if event not in self.EVENTS:
            raise ValueError("unknown training callback event")
        payload = dict(logs or {})
        for callback in self.callbacks:
            callback(event, self, epoch, dict(payload))

    def fit(self, train_data: DataLoader, validation_data: DataLoader | None = None) -> MetricHistory:
        if not isinstance(train_data, DataLoader):
            raise TypeError("train_data must be a DataLoader")
        if validation_data is not None and not isinstance(validation_data, DataLoader):
            raise TypeError("validation_data must be a DataLoader")
        if self.config.monitor.startswith("val_") and validation_data is None:
            raise ValueError("validation_data is required for a val_ monitor")
        if self.config.monitor not in ("loss", "train_loss") and not (
            self.config.monitor.startswith("val_") and validation_data is not None
        ):
            raise ValueError("monitor must be loss/train_loss or a validation metric")
        self._emit("on_train_begin", epoch=self.completed_epochs)
        stopped = self.early_stopping.stopped
        while self.completed_epochs < self.config.epochs and not stopped:
            epoch = self.completed_epochs
            train_data.set_epoch(epoch)
            self.trainer.model.train(True)
            self._emit("on_epoch_begin", epoch=epoch)
            total_loss, samples = 0.0, 0
            pending = []
            def update_group(group, batch_index):
                nonlocal total_loss, samples
                value = (self.trainer.train_batch(group[0][0], group[0][1])
                         if len(group) == 1 and self.trainer.accumulation_steps == 1
                         else self.trainer.train_micro_batches(group))
                count = sum(item[0].shape[0] for item in group)
                total_loss += value * count
                samples += count
                self.global_step += 1
                self._emit("on_batch_end", epoch=epoch,
                           logs={"batch": batch_index, "step": self.global_step,
                                 "loss": value, "samples": count,
                                 "micro_batches": len(group)})
            for batch_index, batch in enumerate(train_data):
                if len(batch) < 2:
                    raise ValueError("training batches must contain inputs and targets")
                pending.append((batch[0], batch[1]))
                if len(pending) == self.trainer.accumulation_steps:
                    update_group(tuple(pending), batch_index)
                    pending.clear()
            if pending:
                update_group(tuple(pending), batch_index)
            if samples == 0:
                raise ValueError("training dataset produced no samples")
            record = {"train_loss": total_loss / samples}
            if validation_data is not None:
                validation = evaluate(self.trainer.model, validation_data,
                                      self.trainer.loss_fn, self.metrics)
                record.update({f"val_{key}": value for key, value in validation.items()})
            else:
                train_metrics = evaluate(self.trainer.model, train_data,
                                         self.trainer.loss_fn, self.metrics)
                record.update({f"train_{key}": value for key, value in train_metrics.items()
                               if key != "loss"})
            self.history.epochs.append(record)
            self.history.steps = self.global_step
            monitor_key = "train_loss" if self.config.monitor == "loss" else self.config.monitor
            monitor_value = record.get(monitor_key)
            if monitor_value is None:
                raise ValueError(f"monitored metric {self.config.monitor!r} is unavailable")
            improved = self.early_stopping.update(monitor_value)
            if improved:
                self.best_checkpoint = save_checkpoint(
                    self.trainer.model, self.trainer.optimizer,
                    scheduler=self.scheduler, epoch=epoch + 1,
                    step=self.global_step,
                )
            if self.scheduler is not None:
                self.scheduler.step()
            self.completed_epochs = epoch + 1
            train_data.set_epoch(self.completed_epochs)
            self._emit("on_epoch_end", epoch=epoch, logs=record)
            stopped = self.early_stopping.stopped
        if self.config.restore_best_weights and self.best_checkpoint is not None:
            # Restore only best model tensors; keep final optimizer/scheduler progress.
            best_state = json.loads(self.best_checkpoint.decode("utf-8"))
            parameters = self.trainer.model.parameters()
            records = best_state.get("model", [])
            if len(records) != len(parameters):
                raise ValueError("best checkpoint model layout mismatch")
            candidates = []
            for parameter, record in zip(parameters, records, strict=True):
                if record.get("shape") != list(parameter.tensor.shape):
                    raise ValueError("best checkpoint tensor shape mismatch")
                candidates.append(Tensor.from_flat(
                    record["values"], parameter.tensor.shape, requires_grad=True,
                    engine=parameter.tensor.engine, dtype=parameter.tensor.dtype,
                ))
            for parameter, candidate in zip(parameters, candidates, strict=True):
                parameter._tensor, parameter._grad = candidate, None
        self._emit("on_train_end", epoch=self.completed_epochs,
                   logs={"stopped_early": stopped, "epochs_completed": self.completed_epochs})
        return self.history

    def state_dict(self) -> dict:
        return {"config": asdict(self.config), "history": self.history.state_dict(),
                "early_stopping": self.early_stopping.state_dict(),
                "best_checkpoint": (base64.b64encode(self.best_checkpoint).decode("ascii")
                                    if self.best_checkpoint is not None else None),
                "completed_epochs": self.completed_epochs, "global_step": self.global_step}

    def load_state_dict(self, state: dict) -> None:
        if state.get("config") != asdict(self.config):
            raise ValueError("experiment configuration mismatch on resume")
        history = MetricHistory.from_state_dict(state.get("history", {}))
        early = EarlyStopping(self.config.patience, mode=self.config.mode,
                              min_delta=self.config.min_delta)
        early.load_state_dict(state.get("early_stopping", {}))
        encoded = state.get("best_checkpoint")
        try:
            best = base64.b64decode(encoded, validate=True) if encoded is not None else None
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid best-checkpoint encoding") from exc
        completed, step = state.get("completed_epochs"), state.get("global_step")
        if (type(completed) is not int or not 0 <= completed <= self.config.epochs
                or type(step) is not int or step < 0 or len(history.epochs) != completed):
            raise ValueError("invalid orchestration progress")
        self.history, self.early_stopping = history, early
        self.best_checkpoint, self.completed_epochs, self.global_step = best, completed, step


def save_training_checkpoint(loop: NativeTrainingLoop, train_data: DataLoader) -> bytes:
    """Checkpoint epoch-boundary orchestration state with model/optimizer/sampler state."""
    if not isinstance(loop, NativeTrainingLoop) or not isinstance(train_data, DataLoader):
        raise TypeError("save_training_checkpoint requires a loop and DataLoader")
    base = save_checkpoint(loop.trainer.model, loop.trainer.optimizer,
                           scheduler=loop.scheduler, epoch=loop.completed_epochs,
                           step=loop.global_step, sampler=train_data.sampler)
    state = json.loads(base.decode("utf-8"))
    state["orchestration"] = loop.state_dict()
    payload = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(payload) > 64 * 1024 * 1024:
        raise ValueError("training checkpoint exceeds the 64 MiB limit")
    return payload


def load_training_checkpoint(data: bytes, loop: NativeTrainingLoop,
                             train_data: DataLoader) -> dict:
    """Restore all loop state at a completed-epoch boundary before continuing fit()."""
    if not isinstance(loop, NativeTrainingLoop) or not isinstance(train_data, DataLoader):
        raise TypeError("load_training_checkpoint requires a loop and DataLoader")
    if not isinstance(data, bytes) or len(data) > 64 * 1024 * 1024:
        raise ValueError("training checkpoint must be bytes no larger than 64 MiB")
    try:
        state = json.loads(data.decode("utf-8"))
        if not isinstance(state, dict):
            raise ValueError("checkpoint root must be an object")
        orchestration = state["orchestration"]
        if (not isinstance(orchestration, dict)
                or state.get("epoch") != orchestration.get("completed_epochs")
                or state.get("step") != orchestration.get("global_step")):
            raise ValueError("orchestration and model checkpoint progress disagree")
        base = {key: value for key, value in state.items() if key != "orchestration"}
        payload = json.dumps(base, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError("invalid orchestration checkpoint") from exc
    # Preflight run-state before model and optimizer tensors are changed.
    probe = NativeTrainingLoop(loop.trainer, loop.config, scheduler=loop.scheduler,
                               metrics=loop.metrics, callbacks=())
    probe.load_state_dict(orchestration)
    progress = load_checkpoint(payload, loop.trainer.model, loop.trainer.optimizer,
                               scheduler=loop.scheduler, sampler=train_data.sampler)
    if progress["epoch"] != orchestration.get("completed_epochs") or progress["step"] != orchestration.get("global_step"):
        raise ValueError("orchestration and model checkpoint progress disagree")
    loop.load_state_dict(orchestration)
    loop.trainer.history.steps = loop.global_step
    return progress


__all__ = ("ExperimentConfig", "MetricHistory", "EarlyStopping", "evaluate",
           "NativeTrainingLoop", "save_training_checkpoint", "load_training_checkpoint")
