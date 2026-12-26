"""Deterministic native data and training utilities for RID v3.

All numerical work is performed by RID Tensor operations; this module uses only
the Python standard library for sampling, scheduling, and checkpoint encoding.
"""
from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass

from .nn import Module, Parameter
from .optim import Adagrad, Adam, AdamW, Optimizer, SGD
from .tensor import Tensor


def _tensor_rows(tensor: Tensor, indices: tuple[int, ...]) -> Tensor:
    if tensor.rank < 1:
        raise ValueError("datasets require tensors with a leading sample dimension")
    row_width = math.prod(tensor.shape[1:])
    values = []
    for index in indices:
        start = index * row_width
        values.extend(tensor._read_flat(start + offset) for offset in range(row_width))
    return Tensor.from_flat(values, (len(indices),) + tensor.shape[1:],
                            engine=tensor.engine, dtype=tensor.dtype)


class TensorDataset:
    """Immutable aligned tensors with deterministic indexed access."""
    def __init__(self, *tensors: Tensor) -> None:
        if not tensors or any(not isinstance(item, Tensor) or item.rank < 1 for item in tensors):
            raise ValueError("TensorDataset requires one or more non-scalar Tensors")
        count = tensors[0].shape[0]
        if count <= 0 or any(item.shape[0] != count for item in tensors):
            raise ValueError("dataset tensors must have the same non-empty leading dimension")
        if any(item.engine is not tensors[0].engine for item in tensors):
            raise ValueError("dataset tensors must share one TensorEngine")
        self.tensors = tuple(tensors)
        self.size = count

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        if type(index) is not int or not 0 <= index < self.size:
            raise IndexError("dataset index out of range")
        return tuple(_tensor_rows(tensor, (index,)) for tensor in self.tensors)


class BatchSampler:
    """Epoch-addressable sampler; a seed and epoch uniquely determine order."""
    def __init__(self, size: int, batch_size: int, *, shuffle: bool = True,
                 seed: int = 0, drop_last: bool = False) -> None:
        if type(size) is not int or size <= 0 or type(batch_size) is not int or batch_size <= 0:
            raise ValueError("size and batch_size must be positive integers")
        if type(seed) is not int or type(shuffle) is not bool or type(drop_last) is not bool:
            raise TypeError("seed, shuffle, and drop_last have invalid types")
        self.size, self.batch_size = size, batch_size
        self.shuffle, self.seed, self.drop_last = shuffle, seed, drop_last
        self.epoch = 0

    def batches(self, *, epoch: int | None = None):
        selected_epoch = self.epoch if epoch is None else epoch
        if type(selected_epoch) is not int or selected_epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        order = list(range(self.size))
        if self.shuffle:
            random.Random(self.seed + selected_epoch).shuffle(order)
        for start in range(0, self.size, self.batch_size):
            batch = order[start:start + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                break
            yield tuple(batch)

    def next_epoch(self) -> None:
        self.epoch += 1

    def state_dict(self) -> dict:
        return {"size": self.size, "batch_size": self.batch_size, "shuffle": self.shuffle,
                "seed": self.seed, "drop_last": self.drop_last, "epoch": self.epoch}

    def load_state_dict(self, state: dict) -> None:
        expected = self.state_dict()
        for key in ("size", "batch_size", "shuffle", "seed", "drop_last"):
            if state.get(key) != expected[key]:
                raise ValueError(f"sampler checkpoint mismatch for {key}")
        epoch = state.get("epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("invalid sampler epoch")
        self.epoch = epoch


class DataLoader:
    """Deterministic mini-batch loader returning tuples of aligned RID Tensors."""
    def __init__(self, dataset: TensorDataset, batch_size: int, *, shuffle: bool = False,
                 seed: int = 0, drop_last: bool = False) -> None:
        if not isinstance(dataset, TensorDataset):
            raise TypeError("dataset must be a TensorDataset")
        self.dataset = dataset
        self.sampler = BatchSampler(len(dataset), batch_size, shuffle=shuffle,
                                    seed=seed, drop_last=drop_last)

    def __len__(self) -> int:
        count, remainder = divmod(self.sampler.size, self.sampler.batch_size)
        return count if self.sampler.drop_last or not remainder else count + 1

    def __iter__(self):
        for indices in self.sampler.batches():
            yield tuple(_tensor_rows(tensor, indices) for tensor in self.dataset.tensors)

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.sampler.epoch = epoch


class LRScheduler:
    def __init__(self, optimizer: Optimizer) -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError("scheduler requires an RID optimizer")
        self.optimizer = optimizer
        self.last_epoch = -1
        self.base_rate = optimizer.learning_rate

    def step(self) -> float:
        self.last_epoch += 1
        self.optimizer.learning_rate = self.get_lr()
        return self.optimizer.learning_rate

    def get_lr(self) -> float:
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {"type": type(self).__name__, "last_epoch": self.last_epoch,
                "base_rate": self.base_rate,
                "configuration": {key: value for key, value in vars(self).items()
                                 if key not in ("optimizer", "last_epoch", "base_rate")}}

    def load_state_dict(self, state: dict) -> None:
        if state.get("type") != type(self).__name__:
            raise ValueError("scheduler checkpoint type mismatch")
        expected_configuration = {key: value for key, value in vars(self).items()
                                  if key not in ("optimizer", "last_epoch", "base_rate")}
        if state.get("configuration") != expected_configuration:
            raise ValueError("scheduler checkpoint configuration mismatch")
        epoch, rate = state.get("last_epoch"), state.get("base_rate")
        if type(epoch) is not int or epoch < -1 or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("invalid scheduler checkpoint")
        self.last_epoch, self.base_rate = epoch, float(rate)
        self.optimizer.learning_rate = self.get_lr() if epoch >= 0 else self.base_rate


class StepLR(LRScheduler):
    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1) -> None:
        super().__init__(optimizer)
        if type(step_size) is not int or step_size <= 0 or not 0 < gamma <= 1:
            raise ValueError("step_size must be positive and gamma in (0, 1]")
        self.step_size, self.gamma = step_size, float(gamma)

    def get_lr(self) -> float:
        return self.base_rate * self.gamma ** (max(0, self.last_epoch + 1) // self.step_size)


class ExponentialLR(LRScheduler):
    def __init__(self, optimizer: Optimizer, gamma: float) -> None:
        super().__init__(optimizer)
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = float(gamma)

    def get_lr(self) -> float:
        return self.base_rate * self.gamma ** max(0, self.last_epoch + 1)


class CosineAnnealingLR(LRScheduler):
    def __init__(self, optimizer: Optimizer, total_steps: int, eta_min: float = 0.0) -> None:
        super().__init__(optimizer)
        if type(total_steps) is not int or total_steps <= 0 or not 0 <= eta_min < self.base_rate:
            raise ValueError("invalid cosine scheduler bounds")
        self.total_steps, self.eta_min = total_steps, float(eta_min)

    def get_lr(self) -> float:
        progress = min(max(0, self.last_epoch + 1), self.total_steps) / self.total_steps
        return self.eta_min + (self.base_rate - self.eta_min) * (1 + math.cos(math.pi * progress)) / 2


def clip_grad_norm_(parameters, max_norm: float) -> float:
    """Clip accumulated gradients in place via RID's gradient registry."""
    from .autograd import _GRADIENTS
    values = tuple(parameters)
    if not values or any(not isinstance(item, Parameter) for item in values):
        raise ValueError("gradient clipping requires Parameters")
    if not isinstance(max_norm, (int, float)) or not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("max_norm must be positive and finite")
    gradients = [(item.tensor, item.grad) for item in values]
    if any(grad is None for _, grad in gradients):
        raise RuntimeError("all parameters must have gradients before clipping")
    norm = math.sqrt(sum(float(value) ** 2 for _, grad in gradients for value in grad.to_flat_list()))
    if not math.isfinite(norm):
        raise FloatingPointError("gradient norm is non-finite")
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for parameter, (leaf, gradient) in zip(values, gradients, strict=True):
            _GRADIENTS[leaf] = Tensor.from_flat(
                (float(value) * scale for value in gradient.to_flat_list()),
                gradient.shape, engine=gradient.engine, dtype=gradient.dtype,
            )
    return norm


def _optimizer_state(optimizer: Optimizer) -> dict:
    if optimizer._update_mode == "differentiable":
        raise ValueError("checkpointing graph-preserving unrolled optimizer state is not supported; detach_graph() first")
    state = {"type": type(optimizer).__name__, "learning_rate": optimizer.learning_rate,
             "update_mode": optimizer._update_mode}
    if isinstance(optimizer, Adam):
        state.update(step=optimizer._step, beta1=optimizer.beta1,
                     beta2=optimizer.beta2, epsilon=optimizer.epsilon,
                     first={str(i): v for i, v in enumerate(
                         [optimizer._first_moment[id(p)] for p in optimizer.parameters])},
                     second={str(i): v for i, v in enumerate(
                         [optimizer._second_moment[id(p)] for p in optimizer.parameters])})
        if isinstance(optimizer, AdamW):
            state["weight_decay"] = optimizer.weight_decay
    elif isinstance(optimizer, Adagrad):
        state.update(initial_accumulator_value=optimizer.initial_accumulator_value,
                     epsilon=optimizer.epsilon,
                     accumulator={str(i): v for i, v in enumerate(
                         [optimizer._accumulator[id(p)] for p in optimizer.parameters])})
    return state


def _restore_optimizer(optimizer: Optimizer, state: dict) -> None:
    if state.get("type") != type(optimizer).__name__:
        raise ValueError("optimizer checkpoint type mismatch")
    rate = state.get("learning_rate")
    if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid optimizer learning rate")
    if isinstance(optimizer, Adam):
        step = state.get("step")
        first, second = state.get("first"), state.get("second")
        if (type(step) is not int or step < 0 or state.get("beta1") != optimizer.beta1
                or state.get("beta2") != optimizer.beta2 or state.get("epsilon") != optimizer.epsilon
                or not isinstance(first, dict) or not isinstance(second, dict)):
            raise ValueError("invalid Adam checkpoint state")
        expected = {str(i) for i in range(len(optimizer.parameters))}
        if set(first) != expected or set(second) != expected:
            raise ValueError("Adam checkpoint parameter layout mismatch")
        for i, parameter in enumerate(optimizer.parameters):
            count = parameter.tensor.numel
            if len(first[str(i)]) != count or len(second[str(i)]) != count:
                raise ValueError("Adam checkpoint moment shape mismatch")
            if any(not math.isfinite(float(x)) for x in first[str(i)] + second[str(i)]):
                raise ValueError("Adam checkpoint moments must be finite")
        for i, parameter in enumerate(optimizer.parameters):
            optimizer._first_moment[id(parameter)] = [float(x) for x in first[str(i)]]
            optimizer._second_moment[id(parameter)] = [float(x) for x in second[str(i)]]
        optimizer._step = step
        if isinstance(optimizer, AdamW) and state.get("weight_decay") != optimizer.weight_decay:
            raise ValueError("AdamW checkpoint weight decay mismatch")
    elif isinstance(optimizer, Adagrad):
        accumulator = state.get("accumulator")
        if (state.get("initial_accumulator_value") != optimizer.initial_accumulator_value
                or state.get("epsilon") != optimizer.epsilon or not isinstance(accumulator, dict)):
            raise ValueError("invalid Adagrad checkpoint configuration")
        expected = {str(i) for i in range(len(optimizer.parameters))}
        if set(accumulator) != expected:
            raise ValueError("Adagrad checkpoint parameter layout mismatch")
        for i, parameter in enumerate(optimizer.parameters):
            values = accumulator[str(i)]
            if (not isinstance(values, list) or len(values) != parameter.tensor.numel
                    or any(not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in values)):
                raise ValueError("invalid Adagrad accumulator values")
        for i, parameter in enumerate(optimizer.parameters):
            optimizer._accumulator[id(parameter)] = [float(x) for x in accumulator[str(i)]]
    optimizer.learning_rate = float(rate)
    optimizer._update_mode = state.get("update_mode")


def _to_tuple_tree(value):
    return tuple(_to_tuple_tree(item) for item in value) if isinstance(value, list) else value


def save_checkpoint(model: Module, optimizer: Optimizer, *, scheduler: LRScheduler | None = None,
                    epoch: int = 0, step: int = 0, sampler: BatchSampler | None = None) -> bytes:
    """Create a canonical, data-only checkpoint; no pickle or executable payloads."""
    if not isinstance(model, Module) or not isinstance(optimizer, Optimizer):
        raise TypeError("checkpoint requires a Module and Optimizer")
    parameters = model.parameters()
    if {id(p) for p in parameters} != {id(p) for p in optimizer.parameters}:
        raise ValueError("optimizer must own exactly the model parameters")
    if type(epoch) is not int or epoch < 0 or type(step) is not int or step < 0:
        raise ValueError("epoch and step must be non-negative integers")
    state = {"format": "RIDV3-TRAIN-1", "epoch": epoch, "step": step,
             "training": [m.training for m in model.modules()],
             "rng": [list(m._generator.getstate()) if hasattr(m, "_generator") else None
                     for m in model.modules()],
             "model": [{"shape": list(p.tensor.shape), "dtype": p.tensor.dtype.value,
                        "values": p.tensor.to_flat_list()} for p in parameters],
             "optimizer": _optimizer_state(optimizer),
             "scheduler": scheduler.state_dict() if scheduler else None,
             "sampler": sampler.state_dict() if sampler else None}
    return json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def load_checkpoint(data: bytes, model: Module, optimizer: Optimizer, *,
                    scheduler: LRScheduler | None = None, sampler: BatchSampler | None = None) -> dict:
    """Validate a complete checkpoint before atomically restoring model/optimizer state."""
    if not isinstance(data, bytes) or len(data) > 64 * 1024 * 1024:
        raise ValueError("checkpoint must be bytes no larger than 64 MiB")
    try:
        state = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid training checkpoint encoding") from exc
    if not isinstance(state, dict) or state.get("format") != "RIDV3-TRAIN-1":
        raise ValueError("unsupported training checkpoint format")
    # Validate progress before publishing any restored training state.
    epoch, step = state.get("epoch"), state.get("step")
    if type(epoch) is not int or epoch < 0 or type(step) is not int or step < 0:
        raise ValueError("invalid checkpoint progress counters")
    parameters, modules = model.parameters(), model.modules()
    records = state.get("model")
    if not isinstance(records, list) or len(records) != len(parameters):
        raise ValueError("checkpoint model parameter layout mismatch")
    candidates = []
    for parameter, record in zip(parameters, records, strict=True):
        if record.get("shape") != list(parameter.tensor.shape) or record.get("dtype") != parameter.tensor.dtype.value:
            raise ValueError("checkpoint model tensor metadata mismatch")
        values = record.get("values")
        if not isinstance(values, list) or len(values) != parameter.tensor.numel or any(not math.isfinite(float(v)) for v in values):
            raise ValueError("invalid checkpoint model values")
        candidates.append(Tensor.from_flat(values, parameter.tensor.shape, requires_grad=True,
                                           engine=parameter.tensor.engine, dtype=parameter.tensor.dtype))
    if len(state.get("training", [])) != len(modules) or any(type(x) is not bool for x in state["training"]):
        raise ValueError("checkpoint module training-state mismatch")
    rng_states = state.get("rng")
    if not isinstance(rng_states, list) or len(rng_states) != len(modules):
        raise ValueError("checkpoint module RNG-state mismatch")
    for module, rng_state in zip(modules, rng_states, strict=True):
        if hasattr(module, "_generator") != (rng_state is not None):
            raise ValueError("checkpoint module RNG topology mismatch")
        if rng_state is not None:
            # Validate RNG payloads on a detached generator before touching live state.
            try:
                copy.deepcopy(module._generator).setstate(_to_tuple_tree(rng_state))
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid checkpoint module RNG state") from exc
    # Validate scheduler/sampler compatibility before publishing model tensors.
    if (state.get("scheduler") is None) != (scheduler is None):
        raise ValueError("scheduler checkpoint presence mismatch")
    if (state.get("sampler") is None) != (sampler is None):
        raise ValueError("sampler checkpoint presence mismatch")

    # Snapshot every mutable participant.  Rollback restores object dictionaries
    # directly so a faulty load_state_dict implementation cannot defeat recovery.
    old_opt = _optimizer_state(optimizer)
    old_scheduler = ({key: copy.deepcopy(value) for key, value in vars(scheduler).items() if key != "optimizer"} if scheduler is not None else None)
    old_sampler = copy.deepcopy(vars(sampler)) if sampler is not None else None
    old_rng = [
        module._generator.getstate() if hasattr(module, "_generator") else None
        for module in modules
    ]
    try:
        _restore_optimizer(optimizer, state.get("optimizer", {}))
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        if sampler is not None:
            sampler.load_state_dict(state["sampler"])
        for module, rng_state in zip(modules, rng_states, strict=True):
            if rng_state is not None:
                module._generator.setstate(_to_tuple_tree(rng_state))
    except Exception as restore_error:
        rollback_errors = []
        try:
            _restore_optimizer(optimizer, old_opt)
        except Exception as exc:
            rollback_errors.append(exc)
        for participant, snapshot in ((scheduler, old_scheduler), (sampler, old_sampler)):
            if participant is not None:
                try:
                    if participant is scheduler:
                        optimizer_ref = participant.optimizer
                        vars(participant).clear()
                        vars(participant).update(copy.deepcopy(snapshot))
                        participant.optimizer = optimizer_ref
                    else:
                        vars(participant).clear()
                        vars(participant).update(copy.deepcopy(snapshot))
                except Exception as exc:
                    rollback_errors.append(exc)
        for module, rng_state in zip(modules, old_rng, strict=True):
            if rng_state is not None:
                try:
                    module._generator.setstate(rng_state)
                except Exception as exc:
                    rollback_errors.append(exc)
        if rollback_errors:
            raise RuntimeError(
                "checkpoint restore failed and rollback was incomplete"
            ) from restore_error
        raise

    # Model tensors and training flags are the final, non-callback commit.
    for parameter, candidate in zip(parameters, candidates, strict=True):
        parameter._tensor, parameter._grad = candidate, None
    for module, training in zip(modules, state["training"], strict=True):
        module.training = training
    return {"epoch": epoch, "step": step}


@dataclass
class TrainingHistory:
    losses: list[float]
    steps: int = 0


class NativeTrainer:
    """Eager trainer with micro-batch gradient accumulation and finite-state checks."""
    def __init__(self, model: Module, optimizer: Optimizer, loss_fn, *,
                 accumulation_steps: int = 1, max_grad_norm: float | None = None) -> None:
        if not isinstance(model, Module) or not isinstance(optimizer, Optimizer) or not callable(loss_fn):
            raise TypeError("trainer requires a Module, Optimizer, and callable loss")
        if type(accumulation_steps) is not int or accumulation_steps <= 0:
            raise ValueError("accumulation_steps must be positive")
        if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be positive and finite")
        if {id(p) for p in model.parameters()} != {id(p) for p in optimizer.parameters}:
            raise ValueError("optimizer must own exactly the model parameters")
        self.model, self.optimizer, self.loss_fn = model, optimizer, loss_fn
        self.accumulation_steps, self.max_grad_norm = accumulation_steps, max_grad_norm
        self.history = TrainingHistory([])

    def train_batch(self, inputs: Tensor, targets: Tensor) -> float:
        if not isinstance(inputs, Tensor) or not isinstance(targets, Tensor) or inputs.engine is not targets.engine:
            raise ValueError("training batch tensors must share one TensorEngine")
        self.model.zero_grad()
        total = 0.0
        for index in range(self.accumulation_steps):
            prediction = self.model(inputs) if self.accumulation_steps == 1 else None
            if prediction is not None:
                loss = self.loss_fn(prediction, targets)
            else:
                # A batch can be supplied as (micro_inputs, micro_targets) by train_micro_batches.
                raise RuntimeError("use train_micro_batches when accumulation_steps > 1")
            if loss.rank != 0 or not math.isfinite(float(loss.item())):
                raise FloatingPointError("training loss must be a finite scalar")
            total += float(loss.item())
            loss.backward()
        if self.max_grad_norm is not None:
            clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.history.losses.append(total / self.accumulation_steps)
        self.history.steps += 1
        return self.history.losses[-1]

    def train_micro_batches(self, batches) -> float:
        micro = tuple(batches)
        if not 1 <= len(micro) <= self.accumulation_steps:
            raise ValueError("micro-batch count must be between one and accumulation_steps")
        if any(not isinstance(inputs, Tensor) or not isinstance(targets, Tensor)
               or inputs.engine is not targets.engine for inputs, targets in micro):
            raise ValueError("micro-batch tensors must share one TensorEngine")
        total_samples = sum(inputs.shape[0] for inputs, _ in micro)
        if total_samples <= 0:
            raise ValueError("micro-batches must contain samples")
        self.model.zero_grad()
        total = 0.0
        for inputs, targets in micro:
            prediction = self.model(inputs)
            loss = self.loss_fn(prediction, targets)
            if loss.rank != 0 or not math.isfinite(float(loss.item())):
                raise FloatingPointError("training loss must be a finite scalar")
            from .ops import multiply
            scale = Tensor.from_flat([inputs.shape[0] / total_samples], (), engine=loss.engine, dtype=loss.dtype)
            multiply(loss, scale).backward()
            total += float(loss.item()) * inputs.shape[0]
        if self.max_grad_norm is not None:
            clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        value = total / total_samples
        self.history.losses.append(value)
        self.history.steps += 1
        return value


__all__ = ("TensorDataset", "BatchSampler", "DataLoader", "LRScheduler", "StepLR",
           "ExponentialLR", "CosineAnnealingLR", "WarmupCosineLR", "clip_grad_norm_", "save_checkpoint",
           "load_checkpoint", "NativeTrainer", "TrainingHistory")


class WarmupCosineLR(LRScheduler):
    """Linear warmup followed by cosine decay to a configured minimum rate."""

    def __init__(self, optimizer: Optimizer, warmup_steps: int, total_steps: int,
                 min_rate: float = 0.0) -> None:
        super().__init__(optimizer)
        if (type(warmup_steps) is not int or type(total_steps) is not int
                or warmup_steps <= 0 or total_steps <= warmup_steps):
            raise ValueError("total_steps must be greater than positive warmup_steps")
        if (type(min_rate) not in (int, float) or not math.isfinite(min_rate)
                or min_rate < 0 or min_rate >= self.base_rate):
            raise ValueError("min_rate must be finite, non-negative, and below base rate")
        self.warmup_steps, self.total_steps = warmup_steps, total_steps
        self.min_rate = float(min_rate)

    def get_lr(self) -> float:
        step = max(0, self.last_epoch + 1)
        if step <= self.warmup_steps:
            return self.base_rate * step / self.warmup_steps
        progress = min(step - self.warmup_steps, self.total_steps - self.warmup_steps)
        progress /= self.total_steps - self.warmup_steps
        return self.min_rate + (self.base_rate - self.min_rate) * (1 + math.cos(math.pi * progress)) / 2
