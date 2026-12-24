"""Explicit single-batch training utility for RID v3 native modules."""
from __future__ import annotations

import math

from .nn import Module
from .optim import Optimizer
from .tensor import Tensor


def train_step(
    model: Module, optimizer: Optimizer, inputs: Tensor, targets: Tensor, loss_fn,
) -> float:
    """Run zero-grad -> forward -> scalar loss -> backward -> optimizer step.

    Returns the pre-update scalar loss. Optimizer updates are atomic after
    gradient validation; this helper deliberately does not hide the sequence.
    """
    if not isinstance(model, Module):
        raise TypeError("model must be a Module")
    if not isinstance(optimizer, Optimizer):
        raise TypeError("optimizer must be an Optimizer")
    if not callable(loss_fn):
        raise TypeError("loss_fn must be callable")
    if not isinstance(inputs, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("inputs and targets must be Tensors")
    model_parameters = model.parameters()
    if not model_parameters:
        raise ValueError("model has no parameters")
    if any(parameter not in model_parameters for parameter in optimizer.parameters):
        raise ValueError("optimizer contains a parameter not owned by the model")
    model.zero_grad()
    optimizer.zero_grad()
    prediction = model(inputs)
    loss = loss_fn(prediction, targets)
    if not isinstance(loss, Tensor) or loss.rank != 0:
        raise ValueError("training loss must be a scalar Tensor")
    if loss.engine is not inputs.engine:
        raise ValueError("training loss must use the input TensorEngine")
    value = float(loss.item())
    if not math.isfinite(value):
        raise FloatingPointError("training loss must be finite")
    loss.backward()
    optimizer.step()
    return value
