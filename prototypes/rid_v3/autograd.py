"""Initial RID-owned reverse-mode automatic differentiation engine.

Research prototype: immutable float64 tensors, eager CPU operations, scalar
loss backward, and first-order gradients only. No mutation or higher-order AD.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
from weakref import WeakKeyDictionary, WeakSet

from prototypes.rid_v3.memory import AllocationCategory
from prototypes.rid_v3.tensor import Tensor

VJP = Callable[[list[float]], tuple[list[float], ...]]


@dataclass(frozen=True)
class _Node:
    parents: tuple[Tensor, ...]
    vjp: VJP


_NODES: WeakKeyDictionary[Tensor, _Node] = WeakKeyDictionary()
_GRADIENTS: WeakKeyDictionary[Tensor, Tensor] = WeakKeyDictionary()
_FREED: WeakSet[Tensor] = WeakSet()


def record_operation(output: Tensor, parents: tuple[Tensor, ...], vjp: VJP) -> None:
    """Attach a local vector-Jacobian product to a differentiable result."""
    if not output.requires_grad:
        return
    if any(parent in _FREED for parent in parents):
        raise RuntimeError("cannot extend a graph whose backward state was freed")
    if any(parent.engine is not output.engine for parent in parents):
        raise ValueError("autograd graph tensors must belong to the same TensorEngine")
    _NODES[output] = _Node(
        tuple(parents),
        vjp,
    )


def gradient(tensor: Tensor) -> Tensor | None:
    return _GRADIENTS.get(tensor)


def zero_grad(tensor: Tensor) -> None:
    _GRADIENTS.pop(tensor, None)


def backward(
    output: Tensor,
    grad_output: Tensor | None = None,
    *,
    retain_graph: bool = False,
) -> None:
    """Accumulate first-order gradients from a scalar output.

    Non-scalar outputs require an explicit gradient tensor of identical shape.
    Graph nodes are released after backward unless retain_graph=True.
    """
    global _GRADIENTS
    if not isinstance(output, Tensor):
        raise TypeError("output must be a Tensor")
    if type(retain_graph) is not bool:
        raise TypeError("retain_graph must be a boolean")
    if not output.requires_grad:
        raise RuntimeError("cannot call backward on a tensor without requires_grad")
    if output in _FREED:
        raise RuntimeError("this computation graph has already been freed")

    if grad_output is None:
        if output.rank != 0:
            raise ValueError("non-scalar backward requires an explicit gradient")
        seed = [1.0]
    else:
        if not isinstance(grad_output, Tensor):
            raise TypeError("grad_output must be a Tensor")
        if grad_output.shape != output.shape:
            raise ValueError("grad_output shape must match output shape")
        if grad_output.requires_grad:
            raise ValueError("gradient seeds cannot require gradients; higher-order AD is unsupported")
        if grad_output.engine is not output.engine:
            raise ValueError("gradient seed must belong to the output TensorEngine")
        seed = grad_output.to_flat_list()

    order: list[Tensor] = []
    visited: set[Tensor] = set()
    stack: list[tuple[Tensor, bool]] = [(output, False)]
    while stack:
        current, expanded = stack.pop()
        if expanded:
            order.append(current)
            continue
        if current in visited:
            continue
        visited.add(current)
        stack.append((current, True))
        node = _NODES.get(current)
        if node is not None:
            for parent in reversed(node.parents):
                if parent not in visited:
                    stack.append((parent, False))

    accumulated: dict[Tensor, list[float]] = {output: seed}
    for current in reversed(order):
        upstream = accumulated.get(current)
        if upstream is None:
            continue
        node = _NODES.get(current)
        if node is None:
            continue
        contributions = node.vjp(upstream)
        if len(contributions) != len(node.parents):
            raise RuntimeError("autograd VJP returned an invalid parent count")
        for parent, contribution in zip(node.parents, contributions, strict=True):
            if not parent.requires_grad:
                continue
            if type(contribution) is not list or len(contribution) != parent.numel:
                raise RuntimeError("autograd VJP returned an invalid gradient size")
            if any(type(value) not in (int, float) for value in contribution):
                raise TypeError("autograd VJP gradients must contain Python int or float values")
            target = accumulated.setdefault(parent, [0.0] * parent.numel)
            for index, value in enumerate(contribution):
                target[index] += value

    # Prepare every replacement gradient before mutating the gradient registry.
    # Allocation or validation failure therefore cannot partially commit a
    # backward pass's gradient accumulation.
    pending_gradients: dict[Tensor, Tensor] = {}
    next_gradients: WeakKeyDictionary[Tensor, Tensor] | None = None
    try:
        for tensor, values in accumulated.items():
            if tensor.requires_grad:
                previous = _GRADIENTS.get(tensor)
                if previous is not None:
                    values = [
                        old + new
                        for old, new in zip(
                            previous.to_flat_list(), values, strict=True
                        )
                    ]
                if tensor.engine is None:
                    pending_gradients[tensor] = Tensor.from_flat(values, tensor.shape)
                else:
                    pending_gradients[tensor] = Tensor.from_flat(
                        values,
                        tensor.shape,
                        engine=tensor.engine,
                        _allocation_category=AllocationCategory.AUTODIFF,
                    )

        # Build the complete replacement registry off to the side. Only the
        # final module-level reference assignment commits the transaction.
        next_gradients = WeakKeyDictionary(_GRADIENTS)
        next_gradients.update(pending_gradients)
    except BaseException:
        # Drop every not-yet-published gradient immediately. This releases
        # engine-managed reservations even when the caller retains the
        # propagated exception and its traceback.
        pending_gradients.clear()
        if next_gradients is not None:
            next_gradients.clear()
        raise

    _GRADIENTS = next_gradients

    if not retain_graph:
        for tensor in order:
            if tensor in _NODES:
                _NODES.pop(tensor, None)
                _FREED.add(tensor)
