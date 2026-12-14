"""Initial RID-owned reverse-mode automatic differentiation engine.

Research prototype: immutable float64 tensors, eager CPU operations, scalar
loss backward, and first-order gradients only. No mutation or higher-order AD.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Callable
from weakref import WeakKeyDictionary, WeakSet

from prototypes.rid_v3.memory import AllocationCategory
from prototypes.rid_v3.tensor import Tensor, _Float64Workspace

VJP = Callable[[_Float64Workspace], tuple[_Float64Workspace, ...]]


@dataclass(frozen=True)
class _Node:
    parents: tuple[Tensor, ...]
    vjp: VJP


_NODES: WeakKeyDictionary[Tensor, _Node] = WeakKeyDictionary()
_GRADIENTS: WeakKeyDictionary[Tensor, Tensor] = WeakKeyDictionary()
_FREED: WeakSet[Tensor] = WeakSet()

# Weak dictionaries/sets require explicit synchronization. Registry access is
# protected by one short lock; same-engine graph mutations/backward passes are
# serialized by a per-engine lock. Legacy tensors share one fallback lock.
_REGISTRY_LOCK = RLock()
_LEGACY_AUTOGRAD_LOCK = RLock()


def _engine_lock(tensor: Tensor):
    engine = tensor.engine
    return engine._autograd_lock if engine is not None else _LEGACY_AUTOGRAD_LOCK


def record_operation(output: Tensor, parents: tuple[Tensor, ...], vjp: VJP) -> None:
    """Attach a local vector-Jacobian product to a differentiable result."""
    if not output.requires_grad:
        return
    if any(parent.engine is not output.engine for parent in parents):
        raise ValueError("autograd graph tensors must belong to the same TensorEngine")
    with _engine_lock(output):
        with _REGISTRY_LOCK:
            if any(parent in _FREED for parent in parents):
                raise RuntimeError("cannot extend a graph whose backward state was freed")
            _NODES[output] = _Node(tuple(parents), vjp)


def gradient(tensor: Tensor) -> Tensor | None:
    with _engine_lock(tensor):
        with _REGISTRY_LOCK:
            return _GRADIENTS.get(tensor)


def zero_grad(tensor: Tensor) -> None:
    with _engine_lock(tensor):
        with _REGISTRY_LOCK:
            _GRADIENTS.pop(tensor, None)


def backward(
    output: Tensor,
    grad_output: Tensor | None = None,
    *,
    retain_graph: bool = False,
) -> None:
    """Serialize backward against other mutations of this tensor's engine graph."""
    if not isinstance(output, Tensor):
        raise TypeError("output must be a Tensor")
    with _engine_lock(output):
        _backward_locked(output, grad_output, retain_graph=retain_graph)


def _backward_locked(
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
    with _REGISTRY_LOCK:
        if output in _FREED:
            raise RuntimeError("this computation graph has already been freed")

    if grad_output is None:
        if output.rank != 0:
            raise ValueError("non-scalar backward requires an explicit gradient")
        seed = _Float64Workspace.from_values(output.engine, 1, (1.0,))
    else:
        if not isinstance(grad_output, Tensor):
            raise TypeError("grad_output must be a Tensor")
        if grad_output.shape != output.shape:
            raise ValueError("grad_output shape must match output shape")
        if grad_output.requires_grad:
            raise ValueError("gradient seeds cannot require gradients; higher-order AD is unsupported")
        if grad_output.engine is not output.engine:
            raise ValueError("gradient seed must belong to the output TensorEngine")
        seed = _Float64Workspace.from_values(
            output.engine,
            grad_output.numel,
            (grad_output._read_flat(index) for index in range(grad_output.numel)),
        )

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
        with _REGISTRY_LOCK:
            node = _NODES.get(current)
        if node is not None:
            for parent in reversed(node.parents):
                if parent not in visited:
                    stack.append((parent, False))

    accumulated: dict[Tensor, _Float64Workspace] = {output: seed}
    for current in reversed(order):
        upstream = accumulated.get(current)
        if upstream is None:
            continue
        with _REGISTRY_LOCK:
            node = _NODES.get(current)
        if node is None:
            continue
        contributions = node.vjp(upstream)
        if len(contributions) != len(node.parents):
            raise RuntimeError("autograd VJP returned an invalid parent count")
        for parent, contribution in zip(node.parents, contributions, strict=True):
            if not parent.requires_grad:
                continue
            if (
                not isinstance(contribution, _Float64Workspace)
                or contribution._engine is not parent.engine
                or len(contribution) != parent.numel
            ):
                raise RuntimeError("autograd VJP returned an invalid packed gradient workspace")
            target = accumulated.get(parent)
            if target is None:
                accumulated[parent] = contribution
            else:
                for index, value in enumerate(contribution):
                    target[index] += value
        # Drop unused duplicate-parent contributions before the next node's
        # VJP allocates additional temporary workspaces.
        if node.parents:
            del parent, contribution
        del contributions

    # Prepare every replacement gradient before mutating the gradient registry.
    # Allocation or validation failure therefore cannot partially commit a
    # backward pass's gradient accumulation.
    pending_gradients: dict[Tensor, Tensor] = {}
    next_gradients: WeakKeyDictionary[Tensor, Tensor] | None = None
    try:
        for tensor, values in accumulated.items():
            if tensor.requires_grad:
                with _REGISTRY_LOCK:
                    previous = _GRADIENTS.get(tensor)
                if previous is not None:
                    for index, new in enumerate(values):
                        values[index] = previous._read_flat(index) + new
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
        with _REGISTRY_LOCK:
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

    with _REGISTRY_LOCK:
        _GRADIENTS = next_gradients

    if not retain_graph:
        with _REGISTRY_LOCK:
            for tensor in order:
                if tensor in _NODES:
                    _NODES.pop(tensor, None)
                    _FREED.add(tensor)
