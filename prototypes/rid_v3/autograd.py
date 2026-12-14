"""Initial RID-owned reverse-mode automatic differentiation engine.

Research prototype: immutable float64 tensors, eager CPU operations, scalar
loss backward, and first-order gradients only. No mutation or higher-order AD.
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass
from threading import RLock
from typing import Callable, Generic, TypeVar
from weakref import ref

from prototypes.rid_v3.memory import AllocationCategory
from prototypes.rid_v3.tensor import Tensor, _Float64Workspace

VJP = Callable[[_Float64Workspace], tuple[_Float64Workspace | None, ...]]

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")
_MISSING = object()


class _LockedWeakKeyDictionary(Generic[_Key, _Value]):
    """Weak-key map whose explicit operations and key-removal callbacks share a lock."""

    def __init__(self, lock) -> None:
        self._data: dict[object, _Value] = {}
        self._lock = lock
        self_ref = weakref.ref(self)

        def remove_key(key_ref) -> None:
            owner = self_ref()
            if owner is not None:
                owner._remove(key_ref)

        self._remove_key_callback = remove_key

    def _remove(self, key_ref) -> None:
        with self._lock:
            self._data.pop(key_ref, None)

    def __setitem__(self, key: _Key, value: _Value) -> None:
        with self._lock:
            key_ref = ref(key, self._remove_key_callback)
            self._data[key_ref] = value

    def __getitem__(self, key: _Key) -> _Value:
        with self._lock:
            return self._data[ref(key)]

    def get(self, key: _Key, default=None):
        with self._lock:
            return self._data.get(ref(key), default)

    def pop(self, key: _Key, default=_MISSING):
        with self._lock:
            key_ref = ref(key)
            if default is _MISSING:
                return self._data.pop(key_ref)
            return self._data.pop(key_ref, default)

    def __contains__(self, key: object) -> bool:
        try:
            key_ref = ref(key)
        except TypeError:
            return False
        with self._lock:
            return key_ref in self._data

    def __len__(self) -> int:
        with self._lock:
            return sum(key_ref() is not None for key_ref in self._data)

    def items(self):
        with self._lock:
            return [
                (key, value)
                for key_ref, value in self._data.items()
                if (key := key_ref()) is not None
            ]

    def update(self, values) -> None:
        items = values.items() if hasattr(values, "items") else values
        with self._lock:
            for key, value in items:
                self[key] = value

    def copy(self):
        clone = type(self)(self._lock)
        with self._lock:
            for key_ref, value in self._data.items():
                key = key_ref()
                if key is not None:
                    clone[key] = value
        return clone

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class _LockedWeakSet:
    """Weak set whose key-removal callbacks are synchronized."""

    def __init__(self, lock) -> None:
        self._items = _LockedWeakKeyDictionary(lock)

    def add(self, item) -> None:
        self._items[item] = True

    def __contains__(self, item: object) -> bool:
        return item in self._items

    def __len__(self) -> int:
        return len(self._items)

    def copy(self):
        clone = type(self)(self._items._lock)
        clone._items = self._items.copy()
        return clone

    def clear(self) -> None:
        self._items.clear()


@dataclass(frozen=True)
class _Node:
    parents: tuple[Tensor, ...]
    vjp: VJP


# The registry lock is shared with each weak-key removal callback, not just
# explicit reads/writes. This prevents a collection thread from mutating a
# registry concurrently with another thread's lookup or replacement.
_REGISTRY_LOCK = RLock()
_NODES: _LockedWeakKeyDictionary[Tensor, _Node] = _LockedWeakKeyDictionary(_REGISTRY_LOCK)
_GRADIENTS: _LockedWeakKeyDictionary[Tensor, Tensor] = _LockedWeakKeyDictionary(_REGISTRY_LOCK)
_FREED = _LockedWeakSet(_REGISTRY_LOCK)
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
    """Validate and execute a first-order backward pass with deterministic seed cleanup."""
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

    try:
        _accumulate_backward(output, seed, retain_graph=retain_graph)
    finally:
        seed.release()


def _accumulate_backward(
    output: Tensor,
    seed: _Float64Workspace,
    *,
    retain_graph: bool,
) -> None:
    """Execute graph traversal and gradient publication, releasing all scratch buffers."""
    global _GRADIENTS, _NODES, _FREED
    order: list[Tensor] = []
    visited: set[Tensor] = set()
    stack: list[tuple[Tensor, bool]] = [(output, False)]
    accumulated: dict[Tensor, _Float64Workspace] = {output: seed}
    contributions: tuple[_Float64Workspace, ...] = ()
    pending_gradients: dict[Tensor, Tensor] = {}
    next_gradients: _LockedWeakKeyDictionary[Tensor, Tensor] | None = None
    next_nodes: _LockedWeakKeyDictionary[Tensor, _Node] | None = None
    next_freed: _LockedWeakSet | None = None

    try:
        while stack:
            current, expanded = stack.pop()
            if expanded:
                order.append(current)
                continue
            # A different backward pass may already have released a shared
            # intermediate while another root still references it. Fail closed
            # instead of silently treating that intermediate as a leaf.
            with _REGISTRY_LOCK:
                if current in _FREED:
                    raise RuntimeError(
                        "computation graph contains a node whose backward state was freed"
                    )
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

        for current in reversed(order):
            upstream = accumulated.get(current)
            if upstream is None:
                continue
            with _REGISTRY_LOCK:
                node = _NODES.get(current)
            if node is None:
                continue
            contributions = node.vjp(upstream)
            if not isinstance(contributions, tuple):
                raise RuntimeError("autograd VJP must return a tuple of packed workspaces")
            if len(contributions) != len(node.parents):
                raise RuntimeError("autograd VJP returned an invalid parent count")
            workspace_contributions = [
                item for item in contributions if item is not None
            ]
            contribution_ids = {id(item) for item in workspace_contributions}
            if len(contribution_ids) != len(workspace_contributions):
                raise RuntimeError("autograd VJP must return distinct workspace buffers")
            live_workspace_ids = {id(item) for item in accumulated.values()}
            if contribution_ids & live_workspace_ids:
                raise RuntimeError(
                    "autograd VJP must return new workspace buffers, not alias live gradients"
                )

            for parent, contribution in zip(node.parents, contributions, strict=True):
                if not parent.requires_grad:
                    if contribution is not None:
                        raise RuntimeError(
                            "autograd VJP must return None for a non-differentiable parent"
                        )
                    continue
                if (
                    not isinstance(contribution, _Float64Workspace)
                    or contribution._engine is not parent.engine
                    or len(contribution) != parent.numel
                ):
                    raise RuntimeError(
                        "autograd VJP must return a valid workspace for each differentiable parent"
                    )

                target = accumulated.get(parent)
                if target is None:
                    accumulated[parent] = contribution
                else:
                    for index, value in enumerate(contribution):
                        target[index] += value
                    contribution.release()

            # Every contribution is now either owned by accumulated or released.
            contributions = ()

        # Prepare every replacement gradient before mutating the gradient registry.
        # Allocation or validation failure cannot partially commit a backward pass.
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

        # Prepare gradient publication and graph finalization together.
        # A failure while copying registries or marking graph nodes freed must
        # not leave newly published gradients paired with a half-freed graph.
        with _REGISTRY_LOCK:
            next_gradients = _GRADIENTS.copy()
            next_gradients.update(pending_gradients)
            if not retain_graph:
                next_nodes = _NODES.copy()
                next_freed = _FREED.copy()
                for tensor in order:
                    if tensor in next_nodes:
                        next_nodes.pop(tensor, None)
                        next_freed.add(tensor)
            else:
                next_nodes = _NODES
                next_freed = _FREED
            # Registry readers and writers take _REGISTRY_LOCK, so they cannot observe
            # intermediate stores. The three global stores are not indivisible
            # against asynchronous interruption; that case is excluded by the
            # documented exception-safety contract.
            _GRADIENTS, _NODES, _FREED = next_gradients, next_nodes, next_freed
            next_gradients = None
            next_nodes = None
            next_freed = None
    except BaseException:
        # Drop every unpublished gradient immediately, including when callers
        # retain this exception's traceback.
        pending_gradients.clear()
        if next_gradients is not None:
            next_gradients.clear()
        if next_nodes is not None and next_nodes is not _NODES:
            next_nodes.clear()
        if next_freed is not None and next_freed is not _FREED:
            next_freed.clear()
        raise
    finally:
        # Explicit release is independent of Python finalizer timing and clears
        # the packed payload even if a traceback still retains local variables.
        for workspace in accumulated.values():
            workspace.release()
        if isinstance(contributions, (tuple, list)):
            for contribution in contributions:
                if isinstance(contribution, _Float64Workspace):
                    contribution.release()
