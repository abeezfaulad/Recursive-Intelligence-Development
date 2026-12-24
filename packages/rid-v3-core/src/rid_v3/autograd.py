"""RID-owned reverse- and forward-mode automatic differentiation engine.

The optimized packed-workspace backward path remains the default first-order
engine. A separate scalar grad(create_graph=True) path builds differentiable
VJP graphs for an explicit, documented operation subset.
"""
from __future__ import annotations

import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock
from typing import Callable, Generic, TypeVar
from weakref import ref

from rid_v3.memory import AllocationCategory
from rid_v3.tensor import Tensor, _Float64Workspace

VJP = Callable[[_Float64Workspace], tuple[_Float64Workspace | None, ...]]
JVP = Callable[[tuple[_Float64Workspace | None, ...]], _Float64Workspace]

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")
_MISSING = object()
_GRAD_ENABLED = ContextVar("rid_v3_grad_enabled", default=True)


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
            snapshot = self._data.copy()
            return sum(key_ref() is not None for key_ref in snapshot)

    def items(self):
        with self._lock:
            snapshot = self._data.copy()
            return [
                (key, value)
                for key_ref, value in snapshot.items()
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
            snapshot = self._data.copy()
            for key_ref, value in snapshot.items():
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
    jvp: JVP | None = None
    differentiable_vjp: Callable[[Tensor], tuple[Tensor | None, ...]] | None = None
    differentiable_jvp: Callable[[tuple[Tensor | None, ...]], Tensor] | None = None


# The registry lock is shared with each weak-key removal callback, not just
# explicit reads/writes. This prevents a collection thread from mutating a
# registry concurrently with another thread's lookup or replacement.
_REGISTRY_LOCK = RLock()
_NODES: _LockedWeakKeyDictionary[Tensor, _Node] = _LockedWeakKeyDictionary(_REGISTRY_LOCK)
_GRADIENTS: _LockedWeakKeyDictionary[Tensor, Tensor] = _LockedWeakKeyDictionary(_REGISTRY_LOCK)
_FREED = _LockedWeakSet(_REGISTRY_LOCK)
_LEGACY_AUTOGRAD_LOCK = RLock()


def is_grad_enabled() -> bool:
    """Return whether newly executed Tensor operations record autodiff graphs."""
    return _GRAD_ENABLED.get()


@contextmanager
def no_grad():
    """Temporarily disable graph recording without changing leaf tensors."""
    token = _GRAD_ENABLED.set(False)
    try:
        yield
    finally:
        _GRAD_ENABLED.reset(token)


def _engine_lock(tensor: Tensor):
    engine = tensor.engine
    return engine._autograd_lock if engine is not None else _LEGACY_AUTOGRAD_LOCK


def record_operation(
    output: Tensor, parents: tuple[Tensor, ...], vjp: VJP,
    jvp: JVP | None = None,
    *,
    differentiable_vjp: Callable[[Tensor], tuple[Tensor | None, ...]] | None = None,
    differentiable_jvp: Callable[[tuple[Tensor | None, ...]], Tensor] | None = None,
) -> None:
    """Attach packed rules and optional graph-preserving reverse/forward rules."""
    if not isinstance(output, Tensor):
        raise TypeError("autograd output must be a Tensor")
    if not isinstance(parents, tuple):
        raise TypeError("autograd parents must be a tuple of Tensors")
    if any(not isinstance(parent, Tensor) for parent in parents):
        raise TypeError("every autograd parent must be a Tensor")
    if not callable(vjp):
        raise TypeError("autograd VJP rule must be callable")
    if jvp is not None and not callable(jvp):
        raise TypeError("autograd JVP rule must be callable or None")
    if differentiable_vjp is not None and not callable(differentiable_vjp):
        raise TypeError("differentiable VJP rule must be callable or None")
    if differentiable_jvp is not None and not callable(differentiable_jvp):
        raise TypeError("differentiable JVP rule must be callable or None")
    if not output.requires_grad:
        return
    if not is_grad_enabled():
        object.__setattr__(output, "_requires_grad", False)
        return
    if any(parent.engine is not output.engine for parent in parents):
        raise ValueError("autograd graph tensors must belong to the same TensorEngine")
    with _engine_lock(output):
        with _REGISTRY_LOCK:
            if any(parent in _FREED for parent in parents):
                raise RuntimeError("cannot extend a graph whose backward state was freed")
            _NODES[output] = _Node(tuple(parents), vjp, jvp, differentiable_vjp, differentiable_jvp)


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
            raise ValueError("gradient seeds must be detached; use grad(..., create_graph=True) for higher-order graph-building derivatives")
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
            # Registry readers and writers take _REGISTRY_LOCK, so these
            # reference swaps become visible as one logical publication.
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


def jvp(
    output: Tensor,
    primals: tuple[Tensor, ...],
    tangents: tuple[Tensor, ...],
    *,
    create_graph: bool = False,
) -> Tensor:
    """Evaluate a forward-mode Jacobian-vector product over a recorded graph.

    Every primal must be an input to the graph and every tangent must match its
    primal shape and engine. The graph must have been recorded by operations
    whose output requires gradients. Derivative rules are analytic; this path
    does not call reverse-mode VJPs or finite differences.
    """
    if not isinstance(output, Tensor):
        raise TypeError("output must be a Tensor")
    if not isinstance(primals, tuple) or not isinstance(tangents, tuple):
        raise TypeError("primals and tangents must be tuples")
    if len(primals) != len(tangents) or not primals:
        raise ValueError("primals and tangents must be non-empty tuples of equal length")
    if type(create_graph) is not bool:
        raise TypeError("create_graph must be a boolean")
    if output not in primals and not output.requires_grad:
        raise RuntimeError(
            "JVP requires a recorded operation graph; mark at least one contributing "
            "primal requires_grad=True when constructing the graph"
        )
    for index, (primal, tangent) in enumerate(zip(primals, tangents, strict=True)):
        if not isinstance(primal, Tensor) or not isinstance(tangent, Tensor):
            raise TypeError(f"primal and tangent {index} must be Tensors")
        if primal.shape != tangent.shape or primal.engine is not tangent.engine:
            raise ValueError(f"tangent {index} must match its primal shape and engine")
        if tangent.requires_grad and not create_graph:
            raise ValueError("JVP tangents may require gradients only when create_graph=True")
        if primal.engine is not output.engine:
            raise ValueError("all primals must belong to the output TensorEngine")
    if create_graph:
        return _jvp_graph(output, primals, tangents)
    with _engine_lock(output):
        with _REGISTRY_LOCK:
            if output in _FREED:
                raise RuntimeError("cannot evaluate JVP on a graph whose state was freed")
        tangent_values: dict[Tensor, _Float64Workspace] = {}
        try:
            for primal, tangent in zip(primals, tangents, strict=True):
                if primal in tangent_values:
                    raise ValueError("duplicate primal tensors are not supported")
                tangent_values[primal] = _Float64Workspace.from_values(
                    output.engine, tangent.numel,
                    (tangent._read_flat(i) for i in range(tangent.numel)),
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
            with _REGISTRY_LOCK:
                for primal in primals:
                    if primal not in visited:
                        raise ValueError("every primal must be an ancestor of the JVP output")
                    if _NODES.get(primal) is not None:
                        raise ValueError("JVP primals must be graph leaves, not intermediate results")
            for current in order:
                with _REGISTRY_LOCK:
                    node = _NODES.get(current)
                if node is None:
                    continue
                parent_tangents = tuple(tangent_values.get(parent) for parent in node.parents)
                if not any(value is not None for value in parent_tangents):
                    continue
                if node.jvp is None:
                    raise RuntimeError("this operation has no forward-mode JVP rule")
                result = node.jvp(parent_tangents)
                if not isinstance(result, _Float64Workspace):
                    raise RuntimeError("autograd JVP must return a packed workspace")
                # A derivative rule must return a fresh workspace. Returning
                # one of its inputs would let replacement cleanup invalidate a
                # tangent still owned by the traversal (and can corrupt sibling
                # branches that share that parent tangent).
                if any(result is live for live in tangent_values.values()):
                    raise RuntimeError(
                        "autograd JVP must return a new workspace, not alias a live tangent"
                    )
                if result._engine is not current.engine or len(result) != current.numel:
                    result.release()
                    raise RuntimeError("autograd JVP returned an invalid tangent workspace")
                previous = tangent_values.get(current)
                if previous is not None:
                    previous.release()
                tangent_values[current] = result
            final = tangent_values.get(output)
            if final is None:
                final = _Float64Workspace.zeros(output.engine, output.numel)
            return Tensor.from_flat(final, output.shape, engine=output.engine)
        finally:
            for workspace in tangent_values.values():
                workspace.release()



def _jvp_graph(output: Tensor, primals: tuple[Tensor, ...], tangents: tuple[Tensor, ...]) -> Tensor:
    """Build the JVP as a Tensor graph using explicitly registered Tensor rules."""
    with _engine_lock(output):
        with _REGISTRY_LOCK:
            if output in _FREED:
                raise RuntimeError("cannot evaluate JVP on a graph whose state was freed")
        tangent_values: dict[Tensor, Tensor] = {}
        for primal, tangent in zip(primals, tangents, strict=True):
            if primal in tangent_values:
                raise ValueError("duplicate primal tensors are not supported")
            tangent_values[primal] = tangent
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
        with _REGISTRY_LOCK:
            for primal in primals:
                if primal not in visited:
                    raise ValueError("every primal must be an ancestor of the JVP output")
                if _NODES.get(primal) is not None:
                    raise ValueError("JVP primals must be graph leaves, not intermediate results")
        for current in order:
            with _REGISTRY_LOCK:
                node = _NODES.get(current)
            if node is None:
                continue
            parent_tangents = tuple(tangent_values.get(parent) for parent in node.parents)
            if not any(value is not None for value in parent_tangents):
                continue
            if node.differentiable_jvp is None:
                operation = getattr(node.vjp, "__qualname__", type(node.vjp).__name__)
                raise RuntimeError(
                    "create_graph=True is unsupported: operation has no differentiable JVP "
                    f"(recorded VJP: {operation})"
                )
            result = node.differentiable_jvp(parent_tangents)
            if not isinstance(result, Tensor):
                raise RuntimeError("differentiable JVP must return a Tensor")
            if result.shape != current.shape or result.engine is not current.engine:
                raise RuntimeError("differentiable JVP returned invalid shape or engine")
            if result.dtype is not current.dtype:
                raise RuntimeError("differentiable JVP returned invalid dtype")
            tangent_values[current] = result
        final = tangent_values.get(output)
        if final is None:
            raise RuntimeError("JVP output has no tangent contribution from the supplied primals")
        return final


def grad(output, inputs, *, create_graph=False, retain_graph=False):
    """Return a scalar output's gradient with respect to one or more tensors.

    Graph-building mode is deliberately fail-closed: every traversed node must
    provide a Tensor-valued differentiable VJP rule. The primal graph is kept
    alive so returned gradients can be differentiated again.
    """
    if not isinstance(output, Tensor):
        raise TypeError("output must be a Tensor")
    single = isinstance(inputs, Tensor)
    requested = (inputs,) if single else inputs
    if not isinstance(requested, tuple) or not requested:
        raise TypeError("inputs must be a Tensor or non-empty tuple of Tensors")
    if any(not isinstance(item, Tensor) for item in requested):
        raise TypeError("every input must be a Tensor")
    if len({id(item) for item in requested}) != len(requested):
        raise ValueError("grad inputs must be unique")
    if any(item.engine is not output.engine for item in requested):
        raise ValueError("grad inputs must share the output TensorEngine")
    if output.rank != 0:
        raise ValueError("grad currently requires a scalar output")
    if type(create_graph) is not bool or type(retain_graph) is not bool:
        raise TypeError("create_graph and retain_graph must be booleans")
    if not output.requires_grad:
        raise RuntimeError("grad output must require gradients")
    if not create_graph:
        backward(output, retain_graph=retain_graph)
        result = tuple(gradient(item) for item in requested)
        return result[0] if single else result

    from rid_v3.ops import add
    with _engine_lock(output):
        with _REGISTRY_LOCK:
            if output in _FREED:
                raise RuntimeError("cannot differentiate a graph whose state was freed")
        gradients = {output: Tensor.from_flat([1.0], (), engine=output.engine)}
        order = []
        visited = set()
        stack = [(output, False)]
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
        for current in reversed(order):
            upstream = gradients.get(current)
            if upstream is None:
                continue
            with _REGISTRY_LOCK:
                node = _NODES.get(current)
            if node is None:
                continue
            if node.differentiable_vjp is None:
                if any(parent.requires_grad for parent in node.parents):
                    raise RuntimeError(
                        "create_graph=True is unsupported: operation has no differentiable VJP"
                    )
                continue
            contributions = node.differentiable_vjp(upstream)
            if not isinstance(contributions, tuple) or len(contributions) != len(node.parents):
                raise RuntimeError("differentiable VJP returned an invalid parent tuple")
            for parent, contribution in zip(node.parents, contributions, strict=True):
                if not parent.requires_grad:
                    if contribution is not None:
                        raise RuntimeError("differentiable VJP returned a value for a non-grad parent")
                    continue
                if not isinstance(contribution, Tensor):
                    raise RuntimeError("differentiable VJP must return a Tensor for each grad parent")
                if contribution.shape != parent.shape or contribution.engine is not parent.engine:
                    raise RuntimeError("differentiable VJP returned invalid shape or engine")
                previous = gradients.get(parent)
                gradients[parent] = contribution if previous is None else add(previous, contribution)
        result = tuple(gradients.get(item) for item in requested)
        if any(item is None for item in result):
            raise RuntimeError("one or more grad inputs are unused by output")

        def has_path(root: Tensor, target: Tensor) -> bool:
            pending = [root]
            seen: set[Tensor] = set()
            while pending:
                current = pending.pop()
                if current is target:
                    return True
                if current in seen:
                    continue
                seen.add(current)
                with _REGISTRY_LOCK:
                    node = _NODES.get(current)
                if node is not None:
                    pending.extend(node.parents)
            return False

        def attach_zero_dependency(value: Tensor, parent: Tensor) -> Tensor:
            wrapped = Tensor.from_flat(
                value.to_flat_list(), value.shape, requires_grad=True,
                engine=value.engine, dtype=value.dtype,
            )

            def zero_vjp(upstream):
                first = upstream.copy() if value.requires_grad else None
                second = _Float64Workspace.zeros(parent.engine, parent.numel)
                return (first, second)

            def zero_jvp(tangents):
                tangent = tangents[0]
                return (
                    _Float64Workspace.zeros(wrapped.engine, wrapped.numel)
                    if tangent is None else tangent.copy()
                )

            def zero_differentiable_vjp(upstream):
                zero = Tensor.from_flat(
                    [0.0] * parent.numel, parent.shape,
                    engine=parent.engine, dtype=parent.dtype,
                )
                return (upstream if value.requires_grad else None, zero)

            def zero_differentiable_jvp(tangents):
                tangent = tangents[0]
                return (
                    Tensor.from_flat(
                        (0.0 for _ in range(wrapped.numel)), wrapped.shape,
                        engine=wrapped.engine, dtype=wrapped.dtype,
                    ) if tangent is None else tangent
                )

            record_operation(
                wrapped, (value, parent), zero_vjp, zero_jvp,
                differentiable_vjp=zero_differentiable_vjp,
                differentiable_jvp=zero_differentiable_jvp,
            )
            return wrapped

        differentiable_results = tuple(
            value if value.requires_grad and has_path(value, parent)
            else attach_zero_dependency(value, parent)
            for value, parent in zip(result, requested, strict=True)
        )
        return differentiable_results[0] if single else differentiable_results
