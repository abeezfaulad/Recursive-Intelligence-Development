"""Thread-safe engine-managed allocation accounting primitives for RID v3."""
from __future__ import annotations

from enum import Enum
from threading import RLock


# Construction capability: Reservation instances must be issued by MemoryBudget.
_RESERVATION_FACTORY_KEY = object()


class AllocationCategory(str, Enum):
    """Committed allocation categories under one shared byte limit."""
    PERSISTENT = "persistent"
    AUTODIFF = "autodiff"
    TEMPORARY = "temporary"


class MemoryBudget:
    """Explicit budget for RID-managed payloads; not a process RSS limit."""

    __slots__ = ("_limit", "_lock", "_used", "_peak_reserved_bytes")

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("memory budget configuration fields are immutable")
        object.__setattr__(self, name, value)

    def __init__(self, limit_bytes: int) -> None:
        if type(limit_bytes) is not int:
            raise TypeError("limit_bytes must be an integer")
        if limit_bytes < 0:
            raise ValueError("limit_bytes must be non-negative")
        self._limit = limit_bytes
        # Allocation/storage finalizers can release a reservation while the
        # same thread is allocating another tensor. Reentrancy prevents a
        # finalizer from deadlocking against a budget operation already held
        # by that thread; other threads remain serialized as before.
        self._lock = RLock()
        self._used = {"persistent": 0, "autodiff": 0, "temporary": 0, "pending": 0}
        self._peak_reserved_bytes = 0

    @property
    def limit_bytes(self) -> int:
        return self._limit

    def reserve(self, size_bytes: int) -> Reservation:
        if type(size_bytes) is not int:
            raise TypeError("reservation size must be an integer")
        if size_bytes < 0:
            raise ValueError("reservation size must be non-negative")
        # Construct the token before charging the budget. If token allocation
        # itself fails, no pending bytes are left behind.
        token = Reservation(self, size_bytes, _factory_key=_RESERVATION_FACTORY_KEY)
        with self._lock:
            used = sum(self._used.values())
            available = self._limit - used
            if size_bytes > available:
                raise MemoryError(
                    f"RID engine-managed budget exceeded: {size_bytes} requested, "
                    f"{available} available"
                )
            self._used["pending"] += size_bytes
            object.__setattr__(
                self,
                "_peak_reserved_bytes",
                max(self._peak_reserved_bytes, sum(self._used.values())),
            )
        return token

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            result = dict(self._used)
            result.update(
                limit=self._limit,
                total=sum(self._used.values()),
                peak_reserved_bytes=self._peak_reserved_bytes,
            )
            result["available"] = self._limit - result["total"]
            return result

    def _commit(self, token: Reservation, category: AllocationCategory) -> None:
        with self._lock:
            if token._budget is not self:
                raise ValueError("reservation belongs to a different budget")
            if token._state != "pending":
                raise RuntimeError("only a pending reservation can be committed")
            self._used["pending"] -= token._size_bytes
            self._used[category.value] += token._size_bytes
            object.__setattr__(token, "_category", category)
            object.__setattr__(token, "_state", "committed")

    def _rollback_pending(self, token: Reservation) -> None:
        """Atomically roll back only a still-pending token on context exit."""
        with self._lock:
            if token._budget is not self:
                raise ValueError("reservation belongs to a different budget")
            if token._state == "pending":
                self._used["pending"] -= token._size_bytes
                object.__setattr__(token, "_state", "released")
            elif token._state not in ("committed", "released"):
                raise RuntimeError("reservation has an invalid lifecycle state")

    def _release(self, token: Reservation) -> None:
        with self._lock:
            if token._budget is not self:
                raise ValueError("reservation belongs to a different budget")
            if token._state == "released":
                return
            if token._state == "pending":
                key = "pending"
            elif token._state == "committed" and token._category is not None:
                key = token._category.value
            else:
                raise RuntimeError("reservation has an invalid lifecycle state")
            self._used[key] -= token._size_bytes
            object.__setattr__(token, "_state", "released")


class Reservation:
    """Single-use reservation token; pending tokens roll back on context exit."""

    __slots__ = ("_budget", "_size_bytes", "_state", "_category")

    def __init__(
        self,
        budget: MemoryBudget,
        size_bytes: int,
        *,
        _factory_key: object | None = None,
    ) -> None:
        if _factory_key is not _RESERVATION_FACTORY_KEY:
            raise TypeError("reservations must be created by MemoryBudget.reserve()")
        self._budget = budget
        self._size_bytes = size_bytes
        self._state = "pending"
        self._category: AllocationCategory | None = None

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("reservation fields are managed internally")
        object.__setattr__(self, name, value)

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    @property
    def state(self) -> str:
        with self._budget._lock:
            return self._state

    @property
    def category(self) -> AllocationCategory | None:
        with self._budget._lock:
            return self._category

    def commit(self, category: AllocationCategory) -> Reservation:
        if not isinstance(category, AllocationCategory):
            raise TypeError("category must be an AllocationCategory")
        self._budget._commit(self, category)
        return self

    def release(self) -> None:
        self._budget._release(self)

    def __enter__(self) -> Reservation:
        with self._budget._lock:
            if self._state != "pending":
                raise RuntimeError("only a pending reservation can enter a context")
            return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        # The pending check and rollback happen under one lock acquisition. A
        # concurrent commit therefore either wins before exit or is rejected
        # after the pending reservation has been rolled back.
        self._budget._rollback_pending(self)
        return False
