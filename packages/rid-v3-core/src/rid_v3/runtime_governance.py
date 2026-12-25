"""Cooperative execution budgets and concurrency governance for RID v3."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
import math
from threading import Lock
from time import monotonic
from typing import Iterator


class ResourceLimitExceeded(RuntimeError):
    """An execution exceeded an explicit resource or admission policy."""


@dataclass(frozen=True)
class ExecutionPolicy:
    max_tensor_allocation_bytes: int = 64 * 1024 * 1024
    max_cumulative_allocation_bytes: int = 256 * 1024 * 1024
    max_allocations: int = 100_000
    max_wall_time_seconds: float = 30.0
    max_concurrent_executions: int = 1

    def __post_init__(self) -> None:
        for name in ("max_tensor_allocation_bytes", "max_cumulative_allocation_bytes",
                     "max_allocations", "max_concurrent_executions"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_tensor_allocation_bytes > self.max_cumulative_allocation_bytes:
            raise ValueError("per-allocation limit cannot exceed cumulative allocation limit")
        if (type(self.max_wall_time_seconds) not in (int, float)
                or not math.isfinite(self.max_wall_time_seconds)
                or self.max_wall_time_seconds <= 0):
            raise ValueError("max_wall_time_seconds must be positive and finite")


class ExecutionLease:
    """One cooperative execution budget; cancellation is safe across threads."""

    def __init__(self, policy: ExecutionPolicy) -> None:
        self.policy = policy
        self.started_at = monotonic()
        self.deadline = self.started_at + policy.max_wall_time_seconds
        self._lock = Lock()
        self._cancelled = False
        self._allocations = 0
        self._allocated_bytes = 0

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True

    def checkpoint(self) -> None:
        with self._lock:
            if self._cancelled:
                raise ResourceLimitExceeded("execution was cancelled")
        if monotonic() >= self.deadline:
            raise ResourceLimitExceeded("execution wall-time budget exceeded")

    def check_tensor_allocation(self, byte_count: int) -> None:
        if type(byte_count) is not int or byte_count < 0:
            raise ValueError("allocation byte count must be a non-negative integer")
        self.checkpoint()
        with self._lock:
            if byte_count > self.policy.max_tensor_allocation_bytes:
                raise ResourceLimitExceeded("single tensor allocation exceeds execution policy")
            if self._allocations + 1 > self.policy.max_allocations:
                raise ResourceLimitExceeded("tensor allocation count exceeds execution policy")
            if self._allocated_bytes + byte_count > self.policy.max_cumulative_allocation_bytes:
                raise ResourceLimitExceeded("cumulative tensor allocation exceeds execution policy")
            self._allocations += 1
            self._allocated_bytes += byte_count

    def snapshot(self) -> dict[str, int | float | bool]:
        with self._lock:
            return {
                "allocations": self._allocations,
                "allocated_bytes": self._allocated_bytes,
                "elapsed_seconds": max(0.0, monotonic() - self.started_at),
                "cancelled": self._cancelled,
            }


_ACTIVE: ContextVar[ExecutionLease | None] = ContextVar("rid_v3_execution_lease", default=None)


def check_tensor_allocation(byte_count: int) -> None:
    lease = _ACTIVE.get()
    if lease is not None:
        lease.check_tensor_allocation(byte_count)


def execution_checkpoint() -> None:
    """Cooperative deadline/cancellation check for long-running user loops."""
    lease = _ACTIVE.get()
    if lease is not None:
        lease.checkpoint()


class ResourceGovernor:
    """Thread-safe admission controller for bounded cooperative executions."""

    def __init__(self, policy: ExecutionPolicy | None = None) -> None:
        self.policy = policy or ExecutionPolicy()
        if not isinstance(self.policy, ExecutionPolicy):
            raise TypeError("policy must be an ExecutionPolicy")
        self._lock = Lock()
        self._active = 0

    @property
    def active_executions(self) -> int:
        with self._lock:
            return self._active

    @contextmanager
    def execution(self) -> Iterator[ExecutionLease]:
        with self._lock:
            if self._active >= self.policy.max_concurrent_executions:
                raise ResourceLimitExceeded("concurrent execution limit reached")
            self._active += 1
        lease = ExecutionLease(self.policy)
        token: Token = _ACTIVE.set(lease)
        try:
            yield lease
            lease.checkpoint()
        finally:
            _ACTIVE.reset(token)
            with self._lock:
                self._active -= 1


__all__ = (
    "ResourceLimitExceeded", "ExecutionPolicy", "ExecutionLease",
    "ResourceGovernor", "execution_checkpoint",
)
