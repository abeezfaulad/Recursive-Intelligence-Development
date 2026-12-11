"""Budget enforcement and CPU/wall-clock accounting for matched episodes.

The meter covers the runner after candidate inputs have been supplied. It
accounts for in-process CPU and wall time plus measurement/query callback
counts. It does not account for candidate generation performed by the caller,
GPU kernels, child processes, peak memory, energy, or remote infrastructure
beyond wall-clock latency.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExecutionBudget:
    max_wall_seconds: float
    max_cpu_seconds: float
    max_candidate_count: int
    max_measure_calls: int
    max_query_calls: int

    def __post_init__(self) -> None:
        for name in ("max_wall_seconds", "max_cpu_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite positive number")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be a finite positive number")
        for name in ("max_candidate_count", "max_measure_calls", "max_query_calls"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def sha256(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ExecutionUsage:
    budget_sha256: str
    candidate_count: int
    measure_calls: int
    query_calls: int
    wall_seconds: float
    cpu_seconds: float
    measure_wall_seconds: float
    measure_cpu_seconds: float
    query_wall_seconds: float
    query_cpu_seconds: float
    budget_enforced: bool = True


class ResourceBudgetExceeded(RuntimeError):
    """Raised before or immediately after a callback crosses its declared budget."""


class ExecutionMeter:
    """Single-threaded meter for one matched episode."""

    def __init__(self, budget: ExecutionBudget, candidate_count: int) -> None:
        if not isinstance(budget, ExecutionBudget):
            raise TypeError("budget must be an ExecutionBudget")
        if isinstance(candidate_count, bool) or not isinstance(candidate_count, int) or candidate_count < 1:
            raise ValueError("candidate_count must be a positive integer")
        if candidate_count > budget.max_candidate_count:
            raise ResourceBudgetExceeded(
                f"candidate count {candidate_count} exceeds budget {budget.max_candidate_count}"
            )
        self.budget = budget
        self.candidate_count = candidate_count
        self._wall_start = time.perf_counter()
        self._cpu_start = time.process_time()
        self.measure_calls = 0
        self.query_calls = 0
        self.measure_wall_seconds = 0.0
        self.measure_cpu_seconds = 0.0
        self.query_wall_seconds = 0.0
        self.query_cpu_seconds = 0.0

    def _elapsed(self) -> tuple[float, float]:
        return (
            time.perf_counter() - self._wall_start,
            time.process_time() - self._cpu_start,
        )

    def check(self) -> None:
        wall, cpu = self._elapsed()
        if wall > self.budget.max_wall_seconds:
            raise ResourceBudgetExceeded(
                f"wall-clock budget exceeded: {wall:.6f}s > {self.budget.max_wall_seconds:.6f}s"
            )
        if cpu > self.budget.max_cpu_seconds:
            raise ResourceBudgetExceeded(
                f"process CPU budget exceeded: {cpu:.6f}s > {self.budget.max_cpu_seconds:.6f}s"
            )

    def preflight_query_calls(self, required: int) -> None:
        if isinstance(required, bool) or not isinstance(required, int) or required < 0:
            raise ValueError("required query call count must be a non-negative integer")
        self.check()
        if required > self.budget.max_query_calls:
            raise ResourceBudgetExceeded(
                f"frozen selection requires {required} query calls; budget allows {self.budget.max_query_calls}"
            )

    def call(self, kind: str, callback, *args, **kwargs):
        if kind not in {"measure", "query"}:
            raise ValueError("metered callback kind must be 'measure' or 'query'")
        self.check()
        if kind == "measure":
            self.measure_calls += 1
            if self.measure_calls > self.budget.max_measure_calls:
                raise ResourceBudgetExceeded(
                    f"measurement callback count exceeds budget {self.budget.max_measure_calls}"
                )
        else:
            self.query_calls += 1
            if self.query_calls > self.budget.max_query_calls:
                raise ResourceBudgetExceeded(
                    f"query callback count exceeds budget {self.budget.max_query_calls}"
                )
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        try:
            result = callback(*args, **kwargs)
        except BaseException:
            wall_delta = time.perf_counter() - wall_start
            cpu_delta = time.process_time() - cpu_start
            self._record(kind, wall_delta, cpu_delta)
            raise
        wall_delta = time.perf_counter() - wall_start
        cpu_delta = time.process_time() - cpu_start
        self._record(kind, wall_delta, cpu_delta)
        self.check()
        return result

    def _record(self, kind: str, wall: float, cpu: float) -> None:
        if kind == "measure":
            self.measure_wall_seconds += wall
            self.measure_cpu_seconds += cpu
        else:
            self.query_wall_seconds += wall
            self.query_cpu_seconds += cpu

    def finish(self) -> ExecutionUsage:
        self.check()
        wall, cpu = self._elapsed()
        return ExecutionUsage(
            budget_sha256=self.budget.sha256,
            candidate_count=self.candidate_count,
            measure_calls=self.measure_calls,
            query_calls=self.query_calls,
            wall_seconds=wall,
            cpu_seconds=cpu,
            measure_wall_seconds=self.measure_wall_seconds,
            measure_cpu_seconds=self.measure_cpu_seconds,
            query_wall_seconds=self.query_wall_seconds,
            query_cpu_seconds=self.query_cpu_seconds,
        )


__all__ = [
    "ExecutionBudget",
    "ExecutionMeter",
    "ExecutionUsage",
    "ResourceBudgetExceeded",
]
