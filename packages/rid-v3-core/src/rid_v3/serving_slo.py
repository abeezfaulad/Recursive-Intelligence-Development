"""Rolling-window SLO evaluation for the native RID v3 serving runtime.

This module is dependency-free and consumes snapshots emitted by the in-process
serving reliability layer. It deliberately does not export telemetry or make
network calls.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time
from typing import Any


@dataclass(frozen=True)
class SLOPolicy:
    """Operational thresholds evaluated over a rolling observation window."""

    window_seconds: float = 60.0
    max_p95_latency_ms: float = 250.0
    max_error_rate: float = 0.01
    min_throughput_per_second: float = 0.0
    min_samples: int = 1

    def __post_init__(self) -> None:
        for name in ("window_seconds", "max_p95_latency_ms"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if (not isinstance(self.max_error_rate, (int, float))
                or not math.isfinite(self.max_error_rate)
                or not 0 <= self.max_error_rate <= 1):
            raise ValueError("max_error_rate must be in [0, 1]")
        if (not isinstance(self.min_throughput_per_second, (int, float))
                or not math.isfinite(self.min_throughput_per_second)
                or self.min_throughput_per_second < 0):
            raise ValueError("min_throughput_per_second must be non-negative and finite")
        if type(self.min_samples) is not int or self.min_samples <= 0:
            raise ValueError("min_samples must be a positive integer")


class SLOMonitor:
    """Thread-safe rolling SLO evaluator with bounded, deduplicated samples.

    Call :meth:`observe` with the metrics snapshot from
    `ReliableInferenceServer.metrics_snapshot()`. Only completed trace records
    are considered. Request IDs are deduplicated because snapshots intentionally
    repeat recent records. The sample buffer is bounded even if a caller supplies
    an unusually long SLO window.
    """

    def __init__(self, policy: SLOPolicy = SLOPolicy(), *, max_samples: int = 100_000):
        if not isinstance(policy, SLOPolicy):
            raise TypeError("policy must be an SLOPolicy")
        if type(max_samples) is not int or max_samples <= 0:
            raise ValueError("max_samples must be a positive integer")
        self.policy = policy
        self._samples: deque[tuple[float, float, bool]] = deque(maxlen=max_samples)
        self._seen: set[str] = set()
        self._seen_order: deque[str] = deque(maxlen=max_samples)
        self._lock = threading.RLock()

    def observe(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(snapshot, dict):
            raise TypeError("snapshot must be a metrics dictionary")
        traces = snapshot.get("traces", ())
        now = time.monotonic()
        # Validate the complete input before mutating deduplication or sample
        # state. A malformed late trace must not partially ingest its snapshot.
        validated = []
        for trace in traces:
            request_id = getattr(trace, "request_id", None)
            finished = getattr(trace, "finished_at", None)
            status = getattr(trace, "status", None)
            queue_wait = getattr(trace, "queue_wait_ms", None)
            service = getattr(trace, "service_ms", None)
            if (not isinstance(request_id, str) or not request_id
                    or not isinstance(finished, (int, float))
                    or not math.isfinite(finished) or finished > now + 1e-6
                    or status not in ("success", "error", "cancelled")
                    or not isinstance(queue_wait, (int, float))
                    or not isinstance(service, (int, float))
                    or not math.isfinite(queue_wait) or not math.isfinite(service)
                    or queue_wait < 0 or service < 0):
                raise ValueError("snapshot contains an invalid serving trace")
            validated.append((request_id, float(finished), float(queue_wait + service),
                              status == "success"))

        accepted = 0
        with self._lock:
            for request_id, finished, latency, success in validated:
                if request_id in self._seen:
                    continue
                if len(self._seen_order) == self._seen_order.maxlen:
                    expired_id = self._seen_order[0]
                    self._seen.discard(expired_id)
                self._seen.add(request_id)
                self._seen_order.append(request_id)
                self._samples.append((finished, latency, success))
                accepted += 1
            return self._evaluate_locked(now, accepted)

    def snapshot(self) -> dict[str, Any]:
        """Evaluate the current window without ingesting another metrics snapshot."""
        with self._lock:
            return self._evaluate_locked(time.monotonic(), 0)

    def _evaluate_locked(self, now: float, newly_observed: int) -> dict[str, Any]:
        cutoff = now - float(self.policy.window_seconds)
        # Worker threads can finish out of submission order, so expire every
        # stale sample rather than assuming the deque is timestamp-sorted.
        self._samples = deque(
            (sample for sample in self._samples if sample[0] >= cutoff),
            maxlen=self._samples.maxlen,
        )
        samples = tuple(self._samples)
        count = len(samples)
        failures = sum(not success for _, _, success in samples)
        error_rate = failures / count if count else 0.0
        latencies = sorted(latency for _, latency, _ in samples)
        p95 = latencies[min(count - 1, math.ceil(count * 0.95) - 1)] if count else 0.0
        if count > 1:
            timestamps = [sample[0] for sample in samples]
            span = max(timestamps) - min(timestamps)
        else:
            span = 0.0
        throughput = count / span if span > 0 else 0.0
        enough_data = count >= self.policy.min_samples
        violations = []
        if enough_data:
            if p95 > self.policy.max_p95_latency_ms:
                violations.append("p95_latency")
            if error_rate > self.policy.max_error_rate:
                violations.append("error_rate")
            if throughput < self.policy.min_throughput_per_second:
                violations.append("throughput")
        return {
            "status": "insufficient_data" if not enough_data else ("degraded" if violations else "healthy"),
            "window_seconds": float(self.policy.window_seconds),
            "samples": count,
            "newly_observed": newly_observed,
            "error_rate": error_rate,
            "p95_latency_ms": p95,
            "throughput_per_second": throughput,
            "error_budget_remaining": max(0.0, self.policy.max_error_rate - error_rate),
            "violations": tuple(violations),
        }
