"""Bounded observability and reliability controls for native RID v3 serving."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import threading
import time
from typing import Any
from .serving import InferenceServer, ModelRegistry, ServingError, _Request

@dataclass(frozen=True)
class ServingTrace:
    request_id: str
    model_name: str
    model_version: str
    submitted_at: float
    started_at: float
    finished_at: float
    queue_wait_ms: float
    service_ms: float
    status: str
    error_type: str | None
    batch_size: int

class ServingMetrics:
    """Thread-safe monotonic counters and bounded recent request traces."""
    def __init__(self, trace_limit: int = 2048):
        if type(trace_limit) is not int or trace_limit <= 0:
            raise ValueError("trace_limit must be positive")
        self._lock = threading.RLock()
        self._traces = deque(maxlen=trace_limit)
        self._submitted = self._completed = self._failed = self._shed = 0
        self._batches = self._batch_items = self._queue_high = self._inflight = 0
        self._latency_total = self._latency_max = 0.0
        self._first_submit = self._last_finish = None

    def submit(self, depth: int, *, submitted_at: float | None = None):
        """Record an admitted request using its pre-enqueue monotonic timestamp."""
        timestamp = time.monotonic() if submitted_at is None else float(submitted_at)
        if not math.isfinite(timestamp):
            raise ValueError("submitted_at must be finite")
        with self._lock:
            self._submitted += 1
            if self._first_submit is None or timestamp < self._first_submit:
                self._first_submit = timestamp
            self._queue_high = max(self._queue_high, depth)

    def shed(self):
        with self._lock:
            self._shed += 1

    def begin(self, count: int):
        with self._lock:
            self._inflight += count
            self._batches += 1
            self._batch_items += count

    def finish(self, traces: list[ServingTrace]):
        with self._lock:
            self._inflight = max(0, self._inflight - len(traces))
            for trace in traces:
                if self._last_finish is None or trace.finished_at > self._last_finish:
                    self._last_finish = trace.finished_at
                self._traces.append(trace)
                latency = trace.queue_wait_ms + trace.service_ms
                self._latency_total += latency
                self._latency_max = max(self._latency_max, latency)
                if trace.status == "success":
                    self._completed += 1
                else:
                    self._failed += 1

    def snapshot(self, queue_depth: int = 0) -> dict[str, Any]:
        with self._lock:
            done = self._completed + self._failed
            return {
                "submitted": self._submitted, "completed": self._completed,
                "failed": self._failed, "shed": self._shed, "inflight": self._inflight,
                "queue_depth": queue_depth, "queue_high_watermark": self._queue_high,
                "batches": self._batches, "batch_items": self._batch_items,
                "batch_efficiency": self._batch_items / self._batches if self._batches else 0.0,
                "average_latency_ms": self._latency_total / done if done else 0.0,
                "max_latency_ms": self._latency_max,
                "error_rate": self._failed / done if done else 0.0,
                "throughput_requests_per_second": (
                    done / (self._last_finish - self._first_submit)
                    if done and self._first_submit is not None and self._last_finish > self._first_submit
                    else 0.0
                ),
                "traces": tuple(self._traces),
            }

class ReliableInferenceServer(InferenceServer):
    """Serving with traces, queue shedding, circuit breaker and worker recovery."""
    def __init__(self, registry: ModelRegistry, *, max_queue_fraction: float = 1.0,
                 max_consecutive_failures: int = 5, min_memory_available_fraction: float = 0.0,
                 trace_limit: int = 2048, overload_policy: str = "shed",
                 backpressure_timeout_ms: float = 100.0, **kwargs):
        if not isinstance(max_queue_fraction, (int, float)) or not math.isfinite(max_queue_fraction) or not 0 < max_queue_fraction <= 1:
            raise ValueError("max_queue_fraction must be in (0, 1]")
        if type(max_consecutive_failures) is not int or max_consecutive_failures <= 0:
            raise ValueError("max_consecutive_failures must be positive")
        if not isinstance(min_memory_available_fraction, (int, float)) or not math.isfinite(min_memory_available_fraction) or not 0 <= min_memory_available_fraction <= 1:
            raise ValueError("min_memory_available_fraction must be in [0, 1]")
        if overload_policy not in ("shed", "block", "reject"):
            raise ValueError("overload_policy must be 'shed', 'block', or 'reject'")
        if (not isinstance(backpressure_timeout_ms, (int, float))
                or not math.isfinite(backpressure_timeout_ms) or backpressure_timeout_ms < 0):
            raise ValueError("backpressure_timeout_ms must be non-negative and finite")
        super().__init__(registry, **kwargs)
        self.min_memory_available_fraction = float(min_memory_available_fraction)
        self.metrics = ServingMetrics(trace_limit)
        self.max_queue_fraction = float(max_queue_fraction)
        self.max_consecutive_failures = max_consecutive_failures
        self.overload_policy = overload_policy
        self.backpressure_timeout = float(backpressure_timeout_ms) / 1000.0
        self._reliability_lock = threading.RLock()
        self._admission_lock = threading.Lock()
        self._consecutive_failures = 0
        self._breaker_open = False
        self._worker_generation = len(self._threads)

    def submit(self, model_name, inputs, *, version=None, timeout_ms=None):
        self.recover_workers()
        # Serialize admission decisions without holding the reliability lock
        # while waiting: workers need that lock to publish completion state.
        with self._admission_lock:
            with self._reliability_lock:
                if self._breaker_open:
                    self.metrics.shed()
                    raise ServingError("serving failure budget exhausted; circuit is open")
            watermark = max(1, math.ceil(self._queue.maxsize * self.max_queue_fraction))
            if self.overload_policy == "block":
                deadline = time.monotonic() + self.backpressure_timeout
                while self._queue.qsize() >= watermark:
                    if self._closed.is_set():
                        raise ServingError("serving server is closing")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.metrics.shed()
                        raise ServingError("serving backpressure deadline expired at queue watermark")
                    time.sleep(min(0.001, remaining))
            elif self._queue.qsize() >= watermark:
                if self.overload_policy == "shed":
                    self.metrics.shed()
                    raise ServingError("serving backpressure shed request at queue watermark")
                raise ServingError("serving request rejected at queue watermark")
            if self.min_memory_available_fraction:
                snapshot = self.registry.resolve(model_name, version)
                memory = snapshot.engine.memory_snapshot()
                limit = memory["limit"]
                if limit and memory["available"] / limit < self.min_memory_available_fraction:
                    self.metrics.shed()
                    raise ServingError("serving request shed due to RID engine memory pressure")
            with self._reliability_lock:
                if self._breaker_open:
                    self.metrics.shed()
                    raise ServingError("serving failure budget exhausted; circuit is open")
            # Capture admission time before the request becomes visible to a
            # worker. A very fast worker may finish before this method resumes.
            admitted_at = time.monotonic()
            future = super().submit(model_name, inputs, version=version, timeout_ms=timeout_ms)
            self.metrics.submit(self._queue.qsize(), submitted_at=admitted_at)
            return future

    def _execute(self, batch: list[_Request]) -> None:
        active = [request for request in batch if not request.future.cancelled()]
        if not active:
            return super()._execute(batch)
        started = time.monotonic()
        self.metrics.begin(len(active))
        try:
            super()._execute(batch)
        except Exception as exc:
            for request in active:
                if not request.future.done():
                    request.future.set_exception(exc)
        finished = time.monotonic()
        traces = []
        failures = 0
        for request in active:
            future = request.future
            status, error_type = "success", None
            if future.cancelled():
                status, error_type = "cancelled", "CancelledError"
            elif future.exception() is not None:
                status, error_type = "error", type(future.exception()).__name__
            if status != "success":
                failures += 1
            traces.append(ServingTrace(
                request.context.request_id, request.context.model_name,
                request.context.model_version, request.context.submitted_at,
                started, finished,
                max(0.0, (started-request.context.submitted_at)*1000),
                max(0.0, (finished-started)*1000), status, error_type, len(active)))
        self.metrics.finish(traces)
        with self._reliability_lock:
            if failures:
                self._consecutive_failures += failures
                self._breaker_open = self._consecutive_failures >= self.max_consecutive_failures
            elif traces:
                self._consecutive_failures = 0

    def _worker(self) -> None:
        """Run one worker and replace it if it exits before server shutdown."""
        current = threading.current_thread()
        try:
            super()._worker()
        finally:
            if not self._closed.is_set():
                with self._lifecycle_lock:
                    if not self._closed.is_set():
                        try:
                            index = self._threads.index(current)
                        except ValueError:
                            index = None
                        if index is not None:
                            replacement = threading.Thread(
                                target=self._worker,
                                name=f"rid-v3-inference-recovery-{self._worker_generation}",
                                daemon=True,
                            )
                            self._worker_generation += 1
                            self._threads[index] = replacement
                            replacement.start()

    def reset_failure_budget(self):
        with self._reliability_lock:
            self._consecutive_failures = 0
            self._breaker_open = False

    def recover_workers(self) -> int:
        if self._closed.is_set():
            return 0
        recovered = 0
        with self._lifecycle_lock:
            if self._closed.is_set():
                return 0
            for index, thread in enumerate(tuple(self._threads)):
                if not thread.is_alive():
                    replacement = threading.Thread(
                        target=self._worker,
                        name=f"rid-v3-inference-recovery-{self._worker_generation}",
                        daemon=True)
                    self._worker_generation += 1
                    self._threads[index] = replacement
                    replacement.start()
                    recovered += 1
        return recovered

    def health(self) -> dict[str, Any]:
        alive = sum(thread.is_alive() for thread in self._threads)
        return {"status": "healthy" if alive else "unhealthy",
                "workers_alive": alive, "workers_configured": len(self._threads),
                "queue_depth": self._queue.qsize(), "closed": self._closed.is_set(),
                "failure_budget_open": self._breaker_open}

    def readiness(self) -> dict[str, Any]:
        state = self.health()
        return {"ready": not state["closed"] and state["workers_alive"] > 0
                and not state["failure_budget_open"], **state}

    def metrics_snapshot(self):
        return self.metrics.snapshot(self._queue.qsize())

    def drain(self, timeout: float | None = None) -> bool:
        if timeout is not None and (not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or timeout < 0):
            raise ValueError("timeout must be non-negative and finite")
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        self.close(wait=False)
        while not self._queue.empty() or self.metrics_snapshot()["inflight"]:
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.002)
        for thread in self._threads:
            remaining = None if deadline is None else max(0.0, deadline-time.monotonic())
            thread.join(remaining)
        return all(not thread.is_alive() for thread in self._threads)
