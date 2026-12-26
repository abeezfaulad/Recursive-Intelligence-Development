"""Local multi-process worker execution built on the RID v3 scheduler.

This is a process-isolated local execution backend. It is not a network
transport or a security sandbox; submitted callables and arguments must be
picklable by the multiprocessing runtime.
"""
from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context
import math
from concurrent.futures.process import BrokenProcessPool
from threading import RLock, Thread
from time import monotonic, sleep
from typing import Any, Callable

from .distributed import (
    DistributedExecutionError, DistributedScheduler, NoEligibleWorkerError,
    WorkerDescriptor, WorkerLease,
)


def _invoke(function: Callable, args: tuple, kwargs: dict):
    return function(*args, **kwargs)


class ProcessTask:
    """Small future facade exposing the selected worker and lease identity."""

    def __init__(self, task_id: str, lease: WorkerLease, future: Future) -> None:
        self.task_id, self.lease, self._future = task_id, lease, future
        self.worker_id = lease.worker_id

    def result(self, timeout: float | None = None):
        return self._future.result(timeout=timeout)

    def exception(self, timeout: float | None = None):
        return self._future.exception(timeout=timeout)

    def cancel(self) -> bool:
        return self._future.cancel()

    def done(self) -> bool:
        return self._future.done()

    def cancelled(self) -> bool:
        return self._future.cancelled()


class ProcessWorkerPool:
    """Bounded local process workers with deterministic placement and recovery."""

    def __init__(self, workers: tuple[WorkerDescriptor, ...] | list[WorkerDescriptor], *,
                 heartbeat_timeout_s: float = 30.0, lease_timeout_s: float = 300.0) -> None:
        if not isinstance(workers, (tuple, list)) or not workers:
            raise ValueError("at least one worker descriptor is required")
        if any(not isinstance(item, WorkerDescriptor) for item in workers):
            raise TypeError("workers must contain WorkerDescriptor instances")
        if any(item.capacity != 1 for item in workers):
            raise ValueError("each process worker descriptor must have capacity=1; add worker descriptors to scale out")
        if len({item.worker_id for item in workers}) != len(workers):
            raise ValueError("worker IDs must be unique")
        self._lock = RLock()
        self._heartbeat_timeout_s = float(heartbeat_timeout_s)
        self._descriptors = {item.worker_id: item for item in workers}
        self._scheduler = DistributedScheduler(
            heartbeat_timeout_s=heartbeat_timeout_s, lease_timeout_s=lease_timeout_s
        )
        self._executors: dict[str, ProcessPoolExecutor] = {}
        self._active: dict[str, tuple[WorkerLease, Future, ProcessPoolExecutor]] = {}
        self._recoveries = {item.worker_id: 0 for item in workers}
        self._closed = False
        # A dedicated spawn context avoids forking a potentially multithreaded
        # coordinator and keeps worker startup consistent across Python 3.10–3.14.
        self._mp_context = get_context("spawn")
        try:
            for descriptor in workers:
                if descriptor.capacity <= 0:
                    raise ValueError("worker capacity must be positive")
                self._scheduler.register_worker(descriptor, now=monotonic())
                # Use the same explicit spawn context for every worker.
                # This avoids inheriting unsafe coordinator state through fork.
                self._executors[descriptor.worker_id] = ProcessPoolExecutor(
                    max_workers=descriptor.capacity, mp_context=self._mp_context,
                )
        except BaseException:
            for executor in self._executors.values():
                executor.shutdown(wait=False, cancel_futures=True)
            raise

    @property
    def active_tasks(self) -> int:
        with self._lock:
            return len(self._active)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "closed": self._closed,
                "active_tasks": len(self._active),
                "recoveries": dict(self._recoveries),
                "scheduler": self._scheduler.snapshot(now=monotonic()),
            }

    def submit(self, task_id: str, function: Callable, *args: Any,
               required_labels=(), memory_bytes: int = 0, **kwargs: Any) -> ProcessTask:
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 256:
            raise ValueError("task_id must be a non-empty string of at most 256 characters")
        if not callable(function):
            raise TypeError("function must be callable")
        with self._lock:
            if self._closed:
                raise RuntimeError("process worker pool is closed")
            # Future.result() can return before concurrent.futures has invoked
            # its callbacks. Reap finished work before asking the scheduler for
            # a lease, otherwise an immediate submit can see a false busy slot.
            for active_task_id, (active_lease, active_future, active_executor) in tuple(self._active.items()):
                if active_future.done():
                    self._finish(
                        active_task_id, active_lease, active_executor, active_future
                    )
            if task_id in self._active:
                raise ValueError(f"task_id {task_id!r} is already active")
            now = monotonic()
            # The local supervisor is the source of liveness for these process
            # executors; refresh idle workers before scheduler heartbeat expiry.
            for worker_id in self._executors:
                self._scheduler.heartbeat(worker_id, now=now)
            lease = self._scheduler.schedule(
                task_id, required_labels=required_labels,
                memory_bytes=memory_bytes, now=now,
            )
            executor = self._executors[lease.worker_id]
            try:
                future = executor.submit(_invoke, function, tuple(args), dict(kwargs))
            except BrokenProcessPool:
                self._scheduler.complete(lease)
                # A completion callback may already have replaced this executor.
                # Compare identity so one broken generation is recovered once.
                if self._executors[lease.worker_id] is executor:
                    self._replace_worker(lease.worker_id)
                lease = self._scheduler.schedule(
                    task_id, required_labels=required_labels,
                    memory_bytes=memory_bytes, now=monotonic(),
                )
                executor = self._executors[lease.worker_id]
                try:
                    future = executor.submit(_invoke, function, tuple(args), dict(kwargs))
                except BaseException:
                    self._scheduler.complete(lease)
                    raise
            except BaseException:
                self._scheduler.complete(lease)
                raise
            self._active[task_id] = (lease, future, executor)
            future.add_done_callback(
                lambda completed: self._finish(task_id, lease, executor, completed)
            )
            return ProcessTask(task_id, lease, future)

    def submit_many(self, tasks) -> tuple[ProcessTask, ...]:
        """Dispatch one task per available process worker.

        Each entry is a four-tuple of task ID, callable, positional args, and
        keyword args. Admission is serialized so concurrent submitters cannot
        consume capacity between preflight and dispatch.
        """
        specifications = tuple(tasks)
        if not specifications:
            raise ValueError("submit_many requires at least one task")
        normalized = []
        task_ids = set()
        for index, specification in enumerate(specifications):
            if not isinstance(specification, (tuple, list)) or len(specification) != 4:
                raise ValueError(f"task {index} must contain ID, function, args, kwargs")
            task_id, function, args, kwargs = specification
            if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 256:
                raise ValueError(f"task {index} has an invalid task_id")
            if task_id in task_ids:
                raise ValueError("task IDs in a batch must be unique")
            task_ids.add(task_id)
            if not callable(function):
                raise TypeError(f"task {task_id} function must be callable")
            if not isinstance(args, (tuple, list)) or not isinstance(kwargs, dict):
                raise TypeError(f"task {task_id} args/kwargs must be a sequence and dict")
            normalized.append((task_id, function, tuple(args), dict(kwargs)))

        with self._lock:
            if self._closed:
                raise RuntimeError("process worker pool is closed")

            # Future.result() may raise before concurrent.futures has run its
            # done callbacks. Reap completed generations synchronously before
            # checking capacity so an immediate replay cannot observe workers
            # as busy after their tasks have already finished.
            for active_task_id, (active_lease, active_future, active_executor) in tuple(self._active.items()):
                if active_future.done():
                    self._finish(
                        active_task_id, active_lease, active_executor, active_future
                    )

            active_conflicts = task_ids.intersection(self._active)
            if active_conflicts:
                duplicate = sorted(active_conflicts)[0]
                raise ValueError(f"task_id {duplicate!r} is already active")
            if len(normalized) > len(self._executors) - len(self._active):
                raise NoEligibleWorkerError(
                    "batch exceeds currently available process-worker capacity"
                )
            submitted = []
            try:
                for task_id, function, args, kwargs in normalized:
                    submitted.append(self.submit(task_id, function, *args, **kwargs))
            except BaseException:
                for task in submitted:
                    task.cancel()
                raise
            return tuple(submitted)

    def run_recoverable(
        self, task_id: str, function: Callable, *args: Any,
        max_attempts: int = 3, timeout: float | None = None,
        retry_safe: bool = False, **kwargs: Any,
    ):
        """Run an idempotent task with bounded retry after process loss.

        The callable must be safe to execute more than once. Application side
        effects must be deduplicated by the caller; this method only guarantees
        that a broken process task is resubmitted after its worker generation
        has been replaced. Ordinary task exceptions and timeouts are not retried.
        """
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 200:
            raise ValueError("task_id must be a non-empty string of at most 200 characters")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be an integer from 1 to 10")
        if type(retry_safe) is not bool or not retry_safe:
            raise ValueError("retry_safe=True is required for process-loss retries")
        if timeout is not None and (
            not isinstance(timeout, (int, float)) or isinstance(timeout, bool)
            or not math.isfinite(timeout) or timeout <= 0
        ):
            raise ValueError("timeout must be positive or None")

        for attempt in range(max_attempts):
            attempt_id = f"{task_id}:attempt-{attempt + 1}"
            with self._lock:
                baseline_recoveries = dict(self._recoveries)
            task = self.submit(attempt_id, function, *args, **kwargs)
            try:
                return task.result(timeout=timeout)
            except BrokenProcessPool:
                worker_id = task.worker_id
                deadline = monotonic() + max(10.0, self._heartbeat_timeout_s * 2.0)
                while monotonic() < deadline:
                    with self._lock:
                        recovered = self._recoveries[worker_id] > baseline_recoveries[worker_id]
                        still_active = attempt_id in self._active
                        closed = self._closed
                    if recovered and not still_active:
                        break
                    if closed:
                        raise RuntimeError("process worker pool closed during task recovery")
                    sleep(0.005)
                else:
                    raise TimeoutError(
                        f"worker {worker_id} did not recover after task process loss"
                    )
                if attempt + 1 == max_attempts:
                    raise
        raise RuntimeError("unreachable recoverable task state")

    def _replace_worker(self, worker_id: str) -> None:
        descriptor = self._descriptors[worker_id]
        old_executor = self._executors[worker_id]
        # ProcessPoolExecutor invokes Future callbacks from its manager thread
        # while handling a broken pool. Calling shutdown() in that callback
        # attempts to reacquire the executor's own shutdown lock, which the
        # manager thread already holds. Defer teardown to a separate daemon
        # thread so the callback can return and release that internal lock.
        Thread(
            target=old_executor.shutdown,
            kwargs={"wait": False, "cancel_futures": True},
            name=f"rid-v3-reap-{worker_id}",
            daemon=True,
        ).start()
        self._executors[worker_id] = ProcessPoolExecutor(
            max_workers=descriptor.capacity, mp_context=self._mp_context,
        )
        self._scheduler.register_worker(descriptor, now=monotonic())
        self._recoveries[worker_id] += 1

    def _finish(self, task_id: str, lease: WorkerLease,
                executor: ProcessPoolExecutor, future: Future) -> None:
        try:
            failure = future.exception()
        except BaseException as exc:
            failure = exc
        broken = isinstance(failure, BrokenProcessPool)
        with self._lock:
            active = self._active.get(task_id)
            if active is None or active[0] != lease or active[2] is not executor:
                return
            del self._active[task_id]
            try:
                self._scheduler.complete(lease)
            except DistributedExecutionError:
                # A lease may already have expired and been reclaimed by the scheduler.
                pass
            if self._closed:
                return
            worker_id = lease.worker_id
            if broken:
                # Do not replace a newer executor if submit() already recovered
                # this failed generation while the callback was being scheduled.
                if self._executors[worker_id] is executor:
                    self._replace_worker(worker_id)
            elif self._executors[worker_id] is executor:
                self._scheduler.heartbeat(worker_id, now=monotonic())

    def close(self, *, wait: bool = True, cancel_pending: bool = False) -> None:
        if type(wait) is not bool or type(cancel_pending) is not bool:
            raise TypeError("wait and cancel_pending must be booleans")
        with self._lock:
            if self._closed:
                return
            self._closed = True
            executors = tuple(self._executors.values())
        for executor in executors:
            executor.shutdown(wait=wait, cancel_futures=cancel_pending)

    def __enter__(self) -> "ProcessWorkerPool":
        if self._closed:
            raise RuntimeError("process worker pool is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        # Do not block exception propagation on a worker that may itself be
        # stuck or broken. Pending work is cancelled; the executor supervisor
        # completes shutdown asynchronously.
        self.close(wait=exc_type is None, cancel_pending=exc_type is not None)


__all__ = ("ProcessTask", "ProcessWorkerPool")
