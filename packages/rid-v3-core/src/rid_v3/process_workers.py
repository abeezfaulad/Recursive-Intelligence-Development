"""Local multi-process worker execution built on the RID v3 scheduler.

This is a process-isolated local execution backend. It is not a network
transport or a security sandbox; submitted callables and arguments must be
picklable by the multiprocessing runtime.
"""
from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from threading import RLock
from time import monotonic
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
        self._descriptors = {item.worker_id: item for item in workers}
        self._scheduler = DistributedScheduler(
            heartbeat_timeout_s=heartbeat_timeout_s, lease_timeout_s=lease_timeout_s
        )
        self._executors: dict[str, ProcessPoolExecutor] = {}
        self._active: dict[str, tuple[WorkerLease, Future, ProcessPoolExecutor]] = {}
        self._recoveries = {item.worker_id: 0 for item in workers}
        self._closed = False
        try:
            for descriptor in workers:
                if descriptor.capacity <= 0:
                    raise ValueError("worker capacity must be positive")
                self._scheduler.register_worker(descriptor, now=monotonic())
                self._executors[descriptor.worker_id] = ProcessPoolExecutor(
                    max_workers=descriptor.capacity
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
        if not callable(function):
            raise TypeError("function must be callable")
        with self._lock:
            if self._closed:
                raise RuntimeError("process worker pool is closed")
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

    def _replace_worker(self, worker_id: str) -> None:
        descriptor = self._descriptors[worker_id]
        old_executor = self._executors[worker_id]
        old_executor.shutdown(wait=False, cancel_futures=True)
        self._executors[worker_id] = ProcessPoolExecutor(max_workers=descriptor.capacity)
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
        self.close(wait=True, cancel_pending=exc_type is not None)


__all__ = ("ProcessTask", "ProcessWorkerPool")
