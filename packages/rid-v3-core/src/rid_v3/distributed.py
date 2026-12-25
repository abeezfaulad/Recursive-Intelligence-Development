"""Transport-agnostic worker placement and lease primitives for RID v3.

This module provides the deterministic control-plane foundation for distributed
execution. It does not implement a network transport or claim remote execution.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Iterable


class DistributedExecutionError(RuntimeError):
    """Base error for worker registration, placement, and lease failures."""


class NoEligibleWorkerError(DistributedExecutionError):
    """No live worker satisfies the requested labels and resource constraints."""


@dataclass(frozen=True)
class WorkerDescriptor:
    """Stable worker capabilities advertised to the scheduler."""

    worker_id: str
    labels: frozenset[str] = frozenset()
    capacity: int = 1
    memory_bytes: int | None = None
    devices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.worker_id, str) or not self.worker_id.strip() or len(self.worker_id) > 128:
            raise ValueError("worker_id must be a non-empty string of at most 128 characters")
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if self.memory_bytes is not None and (type(self.memory_bytes) is not int or self.memory_bytes <= 0):
            raise ValueError("memory_bytes must be a positive integer or None")
        if not isinstance(self.labels, frozenset) or any(
            not isinstance(label, str) or not label.strip() for label in self.labels
        ):
            raise TypeError("labels must be a frozenset of non-empty strings")
        if not isinstance(self.devices, tuple) or any(
            not isinstance(device, str) or not device.strip() for device in self.devices
        ):
            raise TypeError("devices must be a tuple of non-empty strings")


@dataclass(frozen=True)
class WorkerLease:
    """A bounded task reservation pinned to a worker generation."""

    task_id: str
    worker_id: str
    worker_generation: int
    issued_at: float
    expires_at: float
    reserved_memory_bytes: int = 0


@dataclass
class _WorkerState:
    descriptor: WorkerDescriptor
    generation: int
    last_heartbeat: float
    healthy: bool = True
    in_flight: int = 0
    reserved_memory_bytes: int = 0


class DistributedScheduler:
    """Thread-safe deterministic worker placement with bounded task leases.

    Workers are selected by least normalized load, then worker ID. Heartbeats
    gate eligibility, capacity and advertised memory are reserved atomically,
    and expired leases release reservations exactly once.
    """

    def __init__(self, *, heartbeat_timeout_s: float = 15.0, lease_timeout_s: float = 60.0):
        for name, value in (("heartbeat_timeout_s", heartbeat_timeout_s),
                            ("lease_timeout_s", lease_timeout_s)):
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self.lease_timeout_s = float(lease_timeout_s)
        self._lock = threading.RLock()
        self._workers: dict[str, _WorkerState] = {}
        self._leases: dict[str, WorkerLease] = {}
        self._generation = 0

    @staticmethod
    def _timestamp(value: float | None) -> float:
        result = time.monotonic() if value is None else value
        if not isinstance(result, (int, float)) or isinstance(result, bool) or not math.isfinite(result):
            raise ValueError("timestamp must be finite")
        return float(result)

    @staticmethod
    def _task_id(task_id: str) -> str:
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 256:
            raise ValueError("task_id must be a non-empty string of at most 256 characters")
        return task_id

    def register_worker(self, descriptor: WorkerDescriptor, *, now: float | None = None) -> int:
        if not isinstance(descriptor, WorkerDescriptor):
            raise TypeError("descriptor must be a WorkerDescriptor")
        timestamp = self._timestamp(now)
        with self._lock:
            existing = self._workers.get(descriptor.worker_id)
            if existing is not None and existing.in_flight:
                raise DistributedExecutionError("cannot replace a worker with active task leases")
            self._generation += 1
            self._workers[descriptor.worker_id] = _WorkerState(
                descriptor=descriptor, generation=self._generation, last_heartbeat=timestamp
            )
            return self._generation

    def unregister_worker(self, worker_id: str) -> None:
        with self._lock:
            state = self._workers.get(worker_id)
            if state is None:
                raise DistributedExecutionError(f"unknown worker: {worker_id}")
            if state.in_flight:
                raise DistributedExecutionError("cannot unregister a worker with active task leases")
            del self._workers[worker_id]

    def heartbeat(self, worker_id: str, *, now: float | None = None) -> None:
        timestamp = self._timestamp(now)
        with self._lock:
            state = self._workers.get(worker_id)
            if state is None:
                raise DistributedExecutionError(f"unknown worker: {worker_id}")
            if timestamp < state.last_heartbeat:
                raise ValueError("heartbeat timestamp cannot move backwards")
            state.last_heartbeat = timestamp
            state.healthy = True

    def mark_unhealthy(self, worker_id: str) -> None:
        with self._lock:
            state = self._workers.get(worker_id)
            if state is None:
                raise DistributedExecutionError(f"unknown worker: {worker_id}")
            state.healthy = False

    def schedule(self, task_id: str, *, required_labels: Iterable[str] = (),
                 memory_bytes: int = 0, now: float | None = None) -> WorkerLease:
        task_id = self._task_id(task_id)
        timestamp = self._timestamp(now)
        labels = frozenset(required_labels)
        if any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError("required_labels must contain non-empty strings")
        if type(memory_bytes) is not int or memory_bytes < 0:
            raise ValueError("memory_bytes must be a non-negative integer")
        with self._lock:
            if task_id in self._leases:
                raise DistributedExecutionError(f"task already has an active lease: {task_id}")
            eligible: list[_WorkerState] = []
            for state in self._workers.values():
                if timestamp - state.last_heartbeat > self.heartbeat_timeout_s:
                    state.healthy = False
                descriptor = state.descriptor
                if not state.healthy or state.in_flight >= descriptor.capacity:
                    continue
                if not labels.issubset(descriptor.labels):
                    continue
                if memory_bytes:
                    if descriptor.memory_bytes is None:
                        continue
                    if state.reserved_memory_bytes + memory_bytes > descriptor.memory_bytes:
                        continue
                eligible.append(state)
            if not eligible:
                raise NoEligibleWorkerError("no healthy worker satisfies task labels, capacity, and memory")
            selected = min(
                eligible,
                key=lambda state: (state.in_flight / state.descriptor.capacity,
                                   state.descriptor.worker_id),
            )
            lease = WorkerLease(
                task_id=task_id,
                worker_id=selected.descriptor.worker_id,
                worker_generation=selected.generation,
                issued_at=timestamp,
                expires_at=timestamp + self.lease_timeout_s,
                reserved_memory_bytes=memory_bytes,
            )
            selected.in_flight += 1
            selected.reserved_memory_bytes += memory_bytes
            self._leases[task_id] = lease
            return lease

    def complete(self, lease: WorkerLease) -> None:
        if not isinstance(lease, WorkerLease):
            raise TypeError("lease must be a WorkerLease")
        with self._lock:
            active = self._leases.get(lease.task_id)
            if active != lease:
                raise DistributedExecutionError("lease is unknown, stale, or already completed")
            state = self._workers.get(lease.worker_id)
            if state is None or state.generation != lease.worker_generation:
                raise DistributedExecutionError("lease worker generation is no longer registered")
            state.in_flight -= 1
            state.reserved_memory_bytes -= lease.reserved_memory_bytes
            del self._leases[lease.task_id]

    def expire_leases(self, *, now: float | None = None) -> tuple[WorkerLease, ...]:
        timestamp = self._timestamp(now)
        with self._lock:
            expired = tuple(sorted(
                (lease for lease in self._leases.values() if lease.expires_at <= timestamp),
                key=lambda lease: lease.task_id,
            ))
            for lease in expired:
                state = self._workers.get(lease.worker_id)
                if state is not None and state.generation == lease.worker_generation:
                    state.in_flight -= 1
                    state.reserved_memory_bytes -= lease.reserved_memory_bytes
                del self._leases[lease.task_id]
            return expired

    def snapshot(self, *, now: float | None = None) -> dict:
        timestamp = self._timestamp(now)
        with self._lock:
            workers = []
            for worker_id in sorted(self._workers):
                state = self._workers[worker_id]
                if timestamp - state.last_heartbeat > self.heartbeat_timeout_s:
                    state.healthy = False
                workers.append({
                    "worker_id": worker_id,
                    "generation": state.generation,
                    "healthy": state.healthy,
                    "capacity": state.descriptor.capacity,
                    "in_flight": state.in_flight,
                    "memory_bytes": state.descriptor.memory_bytes,
                    "reserved_memory_bytes": state.reserved_memory_bytes,
                    "labels": tuple(sorted(state.descriptor.labels)),
                    "devices": state.descriptor.devices,
                    "last_heartbeat": state.last_heartbeat,
                })
            return {
                "workers": tuple(workers),
                "active_leases": len(self._leases),
                "lease_task_ids": tuple(sorted(self._leases)),
            }


class SynchronousGradientReducer:
    """Sample-weighted gradient reduction for native RID model replicas.

    Replica execution and transport remain caller-owned. This reducer validates
    identical starting parameters, accepts gradients from distinct TensorEngines,
    and publishes a weighted mean only after every candidate has been validated.
    """

    @staticmethod
    def _replicas(replicas, *, allow_parameter_divergence=False):
        from .nn import Module
        models = tuple(replicas)
        if len(models) < 2 or any(not isinstance(model, Module) for model in models):
            raise ValueError("synchronous reduction requires at least two Module replicas")
        parameters = tuple(model.parameters() for model in models)
        if not parameters[0]:
            raise ValueError("replicas must contain trainable parameters")
        layout = tuple((item.tensor.shape, item.tensor.dtype) for item in parameters[0])
        values = tuple(tuple(item.tensor.to_flat_list()) for item in parameters[0])
        for index, items in enumerate(parameters[1:], start=1):
            if tuple((item.tensor.shape, item.tensor.dtype) for item in items) != layout:
                raise ValueError(f"replica {index} parameter layout mismatch")
            replica_values = tuple(tuple(item.tensor.to_flat_list()) for item in items)
            if not allow_parameter_divergence and replica_values != values:
                raise ValueError(f"replica {index} parameters diverged before reduction")
        return models, parameters

    def reduce(self, replicas, sample_counts) -> tuple:
        """Install sample-weighted mean gradients on replica zero."""
        from .tensor import Tensor
        _, parameters = self._replicas(replicas)
        counts = tuple(sample_counts)
        if (len(counts) != len(parameters)
                or any(type(count) is not int or count <= 0 for count in counts)):
            raise ValueError("sample_counts must contain one positive integer per replica")
        total = sum(counts)
        local = []
        for replica_index, items in enumerate(parameters):
            gradients = []
            for parameter_index, parameter in enumerate(items):
                gradient = parameter.grad
                if (not isinstance(gradient, Tensor)
                        or gradient.shape != parameter.tensor.shape
                        or gradient.engine is not parameter.tensor.engine
                        or gradient.dtype != parameter.tensor.dtype):
                    raise ValueError(
                        f"replica {replica_index} parameter {parameter_index} has no valid gradient"
                    )
                values = tuple(float(value) for value in gradient.to_flat_list())
                if any(not math.isfinite(value) for value in values):
                    raise FloatingPointError("replica gradients must be finite")
                gradients.append(gradient)
            local.append(tuple(gradients))

        candidates = []
        for parameter_index, parameter in enumerate(parameters[0]):
            values = []
            for element_index in range(parameter.tensor.numel):
                value = math.fsum(
                    float(local[replica_index][parameter_index]._read_flat(element_index))
                    * counts[replica_index]
                    for replica_index in range(len(parameters))
                ) / total
                if not math.isfinite(value):
                    raise FloatingPointError("gradient reduction produced a non-finite value")
                values.append(value)
            candidates.append(Tensor.from_flat(
                values, parameter.tensor.shape, engine=parameter.tensor.engine,
                dtype=parameter.tensor.dtype,
            ))

        for parameter, gradient in zip(parameters[0], candidates, strict=True):
            parameter.zero_grad()
            parameter._grad = gradient
        return tuple(candidates)

    def synchronize_parameters(self, replicas, *, source=0) -> None:
        """Broadcast one replica's parameters to peers, clearing stale gradients."""
        from .tensor import Tensor
        models, parameters = self._replicas(replicas, allow_parameter_divergence=True)
        if type(source) is not int or not 0 <= source < len(models):
            raise ValueError("source must identify an existing replica")
        candidates = []
        for index, items in enumerate(parameters):
            if index == source:
                continue
            for source_parameter, destination in zip(parameters[source], items, strict=True):
                candidates.append((destination, Tensor.from_flat(
                    source_parameter.tensor.to_flat_list(), destination.tensor.shape,
                    requires_grad=True, engine=destination.tensor.engine,
                    dtype=destination.tensor.dtype,
                )))
        for destination, candidate in candidates:
            destination._tensor = candidate
            destination._grad = None


class SynchronousDataParallelTrainer:
    """Train in-process replicas with sample-weighted gradient synchronization.

    Each replica computes its local mean loss and backward pass on its own
    TensorEngine. The leader optimizer applies one update from the weighted
    global gradient, then the updated parameters are broadcast to every replica.
    This class does not create processes or provide network transport.
    """

    def __init__(self, replicas, optimizer, loss_fn, *, reducer=None):
        from .optim import Optimizer
        if not isinstance(optimizer, Optimizer):
            raise TypeError("optimizer must be an RID Optimizer")
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable")
        models, parameters = SynchronousGradientReducer._replicas(replicas)
        if {id(item) for item in parameters[0]} != {id(item) for item in optimizer.parameters}:
            raise ValueError("optimizer must own exactly the primary replica parameters")
        if reducer is not None and not isinstance(reducer, SynchronousGradientReducer):
            raise TypeError("reducer must be a SynchronousGradientReducer")
        self.replicas = models
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.reducer = reducer or SynchronousGradientReducer()
        self.steps = 0

    def train_batch(self, batches) -> float:
        """Run one synchronized update from one local batch per replica."""
        from .tensor import Tensor
        values = tuple(batches)
        if len(values) != len(self.replicas):
            raise ValueError("one (inputs, targets) batch is required per replica")
        _, parameters = self.reducer._replicas(self.replicas)
        sample_counts = []
        losses = []
        try:
            for model, local_batch, local_parameters in zip(
                self.replicas, values, parameters, strict=True
            ):
                if not isinstance(local_batch, (tuple, list)) or len(local_batch) != 2:
                    raise ValueError("each replica batch must contain inputs and targets")
                inputs, targets = local_batch
                if (not isinstance(inputs, Tensor) or not isinstance(targets, Tensor)
                        or inputs.rank < 1 or inputs.shape[0] <= 0
                        or inputs.engine is not local_parameters[0].tensor.engine
                        or targets.engine is not inputs.engine):
                    raise ValueError("replica inputs and targets must be non-empty and use its TensorEngine")
                model.zero_grad()
                model.train(True)
                prediction = model(inputs)
                loss = self.loss_fn(prediction, targets)
                if not isinstance(loss, Tensor) or loss.rank != 0 or loss.engine is not inputs.engine:
                    raise ValueError("loss_fn must return a scalar Tensor on the replica engine")
                loss_value = float(loss.item())
                if not math.isfinite(loss_value):
                    raise FloatingPointError("replica loss must be finite")
                loss.backward()
                losses.append(loss_value)
                sample_counts.append(inputs.shape[0])

            self.reducer.reduce(self.replicas, sample_counts)
            self.optimizer.step()
            self.reducer.synchronize_parameters(self.replicas, source=0)
            self.steps += 1
            return math.fsum(loss * count for loss, count in zip(
                losses, sample_counts, strict=True
            )) / sum(sample_counts)
        finally:
            for model in self.replicas:
                model.zero_grad()

    def with_process_workers(
        self, worker_pool, replica_step, *, checkpoint_path=None,
        max_attempts=3, task_timeout=None, retry_safe=False,
        scheduler=None, sampler=None, governance_contract=None, job_contract=None, replica_step_id=None,
    ):
        """Create a process-backed coordinator for this trainer.

        The returned coordinator dispatches picklable replica-step functions
        through ProcessWorkerPool while keeping optimizer updates in this
        trainer's parent process.
        """
        from .process_training import ProcessBackedSynchronousTrainer
        return ProcessBackedSynchronousTrainer(
            self, worker_pool, replica_step, checkpoint_path=checkpoint_path,
            max_attempts=max_attempts, task_timeout=task_timeout,
            retry_safe=retry_safe, scheduler=scheduler, sampler=sampler,
            governance_contract=governance_contract, job_contract=job_contract,\n            replica_step_id=replica_step_id,
        )


__all__ = ("SynchronousGradientReducer", "SynchronousDataParallelTrainer")
