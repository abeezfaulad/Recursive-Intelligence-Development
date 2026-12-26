"""Process-backed synchronous training and durable step commits for RID v3.

Workers receive plain parameter values and caller-owned batch payloads, then
return finite gradient arrays. Live Modules, TensorEngines, optimizers, and
autograd graphs never cross process boundaries. The coordinator alone applies
optimizer updates and commits steps.
"""
from __future__ import annotations

from concurrent.futures.process import BrokenProcessPool
import hashlib
import json
import math
from collections.abc import Mapping
from typing import Callable

from .distributed import SynchronousDataParallelTrainer
from .distributed_checkpoint import load_distributed_checkpoint, save_distributed_checkpoint
from .process_workers import ProcessWorkerPool
from .tensor import Tensor


def _finite_number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must contain only finite numbers")
    return float(value)


class ProcessBackedSynchronousTrainer:
    """Execute replica gradient work in OS processes and commit in the parent.

    replica_step must be a module-level/picklable callable accepting
    (replica_index, parameter_values, batch_payload) and returning a mapping
    with loss, sample_count, and gradients. Gradients are per-example means;
    the coordinator combines them using sample counts.

    The wrapped trainer owns the authoritative model, optimizer, and replicas.
    Checkpoints are written only after a complete optimizer update and parameter
    broadcast. Failed or partial replica batches never mutate parent training
    state and can therefore be replayed from the preceding committed step.
    """

    def __init__(
        self, trainer: SynchronousDataParallelTrainer, worker_pool: ProcessWorkerPool,
        replica_step: Callable, *, checkpoint_path=None, max_attempts: int = 3,
        task_timeout: float | None = None, retry_safe: bool = False,
        scheduler=None, sampler=None, governance_contract=None, job_contract=None, replica_step_id=None,
    ):
        if not isinstance(trainer, SynchronousDataParallelTrainer):
            raise TypeError("trainer must be a SynchronousDataParallelTrainer")
        if not isinstance(worker_pool, ProcessWorkerPool):
            raise TypeError("worker_pool must be a ProcessWorkerPool")
        if not callable(replica_step):
            raise TypeError("replica_step must be callable")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be between 1 and 10")
        if task_timeout is not None and (
            type(task_timeout) not in (int, float)
            or not math.isfinite(task_timeout) or task_timeout <= 0
        ):
            raise ValueError("task_timeout must be positive and finite")
        if type(retry_safe) is not bool:
            raise TypeError("retry_safe must be a boolean")
        self.trainer, self.worker_pool, self.replica_step = trainer, worker_pool, replica_step
        self.checkpoint_path = checkpoint_path
        from .training_system import LRScheduler
        if scheduler is not None and not isinstance(scheduler, LRScheduler):
            raise TypeError("scheduler must be an RID LRScheduler or None")
        if sampler is not None and not (
            callable(getattr(sampler, "state_dict", None))
            and callable(getattr(sampler, "load_state_dict", None))
        ):
            raise TypeError("sampler must expose state_dict/load_state_dict for durable recovery")
        self.scheduler, self.sampler = scheduler, sampler
        self.governance_contract = None
        self.governance_contract_sha256 = None
        if governance_contract is not None:
            required = {"architecture", "model_schema", "optimizer", "training"}
            if not isinstance(governance_contract, Mapping) or set(governance_contract) != required:
                raise ValueError("governance_contract must define architecture, model_schema, optimizer, and training")
            try:
                normalized_contract = json.loads(json.dumps(
                    dict(governance_contract), sort_keys=True, separators=(",", ":"), allow_nan=False,
                ))
            except (TypeError, ValueError) as exc:
                raise ValueError("governance_contract must be finite JSON data") from exc
            self.governance_contract = normalized_contract
            self.governance_contract_sha256 = hashlib.sha256(json.dumps(
                normalized_contract, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")).hexdigest()
        self.job_contract = None
        self.job_contract_sha256 = None
        if job_contract is not None:
            if not isinstance(job_contract, Mapping) or not job_contract:
                raise ValueError("job_contract must be a non-empty mapping or None")
            try:
                self.job_contract = json.loads(json.dumps(
                    dict(job_contract), sort_keys=True, separators=(",", ":"), allow_nan=False,
                ))
            except (TypeError, ValueError) as exc:
                raise ValueError("job_contract must be finite JSON data") from exc
            self.job_contract_sha256 = hashlib.sha256(json.dumps(
                self.job_contract, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")).hexdigest()
        if replica_step_id is not None and (not isinstance(replica_step_id, str) or not replica_step_id.strip() or len(replica_step_id) > 256):
            raise ValueError("replica_step_id must be a non-empty stable identifier of at most 256 characters")
        self.replica_step_id = replica_step_id
        self.replica_step_sha256 = hashlib.sha256(replica_step_id.encode("utf-8")).hexdigest() if replica_step_id is not None else None
        self.max_attempts, self.task_timeout, self.retry_safe = max_attempts, task_timeout, retry_safe
        self.completed_tasks = 0
        self.next_sequence = 0
        self.epoch = 0
        self._pending = None
        self._needs_restore = False

    def _ensure_usable(self):
        if self._needs_restore:
            raise RuntimeError("training state is uncommitted; restore the last checkpoint before continuing")

    def _parameter_payload(self):
        return tuple(
            (tuple(parameter.tensor.shape),
             tuple(float(value) for value in parameter.tensor.to_flat_list()),
             str(parameter.tensor.dtype))
            for parameter in self.trainer.optimizer.parameters
        )

    def _validate_result(self, result, parameter_payload, replica_index):
        if not isinstance(result, dict):
            raise TypeError(f"replica {replica_index} result must be a dictionary")
        loss = _finite_number(result.get("loss"), "replica loss")
        count = result.get("sample_count")
        if type(count) is not int or count <= 0:
            raise ValueError("replica sample_count must be a positive integer")
        gradients = result.get("gradients")
        if not isinstance(gradients, (tuple, list)) or len(gradients) != len(parameter_payload):
            raise ValueError(f"replica {replica_index} gradient parameter count mismatch")
        normalized = []
        for index, (gradient, (shape, _, _)) in enumerate(zip(gradients, parameter_payload, strict=True)):
            if not isinstance(gradient, (tuple, list)):
                raise TypeError(f"replica {replica_index} gradient {index} must be a sequence")
            values = tuple(_finite_number(value, "gradient") for value in gradient)
            if len(values) != math.prod(shape):
                raise ValueError(f"replica {replica_index} gradient {index} shape mismatch")
            normalized.append(values)
        return loss, count, tuple(normalized)

    def train_batch(
        self, batches, *, step_id: str | None = None, on_commit: Callable[[], None] | None = None,
    ) -> float:
        """Run one synchronous update; on_commit advances input state inside its checkpoint transaction.

        The callback runs only after optimizer update and replica broadcast succeed,
        but before the durable checkpoint is written. If it or checkpoint writing
        fails, the run is marked for restore from the preceding durable checkpoint.
        Callbacks must only mutate state represented by the configured sampler.
        """
        if on_commit is not None and not callable(on_commit):
            raise TypeError("on_commit must be callable or None")
        self._ensure_usable()
        if self._pending is not None:
            raise RuntimeError("an uncommitted step exists; resume it before submitting another batch")
        values = tuple(batches)
        if len(values) != len(self.trainer.replicas):
            raise ValueError("one serializable batch payload is required per replica")
        if not self.retry_safe:
            raise ValueError("process replay requires explicit retry_safe=True opt-in")
        identity = step_id or f"train-step-{self.next_sequence}"
        if not isinstance(identity, str) or not identity.strip() or len(identity) > 160:
            raise ValueError("step_id must be a non-empty string of at most 160 characters")
        parameter_payload = self._parameter_payload()
        try:
            durable_batches = json.loads(json.dumps(values, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("durable replica batches must be finite JSON data") from exc
        self._pending = {"step_id": identity, "batches": durable_batches}
        if self.checkpoint_path is not None:
            try:
                # Persist the replay intent before dispatch. If this first
                # checkpoint fails, no worker has run and no model state has
                # changed, so discard the in-memory intent and allow a clean
                # retry rather than leaving the coordinator permanently busy.
                self.save_checkpoint()
            except BaseException:
                self._pending = None
                raise
        tasks = tuple(
            (f"{identity}:replica-{index}", self.replica_step,
             (index, parameter_payload, batch), {})
            for index, batch in enumerate(values)
        )
        submitted = self.worker_pool.submit_many(tasks)
        results = [None] * len(submitted)
        failures = []
        for index, task in enumerate(submitted):
            try:
                results[index] = task.result(timeout=self.task_timeout)
            except BrokenProcessPool:
                failures.append(index)
            except BaseException:
                for pending in submitted:
                    pending.cancel()
                raise
        for index in failures:
            results[index] = self.worker_pool.run_recoverable(
                f"{identity}:replica-{index}:replay", self.replica_step,
                index, parameter_payload, values[index], max_attempts=self.max_attempts,
                timeout=self.task_timeout, retry_safe=True,
            )

        validated = tuple(
            self._validate_result(result, parameter_payload, index)
            for index, result in enumerate(results)
        )
        total_samples = sum(item[1] for item in validated)
        parameters = self.trainer.optimizer.parameters
        candidates = []
        for parameter_index, parameter in enumerate(parameters):
            aggregate = []
            for element in range(parameter.tensor.numel):
                value = math.fsum(
                    validated[replica][2][parameter_index][element] * validated[replica][1]
                    for replica in range(len(validated))
                ) / total_samples
                if not math.isfinite(value):
                    raise FloatingPointError("aggregated gradient is non-finite")
                aggregate.append(value)
            candidates.append(Tensor.from_flat(
                aggregate, parameter.tensor.shape, engine=parameter.tensor.engine,
                dtype=parameter.tensor.dtype,
            ))

        # Nothing mutates until every worker result and aggregate is validated.
        for parameter, gradient in zip(parameters, candidates, strict=True):
            parameter._grad = gradient
        pending = self._pending
        update_started = False
        try:
            update_started = True
            self.trainer.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.trainer.reducer.synchronize_parameters(self.trainer.replicas, source=0)
            if on_commit is not None:
                on_commit()
            self.trainer.steps += 1
            self.completed_tasks += len(validated)
            self.next_sequence += 1
            mean_loss = math.fsum(loss * count for loss, count, _ in validated) / total_samples
            if self.checkpoint_path is not None:
                self._pending = None
                try:
                    self.save_checkpoint()
                except BaseException:
                    self._pending = pending
                    self._needs_restore = True
                    raise
            else:
                self._pending = None
            return mean_loss
        except BaseException:
            # Any failure after publishing an optimizer update requires loading
            # the last durable checkpoint before another step can be attempted.
            if update_started and self._pending is not None:
                self._needs_restore = True
            raise
        finally:
            for model in self.trainer.replicas:
                model.zero_grad()

    def run_streaming(
        self, indexed_batches, total_steps: int, *, encode_batch: Callable | None = None,
    ) -> tuple[float, ...]:
        """Train from an indexed checkpointable stream inside the distributed commit boundary.

        indexed_batches yields (batch_index, replica_batches). Each replica batch
        is converted to the JSON-safe worker payload by encode_batch (or passed
        through unchanged). The configured sampler must expose acknowledge_batch
        and durable state methods. Acknowledgement occurs after optimizer update
        and replica synchronization, immediately before the checkpoint containing
        both model/optimizer and cursor state. A crash before that checkpoint
        restores the previous model and cursor, so the same batch is replayed.
        A crash after it resumes at the next batch.
        """
        if self.checkpoint_path is None:
            raise ValueError(
                "run_streaming requires checkpoint_path so model, optimizer, and sampler cursor commit atomically"
            )
        source_id = getattr(self.sampler, "source_id", None)
        if source_id is None:
            source_id = getattr(getattr(self.sampler, "dataset", None), "source_id", None)
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(
                "run_streaming requires an immutable non-empty source_id for durable replay"
            )
        if not callable(getattr(self.sampler, "acknowledge_batch", None)):
            raise TypeError("run_streaming requires a checkpointable sampler with acknowledge_batch")
        if type(total_steps) is not int or total_steps < 0:
            raise ValueError("total_steps must be a non-negative integer")
        if encode_batch is not None and not callable(encode_batch):
            raise TypeError("encode_batch must be callable or None")
        losses = []
        iterator = iter(indexed_batches)
        while self.trainer.steps < total_steps:
            try:
                batch_index, replica_batches = next(iterator)
            except StopIteration:
                break
            encoded = tuple(
                encode_batch(batch) if encode_batch is not None else batch
                for batch in replica_batches
            )
            loss = self.train_batch(
                encoded,
                step_id=f"stream-batch-{batch_index}",
                on_commit=lambda index=batch_index: self.sampler.acknowledge_batch(index),
            )
            losses.append(loss)
        return tuple(losses)

    def _worker_progress(self):
        # Refuse to checkpoint if any in-memory replica has drifted.
        self.trainer.reducer._replicas(self.trainer.replicas)
        parameter_digest = hashlib.sha256(
            json.dumps(self._parameter_payload(), separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        snapshot = self.worker_pool.snapshot()
        workers = {}
        for item in snapshot["scheduler"]["workers"]:
            workers[item["worker_id"]] = {
                "generation": item["generation"],
                "completed_tasks": self.completed_tasks,
                "next_sequence": self.next_sequence,
                "state": {
                    "last_committed_step": self.trainer.steps,
                    "parameter_sha256": parameter_digest,
                    "governance_contract_sha256": self.governance_contract_sha256,
                    "governance_contract": self.governance_contract,
                    "job_contract_sha256": self.job_contract_sha256,
                    "job_contract": self.job_contract,
                    "replica_step_sha256": self.replica_step_sha256,
                    "pending": self._pending,
                },
            }
        return workers

    def save_checkpoint(self, *, scheduler=None, sampler=None):
        self._ensure_usable()
        if self.checkpoint_path is None:
            raise ValueError("checkpoint_path was not configured")
        selected_scheduler = self.scheduler if scheduler is None else scheduler
        selected_sampler = self.sampler if sampler is None else sampler
        return save_distributed_checkpoint(
            self.checkpoint_path, self.trainer.replicas[0], self.trainer.optimizer,
            scheduler=selected_scheduler, sampler=selected_sampler, epoch=self.epoch,
            step=self.trainer.steps, worker_states=self._worker_progress(),
        )

    def resume(self, *, scheduler=None, sampler=None):
        if self.checkpoint_path is None:
            raise ValueError("checkpoint_path was not configured")
        selected_scheduler = self.scheduler if scheduler is None else scheduler
        selected_sampler = self.sampler if sampler is None else sampler
        from .training_system import save_checkpoint, load_checkpoint

        # Keep a complete in-memory rollback point for the primary model,
        # optimizer, scheduler and sampler, plus every replica and coordinator
        # cursor. A failure during replica broadcast must not leave a mixed run.
        primary = self.trainer.replicas[0]
        rollback_payload = save_checkpoint(
            primary, self.trainer.optimizer, scheduler=selected_scheduler,
            sampler=selected_sampler, epoch=self.epoch, step=self.trainer.steps,
        )
        replica_snapshots = tuple(
            tuple((parameter._tensor, parameter._grad) for parameter in model.parameters())
            for model in self.trainer.replicas
        )
        coordinator_snapshot = (
            self.trainer.steps, self.epoch, self.completed_tasks,
            self.next_sequence, self._pending, self._needs_restore,
        )
        worker_ids = tuple(sorted(self.worker_pool.snapshot()["recoveries"]))
        try:
            restored = load_distributed_checkpoint(
                self.checkpoint_path, primary, self.trainer.optimizer,
                scheduler=selected_scheduler, sampler=selected_sampler,
                expected_worker_ids=worker_ids,
                require_consistent_worker_progress=True,
                expected_worker_state={
                    "governance_contract_sha256": self.governance_contract_sha256,
                    "job_contract_sha256": self.job_contract_sha256,
                    "replica_step_sha256": self.replica_step_sha256,
                },
            )
            self.trainer.reducer.synchronize_parameters(self.trainer.replicas, source=0)
            # Verify the broadcast actually produced a consistent replica set.
            self.trainer.reducer._replicas(self.trainer.replicas)
            self.trainer.steps, self.epoch = restored["step"], restored["epoch"]
            self.completed_tasks = max(
                (state["completed_tasks"] for state in restored["workers"].values()), default=0
            )
            self.next_sequence = max(
                (state["next_sequence"] for state in restored["workers"].values()),
                default=restored["step"],
            )
            states = tuple(restored["workers"].values())
            if states:
                reference_state = states[0]["state"]
                if any(item["state"] != reference_state for item in states[1:]):
                    raise ValueError("worker checkpoint progress is inconsistent across replicas")
                self._pending = reference_state.get("pending")
                actual_parameter_digest = hashlib.sha256(
                    json.dumps(self._parameter_payload(), separators=(",", ":"), allow_nan=False).encode("utf-8")
                ).hexdigest()
                if actual_parameter_digest != reference_state.get("parameter_sha256"):
                    raise ValueError("restored model parameters do not match the distributed replica checkpoint")
            self._needs_restore = False
            return restored
        except BaseException as restore_error:
            rollback_errors = []
            try:
                load_checkpoint(
                    rollback_payload, primary, self.trainer.optimizer,
                    scheduler=selected_scheduler, sampler=selected_sampler,
                )
            except BaseException as exc:
                rollback_errors.append(exc)
            for model, snapshots in zip(self.trainer.replicas, replica_snapshots, strict=True):
                for parameter, (tensor, gradient) in zip(model.parameters(), snapshots, strict=True):
                    parameter._tensor, parameter._grad = tensor, gradient
            (
                self.trainer.steps, self.epoch, self.completed_tasks,
                self.next_sequence, self._pending, self._needs_restore,
            ) = coordinator_snapshot
            if rollback_errors:
                raise RuntimeError("distributed resume failed and primary rollback was incomplete") from restore_error
            raise

    def resume_pending(self) -> float:
        """Replay the last uncommitted batch captured before worker dispatch."""
        if self._pending is None:
            raise ValueError("there is no interrupted in-flight training step to resume")
        pending = self._pending
        self._pending = None
        try:
            return self.train_batch(pending["batches"], step_id=pending["step_id"])
        except BaseException:
            if self._pending is None:
                self._pending = pending
            raise

    def run_steps(self, batch_provider, total_steps: int, *, after_step=None) -> tuple[float, ...]:
        """Run or resume a deterministic job through a committed step boundary.

        batch_provider(sequence) must return one JSON-safe payload per replica.
        After restart, call resume() and then run_steps() with the same provider.
        For durable jobs, configure job_contract with stable dataset, preprocessing,
        sampler/order, and provider-version identifiers, and replica_step_id with a
        stable worker implementation/version identifier. Both are checked before
        checkpoint restoration to prevent accidental execution-contract drift.
        An interrupted pending step is replayed first, then generation continues from
        next_sequence. after_step is post-commit bookkeeping.
        """
        if not callable(batch_provider):
            raise TypeError("batch_provider must be callable")
        if type(total_steps) is not int or total_steps < self.next_sequence:
            raise ValueError("total_steps must be an integer at or beyond the current sequence")
        if after_step is not None and not callable(after_step):
            raise TypeError("after_step must be callable or None")
        losses = []
        if self._pending is not None:
            loss = self.resume_pending()
            losses.append(loss)
            if after_step is not None:
                after_step(self, loss)
            if self.checkpoint_path is not None:
                self.save_checkpoint()
        while self.next_sequence < total_steps:
            sequence = self.next_sequence
            loss = self.train_batch(batch_provider(sequence))
            losses.append(loss)
            if after_step is not None:
                after_step(self, loss)
            if self.checkpoint_path is not None:
                self.save_checkpoint()
        return tuple(losses)


__all__ = ("ProcessBackedSynchronousTrainer",)
