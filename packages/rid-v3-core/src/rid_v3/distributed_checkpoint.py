"""Atomic, integrity-checked checkpoints for distributed RID v3 training.

The model/optimizer payload uses the existing data-only training checkpoint
format. This envelope adds worker generations and resumable task progress;
it never serializes Python objects or executable callables.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Mapping

from .nn import Module
from .optim import Optimizer
from .training_system import BatchSampler, LRScheduler, load_checkpoint, save_checkpoint

FORMAT = "RIDV3-DIST-1"
MAX_CHECKPOINT_BYTES = 96 * 1024 * 1024


def _reject_nonstandard_constant(value):
    raise ValueError(f"non-standard JSON constant in checkpoint: {value}")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint manifest key: {key}")
        result[key] = value
    return result


def _canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _worker_manifest(worker_states: Mapping[str, dict]) -> dict:
    if not isinstance(worker_states, Mapping):
        raise TypeError("worker_states must be a mapping")
    result = {}
    for worker_id, state in worker_states.items():
        if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 128:
            raise ValueError("worker IDs must be non-empty strings of at most 128 characters")
        if not isinstance(state, dict):
            raise TypeError(f"worker state for {worker_id} must be a dictionary")
        generation = state.get("generation")
        completed = state.get("completed_tasks")
        sequence = state.get("next_sequence")
        if type(generation) is not int or generation <= 0:
            raise ValueError(f"worker {worker_id} generation must be positive")
        if type(completed) is not int or completed < 0:
            raise ValueError(f"worker {worker_id} completed_tasks must be non-negative")
        if type(sequence) is not int or sequence < 0:
            raise ValueError(f"worker {worker_id} next_sequence must be non-negative")
        opaque = state.get("state", {})
        if not isinstance(opaque, dict):
            raise TypeError(f"worker {worker_id} state payload must be a dictionary")
        # Round-trip through strict JSON to reject non-portable values and NaN.
        try:
            opaque = json.loads(_canonical(opaque).decode("utf-8"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"worker {worker_id} state is not canonical JSON data") from exc
        result[worker_id] = {
            "generation": generation,
            "completed_tasks": completed,
            "next_sequence": sequence,
            "state": opaque,
        }
    return result


def save_distributed_checkpoint(
    path: str | os.PathLike,
    model: Module,
    optimizer: Optimizer,
    *,
    worker_states: Mapping[str, dict],
    scheduler: LRScheduler | None = None,
    epoch: int = 0,
    step: int = 0,
    sampler: BatchSampler | None = None,
) -> str:
    """Atomically persist training state and worker progress; return manifest SHA-256."""
    destination = Path(path)
    if not isinstance(model, Module) or not isinstance(optimizer, Optimizer):
        raise TypeError("checkpoint requires a Module and Optimizer")
    worker_manifest = _worker_manifest(worker_states)
    payload = save_checkpoint(
        model, optimizer, scheduler=scheduler, epoch=epoch, step=step, sampler=sampler,
    )
    manifest = {
        "format": FORMAT,
        "training_payload": base64.b64encode(payload).decode("ascii"),
        "training_payload_sha256": hashlib.sha256(payload).hexdigest(),
        "workers": worker_manifest,
    }
    digest = hashlib.sha256(_canonical(manifest)).hexdigest()
    manifest["manifest_sha256"] = digest
    encoded = _canonical(manifest)
    if len(encoded) > MAX_CHECKPOINT_BYTES:
        raise ValueError("distributed checkpoint exceeds the size limit")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent, prefix=f".{destination.name}.",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # Some filesystems do not support directory fsync; the file itself
            # has still been flushed and atomically replaced.
            pass
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
    return digest


def load_distributed_checkpoint(
    path: str | os.PathLike,
    model: Module,
    optimizer: Optimizer,
    *,
    scheduler: LRScheduler | None = None,
    sampler: BatchSampler | None = None,
    expected_worker_ids=None,
    require_consistent_worker_progress: bool = False,
    expected_worker_state: Mapping | None = None,
) -> dict:
    """Verify the complete manifest before restoring model and worker progress."""
    source = Path(path)
    try:
        size = source.stat().st_size
        if size <= 0 or size > MAX_CHECKPOINT_BYTES:
            raise ValueError("distributed checkpoint size is invalid")
        encoded = source.read_bytes()
        # Recheck the bytes actually read: a concurrent replacement or file
        # growth between stat() and read_bytes() must not bypass the size cap.
        if not encoded or len(encoded) > MAX_CHECKPOINT_BYTES:
            raise ValueError("distributed checkpoint size is invalid")
        manifest = json.loads(
            encoded.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("unable to read distributed checkpoint") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError("unsupported distributed checkpoint format")
    if set(manifest) != {"format", "training_payload", "training_payload_sha256", "workers", "manifest_sha256"}:
        raise ValueError("distributed checkpoint manifest fields are invalid")
    supplied_digest = manifest.get("manifest_sha256")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    actual_digest = hashlib.sha256(_canonical(unsigned)).hexdigest()
    if not isinstance(supplied_digest, str) or supplied_digest != actual_digest:
        raise ValueError("distributed checkpoint manifest integrity check failed")
    try:
        payload = base64.b64decode(manifest["training_payload"], validate=True)
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("distributed checkpoint training payload is invalid") from exc
    if hashlib.sha256(payload).hexdigest() != manifest.get("training_payload_sha256"):
        raise ValueError("distributed checkpoint training payload checksum mismatch")
    workers = manifest.get("workers")
    if not isinstance(workers, dict):
        raise ValueError("distributed checkpoint worker manifest is invalid")
    # Revalidate worker records and optional topology before touching live state.
    normalized = _worker_manifest(workers)
    if normalized != workers:
        raise ValueError("distributed checkpoint worker manifest is not canonical")
    if expected_worker_ids is not None:
        expected = tuple(expected_worker_ids)
        if (len(set(expected)) != len(expected) or set(expected) != set(workers)):
            raise ValueError("distributed checkpoint worker topology mismatch")
    if type(require_consistent_worker_progress) is not bool:
        raise TypeError("require_consistent_worker_progress must be a boolean")
    if expected_worker_state is not None:
        if not isinstance(expected_worker_state, Mapping):
            raise TypeError("expected_worker_state must be a mapping or None")
        try:
            expected_state = json.loads(_canonical(dict(expected_worker_state)).decode("utf-8"))
        except (TypeError, ValueError) as exc:
            raise ValueError("expected worker state must be finite canonical JSON data") from exc
        for worker_id, record in workers.items():
            if any(record["state"].get(key) != value for key, value in expected_state.items()):
                raise ValueError(f"distributed checkpoint worker state mismatch for {worker_id}")
    if require_consistent_worker_progress and workers:
        def recovery_cursor(record):
            return (record["completed_tasks"], record["next_sequence"], record["state"])
        reference = recovery_cursor(next(iter(workers.values())))
        if any(recovery_cursor(record) != reference for record in tuple(workers.values())[1:]):
            raise ValueError("distributed checkpoint worker progress is inconsistent")
    progress = load_checkpoint(
        payload, model, optimizer, scheduler=scheduler, sampler=sampler,
    )
    return {
        **progress,
        "workers": normalized,
        "manifest_sha256": actual_digest,
    }


__all__ = ("save_distributed_checkpoint", "load_distributed_checkpoint")
