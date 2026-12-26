"""Phase 42 distributed checkpoint integrity and recovery tests."""
from __future__ import annotations

import json

import pytest

from rid_v3 import TensorEngine
from rid_v3.nn import Module, Parameter
from rid_v3.optim import SGD
from rid_v3.training_system import BatchSampler, StepLR
from rid_v3.distributed_checkpoint import (
    load_distributed_checkpoint, save_distributed_checkpoint,
)


class CheckpointModel(Module):
    def __init__(self, engine):
        super().__init__()
        self.weight = Parameter(engine.tensor([1.0, 2.0], (2,)))

    def forward(self, inputs):
        return inputs


def components():
    engine = TensorEngine(4096)
    model = CheckpointModel(engine)
    optimizer = SGD(model.parameters(), learning_rate=0.2)
    scheduler = StepLR(optimizer, step_size=2, gamma=0.5)
    sampler = BatchSampler(12, 3, seed=7)
    return model, optimizer, scheduler, sampler


def worker_states():
    return {
        "replica-a": {
            "generation": 3, "completed_tasks": 18, "next_sequence": 19,
            "state": {"epoch": 4, "batch_offset": 6, "loss": 0.125},
        },
        "replica-b": {
            "generation": 5, "completed_tasks": 17, "next_sequence": 18,
            "state": {"epoch": 4, "batch_offset": 5, "loss": 0.131},
        },
    }


def test_distributed_checkpoint_restores_model_optimizer_scheduler_sampler_and_workers(tmp_path):
    path = tmp_path / "run" / "latest.ridckpt"
    model, optimizer, scheduler, sampler = components()
    scheduler.step()
    sampler.next_epoch()
    original_rate = optimizer.learning_rate
    digest = save_distributed_checkpoint(
        path, model, optimizer, scheduler=scheduler, sampler=sampler,
        epoch=4, step=35, worker_states=worker_states(),
    )

    model.weight._tensor = model.weight.tensor.engine.tensor([9.0, 9.0], (2,))
    optimizer.learning_rate = 0.9
    scheduler.last_epoch = -1
    sampler.epoch = 0
    restored = load_distributed_checkpoint(
        path, model, optimizer, scheduler=scheduler, sampler=sampler,
        expected_worker_ids=("replica-a", "replica-b"),
    )

    assert restored["epoch"] == 4 and restored["step"] == 35
    assert restored["manifest_sha256"] == digest
    assert restored["workers"] == worker_states()
    assert model.weight.tensor.to_flat_list() == [1.0, 2.0]
    assert optimizer.learning_rate == original_rate
    assert scheduler.last_epoch == 0
    assert sampler.epoch == 1


def test_distributed_checkpoint_rejects_tampered_manifest_without_mutating_model(tmp_path):
    path = tmp_path / "tampered.ridckpt"
    model, optimizer, scheduler, sampler = components()
    save_distributed_checkpoint(
        path, model, optimizer, worker_states=worker_states(),
    )
    manifest = json.loads(path.read_text())
    manifest["workers"]["replica-a"]["completed_tasks"] = 999
    path.write_text(json.dumps(manifest))

    model.weight._tensor = model.weight.tensor.engine.tensor([7.0, 8.0], (2,))
    before = model.weight.tensor.to_flat_list()
    with pytest.raises(ValueError, match="manifest integrity"):
        load_distributed_checkpoint(path, model, optimizer)
    assert model.weight.tensor.to_flat_list() == before


def test_distributed_checkpoint_rejects_worker_topology_before_restore(tmp_path):
    path = tmp_path / "topology.ridckpt"
    model, optimizer, _, _ = components()
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())
    model.weight._tensor = model.weight.tensor.engine.tensor([7.0, 8.0], (2,))
    before = model.weight.tensor.to_flat_list()
    with pytest.raises(ValueError, match="topology mismatch"):
        load_distributed_checkpoint(
            path, model, optimizer, expected_worker_ids=("replica-a", "replica-c"),
        )
    assert model.weight.tensor.to_flat_list() == before


def test_distributed_checkpoint_rejects_non_json_worker_state(tmp_path):
    model, optimizer, _, _ = components()
    invalid = {"replica-a": {
        "generation": 1, "completed_tasks": 0, "next_sequence": 0,
        "state": {"not_portable": object()},
    }}
    with pytest.raises(ValueError, match="canonical JSON"):
        save_distributed_checkpoint(tmp_path / "invalid.ridckpt", model, optimizer,
                                    worker_states=invalid)



def test_distributed_checkpoint_rejects_duplicate_json_keys_before_restore(tmp_path):
    path = tmp_path / "duplicate-keys.ridckpt"
    model, optimizer, _, _ = components()
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())
    encoded = path.read_text(encoding="utf-8")
    # Duplicate the format member. JSON parsers that silently accept the last
    # occurrence make signed/canonical interpretation ambiguous.
    encoded = encoded.replace('"format":"RIDV3-DIST-1"', '"format":"RIDV3-DIST-1","format":"RIDV3-DIST-1"', 1)
    path.write_text(encoded, encoding="utf-8")
    model.weight._tensor = model.weight.tensor.engine.tensor([7.0, 8.0], (2,))
    before = model.weight.tensor.to_flat_list()
    with pytest.raises(ValueError, match="duplicate checkpoint manifest key"):
        load_distributed_checkpoint(path, model, optimizer)
    assert model.weight.tensor.to_flat_list() == before


def test_distributed_checkpoint_rejects_unrecognized_manifest_fields(tmp_path):
    path = tmp_path / "unknown-field.ridckpt"
    model, optimizer, _, _ = components()
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["unexpected"] = "ignored-data"
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    from rid_v3.distributed_checkpoint import _canonical
    import hashlib
    manifest["manifest_sha256"] = hashlib.sha256(_canonical(unsigned)).hexdigest()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    model.weight._tensor = model.weight.tensor.engine.tensor([7.0, 8.0], (2,))
    before = model.weight.tensor.to_flat_list()
    with pytest.raises(ValueError, match="manifest fields are invalid"):
        load_distributed_checkpoint(path, model, optimizer)
    assert model.weight.tensor.to_flat_list() == before



def test_failed_atomic_replace_preserves_previous_checkpoint_and_cleans_temp(tmp_path, monkeypatch):
    import rid_v3.distributed_checkpoint as checkpoint_module

    path = tmp_path / "latest.ridckpt"
    model, optimizer, _, _ = components()
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())
    previous = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(checkpoint_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())

    assert path.read_bytes() == previous
    assert list(tmp_path.glob(".latest.ridckpt.*.tmp")) == []


def test_partial_checkpoint_write_cleans_temp_and_preserves_previous_file(tmp_path, monkeypatch):
    import rid_v3.distributed_checkpoint as checkpoint_module

    path = tmp_path / "latest.ridckpt"
    model, optimizer, _, _ = components()
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())
    previous = path.read_bytes()
    original_named_temporary_file = checkpoint_module.tempfile.NamedTemporaryFile

    class PartialWriter:
        def __init__(self, *args, **kwargs):
            self.stream = original_named_temporary_file(*args, **kwargs)

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def write(self, data):
            self.stream.write(data[: max(1, len(data) // 3)])
            raise OSError("simulated storage exhaustion")

        def __getattr__(self, name):
            return getattr(self.stream, name)

    monkeypatch.setattr(
        checkpoint_module.tempfile, "NamedTemporaryFile", PartialWriter,
    )
    with pytest.raises(OSError, match="simulated storage exhaustion"):
        save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())

    assert path.read_bytes() == previous
    assert list(tmp_path.glob(".latest.ridckpt.*.tmp")) == []



def test_invalid_training_progress_is_rejected_before_any_state_restore(tmp_path):
    import base64
    import hashlib
    from rid_v3.distributed_checkpoint import _canonical

    path = tmp_path / "invalid-progress.ridckpt"
    model, optimizer, _, _ = components()
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())
    manifest = json.loads(path.read_text(encoding="utf-8"))
    payload = json.loads(base64.b64decode(manifest["training_payload"]))
    payload["epoch"] = -1
    encoded_payload = _canonical(payload)
    manifest["training_payload"] = base64.b64encode(encoded_payload).decode("ascii")
    manifest["training_payload_sha256"] = hashlib.sha256(encoded_payload).hexdigest()
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = hashlib.sha256(_canonical(unsigned)).hexdigest()
    path.write_bytes(_canonical(manifest))

    model.weight._tensor = model.weight.tensor.engine.tensor([7.0, 8.0], (2,))
    optimizer.learning_rate = 0.73
    before = model.weight.tensor.to_flat_list()
    with pytest.raises(ValueError, match="progress counters"):
        load_distributed_checkpoint(path, model, optimizer)

    assert model.weight.tensor.to_flat_list() == before
    assert optimizer.learning_rate == 0.73


def test_distributed_checkpoint_rejects_nonstandard_json_constants(tmp_path):
    path = tmp_path / "nonstandard-json.ridckpt"
    model, optimizer, _, _ = components()
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())
    encoded = path.read_text(encoding="utf-8")
    encoded = encoded.replace('"format":"RIDV3-DIST-1"', '"format":"RIDV3-DIST-1","extra":NaN', 1)
    path.write_text(encoded, encoding="utf-8")
    model.weight._tensor = model.weight.tensor.engine.tensor([7.0, 8.0], (2,))
    before = model.weight.tensor.to_flat_list()
    with pytest.raises(ValueError, match="non-standard JSON constant"):
        load_distributed_checkpoint(path, model, optimizer)
    assert model.weight.tensor.to_flat_list() == before


def test_distributed_checkpoint_rechecks_actual_read_size_after_stat(tmp_path, monkeypatch):
    from pathlib import Path
    import rid_v3.distributed_checkpoint as checkpoint_module

    path = tmp_path / "growing-checkpoint.ridckpt"
    model, optimizer, _, _ = components()
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states())
    model.weight._tensor = model.weight.tensor.engine.tensor([7.0, 8.0], (2,))
    before = model.weight.tensor.to_flat_list()
    original_read_bytes = Path.read_bytes

    def oversized_read(candidate):
        if candidate == path:
            return b"x" * (checkpoint_module.MAX_CHECKPOINT_BYTES + 1)
        return original_read_bytes(candidate)

    monkeypatch.setattr(Path, "read_bytes", oversized_read)
    with pytest.raises(ValueError, match="size is invalid"):
        load_distributed_checkpoint(path, model, optimizer)
    assert model.weight.tensor.to_flat_list() == before
