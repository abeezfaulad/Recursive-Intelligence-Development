"""Phase 29 model lifecycle, artifact integrity, and inference tests."""
import hashlib
import json

import pytest

from rid_v3 import TensorEngine
from rid_v3.nn import Linear, Module, ReLU, Sequential, Tanh
from rid_v3.serialization import serialize_tensor
from rid_v3.model_lifecycle import (
    ModelFormatError, ModelMetadata, architecture_config, build_model,
    compatibility_fingerprint, create_inference_bundle, export_model,
    load_inference_bundle, load_model, predict_batches, validate_model,
)


def make_model(engine):
    return Sequential(Linear(3, 5, engine=engine, seed=11), ReLU(),
                      Linear(5, 2, engine=engine, seed=12), Tanh())


def test_model_only_roundtrip_is_deterministic_and_independent_of_training_state():
    engine = TensorEngine(32 * 1024 * 1024)
    model = make_model(engine)
    metadata = ModelMetadata("classifier", "1.2.3", "native test",
                             {"task": "classification"})
    first = export_model(model, metadata)
    second = export_model(model, metadata)
    assert first == second
    restored, restored_meta = load_model(first, TensorEngine(32 * 1024 * 1024))
    assert restored_meta == metadata
    assert export_model(restored, metadata) == first
    assert [p.tensor.to_flat_list() for p in restored.parameters()] == [
        p.tensor.to_flat_list() for p in model.parameters()
    ]


def test_architecture_reconstruction_and_fingerprint_detect_topology_change():
    engine = TensorEngine(32 * 1024 * 1024)
    model = make_model(engine)
    config = architecture_config(model)
    rebuilt = build_model(config, TensorEngine(32 * 1024 * 1024))
    assert compatibility_fingerprint(model) == compatibility_fingerprint(rebuilt)
    other = Sequential(Linear(3, 4, engine=engine, seed=11), ReLU())
    assert compatibility_fingerprint(model) != compatibility_fingerprint(other)


def test_inference_bundle_batches_without_graph_and_restores_mode():
    engine = TensorEngine(32 * 1024 * 1024)
    model = make_model(engine)
    model.train(True)
    inputs = engine.tensor([float(i) for i in range(21)], (7, 3))
    artifact = export_model(model, ModelMetadata("batch-model", "0.1.0"))
    bundle = create_inference_bundle(artifact)
    loaded, _ = load_inference_bundle(bundle, TensorEngine(32 * 1024 * 1024))
    target_engine = loaded.parameters()[0].tensor.engine
    x = target_engine.tensor([float(i) for i in range(21)], (7, 3))
    before = [m.training for m in loaded.modules()]
    outputs = predict_batches(loaded, x, 3)
    assert [o.shape[0] for o in outputs] == [3, 3, 1]
    assert all(not o.requires_grad for o in outputs)
    assert [m.training for m in loaded.modules()] == before


def test_corruption_tampering_duplicate_keys_and_unsafe_architecture_rejected():
    engine = TensorEngine(32 * 1024 * 1024)
    artifact = export_model(make_model(engine), ModelMetadata("secure", "1.0.0"))
    with pytest.raises(ModelFormatError):
        load_model(artifact[:-1] + bytes([artifact[-1] ^ 1]), TensorEngine(32 * 1024 * 1024))
    envelope = json.loads(artifact)
    envelope["payload"]["architecture"] = {"type": "__import__", "name": "os"}
    envelope["sha256"] = hashlib.sha256(json.dumps(
        envelope["payload"], sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    forged = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(ModelFormatError):
        load_model(forged, TensorEngine(32 * 1024 * 1024))
    with pytest.raises(ModelFormatError):
        load_model(b'{"payload":{},"payload":{},"sha256":"x"}',
                   TensorEngine(32 * 1024 * 1024))


def test_load_rejects_incompatible_version_metadata_and_invalid_inputs():
    engine = TensorEngine(32 * 1024 * 1024)
    with pytest.raises(ValueError):
        ModelMetadata("bad", "latest")
    with pytest.raises(ValueError, match="parameters"):
        export_model(Module(), ModelMetadata("empty", "1.0.0"))
    with pytest.raises(ModelFormatError):
        load_model(b"not-json", engine)


def test_validation_rejects_nonfinite_parameters():
    engine = TensorEngine(32 * 1024 * 1024)
    model = Linear(2, 1, engine=engine, seed=1)
    model.weight._tensor = engine.tensor([float("nan"), 1.0], (1, 2), requires_grad=True)
    with pytest.raises(ValueError, match="finite"):
        validate_model(model)


def test_inference_bundle_detects_outer_envelope_tampering():
    engine = TensorEngine(32 * 1024 * 1024)
    artifact = export_model(make_model(engine), ModelMetadata("bundle", "1.0.0"))
    bundle = create_inference_bundle(artifact)
    envelope = json.loads(bundle)
    envelope["payload"]["model_version"] = "9.9.9"
    forged = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(ModelFormatError):
        load_inference_bundle(forged, TensorEngine(32 * 1024 * 1024))
