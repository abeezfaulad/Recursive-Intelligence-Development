"""Tests for backend-independent parameter snapshots."""
from dataclasses import replace

import numpy as np
import pytest

from rid.nn import RIDModel
from rid.nn.state import LayerState, ParameterTensor


def _non_finite_state(state):
    first = state.layers[0]
    dtype = np.dtype(first.weight.dtype)
    invalid = np.full(first.weight.shape, np.nan, dtype=dtype)
    corrupted = ParameterTensor(
        shape=first.weight.shape,
        dtype=first.weight.dtype,
        data=invalid.tobytes(order="C"),
    )
    return replace(state, layers=(LayerState(corrupted, first.bias), *state.layers[1:]))


def test_numpy_state_round_trip_has_same_predictions_and_fingerprint():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(24, 3))
    model = RIDModel(3, 2, hidden_dims=(5, 4), seed=9)
    model.fit(X, np.arange(24) % 2, epochs=2)
    state = model.export_state()
    clone = RIDModel(3, 2, hidden_dims=(5, 4), seed=99)
    clone.load_state(state)
    np.testing.assert_allclose(clone.predict_proba(X), model.predict_proba(X))
    assert clone.export_state().fingerprint == state.fingerprint


def test_state_rejects_architecture_mismatch_without_mutating_model():
    model = RIDModel(2, 2, hidden_dims=(4,), seed=1)
    before = model.export_state().fingerprint
    incompatible = RIDModel(2, 2, hidden_dims=(5,), seed=2).export_state()
    with pytest.raises(ValueError, match="architecture"):
        model.load_state(incompatible)
    assert model.export_state().fingerprint == before


def test_model_state_fingerprint_is_stable():
    model = RIDModel(2, 2, hidden_dims=(3,), seed=5)
    state = model.export_state()
    assert state.fingerprint == state.fingerprint
    assert len(state.fingerprint) == 64
    changed = RIDModel(2, 2, hidden_dims=(3,), seed=6).export_state()
    assert changed.fingerprint != state.fingerprint


def test_numpy_load_state_rejects_non_finite_parameters_atomically():
    model = RIDModel(2, 2, hidden_dims=(4,), seed=1)
    before = model.export_state().fingerprint
    invalid_state = _non_finite_state(model.export_state())
    with pytest.raises(ValueError, match="finite"):
        model.load_state(invalid_state)
    assert model.export_state().fingerprint == before


def test_torch_load_state_rejects_non_finite_parameters_atomically():
    pytest.importorskip("torch")
    from rid.nn import RIDTorchModel

    model = RIDTorchModel(2, 2, hidden_dims=(4,), seed=1, device="cpu")
    before = model.export_state().fingerprint
    invalid_state = _non_finite_state(model.export_state())
    with pytest.raises(ValueError, match="finite"):
        model.load_state(invalid_state)
    assert model.export_state().fingerprint == before


def test_torch_load_state_rejects_values_that_overflow_target_dtype():
    pytest.importorskip("torch")
    from rid.nn import RIDTorchModel

    model = RIDTorchModel(2, 2, hidden_dims=(4,), seed=1, device="cpu")
    state = model.export_state()
    first = state.layers[0]
    huge = np.full(first.weight.shape, np.finfo(np.float64).max, dtype=np.float64)
    weight = ParameterTensor(
        shape=first.weight.shape,
        dtype="float64",
        data=huge.tobytes(order="C"),
    )
    invalid_state = replace(
        state, layers=(LayerState(weight, first.bias), *state.layers[1:])
    )
    before = model.export_state().fingerprint
    with pytest.raises(ValueError, match="target dtype"):
        model.load_state(invalid_state)
    assert model.export_state().fingerprint == before


def test_numpy_to_torch_and_torch_to_numpy_state_transfer():
    pytest.importorskip("torch")
    source = RIDModel(2, 2, hidden_dims=(4,), seed=8)
    target = __import__("rid").create_model(
        backend="torch", input_dim=2, output_dim=2, hidden_dims=(4,), seed=99, device="cpu"
    )
    target.load_state(source.export_state())
    X = np.array([[0.1, 0.2], [-0.4, 0.8], [1.0, -0.5]])
    np.testing.assert_allclose(
        target.predict_proba(X), source.predict_proba(X), rtol=1e-5, atol=1e-6
    )
    restored = RIDModel(2, 2, hidden_dims=(4,), seed=3)
    restored.load_state(target.export_state())
    np.testing.assert_allclose(
        restored.predict_proba(X), source.predict_proba(X), rtol=1e-5, atol=1e-6
    )



@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dim": True, "output_dim": 2, "hidden_dims": (3,)},
        {"input_dim": 2, "output_dim": True, "hidden_dims": (3,)},
        {"input_dim": 2, "output_dim": 2, "hidden_dims": (True,)},
    ],
)
def test_numpy_model_rejects_boolean_dimensions(kwargs):
    with pytest.raises(ValueError, match="positive integer"):
        RIDModel(**kwargs)


def test_model_state_rejects_non_integer_dimensions_and_boolean_schema_version():
    state = RIDModel(2, 2, hidden_dims=(3,)).export_state()
    for field, value in (
        ("input_dim", 2.0),
        ("output_dim", 2.0),
        ("hidden_dims", (True,)),
        ("hidden_dims", (1.0,)),
        ("schema_version", True),
    ):
        with pytest.raises(ValueError):
            replace(state, **{field: value})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dim": True, "output_dim": 2, "hidden_dims": (3,)},
        {"input_dim": 2, "output_dim": True, "hidden_dims": (3,)},
        {"input_dim": 2, "output_dim": 2, "hidden_dims": (True,)},
    ],
)
def test_torch_model_rejects_boolean_dimensions(kwargs):
    pytest.importorskip("torch")
    from rid.nn import RIDTorchModel

    with pytest.raises(ValueError, match="positive integer"):
        RIDTorchModel(**kwargs)


def test_model_state_rejects_single_output_classification():
    state = RIDModel(2, 2, hidden_dims=(3,)).export_state()
    with pytest.raises(ValueError, match="output_dim"):
        replace(state, output_dim=1)
