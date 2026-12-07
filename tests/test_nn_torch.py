"""Optional tests for the PyTorch RID model backend."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rid.nn import create_model


def _data():
    rng = np.random.default_rng(44)
    a = rng.normal((-1.2, -0.8), 0.3, size=(80, 2))
    b = rng.normal((1.2, 0.8), 0.3, size=(80, 2))
    return np.vstack((a, b)), np.r_[np.zeros(80, dtype=np.int64), np.ones(80, dtype=np.int64)]


def test_torch_backend_trains_and_matches_common_interface():
    X, y = _data()
    model = create_model(backend="torch", input_dim=2, output_dim=2, hidden_dims=(12,), seed=5)
    before = model.evaluate(X, y)["loss"]
    model.fit(X, y, epochs=20, batch_size=16, learning_rate=0.08)
    after = model.evaluate(X, y)
    assert after["loss"] < before
    assert after["accuracy"] > 0.95
    assert model.predict(X).shape == y.shape
    assert model.predict_proba(X).shape == (len(X), 2)


def test_torch_backend_save_load_round_trip(tmp_path):
    X, y = _data()
    model = create_model(backend="torch", input_dim=2, output_dim=2, hidden_dims=(8,), seed=2)
    model.fit(X, y, epochs=3)
    expected = model.predict_proba(X)
    path = tmp_path / "torch-model.rid"
    model.save(path)
    restored = type(model).load(path)
    np.testing.assert_allclose(restored.predict_proba(X), expected, rtol=1e-6, atol=1e-6)


def test_torch_backend_regression():
    X = np.linspace(-1, 1, 60).reshape(-1, 1)
    y = 2.5 * X + 0.25
    model = create_model(backend="torch", input_dim=1, output_dim=1,
                         hidden_dims=(8,), task="regression", seed=7)
    before = model.evaluate(X, y)["mse"]
    model.fit(X, y, epochs=40, batch_size=15, learning_rate=0.03)
    assert model.evaluate(X, y)["mse"] < before
