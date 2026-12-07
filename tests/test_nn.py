import numpy as np
import pytest

from rid.nn import RIDModel


def make_separable_data():
    rng = np.random.default_rng(12)
    left = rng.normal(loc=(-1.5, -1.0), scale=0.35, size=(100, 2))
    right = rng.normal(loc=(1.5, 1.0), scale=0.35, size=(100, 2))
    X = np.vstack([left, right])
    y = np.concatenate([np.zeros(100, dtype=np.int64), np.ones(100, dtype=np.int64)])
    return X, y


def test_mlp_learns_classification_task():
    X, y = make_separable_data()
    model = RIDModel(2, 2, hidden_dims=(16, 8), seed=4)
    before = model.evaluate(X, y)
    history = model.fit(X, y, epochs=35, batch_size=24, learning_rate=0.04)
    after = model.evaluate(X, y)
    assert len(history) == 35
    assert after["loss"] < before["loss"] * 0.25
    assert after["accuracy"] > 0.95
    assert model.predict(X).shape == y.shape
    assert model.predict_proba(X).shape == (len(X), 2)


def test_save_load_preserves_predictions(tmp_path):
    X, y = make_separable_data()
    model = RIDModel(2, 2, hidden_dims=(8,), seed=3)
    model.fit(X, y, epochs=5)
    expected = model.predict_proba(X)
    path = tmp_path / "model.rid"
    model.save(path)
    restored = RIDModel.load(path)
    np.testing.assert_allclose(restored.predict_proba(X), expected)
    assert restored.task == model.task


def test_regression_training():
    X = np.linspace(-2, 2, 80).reshape(-1, 1)
    y = 3.0 * X - 0.5
    model = RIDModel(1, 1, hidden_dims=(12,), task="regression", seed=8)
    before = model.evaluate(X, y)["mse"]
    model.fit(X, y, epochs=120, batch_size=20, learning_rate=0.02)
    assert model.evaluate(X, y)["mse"] < before


@pytest.mark.parametrize("kwargs", [
    {"input_dim": 0, "output_dim": 2},
    {"input_dim": 2, "output_dim": 0},
    {"input_dim": 2, "output_dim": 2, "task": "unknown"},
    {"input_dim": 2, "output_dim": 2, "hidden_dims": (4, 0)},
])
def test_invalid_architectures_are_rejected(kwargs):
    with pytest.raises(ValueError):
        RIDModel(**kwargs)
