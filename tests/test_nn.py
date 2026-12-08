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


def test_numpy_model_load_rejects_non_finite_checkpoint(tmp_path):
    model = RIDModel(2, 2, hidden_dims=(4,), seed=2)
    path = tmp_path / "corrupt-model.rid"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name].copy() for name in archive.files}
    payload["weight_0"][0, 0] = np.nan
    with path.open("wb") as stream:
        np.savez_compressed(stream, **payload)

    with pytest.raises(ValueError, match="finite"):
        RIDModel.load(path)


def test_numpy_training_rejects_non_finite_update_atomically():
    model = RIDModel(1, 2, hidden_dims=(), seed=1)
    model.weights[0].fill(0.0)
    model.biases[0].fill(0.0)
    before = model.export_state().fingerprint

    with pytest.raises(FloatingPointError, match="parameter update"):
        model.fit(
            np.array([[10.0]]),
            np.array([1], dtype=np.int64),
            epochs=1,
            batch_size=1,
            learning_rate=1e308,
            shuffle=False,
        )

    assert model.export_state().fingerprint == before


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

def test_backpropagation_matches_finite_differences():
    model = RIDModel(2, 2, hidden_dims=(3,), seed=19)
    X = np.array([[0.2, -0.7], [1.1, 0.4], [-0.3, 0.8]], dtype=float)
    y = np.array([0, 1, 0], dtype=np.int64)
    _, grad_w, grad_b = model._loss_and_gradient(X, y)
    epsilon = 1e-6

    for layer in range(len(model.weights)):
        for index in np.ndindex(model.weights[layer].shape):
            original = model.weights[layer][index]
            model.weights[layer][index] = original + epsilon
            plus = model._loss_and_gradient(X, y)[0]
            model.weights[layer][index] = original - epsilon
            minus = model._loss_and_gradient(X, y)[0]
            model.weights[layer][index] = original
            numerical = (plus - minus) / (2 * epsilon)
            assert numerical == pytest.approx(grad_w[layer][index], abs=2e-5)

        for index in np.ndindex(model.biases[layer].shape):
            original = model.biases[layer][index]
            model.biases[layer][index] = original + epsilon
            plus = model._loss_and_gradient(X, y)[0]
            model.biases[layer][index] = original - epsilon
            minus = model._loss_and_gradient(X, y)[0]
            model.biases[layer][index] = original
            numerical = (plus - minus) / (2 * epsilon)
            assert numerical == pytest.approx(grad_b[layer][index], abs=2e-5)



def test_single_logit_classification_is_rejected():
    with pytest.raises(ValueError, match="output_dim >= 2"):
        RIDModel(2, 1, task="classification")


@pytest.mark.parametrize("labels", [
    np.array([0.0, 1.0]),
    np.array([-1, 1]),
    np.array([0, 2]),
])
def test_evaluate_rejects_invalid_classification_labels(labels):
    model = RIDModel(2, 2, hidden_dims=(), seed=2)
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="classification"):
        model.evaluate(X, labels)


def test_evaluate_rejects_non_finite_regression_targets():
    model = RIDModel(1, 1, hidden_dims=(), task="regression")
    with pytest.raises(ValueError, match="finite"):
        model.evaluate(np.array([[0.0], [1.0]]), np.array([[0.0], [np.nan]]))
