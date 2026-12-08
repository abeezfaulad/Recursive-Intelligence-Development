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


def test_torch_backend_load_rejects_non_finite_checkpoint(tmp_path):
    model = create_model(
        backend="torch", input_dim=2, output_dim=2, hidden_dims=(4,), seed=2
    )
    path = tmp_path / "corrupt-torch-model.rid"
    model.save(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    first_key = next(iter(payload["state_dict"]))
    payload["state_dict"][first_key][0, 0] = float("nan")
    torch.save(payload, path)

    with pytest.raises(ValueError, match="finite tensor"):
        type(model).load(path)


def test_torch_training_rejects_non_finite_update_atomically():
    model = create_model(
        backend="torch", input_dim=1, output_dim=2, hidden_dims=(),
        seed=1, device="cpu",
    )
    with torch.no_grad():
        for parameter in model.network.parameters():
            parameter.zero_()
    before = model.export_state().fingerprint

    with pytest.raises(FloatingPointError, match="parameter update"):
        model.fit(
            np.array([[10.0]], dtype=np.float32),
            np.array([1], dtype=np.int64),
            epochs=1,
            batch_size=1,
            learning_rate=1e38,
            shuffle=False,
        )

    assert model.export_state().fingerprint == before


def test_torch_backend_regression():
    X = np.linspace(-1, 1, 60).reshape(-1, 1)
    y = 2.5 * X + 0.25
    model = create_model(backend="torch", input_dim=1, output_dim=1,
                         hidden_dims=(8,), task="regression", seed=7)
    before = model.evaluate(X, y)["mse"]
    model.fit(X, y, epochs=40, batch_size=15, learning_rate=0.03)
    assert model.evaluate(X, y)["mse"] < before

def test_torch_model_initialization_does_not_mutate_global_rng():
    before = torch.random.get_rng_state().clone()
    first = create_model(backend="torch", input_dim=2, output_dim=2, hidden_dims=(5,), seed=91)
    after = torch.random.get_rng_state()
    assert torch.equal(before, after)
    second = create_model(backend="torch", input_dim=2, output_dim=2, hidden_dims=(5,), seed=91)
    for left, right in zip(first.network.parameters(), second.network.parameters()):
        assert torch.equal(left, right)


def test_torch_backend_rejects_invalid_device():
    with pytest.raises(ValueError, match="device must be"):
        create_model(backend="torch", input_dim=2, output_dim=2, device="tpu")



def test_torch_backend_rejects_single_logit_classification():
    with pytest.raises(ValueError, match="output_dim >= 2"):
        create_model(backend="torch", input_dim=2, output_dim=1, task="classification")


@pytest.mark.parametrize("labels", [
    np.array([0.0, 1.0]),
    np.array([-1, 1]),
    np.array([0, 2]),
])
def test_torch_evaluate_rejects_invalid_classification_labels(labels):
    model = create_model(backend="torch", input_dim=2, output_dim=2, hidden_dims=(), device="cpu")
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="classification"):
        model.evaluate(X, labels)


def test_torch_evaluate_rejects_non_finite_regression_targets():
    model = create_model(
        backend="torch", input_dim=1, output_dim=1, task="regression",
        hidden_dims=(), device="cpu",
    )
    with pytest.raises(ValueError, match="finite"):
        model.evaluate(np.array([[0.0], [1.0]]), np.array([[0.0], [np.nan]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cpu_model_initialization_preserves_cuda_rng_state():
    before = [state.clone() for state in torch.cuda.get_rng_state_all()]
    create_model(
        backend="torch", input_dim=2, output_dim=2, hidden_dims=(5,),
        seed=17, device="cpu",
    )
    after = torch.cuda.get_rng_state_all()
    assert all(torch.equal(left, right) for left, right in zip(before, after))
