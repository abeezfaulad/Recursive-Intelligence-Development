"""Tests for RID's backend contract and registry."""
from dataclasses import dataclass

import pytest

from rid.nn import (
    BackendCapabilities,
    available_backends,
    create_model,
    get_backend,
    register_backend,
)


def test_numpy_backend_is_registered_lazily_and_creates_model():
    assert "numpy" in available_backends()
    model = create_model(backend="numpy", input_dim=2, output_dim=2, hidden_dims=(4,))
    assert model.__class__.__name__ == "RIDModel"


def test_numpy_backend_is_the_default():
    model = create_model(input_dim=2, output_dim=1, task="regression")
    assert model.task == "regression"


def test_unknown_backend_has_actionable_error():
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("missing-backend")


def test_custom_backend_can_be_registered_and_used():
    @dataclass
    class FakeBackend:
        name: str = "test-fake"
        capabilities: BackendCapabilities = BackendCapabilities(devices=("cpu", "test"))
        def create_model(self, **kwargs):
            return {"backend": self.name, "config": kwargs}

    backend = FakeBackend()
    register_backend(backend)
    try:
        result = create_model(backend="test-fake", width=7)
        assert result == {"backend": "test-fake", "config": {"width": 7}}
        assert get_backend("test-fake") is backend
    finally:
        # The registry is intentionally process-global; restore test isolation.
        from rid.nn.backend import _REGISTRY, _LOCK
        with _LOCK:
            _REGISTRY.pop("test-fake", None)


def test_duplicate_backend_registration_is_rejected():
    @dataclass
    class FakeBackend:
        name: str = "test-duplicate"
        capabilities: BackendCapabilities = BackendCapabilities()
        def create_model(self, **kwargs):
            return kwargs

    backend = FakeBackend()
    register_backend(backend)
    try:
        with pytest.raises(ValueError, match="already registered"):
            register_backend(backend)
    finally:
        from rid.nn.backend import _REGISTRY, _LOCK
        with _LOCK:
            _REGISTRY.pop("test-duplicate", None)


def test_backend_contract_rejects_invalid_capabilities():
    class InvalidBackend:
        name = "invalid"
        capabilities = {}
        def create_model(self, **kwargs):
            return kwargs

    with pytest.raises(TypeError, match="BackendCapabilities"):
        register_backend(InvalidBackend())
