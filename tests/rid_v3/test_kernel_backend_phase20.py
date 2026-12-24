"""Qualification for dependency-free RID CPU backend registration and dispatch."""
from pathlib import Path

import pytest

if Path(__file__).parent.name == "rid_v3":
    pytest.skip("installed-package-only qualification", allow_module_level=True)

from rid_v3 import TensorEngine, dot, matmul
from rid_v3.kernels import (
    KernelCapabilities, ReferenceCPUBackend, available_backends,
    get_backend, register_backend, select_backend,
)


class _ReferenceBackendAdapter(ReferenceCPUBackend):
    @property
    def name(self):
        return "test-reference-adapter"


def test_reference_backend_is_default_and_registry_is_discoverable():
    previous = select_backend("reference")
    try:
        assert get_backend().name == "rid-cpu-reference"
        assert "reference" in available_backends()
        with pytest.raises(ValueError, match="unknown"):
            select_backend("missing-backend")
    finally:
        select_backend(previous)


def test_backend_registration_selection_and_numeric_dispatch():
    backend = _ReferenceBackendAdapter()
    register_backend("test-reference-adapter", backend, replace=True)
    engine = TensorEngine(8_000_000)
    left = engine.tensor([1.0, 2.0, 3.0, 4.0], (2, 2))
    right = engine.tensor([2.0, 0.0, 1.0, 2.0], (2, 2))
    vector_left = engine.tensor([1.0, 2.0, 3.0], (3,))
    vector_right = engine.tensor([2.0, 0.5, -1.0], (3,))

    previous = select_backend("reference")
    expected_matrix = matmul(left, right).to_flat_list()
    expected_dot = dot(vector_left, vector_right).item()
    try:
        assert select_backend("test-reference-adapter") == "reference"
        assert get_backend().name == "test-reference-adapter"
        assert matmul(left, right).to_flat_list() == expected_matrix
        assert dot(vector_left, vector_right).item() == expected_dot
        assert get_backend().capabilities == KernelCapabilities(
            "cpu", True, True, True,
        )
        with pytest.raises(ValueError, match="already registered"):
            register_backend("test-reference-adapter", backend)
    finally:
        select_backend(previous)


def test_registry_rejects_invalid_backend_contracts():
    with pytest.raises(TypeError, match="protocol"):
        register_backend("broken", object())


def test_backend_context_is_nested_and_restores_after_exceptions():
    from rid_v3.kernels import use_backend

    register_backend(
        "test-reference-adapter", _ReferenceBackendAdapter(), replace=True,
    )
    select_backend("reference")
    with pytest.raises(RuntimeError, match="sentinel"):
        with use_backend("test-reference-adapter") as selected:
            assert selected.name == "test-reference-adapter"
            assert get_backend().name == "test-reference-adapter"
            with use_backend("reference"):
                assert get_backend().name == "rid-cpu-reference"
            assert get_backend().name == "test-reference-adapter"
            raise RuntimeError("sentinel")
    assert get_backend().name == "rid-cpu-reference"


def test_backend_selection_is_isolated_by_context_copy():
    from contextvars import copy_context

    register_backend(
        "test-reference-adapter", _ReferenceBackendAdapter(), replace=True,
    )
    select_backend("reference")
    isolated = copy_context()
    isolated.run(select_backend, "test-reference-adapter")
    assert isolated.run(lambda: get_backend().name) == "test-reference-adapter"
    assert get_backend().name == "rid-cpu-reference"


def test_registry_requires_name_to_match_backend_identity():
    backend = _ReferenceBackendAdapter()
    with pytest.raises(ValueError, match="match backend.name"):
        register_backend("different-name", backend)
