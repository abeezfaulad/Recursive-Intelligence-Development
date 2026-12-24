"""Backend registration and optional vectorized CPU kernel qualification."""
import pytest

from rid_v3 import DType, TensorEngine, dot, matmul
from rid_v3.kernels import (
    available_backends, enable_numpy_backend, get_backend, select_backend,
)


def test_reference_backend_is_default_and_backend_selection_is_reversible():
    previous = select_backend("reference")
    try:
        assert get_backend().name == "rid-cpu-reference"
        assert "reference" in available_backends()
        with pytest.raises(ValueError, match="unknown"):
            select_backend("missing-backend")
    finally:
        select_backend(previous)


def test_optional_numpy_backend_matches_reference_for_dense_float_kernels():
    pytest.importorskip("numpy")
    engine = TensorEngine(8_000_000)
    left = engine.tensor(
        [0.25, -1.0, 2.5, 3.0, 4.0, 0.5], (2, 3), dtype=DType.FLOAT64,
    )
    right = engine.tensor(
        [1.0, 2.0, 0.5, -2.0, 3.0, 1.5], (3, 2), dtype=DType.FLOAT64,
    )
    vector_left = engine.tensor([1.5, -2.0, 4.0], (3,))
    vector_right = engine.tensor([2.0, 0.25, -1.0], (3,))

    select_backend("reference")
    expected_matrix = matmul(left, right).to_flat_list()
    expected_dot = dot(vector_left, vector_right).item()

    previous = enable_numpy_backend()
    try:
        assert get_backend().name == "rid-cpu-numpy"
        actual_matrix = matmul(left, right).to_flat_list()
        actual_dot = dot(vector_left, vector_right).item()
        assert actual_matrix == pytest.approx(expected_matrix, rel=1e-12, abs=1e-12)
        assert actual_dot == pytest.approx(expected_dot, rel=1e-12, abs=1e-12)
    finally:
        select_backend(previous)


def test_optional_numpy_backend_handles_strided_views():
    pytest.importorskip("numpy")
    engine = TensorEngine(8_000_000)
    left = engine.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2),
    ).transpose()
    right = engine.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2),
    )
    select_backend("reference")
    expected = matmul(left, right).to_flat_list()
    previous = enable_numpy_backend()
    try:
        assert matmul(left, right).to_flat_list() == pytest.approx(expected)
    finally:
        select_backend(previous)


def test_optional_numpy_backend_keeps_integer_matmul_exact():
    pytest.importorskip("numpy")
    engine = TensorEngine(8_000_000)
    left = engine.tensor([2**31 - 1, 2**31 - 1], (1, 2), dtype=DType.INT32)
    right = engine.tensor([2, 2], (2, 1), dtype=DType.INT32)
    expected = matmul(left, right).to_flat_list()
    previous = enable_numpy_backend()
    try:
        assert matmul(left, right).to_flat_list() == expected
    finally:
        select_backend(previous)
