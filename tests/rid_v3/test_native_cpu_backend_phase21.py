"""Qualification for the optional RID-owned native C CPU backend."""
from pathlib import Path

import pytest

if Path(__file__).parent.name == "rid_v3":
    pytest.skip("installed-package-only qualification", allow_module_level=True)

from rid_v3 import DType, TensorEngine, dot, matmul, transpose
from rid_v3.kernels import enable_native_backend, get_backend, select_backend


def _enable_native_or_skip():
    try:
        previous = enable_native_backend()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    return previous


def test_native_float_dot_and_matmul_match_reference_backend():
    engine = TensorEngine(16_000_000)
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
    previous = _enable_native_or_skip()
    try:
        assert get_backend().name == "native"
        assert matmul(left, right).to_flat_list() == pytest.approx(
            expected_matrix, rel=1e-12, abs=1e-12,
        )
        assert dot(vector_left, vector_right).item() == pytest.approx(
            expected_dot, rel=1e-12, abs=1e-12,
        )
    finally:
        select_backend(previous)


def test_native_backend_handles_strided_views_and_float32():
    engine = TensorEngine(16_000_000)
    left = engine.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2), dtype=DType.FLOAT32,
    )
    left = transpose(left)
    right = engine.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2), dtype=DType.FLOAT32,
    )
    select_backend("reference")
    expected = matmul(left, right).to_flat_list()
    previous = _enable_native_or_skip()
    try:
        assert matmul(left, right).to_flat_list() == pytest.approx(
            expected, rel=1e-6, abs=1e-6,
        )
    finally:
        select_backend(previous)


def test_native_backend_preserves_exact_integer_fallback():
    engine = TensorEngine(8_000_000)
    left = engine.tensor([2**31 - 1, 2**31 - 1], (1, 2), dtype=DType.INT32)
    right = engine.tensor([2, 2], (2, 1), dtype=DType.INT32)
    select_backend("reference")
    expected = matmul(left, right).to_flat_list()
    previous = _enable_native_or_skip()
    try:
        assert matmul(left, right).to_flat_list() == expected
    finally:
        select_backend(previous)


def test_native_extension_rejects_invalid_sequence_shapes():
    pytest.importorskip("rid_v3._native_cpu")
    from rid_v3 import _native_cpu

    with pytest.raises(ValueError, match="equal lengths"):
        _native_cpu.dot([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="expected"):
        _native_cpu.matmul([1.0], [1.0], 2, 1, 1)
