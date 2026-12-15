"""Conformance tests for the RID v3 kernel dispatch boundary."""
import pytest

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.kernels import (
    backend_info, execute_binary, execute_unary, get_backend,
)
from prototypes.rid_v3.ops import add, exp, negate
from prototypes.rid_v3.tensor import Tensor
from prototypes.rid_v3.ops import permute_view


def make(values, shape, dtype=DType.FLOAT64, engine=None):
    return Tensor.from_flat(values, shape, dtype=dtype, engine=engine)


def test_reference_backend_declares_deterministic_cpu_capabilities():
    backend = get_backend("cpu")
    assert backend.name == "rid-cpu-reference"
    assert backend.capabilities.device == "cpu"
    assert backend.capabilities.supports_strided_reads
    assert backend.capabilities.supports_all_rid_dtypes
    assert backend.capabilities.deterministic
    assert backend_info() == {
        "name": "rid-cpu-reference",
        "device": "cpu",
        "supports_strided_reads": True,
        "supports_all_rid_dtypes": True,
        "deterministic": True,
    }


def test_binary_and_unary_dispatch_cover_all_scalar_dtypes():
    cases = [
        (DType.BOOL, [True, False], [False, True], DType.INT64, [1, 1]),
        (DType.INT32, [2, 3], [4, 5], DType.INT32, [6, 8]),
        (DType.INT64, [2, 3], [4, 5], DType.INT64, [6, 8]),
        (DType.FLOAT32, [0.5, 1.5], [1.5, 2.5], DType.FLOAT32, [2.0, 4.0]),
        (DType.FLOAT64, [0.5, 1.5], [1.5, 2.5], DType.FLOAT64, [2.0, 4.0]),
    ]
    for dtype, left_values, right_values, output_dtype, expected in cases:
        left = make(left_values, (2,), dtype)
        right = make(right_values, (2,), dtype)
        result = add(left, right)
        assert result.dtype is output_dtype
        assert result.to_flat_list() == expected
        dispatched = list(execute_binary(left, right, lambda a, b: a + b))
        assert dispatched == [a + b for a, b in zip(left_values, right_values)]


def test_dispatch_reads_noncontiguous_views_in_logical_order():
    source = make([1, 2, 3, 4, 5, 6], (2, 3), DType.INT32)
    transposed = permute_view(source, (1, 0))
    assert not transposed.is_contiguous
    doubled = add(transposed, transposed)
    assert doubled.shape == (3, 2)
    assert doubled.dtype is DType.INT32
    assert doubled.to_flat_list() == [2, 8, 4, 10, 6, 12]


def test_unary_dispatch_preserves_existing_operation_semantics():
    values = make([1.0, 2.0], (2,), DType.FLOAT32)
    assert exp(values).dtype is DType.FLOAT32
    assert exp(values).to_flat_list() == pytest.approx([2.7182817, 7.389056])
    integers = make([2, -3], (2,), DType.INT32)
    assert negate(integers).dtype is DType.INT32
    assert negate(integers).to_flat_list() == [-2, 3]
    assert list(execute_unary(integers, lambda value: value * value)) == [4, 9]


def test_reference_binary_kernel_rejects_shape_and_engine_mismatch():
    left = make([1, 2], (2,))
    wrong_shape = make([1, 2], (1, 2))
    with pytest.raises(ValueError, match="equal logical shapes"):
        list(get_backend().binary(left, wrong_shape, lambda a, b: a + b))

    from prototypes.rid_v3.tensor import TensorEngine

    engine_a = TensorEngine(memory_limit_bytes=1024)
    engine_b = TensorEngine(memory_limit_bytes=1024)
    a = make([1], (1,), engine=engine_a)
    b = make([1], (1,), engine=engine_b)
    with pytest.raises(ValueError, match="share a TensorEngine"):
        list(get_backend().binary(a, b, lambda x, y: x + y))


def test_dispatch_rejects_unsupported_devices():
    with pytest.raises(ValueError, match="no RID kernel backend"):
        get_backend("cuda")
