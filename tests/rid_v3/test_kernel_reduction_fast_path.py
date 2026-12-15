"""Conformance tests for contiguous reduction and dot-product fast paths."""
from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.ops import dot, matmul, permute_view, sum as tensor_sum
from prototypes.rid_v3.tensor import Tensor


def test_last_axis_contiguous_reduction_matches_expected_left_to_right_values():
    values = Tensor.from_flat(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), dtype=DType.FLOAT64
    )
    assert tensor_sum(values, axis=1).to_flat_list() == [6.0, 15.0]
    assert tensor_sum(values, axis=1, keepdims=True).to_flat_list() == [6.0, 15.0]


def test_last_axis_fast_path_handles_offset_contiguous_view():
    base = Tensor.from_flat(
        [99, 1, 2, 3, 4, 5, 6, 88], (8,), dtype=DType.INT32
    )
    view = base[1:7]
    assert view.is_contiguous
    assert tensor_sum(view).item() == 21


def test_noncontiguous_reduction_fallback_preserves_logical_axis_order():
    values = Tensor.from_flat(
        [1, 2, 3, 4, 5, 6], (2, 3), dtype=DType.INT32
    )
    transposed = permute_view(values, (1, 0))
    assert not transposed.is_contiguous
    assert tensor_sum(transposed, axis=1).to_flat_list() == [5, 7, 9]


def test_contiguous_dot_fast_path_preserves_float_accumulation_order():
    left = Tensor.from_flat([1.0e16, 1.0, -1.0e16], (3,), dtype=DType.FLOAT64)
    right = Tensor.from_flat([1.0, 1.0, 1.0], (3,), dtype=DType.FLOAT64)
    assert dot(left, right).item() == 0.0


def test_contiguous_dot_fast_path_supports_boolean_and_integer_inputs():
    left = Tensor.from_flat([True, False, True], (3,), dtype=DType.BOOL)
    right = Tensor.from_flat([3, 5, 7], (3,), dtype=DType.INT32)
    assert dot(left, right).item() == 10


def test_contiguous_rank_two_matmul_fast_path_matches_reference_result():
    left = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3), dtype=DType.FLOAT64)
    right = Tensor.from_flat([7, 8, 9, 10, 11, 12], (3, 2), dtype=DType.FLOAT64)
    assert matmul(left, right).to_flat_list() == [58.0, 64.0, 139.0, 154.0]


def test_contiguous_matmul_fast_path_respects_nonzero_storage_offsets():
    left_owner = Tensor.from_flat(
        [99, 99, 99, 99, 1, 2, 3, 4], (2, 2, 2), dtype=DType.INT32
    )
    left = left_owner[1]
    right = Tensor.from_flat([5, 6, 7, 8], (2, 2), dtype=DType.INT32)
    assert left.is_contiguous
    assert left.storage_offset == 4
    assert matmul(left, right).to_flat_list() == [19, 22, 43, 50]


def test_noncontiguous_matmul_fallback_preserves_logical_values():
    source = Tensor.from_flat([1, 3, 2, 4], (2, 2), dtype=DType.INT32)
    transposed = permute_view(source, (1, 0))
    identity = Tensor.from_flat([1, 0, 0, 1], (2, 2), dtype=DType.INT32)
    assert not transposed.is_contiguous
    assert matmul(transposed, identity).to_flat_list() == [1, 2, 3, 4]


def test_matmul_with_zero_inner_dimension_returns_typed_zeros():
    left = Tensor.from_flat([], (2, 0), dtype=DType.INT32)
    right = Tensor.from_flat([], (0, 3), dtype=DType.INT32)
    result = matmul(left, right)
    assert result.shape == (2, 3)
    assert result.dtype is DType.INT64
    assert result.to_flat_list() == [0, 0, 0, 0, 0, 0]
