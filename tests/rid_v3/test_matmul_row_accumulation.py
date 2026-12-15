"""Conformance for cache-friendly contiguous matrix multiplication."""
import pytest

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.kernels import execute_matmul
from prototypes.rid_v3.ops import matmul, permute_view
from prototypes.rid_v3.tensor import Tensor


@pytest.mark.parametrize(
    "dtype,left_values,right_values",
    [
        (DType.BOOL, [True, False, True, True, True, False], [True, False, True, True, False, True]),
        (DType.INT32, [1, -2, 3, 4, 5, -6], [2, 1, -1, 3, 4, -2]),
        (DType.INT64, [1 << 40, 2, -3, 4, 5, 6], [2, 1, -1, 3, 4, -2]),
        (DType.FLOAT32, [0.25, -2.5, 3.0, 4.5, 5.25, -6.0], [2.0, 1.0, -1.0, 3.0, 4.0, -2.0]),
        (DType.FLOAT64, [0.25, -2.5, 3.0, 4.5, 5.25, -6.0], [2.0, 1.0, -1.0, 3.0, 4.0, -2.0]),
    ],
)
def test_contiguous_matmul_row_accumulation_matches_ordered_scalar_reference(
    dtype, left_values, right_values
):
    left = Tensor.from_flat(left_values, (2, 3), dtype=dtype)
    right = Tensor.from_flat(right_values, (3, 2), dtype=dtype)

    expected = []
    for row in range(2):
        for column in range(2):
            total = 0.0 if dtype in (DType.FLOAT32, DType.FLOAT64) else 0
            for inner in range(3):
                total += (
                    left._read_flat(row * 3 + inner)
                    * right._read_flat(inner * 2 + column)
                )
            expected.append(total)

    actual = list(execute_matmul(left, right, 2, 3, 2))
    assert actual == expected
    result = matmul(left, right)
    assert result.to_flat_list() == expected


def test_contiguous_matmul_handles_zero_inner_dimension():
    left = Tensor.from_flat([], (3, 0), dtype=DType.FLOAT64)
    right = Tensor.from_flat([], (0, 2), dtype=DType.FLOAT64)
    assert list(execute_matmul(left, right, 3, 0, 2)) == [0.0] * 6


def test_strided_matmul_fallback_preserves_logical_results():
    left_base = Tensor.from_flat([1, 4, 2, 5, 3, 6], (3, 2), dtype=DType.FLOAT64)
    right_base = Tensor.from_flat([7, 9, 11, 8, 10, 12], (2, 3), dtype=DType.FLOAT64)
    left = permute_view(left_base, (1, 0))
    right = permute_view(right_base, (1, 0))
    assert not left.is_contiguous
    assert not right.is_contiguous

    expected = []
    for row in range(2):
        for column in range(3):
            total = 0.0
            for inner in range(3):
                total += left._read_flat(row * 3 + inner) * right._read_flat(inner * 2 + column)
            expected.append(total)

    assert list(execute_matmul(left, right, 2, 3, 2)) == expected
