"""Conformance tests for bounded-scratch contiguous matrix kernels."""

from prototypes.rid_v3.linalg import matmul as batched_matmul
from prototypes.rid_v3.ops import matmul as matrix_matmul
from prototypes.rid_v3.tensor import Tensor


def _rank_two_reference(left, right, rows, inner, columns):
    values = []
    for row in range(rows):
        for column in range(columns):
            total = 0.0
            for index in range(inner):
                total += left[row * inner + index] * right[index * columns + column]
            values.append(total)
    return values


def test_rank_two_contiguous_kernel_preserves_order_across_column_tile_boundary():
    rows, inner, columns = 2, 3, 257
    left_values = [float((index * 3) % 11 - 5) for index in range(rows * inner)]
    right_values = [
        float((index * 5) % 17 - 8) for index in range(inner * columns)
    ]
    left = Tensor.from_flat(left_values, (rows, inner))
    right = Tensor.from_flat(right_values, (inner, columns))

    result = matrix_matmul(left, right)

    assert result.shape == (rows, columns)
    assert result.to_flat_list() == _rank_two_reference(
        left_values, right_values, rows, inner, columns
    )


def test_batched_contiguous_kernel_preserves_order_across_column_tile_boundary():
    batch, rows, inner, columns = 2, 2, 3, 257
    left_shape = (batch, rows, inner)
    right_shape = (batch, inner, columns)
    left_values = [
        float((index * 3) % 11 - 5) for index in range(batch * rows * inner)
    ]
    right_values = [
        float((index * 5) % 17 - 8) for index in range(batch * inner * columns)
    ]
    left = Tensor.from_flat(left_values, left_shape)
    right = Tensor.from_flat(right_values, right_shape)

    result = batched_matmul(left, right)

    expected = []
    for batch_index in range(batch):
        left_batch = left_values[batch_index * rows * inner:(batch_index + 1) * rows * inner]
        right_batch = right_values[batch_index * inner * columns:(batch_index + 1) * inner * columns]
        expected.extend(
            _rank_two_reference(left_batch, right_batch, rows, inner, columns)
        )
    assert result.shape == (batch, rows, columns)
    assert result.to_flat_list() == expected
