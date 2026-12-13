"""Tests for transparent RID v3 CPU reference operations."""

import sys

import pytest

from prototypes.rid_v3.ops import add, matmul, multiply
from prototypes.rid_v3.tensor import Tensor


def test_elementwise_addition():
    left = Tensor.from_flat([1.0, -2.0, 3.5], (3,))
    right = Tensor.from_flat([4.0, 5.0, -0.5], (3,))

    result = add(left, right)

    assert result.shape == (3,)
    assert result.to_flat_list() == [5.0, 3.0, 3.0]
    assert left.to_flat_list() == [1.0, -2.0, 3.5]
    assert right.to_flat_list() == [4.0, 5.0, -0.5]


def test_elementwise_multiplication():
    left = Tensor.from_flat([1.0, -2.0, 3.5], (3,))
    right = Tensor.from_flat([4.0, 5.0, -0.5], (3,))

    result = multiply(left, right)

    assert result.to_flat_list() == [4.0, -10.0, -1.75]


def test_elementwise_operations_require_equal_shapes():
    left = Tensor.from_flat([1.0, 2.0], (2,))
    right = Tensor.from_flat([1.0, 2.0], (1, 2))

    with pytest.raises(ValueError, match="equal shapes"):
        add(left, right)
    with pytest.raises(ValueError, match="equal shapes"):
        multiply(left, right)


def test_elementwise_operations_reject_non_tensors():
    tensor = Tensor.from_flat([1.0], (1,))

    with pytest.raises(TypeError):
        add(tensor, [1.0])
    with pytest.raises(TypeError):
        multiply(None, tensor)


def test_matrix_multiplication():
    left = Tensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2))
    right = Tensor.from_flat([5.0, 6.0, 7.0, 8.0], (2, 2))

    result = matmul(left, right)

    assert result.shape == (2, 2)
    assert result.to_flat_list() == [19.0, 22.0, 43.0, 50.0]


def test_matrix_multiplication_rectangular():
    left = Tensor.from_flat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
    right = Tensor.from_flat([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], (3, 2))

    result = matmul(left, right)

    assert result.shape == (2, 2)
    assert result.to_flat_list() == [58.0, 64.0, 139.0, 154.0]


def test_matrix_multiplication_zero_inner_dimension():
    left = Tensor.from_flat([], (2, 0))
    right = Tensor.from_flat([], (0, 3))

    result = matmul(left, right)

    assert result.shape == (2, 3)
    assert result.to_flat_list() == [0.0] * 6


def test_matrix_multiplication_checks_output_overflow_before_allocation():
    left = Tensor.from_flat([], (sys.maxsize, 0))
    right = Tensor.from_flat([], (0, 2))

    with pytest.raises(OverflowError):
        matmul(left, right)


def test_matrix_multiplication_rejects_invalid_ranks_and_dimensions():
    matrix = Tensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2))
    vector = Tensor.from_flat([1.0, 2.0], (2,))
    incompatible = Tensor.from_flat([1.0, 2.0, 3.0], (3, 1))

    with pytest.raises(ValueError, match="rank-two"):
        matmul(matrix, vector)
    with pytest.raises(ValueError, match="inner dimensions"):
        matmul(matrix, incompatible)


def test_matrix_multiplication_rejects_non_tensors():
    matrix = Tensor.from_flat([1.0], (1, 1))

    with pytest.raises(TypeError):
        matmul(matrix, [[1.0]])
