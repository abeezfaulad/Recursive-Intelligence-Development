"""Additional independent IEEE-754 edge qualification for RID v3.

These tests pin observable conversion, overflow, subnormal, and ordered
accumulation behavior using Python scalar arithmetic as the reference.
"""
import math

import pytest

from prototypes.rid_v3 import DType, Tensor, exp, matmul, multiply, sum


def test_float32_subnormal_rounding_and_tie_to_even():
    smallest_subnormal = 2.0 ** -149
    halfway_to_smallest_subnormal = 2.0 ** -150

    stored = Tensor.from_flat(
        [smallest_subnormal, halfway_to_smallest_subnormal, 3.0 * halfway_to_smallest_subnormal],
        (3,),
        dtype=DType.FLOAT32,
    ).to_flat_list()

    assert stored[0] == smallest_subnormal
    assert stored[1] == 0.0
    assert stored[2] == 2.0 * smallest_subnormal


def test_float64_multiply_overflow_materializes_as_infinity():
    left = Tensor.from_flat([1e308], (1,), dtype=DType.FLOAT64)
    right = Tensor.from_flat([2.0], (1,), dtype=DType.FLOAT64)

    result = multiply(left, right)

    assert result.dtype is DType.FLOAT64
    assert result.to_flat_list() == [math.inf]


def test_exponential_finite_overflow_materializes_as_positive_infinity():
    result = exp(Tensor.from_flat([1000.0], (1,), dtype=DType.FLOAT64))

    assert result.to_flat_list() == [math.inf]


def test_sum_preserves_documented_left_to_right_cancellation():
    values = Tensor.from_flat([1e16, 1.0, -1e16], (3,), dtype=DType.FLOAT64)

    result = sum(values)

    assert result.item() == 0.0


def test_matrix_contraction_preserves_left_to_right_cancellation():
    left = Tensor.from_flat([1e16, 1.0, -1e16], (1, 3))
    right = Tensor.from_flat([1.0, 1.0, 1.0], (3, 1))

    result = matmul(left, right)

    assert result.shape == (1, 1)
    assert result.to_flat_list() == [0.0]


def test_matrix_contraction_propagates_invalid_infinity_zero_product():
    left = Tensor.from_flat([math.inf, 1.0], (1, 2))
    right = Tensor.from_flat([0.0, 1.0], (2, 1))

    result = matmul(left, right)

    assert math.isnan(result.to_flat_list()[0])
