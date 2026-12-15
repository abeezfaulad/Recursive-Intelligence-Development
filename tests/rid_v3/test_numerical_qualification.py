"""Adversarial numerical-semantics qualification for the RID v3 CPU reference engine.

These tests document representational boundaries and deterministic accumulation
behavior. They do not claim correctly-rounded or compensated summation.
"""
import math

import pytest

from prototypes.rid_v3.dtype import DType, coerce_scalar
from prototypes.rid_v3.ops import add, divide, dot, exp, sum as tensor_sum
from prototypes.rid_v3.tensor import Tensor


def make(values, shape, dtype, *, requires_grad=False):
    return Tensor.from_flat(
        values, shape, dtype=dtype, requires_grad=requires_grad
    )


def test_float32_overflow_underflow_and_subnormal_rounding():
    smallest_subnormal = math.ldexp(1.0, -149)
    half_smallest_subnormal = math.ldexp(1.0, -150)

    assert coerce_scalar(smallest_subnormal, DType.FLOAT32) == smallest_subnormal
    assert coerce_scalar(half_smallest_subnormal, DType.FLOAT32) == 0.0
    assert math.isinf(coerce_scalar(3.5e38, DType.FLOAT32))
    assert math.copysign(1.0, coerce_scalar(-0.0, DType.FLOAT32)) == -1.0


def test_float64_rejects_python_integer_outside_float_conversion_range():
    with pytest.raises(OverflowError):
        coerce_scalar(10**1000, DType.FLOAT64)


def test_exponential_overflow_is_ieee_positive_infinity():
    values = make([709.0, 710.0], (2,), DType.FLOAT64)
    result = exp(values)
    assert math.isfinite(result.at(0))
    assert result.at(0) > 0.0
    assert result.at(1) == math.inf

    narrow = exp(make([88.0, 89.0], (2,), DType.FLOAT32))
    assert narrow.dtype is DType.FLOAT32
    assert math.isfinite(narrow.at(0))
    assert narrow.at(1) == math.inf


def test_float64_reduction_and_dot_are_deterministic_left_to_right_not_compensated():
    values = make([1.0e16, 1.0, -1.0e16], (3,), DType.FLOAT64)
    ones = make([1.0, 1.0, 1.0], (3,), DType.FLOAT64)

    assert tensor_sum(values).item() == 0.0
    assert dot(values, ones).item() == 0.0


def test_mixed_int64_float32_addition_promotes_to_float64_with_expected_precision_limit():
    integer = make([(1 << 53) + 1], (1,), DType.INT64)
    floating = make([0.0], (1,), DType.FLOAT32)

    result = add(integer, floating)
    assert result.dtype is DType.FLOAT64
    assert result.to_flat_list()[0] == float((1 << 53) + 1)
    assert result.to_flat_list()[0] == float(1 << 53)


def test_division_gradient_handles_denominator_square_overflow():
    numerator = make([1.0], (1,), DType.FLOAT64, requires_grad=True)
    denominator = make([1.0e-200], (1,), DType.FLOAT64, requires_grad=True)

    output = divide(numerator, denominator)
    assert output.to_flat_list()[0] == 1.0e200
    tensor_sum(output).backward()

    assert numerator.grad.to_flat_list() == [1.0e200]
    assert denominator.grad.to_flat_list() == [-math.inf]


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_division_rejects_both_signed_zero_divisors(zero):
    numerator = make([1.0], (1,), DType.FLOAT64)
    denominator = make([zero], (1,), DType.FLOAT64)

    with pytest.raises(ZeroDivisionError):
        divide(numerator, denominator)
