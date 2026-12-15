"""Independent public-API dtype promotion and conversion matrix audit.

This file adds conformance tests only; it does not alter tensor production code.
"""
import math

import pytest

from prototypes.rid_v3 import DType, Tensor, add, sum


_CASES = (
    (DType.BOOL, True),
    (DType.INT32, 2),
    (DType.INT64, 2),
    (DType.FLOAT32, 2.25),
    (DType.FLOAT64, 2.25),
)

_EXPECTED_PROMOTION = {
    (DType.BOOL, DType.BOOL): DType.INT64,
    (DType.BOOL, DType.INT32): DType.INT32,
    (DType.BOOL, DType.INT64): DType.INT64,
    (DType.BOOL, DType.FLOAT32): DType.FLOAT32,
    (DType.BOOL, DType.FLOAT64): DType.FLOAT64,
    (DType.INT32, DType.BOOL): DType.INT32,
    (DType.INT32, DType.INT32): DType.INT32,
    (DType.INT32, DType.INT64): DType.INT64,
    (DType.INT32, DType.FLOAT32): DType.FLOAT64,
    (DType.INT32, DType.FLOAT64): DType.FLOAT64,
    (DType.INT64, DType.BOOL): DType.INT64,
    (DType.INT64, DType.INT32): DType.INT64,
    (DType.INT64, DType.INT64): DType.INT64,
    (DType.INT64, DType.FLOAT32): DType.FLOAT64,
    (DType.INT64, DType.FLOAT64): DType.FLOAT64,
    (DType.FLOAT32, DType.BOOL): DType.FLOAT32,
    (DType.FLOAT32, DType.INT32): DType.FLOAT64,
    (DType.FLOAT32, DType.INT64): DType.FLOAT64,
    (DType.FLOAT32, DType.FLOAT32): DType.FLOAT32,
    (DType.FLOAT32, DType.FLOAT64): DType.FLOAT64,
    (DType.FLOAT64, DType.BOOL): DType.FLOAT64,
    (DType.FLOAT64, DType.INT32): DType.FLOAT64,
    (DType.FLOAT64, DType.INT64): DType.FLOAT64,
    (DType.FLOAT64, DType.FLOAT32): DType.FLOAT64,
    (DType.FLOAT64, DType.FLOAT64): DType.FLOAT64,
}


@pytest.mark.parametrize(
    ("left_dtype", "left_value", "right_dtype", "right_value"),
    [
        (left_dtype, left_value, right_dtype, right_value)
        for left_dtype, left_value in _CASES
        for right_dtype, right_value in _CASES
    ],
)
def test_public_add_dtype_promotion_is_complete_and_order_independent(
    left_dtype, left_value, right_dtype, right_value
):
    left = Tensor.from_flat([left_value], (1,), dtype=left_dtype)
    right = Tensor.from_flat([right_value], (1,), dtype=right_dtype)

    result = add(left, right)

    assert result.dtype is _EXPECTED_PROMOTION[left_dtype, right_dtype]
    assert result.dtype is _EXPECTED_PROMOTION[right_dtype, left_dtype]


@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [
        (DType.BOOL, [True, False, True], 2),
        (DType.INT32, [2, 3, 4], 9),
        (DType.INT64, [2, 3, 4], 9),
        (DType.FLOAT32, [2.25, 3.5, 4.0], 9.75),
        (DType.FLOAT64, [2.25, 3.5, 4.0], 9.75),
    ],
)
def test_public_sum_uses_widened_accumulation_dtype(dtype, values, expected):
    result = sum(Tensor.from_flat(values, (len(values),), dtype=dtype))

    expected_dtype = DType.FLOAT64 if dtype in (DType.FLOAT32, DType.FLOAT64) else DType.INT64
    assert result.dtype is expected_dtype
    assert result.item() == expected


def test_float32_storage_obeys_binary32_overflow_and_underflow():
    stored = Tensor.from_flat([1e100, 1e-100], (2,), dtype=DType.FLOAT32)

    values = stored.to_flat_list()
    assert math.isinf(values[0]) and values[0] > 0
    assert values[1] == 0.0


def test_float32_elementwise_overflow_materializes_as_positive_infinity():
    large = Tensor.from_flat([3e38], (1,), dtype=DType.FLOAT32)

    result = add(large, large)

    assert result.dtype is DType.FLOAT32
    value = result.to_flat_list()[0]
    assert math.isinf(value) and value > 0


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (DType.BOOL, 1),
        (DType.INT32, True),
        (DType.INT64, False),
        (DType.FLOAT32, True),
        (DType.FLOAT64, False),
    ],
)
def test_public_tensor_constructor_rejects_boolean_numeric_coercion(dtype, value):
    with pytest.raises(TypeError):
        Tensor.from_flat([value], (1,), dtype=dtype)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        (DType.INT32, 1 << 31),
        (DType.INT32, -(1 << 31) - 1),
        (DType.INT64, 1 << 63),
        (DType.INT64, -(1 << 63) - 1),
    ],
)
def test_public_tensor_constructor_rejects_integer_overflow(dtype, value):
    with pytest.raises(OverflowError):
        Tensor.from_flat([value], (1,), dtype=dtype)
