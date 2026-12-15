"""Regression tests for cached dtype conversion in owning array storage."""

import math

import pytest

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.storage_comparison import ArrayStorage


@pytest.mark.parametrize(
    "dtype,values,expected",
    [
        (DType.BOOL, [True, False, True], [True, False, True]),
        (DType.INT32, [-(1 << 31), 0, (1 << 31) - 1], [-(1 << 31), 0, (1 << 31) - 1]),
        (DType.INT64, [-(1 << 63), 0, (1 << 63) - 1], [-(1 << 63), 0, (1 << 63) - 1]),
        (DType.FLOAT32, [1.0 / 3.0, -0.0], [pytest.approx(1.0 / 3.0), -0.0]),
        (DType.FLOAT64, [1.0 / 3.0, -0.0], [1.0 / 3.0, -0.0]),
    ],
)
def test_array_storage_cached_conversion_preserves_dtype_values(dtype, values, expected):
    storage = ArrayStorage(iter(values), dtype=dtype)
    assert storage.to_list() == expected
    assert storage.memory_bytes == len(values) * {
        DType.BOOL: 1,
        DType.INT32: 4,
        DType.INT64: 8,
        DType.FLOAT32: 4,
        DType.FLOAT64: 8,
    }[dtype]


@pytest.mark.parametrize(
    "dtype,values,error",
    [
        (DType.BOOL, [True, 1], TypeError),
        (DType.INT32, [1, True], TypeError),
        (DType.INT64, [1, 1 << 63], OverflowError),
        (DType.FLOAT32, [1.0, "2.0"], TypeError),
        (DType.FLOAT64, [1.0, object()], TypeError),
    ],
)
def test_array_storage_cached_conversion_preserves_indexed_errors(dtype, values, error):
    with pytest.raises(error, match="flat index 1"):
        ArrayStorage(values, dtype=dtype)


def test_array_storage_write_uses_cached_dtype_contract():
    storage = ArrayStorage([1.0, 2.0], dtype=DType.FLOAT32)
    storage.write(1, 1.0 / 3.0)
    assert storage.read(1) == pytest.approx(1.0 / 3.0)
    with pytest.raises(TypeError, match="flat index 1"):
        storage.write(1, "invalid")


def test_float32_cached_conversion_preserves_overflow_and_nonfinite_values():
    storage = ArrayStorage([math.inf, -math.inf, math.nan, 1e100], dtype=DType.FLOAT32)
    values = storage.to_list()
    assert values[0] == math.inf
    assert values[1] == -math.inf
    assert math.isnan(values[2])
    assert values[3] == math.inf



def test_float64_native_float_fast_path_preserves_signed_zero_and_nonfinite_values():
    values = [-0.0, math.inf, -math.inf, math.nan]
    storage = ArrayStorage(values, dtype=DType.FLOAT64)
    result = storage.to_list()
    assert math.copysign(1.0, result[0]) == -1.0
    assert result[1] == math.inf
    assert result[2] == -math.inf
    assert math.isnan(result[3])
