"""Boundary and promotion tests for RID's scalar dtype contract."""
import math
import struct

import pytest

from prototypes.rid_v3.dtype import (
    DType, accumulation_dtype, coerce_scalar, dtype_info, gradient_dtype,
    promote_types, validate_storage_abi,
)


def test_dtype_widths_and_storage_abi():
    validate_storage_abi()
    assert {dtype: dtype_info(dtype).itemsize for dtype in DType} == {
        DType.BOOL: 1, DType.INT32: 4, DType.INT64: 8,
        DType.FLOAT32: 4, DType.FLOAT64: 8,
    }


@pytest.mark.parametrize(
    "dtype,low,high",
    [
        (DType.INT32, -(1 << 31), (1 << 31) - 1),
        (DType.INT64, -(1 << 63), (1 << 63) - 1),
    ],
)
def test_integer_boundaries_and_checked_overflow(dtype, low, high):
    assert coerce_scalar(low, dtype) == low
    assert coerce_scalar(high, dtype) == high
    with pytest.raises(OverflowError):
        coerce_scalar(low - 1, dtype)
    with pytest.raises(OverflowError):
        coerce_scalar(high + 1, dtype)
    with pytest.raises(TypeError):
        coerce_scalar(True, dtype)


def test_bool_conversion_is_strict():
    assert coerce_scalar(True, DType.BOOL) is True
    with pytest.raises(TypeError):
        coerce_scalar(1, DType.BOOL)


def test_float32_rounding_subnormal_nan_inf_and_signed_zero():
    value = coerce_scalar(1.0 / 3.0, DType.FLOAT32)
    assert struct.pack("=f", value) == struct.pack("=f", 1.0 / 3.0)
    assert coerce_scalar(1e-45, DType.FLOAT32) > 0.0
    assert math.copysign(1.0, coerce_scalar(-0.0, DType.FLOAT32)) < 0
    assert math.isnan(coerce_scalar(math.nan, DType.FLOAT32))
    assert coerce_scalar(math.inf, DType.FLOAT32) == math.inf
    assert coerce_scalar(1e100, DType.FLOAT32) == math.inf
    assert coerce_scalar(-1e100, DType.FLOAT32) == -math.inf


def test_promotion_and_accumulation_contract():
    assert promote_types(DType.BOOL, DType.INT32) is DType.INT32
    assert promote_types(DType.INT32, DType.INT64) is DType.INT64
    assert promote_types(DType.BOOL, DType.FLOAT32) is DType.FLOAT32
    assert promote_types(DType.INT32, DType.FLOAT32) is DType.FLOAT64
    assert promote_types(DType.INT64, DType.FLOAT32) is DType.FLOAT64
    assert promote_types(DType.FLOAT32, DType.FLOAT64) is DType.FLOAT64
    assert accumulation_dtype(DType.BOOL) is DType.INT64
    assert accumulation_dtype(DType.INT32) is DType.INT64
    assert accumulation_dtype(DType.INT64) is DType.INT64
    assert accumulation_dtype(DType.FLOAT32) is DType.FLOAT64
    assert accumulation_dtype(DType.FLOAT64) is DType.FLOAT64


def test_gradients_are_floating_only_and_accumulate_in_float64():
    assert gradient_dtype(DType.FLOAT32) is DType.FLOAT64
    assert gradient_dtype(DType.FLOAT64) is DType.FLOAT64
    for dtype in (DType.BOOL, DType.INT32, DType.INT64):
        with pytest.raises(TypeError):
            gradient_dtype(dtype)


def test_tensor_owning_storage_uses_selected_dtype_and_width():
    from prototypes.rid_v3.tensor import Tensor, TensorEngine

    engine = TensorEngine(64)
    values = Tensor.from_flat([1, 2, 3], (3,), engine=engine, dtype=DType.INT32)
    assert values.dtype is DType.INT32
    assert values.to_flat_list() == [1, 2, 3]
    assert engine.memory_snapshot()["persistent"] == 12
    copied = values.copy()
    assert copied.dtype is DType.INT32
    assert copied.to_flat_list() == [1, 2, 3]
    assert engine.memory_snapshot()["persistent"] == 24


def test_tensor_float32_rounding_and_bool_storage():
    from prototypes.rid_v3.tensor import Tensor

    floats = Tensor.from_flat([1.0 / 3.0, -0.0], (2,), dtype=DType.FLOAT32)
    assert floats.dtype is DType.FLOAT32
    assert floats.to_flat_list()[0] == coerce_scalar(1.0 / 3.0, DType.FLOAT32)
    assert math.copysign(1.0, floats.to_flat_list()[1]) < 0
    flags = Tensor.from_flat([True, False, True], (3,), dtype=DType.BOOL)
    assert flags.dtype is DType.BOOL
    assert flags.to_flat_list() == [True, False, True]


def test_discrete_tensors_cannot_require_gradients():
    from prototypes.rid_v3.tensor import Tensor

    for dtype, value in ((DType.BOOL, True), (DType.INT32, 1), (DType.INT64, 1)):
        with pytest.raises(TypeError):
            Tensor.from_flat([value], (1,), dtype=dtype, requires_grad=True)


def test_dtype_memory_limit_uses_physical_width():
    from prototypes.rid_v3.tensor import Tensor, TensorEngine

    engine = TensorEngine(12)
    tensor = Tensor.from_flat([1, 2, 3], (3,), engine=engine, dtype=DType.INT32)
    assert engine.memory_snapshot()["persistent"] == 12
    with pytest.raises(MemoryError):
        Tensor.from_flat([1.0, 2.0], (2,), engine=engine, dtype=DType.FLOAT64)


def test_views_preserve_dtype_and_do_not_double_charge_storage():
    from prototypes.rid_v3.tensor import Tensor, TensorEngine

    engine = TensorEngine(64)
    tensor = Tensor.from_flat([1, 2, 3, 4], (2, 2), dtype=DType.INT64, engine=engine)
    before = engine.memory_snapshot()["persistent"]
    view = tensor[0]
    assert view.dtype is DType.INT64
    assert view.to_flat_list() == [1, 2]
    assert engine.memory_snapshot()["persistent"] == before


def test_float32_and_int64_payload_accounting():
    from prototypes.rid_v3.tensor import Tensor, TensorEngine

    engine = TensorEngine(64)
    floats = Tensor.from_flat([0.5, 1.5], (2,), dtype=DType.FLOAT32, engine=engine)
    assert floats.dtype is DType.FLOAT32
    assert engine.memory_snapshot()["persistent"] == 8
    integers = Tensor.from_flat([1, 2], (2,), dtype=DType.INT64, engine=engine)
    assert integers.dtype is DType.INT64
    assert engine.memory_snapshot()["persistent"] == 24
