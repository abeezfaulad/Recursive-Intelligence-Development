"""RID-owned scalar dtype contracts for the native tensor engine."""
from __future__ import annotations

import array
import math
import struct
from dataclasses import dataclass
from enum import Enum


class DType(str, Enum):
    BOOL = "bool"
    INT32 = "int32"
    INT64 = "int64"
    FLOAT32 = "float32"
    FLOAT64 = "float64"


@dataclass(frozen=True, slots=True)
class DTypeInfo:
    dtype: DType
    itemsize: int
    array_typecode: str
    kind: str
    minimum: int | None = None
    maximum: int | None = None


_DTYPE_INFO = {
    DType.BOOL: DTypeInfo(DType.BOOL, 1, "B", "bool", 0, 1),
    DType.INT32: DTypeInfo(DType.INT32, 4, "i", "integer", -(1 << 31), (1 << 31) - 1),
    DType.INT64: DTypeInfo(DType.INT64, 8, "q", "integer", -(1 << 63), (1 << 63) - 1),
    DType.FLOAT32: DTypeInfo(DType.FLOAT32, 4, "f", "float"),
    DType.FLOAT64: DTypeInfo(DType.FLOAT64, 8, "d", "float"),
}


def dtype_info(dtype: DType | str) -> DTypeInfo:
    try:
        normalized = dtype if isinstance(dtype, DType) else DType(dtype)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"unsupported RID dtype: {dtype!r}") from exc
    return _DTYPE_INFO[normalized]


def validate_storage_abi() -> None:
    for dtype, info in _DTYPE_INFO.items():
        actual = array.array(info.array_typecode).itemsize
        if actual != info.itemsize:
            raise RuntimeError(
                f"{dtype.value} requires {info.itemsize}-byte array storage; "
                f"this platform provides {actual}"
            )
    if struct.calcsize("=f") != 4 or struct.calcsize("=d") != 8:
        raise RuntimeError("RID float storage requires IEEE binary32 and binary64 widths")


def promote_types(left: DType | str, right: DType | str) -> DType:
    """Precision-conscious common arithmetic dtype."""
    a, b = dtype_info(left).dtype, dtype_info(right).dtype
    if a is b:
        return DType.INT64 if a is DType.BOOL else a
    if DType.FLOAT64 in (a, b):
        return DType.FLOAT64
    if DType.FLOAT32 in (a, b):
        other = b if a is DType.FLOAT32 else a
        return DType.FLOAT32 if other is DType.BOOL else DType.FLOAT64
    if DType.INT64 in (a, b):
        return DType.INT64
    if DType.INT32 in (a, b):
        return DType.INT32
    return DType.BOOL


def accumulation_dtype(dtype: DType | str) -> DType:
    info = dtype_info(dtype)
    if info.kind == "bool" or info.dtype is DType.INT32:
        return DType.INT64
    if info.kind == "integer":
        return DType.INT64
    return DType.FLOAT64


def gradient_dtype(dtype: DType | str) -> DType:
    info = dtype_info(dtype)
    if info.kind != "float":
        raise TypeError(f"gradients are only defined for floating tensors, not {info.dtype.value}")
    return DType.FLOAT64


def _coerce_scalar_with_info(value: object, info: DTypeInfo, *, index: int = 0):
    """Convert using pre-resolved dtype metadata for hot storage-construction loops."""
    if info.kind == "bool":
        if type(value) is not bool:
            raise TypeError(f"bool value at flat index {index} must be bool")
        return value
    if info.kind == "integer":
        if type(value) is not int:
            raise TypeError(f"{info.dtype.value} value at flat index {index} must be int, not bool")
        if value < info.minimum or value > info.maximum:
            raise OverflowError(
                f"value {value} at flat index {index} is outside {info.dtype.value} range"
            )
        return value
    if info.dtype is DType.FLOAT64 and type(value) is float:
        # Python floats already have the exact RID float64 scalar representation.
        return value
    if type(value) not in (int, float):
        raise TypeError(f"{info.dtype.value} value at flat index {index} must be a Python int or float")
    try:
        number = float(value)
    except OverflowError as exc:
        raise OverflowError(f"value at flat index {index} cannot be represented as float64") from exc
    if info.dtype is DType.FLOAT64:
        return number
    try:
        return struct.unpack("=f", struct.pack("=f", number))[0]
    except OverflowError:
        return math.copysign(math.inf, number)


def coerce_scalar(value: object, dtype: DType | str, *, index: int = 0):
    """Checked scalar conversion: discrete casts never wrap; bool is never numeric."""
    return _coerce_scalar_with_info(value, dtype_info(dtype), index=index)


__all__ = [
    "DType", "DTypeInfo", "accumulation_dtype", "coerce_scalar",
    "dtype_info", "gradient_dtype", "promote_types", "validate_storage_abi",
]
