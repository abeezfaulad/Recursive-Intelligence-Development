"""Portable, bounded binary serialization for RID v3 typed tensors.

RIDT v2 stores fixed-width scalar payloads in canonical little-endian order.
RIDT v1 float64 streams remain readable for backwards compatibility.
The format is data-only: shapes and logical row-major values are stored, while
strides, storage offsets, device, and autograd state are intentionally omitted.
"""
from __future__ import annotations

import struct
import sys
from typing import TYPE_CHECKING

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.tensor import MAX_TENSOR_BYTES, MAX_TENSOR_RANK, Tensor

if TYPE_CHECKING:
    from prototypes.rid_v3.tensor import TensorEngine

MAGIC = b"RIDT"
LEGACY_FORMAT_VERSION = 1
FORMAT_VERSION = 2
DTYPE_FLOAT64 = 1
HEADER = struct.Struct(">4sHHHHQ")
U64 = struct.Struct(">Q")

_DTYPE_IDS = {
    DType.FLOAT64: 1,
    DType.BOOL: 2,
    DType.INT32: 3,
    DType.INT64: 4,
    DType.FLOAT32: 5,
}
_ID_TO_DTYPE = {value: key for key, value in _DTYPE_IDS.items()}
_DTYPE_STRUCTS = {
    DType.FLOAT64: struct.Struct("<d"),
    DType.BOOL: struct.Struct("<B"),
    DType.INT32: struct.Struct("<i"),
    DType.INT64: struct.Struct("<q"),
    DType.FLOAT32: struct.Struct("<f"),
}
_LEGACY_FLOAT64 = struct.Struct("<d")

MAX_SERIALIZED_RANK = min(MAX_TENSOR_RANK, 64)
MAX_SERIALIZED_PAYLOAD_BYTES = MAX_TENSOR_BYTES
MAX_SERIALIZED_BYTES = HEADER.size + 8 * MAX_SERIALIZED_RANK + MAX_SERIALIZED_PAYLOAD_BYTES


class SerializationError(ValueError):
    """Base class for invalid or unsupported RID tensor streams."""


class UnsupportedFormatError(SerializationError):
    """The stream uses an unknown format version or dtype identifier."""


def _checked_numel(shape: tuple[int, ...], itemsize: int) -> int:
    if len(shape) > MAX_SERIALIZED_RANK:
        raise SerializationError("tensor rank exceeds the serialization limit")

    # Validate the complete shape before computing its product. A zero-sized
    # axis makes the logical payload empty regardless of where it appears;
    # multiplying preceding dimensions first could otherwise reject a valid
    # empty tensor because of an irrelevant intermediate product.
    for dim in shape:
        if type(dim) is not int or dim < 0 or dim > 0xFFFFFFFFFFFFFFFF:
            raise SerializationError("invalid tensor dimension")
    if any(dim == 0 for dim in shape):
        return 0

    count = 1
    max_elements = MAX_SERIALIZED_PAYLOAD_BYTES // itemsize
    for dim in shape:
        if count > sys.maxsize // dim:
            raise SerializationError("tensor element count overflows the platform limit")
        count *= dim
        if count > max_elements:
            raise SerializationError("tensor payload exceeds the serialization limit")
    return count


def serialize_tensor(tensor: Tensor) -> bytes:
    """Encode a typed Tensor as RIDT v2, independent of host byte order."""
    if not isinstance(tensor, Tensor):
        raise TypeError("tensor must be a RID v3 Tensor")
    dtype = tensor.dtype
    dtype_id = _DTYPE_IDS[dtype]
    element = _DTYPE_STRUCTS[dtype]
    shape = tuple(tensor.shape)
    count = _checked_numel(shape, element.size)
    payload_length = count * element.size
    total_length = HEADER.size + 8 * len(shape) + payload_length
    if total_length > MAX_SERIALIZED_BYTES:
        raise SerializationError("serialized tensor exceeds the total size limit")

    output = bytearray(total_length)
    HEADER.pack_into(output, 0, MAGIC, FORMAT_VERSION, dtype_id, len(shape), 0, payload_length)
    offset = HEADER.size
    for dim in shape:
        U64.pack_into(output, offset, dim)
        offset += U64.size
    for index in range(count):
        value = tensor._read_flat(index)
        if dtype is DType.BOOL:
            value = 1 if value else 0
        element.pack_into(output, offset, value)
        offset += element.size
    return bytes(output)


def deserialize_tensor(
    data: bytes | bytearray | memoryview,
    *,
    engine: TensorEngine | None = None,
) -> Tensor:
    """Decode a bounded RIDT v1 or v2 stream into an owning typed Tensor."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes, bytearray, or memoryview")
    try:
        view = memoryview(data).cast("B")
    except (TypeError, ValueError) as exc:
        raise SerializationError("data must expose a contiguous byte buffer") from exc

    actual_length = view.nbytes
    if actual_length > MAX_SERIALIZED_BYTES:
        raise SerializationError("serialized input exceeds the total size limit")
    if actual_length < HEADER.size:
        raise SerializationError("truncated RIDT header")

    magic, version, dtype_id, rank, flags, payload_length = HEADER.unpack_from(view)
    if magic != MAGIC:
        raise SerializationError("invalid RIDT magic")
    if version not in (LEGACY_FORMAT_VERSION, FORMAT_VERSION):
        raise UnsupportedFormatError(f"unsupported RIDT format version: {version}")
    if version == LEGACY_FORMAT_VERSION:
        if dtype_id != 1:
            raise UnsupportedFormatError(f"unsupported RIDT v1 dtype identifier: {dtype_id}")
        dtype = DType.FLOAT64
        element = _LEGACY_FLOAT64
    else:
        if dtype_id not in _ID_TO_DTYPE:
            raise UnsupportedFormatError(f"unsupported RIDT dtype identifier: {dtype_id}")
        dtype = _ID_TO_DTYPE[dtype_id]
        element = _DTYPE_STRUCTS[dtype]
    if rank > MAX_SERIALIZED_RANK:
        raise SerializationError("tensor rank exceeds the serialization limit")
    if flags != 0:
        raise SerializationError("reserved header flags must be zero")

    dimensions_end = HEADER.size + rank * U64.size
    if actual_length < dimensions_end:
        raise SerializationError("truncated RIDT dimensions")
    shape = tuple(U64.unpack_from(view, HEADER.size + i * U64.size)[0] for i in range(rank))
    count = _checked_numel(shape, element.size)
    expected_payload_length = count * element.size
    if payload_length != expected_payload_length:
        raise SerializationError("payload length does not match the declared shape")
    expected_total_length = dimensions_end + expected_payload_length
    if expected_total_length > MAX_SERIALIZED_BYTES:
        raise SerializationError("declared tensor exceeds the serialization limit")
    if actual_length != expected_total_length:
        if actual_length < expected_total_length:
            raise SerializationError("truncated RIDT payload")
        raise SerializationError("unexpected trailing bytes after RIDT payload")

    payload = view[dimensions_end:expected_total_length]
    if dtype is DType.BOOL:
        raw = bytes(payload)
        if any(value not in (0, 1) for value in raw):
            raise SerializationError("bool payload bytes must be canonical 0 or 1")
        values = (bool(value) for value in raw)
    else:
        values = (item[0] for item in struct.iter_unpack(element.format, payload))
    try:
        return Tensor.from_flat(values, shape, engine=engine, dtype=dtype)
    except (MemoryError, OverflowError, ValueError, TypeError) as exc:
        raise SerializationError(f"RIDT tensor allocation or payload rejected: {exc}") from exc
