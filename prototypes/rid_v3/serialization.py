"""Portable, bounded binary serialization for RID v3 typed tensors.

Format RIDT v2 (all offsets are from the beginning of the stream):
  0..3   magic             4 bytes, ASCII "RIDT"
  4..5   format version    unsigned 16-bit, big-endian (currently 1)
  6..7   dtype identifier  unsigned 16-bit, big-endian (1=float64, 2=bool,\n                           3=int32, 4=int64, 5=float32)
  8..9   rank              unsigned 16-bit, big-endian (0..64)
  10..11 flags/reserved    unsigned 16-bit, big-endian (must be zero)
  12..19 payload length    unsigned 64-bit, big-endian, bytes
  20..   dimensions        rank unsigned 64-bit values, big-endian
  ...    payload           row-major logical values, IEEE-754 binary64,
                           each encoded little-endian

The payload is canonicalized to logical C/row-major order. Strides, storage
offsets, device, autograd graph, and requires_grad are intentionally not stored.
Unknown versions, dtype IDs, flags, malformed lengths, and resource-limit
violations are rejected. No executable object format or pickle is used.

Future dtype IDs are reserved by the format namespace; only ID 1 is implemented.
"""

from __future__ import annotations

import struct
import sys
from typing import TYPE_CHECKING

from prototypes.rid_v3.dtype import DType, dtype_info\nfrom prototypes.rid_v3.tensor import MAX_TENSOR_BYTES, MAX_TENSOR_RANK, Tensor

if TYPE_CHECKING:
    from prototypes.rid_v3.tensor import TensorEngine


MAGIC = b"RIDT"
FORMAT_VERSION = 1
DTYPE_FLOAT64 = 1
HEADER = struct.Struct(">4sHHHHQ")
U64 = struct.Struct(">Q")
_DTYPE_STRUCTS = {\n    DType.FLOAT64: struct.Struct("<d"),\n    DType.BOOL: struct.Struct("<?"),\n    DType.INT32: struct.Struct("<i"),\n    DType.INT64: struct.Struct("<q"),\n    DType.FLOAT32: struct.Struct("<f"),\n}\n_DTYPE_IDS = {DType.FLOAT64: 1, DType.BOOL: 2, DType.INT32: 3, DType.INT64: 4, DType.FLOAT32: 5}\n_ID_TO_DTYPE = {value: key for key, value in _DTYPE_IDS.items()}\n_LEGACY_FLOAT64 = struct.Struct("<d")

# The tensor prototype currently supports only float64. Keep the identifier
# table explicit so future dtypes can be added deliberately and versioned.
_DTYPE_IDS = {"float64": DTYPE_FLOAT64}
_ID_TO_DTYPE = {DTYPE_FLOAT64: "float64"}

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
    count = 1
    for dim in shape:
        if type(dim) is not int or dim < 0 or dim > 0xFFFFFFFFFFFFFFFF:
            raise SerializationError("invalid tensor dimension")
        if dim == 0:
            count = 0
        elif count:
            if count > sys.maxsize // dim:
                raise SerializationError("tensor element count overflows the platform limit")
            count *= dim
        if count > MAX_SERIALIZED_PAYLOAD_BYTES // itemsize:
            raise SerializationError("tensor payload exceeds the serialization limit")
    return count


def serialize_tensor(tensor: Tensor) -> bytes:
    """Encode a Tensor as RIDT v2, independent of host byte order.

    Views are serialized by logical row-major value order, not by exposing
    their backing storage. Serialization is data-only; autograd state is not
    persisted.
    """
    if not isinstance(tensor, Tensor):
        raise TypeError("tensor must be a RID v3 Tensor")
    dtype_name = tensor.dtype.value
    dtype_id = _DTYPE_IDS.get(dtype_name)
    if dtype_id is None:
        raise UnsupportedFormatError(f"unsupported tensor dtype: {dtype_name!r}")

    shape = tuple(tensor.shape)
    count = _checked_numel(shape)
    payload_length = count * FLOAT64_LE.size
    total_length = HEADER.size + 8 * len(shape) + payload_length
    if total_length > MAX_SERIALIZED_BYTES:
        raise SerializationError("serialized tensor exceeds the total size limit")

    output = bytearray(total_length)
    HEADER.pack_into(
        output, 0, MAGIC, FORMAT_VERSION, dtype_id, len(shape), 0, payload_length
    )
    offset = HEADER.size
    for dim in shape:
        U64.pack_into(output, offset, dim)
        offset += U64.size
    for index in range(count):
        FLOAT64_LE.pack_into(output, offset, tensor._read_flat(index))
        offset += FLOAT64_LE.size
    return bytes(output)


def deserialize_tensor(
    data: bytes | bytearray | memoryview,
    *,
    engine: TensorEngine | None = None,
) -> Tensor:
    """Decode a bounded RIDT stream into an owning typed Tensor.

    All header fields, dimensions, computed sizes, and exact stream length are
    validated before Tensor.from_flat performs its payload allocation.
    """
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
    if version != FORMAT_VERSION:
        raise UnsupportedFormatError(f"unsupported RIDT format version: {version}")
    if dtype_id not in _ID_TO_DTYPE:
        raise UnsupportedFormatError(f"unsupported RIDT dtype identifier: {dtype_id}")
    if rank > MAX_SERIALIZED_RANK:
        raise SerializationError("tensor rank exceeds the serialization limit")
    if flags != 0:
        raise SerializationError("reserved header flags must be zero")

    dimensions_end = HEADER.size + rank * U64.size
    if actual_length < dimensions_end:
        raise SerializationError("truncated RIDT dimensions")
    shape = tuple(U64.unpack_from(view, HEADER.size + i * U64.size)[0] for i in range(rank))
    count = _checked_numel(shape)
    expected_payload_length = count * FLOAT64_LE.size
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
    values = (item[0] for item in struct.iter_unpack("<d", payload))
    try:
        return Tensor.from_flat(values, shape, engine=engine)
    except (MemoryError, OverflowError, ValueError, TypeError) as exc:
        raise SerializationError(f"RIDT tensor allocation or payload rejected: {exc}") from exc
