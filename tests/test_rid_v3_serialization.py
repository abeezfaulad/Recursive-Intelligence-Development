"""Security, compatibility, and value-order tests for RID v3 serialization."""

import math
import struct

import pytest

from prototypes.rid_v3.serialization import (
    DTYPE_FLOAT64,
    FORMAT_VERSION,
    HEADER,
    MAGIC,
    MAX_SERIALIZED_RANK,
    SerializationError,
    UnsupportedFormatError,
    deserialize_tensor,
    serialize_tensor,
)
from prototypes.rid_v3.tensor import Tensor


def _tensor(values, shape):
    return Tensor.from_flat(values, shape)


def test_round_trip_scalar_and_empty_tensor():
    scalar = _tensor([-0.0], ())
    restored = deserialize_tensor(serialize_tensor(scalar))
    assert restored.shape == ()
    assert math.copysign(1.0, restored.item()) == -1.0

    empty = _tensor([], (2, 0, 3))
    restored_empty = deserialize_tensor(serialize_tensor(empty))
    assert restored_empty.shape == (2, 0, 3)
    assert restored_empty.numel == 0


def test_round_trip_multidimensional_values_exactly():
    values = [0.0, -0.0, 1.5, -2.25, float("inf"), float("-inf"), float("nan"), 1e-300]
    original = _tensor(values, (2, 4))
    restored = deserialize_tensor(serialize_tensor(original))
    assert restored.shape == (2, 4)
    for index, expected in enumerate(values):
        actual = restored._read_flat(index)
        if math.isnan(expected):
            assert math.isnan(actual)
        else:
            assert struct.pack("<d", actual) == struct.pack("<d", expected)


def test_non_contiguous_view_round_trips_in_logical_order():
    original = _tensor(range(12), (3, 4))
    view = original[:, ::-1]
    assert not view.is_contiguous
    restored = deserialize_tensor(serialize_tensor(view))
    assert restored.shape == (3, 4)
    assert restored.is_contiguous
    assert restored.to_flat_list() == [3.0, 2.0, 1.0, 0.0, 7.0, 6.0, 5.0, 4.0, 11.0, 10.0, 9.0, 8.0]


@pytest.mark.parametrize("cut", range(0, HEADER.size))
def test_truncated_header_rejected(cut):
    blob = serialize_tensor(_tensor([1.0], (1,)))
    with pytest.raises(SerializationError):
        deserialize_tensor(blob[:cut])


def test_truncated_payload_and_trailing_bytes_rejected():
    blob = serialize_tensor(_tensor([1.0, 2.0], (2,)))
    with pytest.raises(SerializationError, match="truncated"):
        deserialize_tensor(blob[:-1])
    with pytest.raises(SerializationError, match="trailing"):
        deserialize_tensor(blob + b"x")


@pytest.mark.parametrize(
    "header_changes,match",
    [
        ({"magic": b"NOPE"}, "magic"),
        ({"version": FORMAT_VERSION + 1}, "version"),
        ({"dtype": 65535}, "dtype"),
        ({"rank": MAX_SERIALIZED_RANK + 1}, "rank"),
        ({"flags": 1}, "flags"),
        ({"payload": 0xFFFFFFFFFFFFFFFF}, "payload"),
    ],
)
def test_hostile_header_rejected(header_changes, match):
    fields = [MAGIC, FORMAT_VERSION, DTYPE_FLOAT64, 0, 0, 0]
    positions = {"magic": 0, "version": 1, "dtype": 2, "rank": 3, "flags": 4, "payload": 5}
    for name, value in header_changes.items():
        fields[positions[name]] = value
    hostile = HEADER.pack(*fields)
    with pytest.raises((SerializationError, UnsupportedFormatError), match=match):
        deserialize_tensor(hostile)


def test_dimension_and_length_corruption_rejected():
    blob = bytearray(serialize_tensor(_tensor([1.0], (1,))))
    # A dimension inconsistent with the declared payload is rejected.
    struct.pack_into(">Q", blob, HEADER.size, 2)
    with pytest.raises(SerializationError):
        deserialize_tensor(blob)


def test_unsupported_dtype_and_version_are_not_silently_accepted():
    blob = bytearray(serialize_tensor(_tensor([1.0], (1,))))
    struct.pack_into(">H", blob, 6, 99)
    with pytest.raises(UnsupportedFormatError, match="dtype"):
        deserialize_tensor(blob)
    blob = bytearray(serialize_tensor(_tensor([1.0], (1,))))
    struct.pack_into(">H", blob, 4, 99)
    with pytest.raises(UnsupportedFormatError, match="version"):
        deserialize_tensor(blob)


def test_bytes_like_inputs_and_type_rejection():
    blob = serialize_tensor(_tensor([3.25], (1,)))
    assert deserialize_tensor(bytearray(blob)).to_flat_list() == [3.25]
    assert deserialize_tensor(memoryview(blob)).to_flat_list() == [3.25]
    with pytest.raises(TypeError):
        deserialize_tensor("not bytes")
