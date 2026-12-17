"""Independent RIDT serialization conformance for the typed tensor API."""

import math
import struct

import pytest

from prototypes.rid_v3 import (
    DType,
    SerializationError,
    Tensor,
    TensorEngine,
    UnsupportedFormatError,
    deserialize_tensor,
    serialize_tensor,
)


_CASES = (
    (DType.BOOL, [True, False, True]),
    (DType.INT32, [-2, 0, 2]),
    (DType.INT64, [-(1 << 62), 0, (1 << 62)]),
    (DType.FLOAT32, [-0.0, 1.25, float("inf")]),
    (DType.FLOAT64, [-0.0, 1.25, float("inf")]),
)


@pytest.mark.parametrize(("dtype", "values"), _CASES)
def test_ridt_v2_round_trip_preserves_all_scalar_dtypes(dtype, values):
    source = Tensor.from_flat(values, (3,), dtype=dtype)

    encoded = serialize_tensor(source)
    restored = deserialize_tensor(encoded)

    assert restored.dtype is dtype
    assert restored.shape == source.shape
    actual = restored.to_flat_list()
    if dtype in (DType.FLOAT32, DType.FLOAT64):
        assert actual[0] == 0.0
        assert math.copysign(1.0, actual[0]) == -1.0
        assert actual[1:] == values[1:]
    else:
        assert actual == values


def test_ridt_v2_bool_payload_is_canonical_zero_or_one():
    source = Tensor.from_flat([True, False, True], (3,), dtype=DType.BOOL)

    encoded = serialize_tensor(source)

    # RIDT header (20 bytes) + one big-endian uint64 shape dimension.
    assert encoded[28:] == bytes((1, 0, 1))


def test_ridt_v2_serializes_noncontiguous_views_in_logical_order():
    source = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3), dtype=DType.INT32)
    view = source[:, ::-1]

    restored = deserialize_tensor(serialize_tensor(view))

    assert restored.dtype is DType.INT32
    assert restored.shape == (2, 3)
    assert restored.to_flat_list() == [3, 2, 1, 6, 5, 4]
    assert restored._allocation is not source._allocation


def test_legacy_ridt_v1_float64_stream_remains_readable():
    header = struct.Struct(">4sHHHHQ")
    shape = struct.pack(">Q", 2)
    payload = struct.pack("<dd", 1.5, -2.25)
    encoded = header.pack(b"RIDT", 1, 1, 1, 0, len(payload)) + shape + payload

    restored = deserialize_tensor(encoded)

    assert restored.dtype is DType.FLOAT64
    assert restored.shape == (2,)
    assert restored.to_flat_list() == [1.5, -2.25]


def test_ridt_rejects_noncanonical_boolean_payload():
    encoded = bytearray(serialize_tensor(Tensor.from_flat([True], (1,), dtype=DType.BOOL)))
    encoded[-1] = 2

    with pytest.raises(SerializationError, match="canonical"):
        deserialize_tensor(encoded)


def test_ridt_rejects_unknown_v2_dtype_identifier():
    encoded = bytearray(serialize_tensor(Tensor.from_flat([1.0], (1,))))
    struct.pack_into(">H", encoded, 6, 0xFFFF)

    with pytest.raises(UnsupportedFormatError, match="dtype identifier"):
        deserialize_tensor(encoded)


@pytest.mark.parametrize("suffix", [b"\\x00", b"extra"])
def test_ridt_rejects_trailing_bytes(suffix):
    encoded = serialize_tensor(Tensor.from_flat([1.0], (1,)))

    with pytest.raises(SerializationError, match="trailing bytes"):
        deserialize_tensor(encoded + suffix)



@pytest.mark.parametrize(
    "shape",
    [
        (),
        (0,),
        (0, 33_554_433),
        (33_554_433, 0),
        (18_446_744_073_709_551_615, 0),
        (2, 0, 33_554_433),
        (2, 33_554_433, 0),
        (0, 2, 3),
        (2, 0, 3),
        (2, 3, 0),
    ],
)
@pytest.mark.parametrize("dtype", [case[0] for case in _CASES])
def test_ridt_round_trip_scalar_and_empty_shapes_for_every_dtype(dtype, shape):
    scalar_values = {case_dtype: case_values[0] for case_dtype, case_values in _CASES}
    values = [scalar_values[dtype]] if shape == () else []
    source = Tensor.from_flat(values, shape, dtype=dtype)

    encoded = serialize_tensor(source)
    restored = deserialize_tensor(encoded)

    assert restored.dtype is dtype
    assert restored.shape == shape
    assert restored.numel == len(values)
    assert restored.to_flat_list() == values
    assert len(encoded) == 20 + 8 * len(shape) + len(values) * {
        DType.BOOL: 1,
        DType.INT32: 4,
        DType.INT64: 8,
        DType.FLOAT32: 4,
        DType.FLOAT64: 8,
    }[dtype]


@pytest.mark.parametrize(
    ("shape", "values"),
    [
        ((), [3.5]),
        ((0,), []),
        ((2, 0), []),
        ((0, 2), []),
        ((2, 0, 3), []),
    ],
)
def test_legacy_ridt_v1_supports_scalar_and_empty_shapes(shape, values):
    header = struct.Struct(">4sHHHHQ")
    dimensions = b"".join(struct.pack(">Q", dim) for dim in shape)
    payload = b"".join(struct.pack("<d", value) for value in values)
    encoded = header.pack(b"RIDT", 1, 1, len(shape), 0, len(payload))
    encoded += dimensions + payload

    restored = deserialize_tensor(encoded)

    assert restored.dtype is DType.FLOAT64
    assert restored.shape == shape
    assert restored.to_flat_list() == values


def test_ridt_deserialization_budget_rejection_releases_all_accounting():
    source = Tensor.from_flat([1.25], (1,), dtype=DType.FLOAT64)
    encoded = serialize_tensor(source)
    engine = TensorEngine(7)

    with pytest.raises(SerializationError, match="allocation or payload rejected"):
        deserialize_tensor(encoded, engine=engine)

    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["total"] == 0



def test_ridt_rejects_rank_above_serialization_limit():
    header = struct.Struct(">4sHHHHQ")
    encoded = header.pack(b"RIDT", 2, 1, 65, 0, 0)

    with pytest.raises(SerializationError, match="rank exceeds"):
        deserialize_tensor(encoded)


def test_ridt_rejects_nonempty_shape_product_over_platform_limit():
    header = struct.Struct(">4sHHHHQ")
    dimensions = struct.pack(">QQ", 1 << 63, 2)
    encoded = header.pack(b"RIDT", 2, 1, 2, 0, 0) + dimensions

    with pytest.raises(SerializationError, match="element count overflows"):
        deserialize_tensor(encoded)
