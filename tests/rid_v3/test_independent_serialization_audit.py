"""Independent RIDT serialization conformance for the typed tensor API."""

import math
import struct

import pytest

from prototypes.rid_v3 import (
    DType,
    SerializationError,
    Tensor,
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



@pytest.mark.parametrize(("dtype", "values"), _CASES)
@pytest.mark.parametrize(
    "view_kind",
    ["transpose", "positive_slice", "negative_slice", "chained_views"],
)
def test_ridt_round_trip_preserves_dtype_across_strided_view_kinds(
    dtype, values, view_kind
):
    from prototypes.rid_v3.ops import permute_view, slice_view

    source_values = (values * 8)[:24]
    source = Tensor.from_flat(source_values, (2, 3, 4), dtype=dtype)
    if view_kind == "transpose":
        view = permute_view(source, (1, 0, 2))
    elif view_kind == "positive_slice":
        view = slice_view(source, (slice(None), slice(None), slice(0, 4, 2)))
    elif view_kind == "negative_slice":
        view = slice_view(source, (slice(None), slice(None), slice(None, None, -1)))
    else:
        view = slice_view(
            permute_view(source, (1, 0, 2)),
            (slice(None, None, -1), slice(None), slice(1, 4, 2)),
        )

    restored = deserialize_tensor(serialize_tensor(view))

    assert restored.dtype is dtype
    assert restored.shape == view.shape
    actual = restored.to_flat_list()
    expected = view.to_flat_list()
    if dtype in (DType.FLOAT32, DType.FLOAT64):
        for got, want in zip(actual, expected, strict=True):
            if math.isnan(want):
                assert math.isnan(got)
            else:
                assert got == want
                if want == 0.0:
                    assert math.copysign(1.0, got) == math.copysign(1.0, want)
    else:
        assert actual == expected
    assert restored._allocation is not source._allocation


@pytest.mark.parametrize(
    ("shape", "values"),
    [
        ((), [3.25]),
        ((0,), []),
        ((2, 0, 3), []),
        ((0, 2, 3), []),
    ],
)
def test_ridt_round_trip_preserves_scalar_and_empty_shapes(shape, values):
    source = Tensor.from_flat(values, shape, dtype=DType.FLOAT64)

    restored = deserialize_tensor(serialize_tensor(source))

    assert restored.dtype is DType.FLOAT64
    assert restored.shape == shape
    assert restored.to_flat_list() == values


@pytest.mark.parametrize("dtype", [DType.FLOAT32, DType.FLOAT64])
def test_ridt_round_trip_preserves_ieee_float_edge_values(dtype):
    values = [-0.0, 0.0, float("inf"), float("-inf"), float("nan")]
    source = Tensor.from_flat(values, (5,), dtype=dtype)

    restored = deserialize_tensor(serialize_tensor(source))
    actual = restored.to_flat_list()

    assert math.copysign(1.0, actual[0]) == -1.0
    assert math.copysign(1.0, actual[1]) == 1.0
    assert actual[2] == float("inf")
    assert actual[3] == float("-inf")
    assert math.isnan(actual[4])
