"""Correctness tests for the RID v3 storage comparison harness."""

import math

import pytest

from prototypes.rid_v3.storage_comparison import (
    ArrayStorage,
    ByteBufferStorage,
    ListStorage,
    _matmul_into,
    run_comparison,
)


@pytest.mark.parametrize(
    "storage_type",
    [ListStorage, ArrayStorage, ByteBufferStorage],
)
def test_storage_round_trip_and_mutation(storage_type):
    values = [0.0, -1.25, 3.5, math.inf, -math.inf, math.nan]
    storage = storage_type(values)

    assert len(storage) == len(values)
    actual = storage.to_list()
    for expected, observed in zip(values, actual, strict=True):
        if math.isnan(expected):
            assert math.isnan(observed)
        else:
            assert observed == expected

    storage.write(1, 9.25)
    assert storage.read(1) == 9.25


@pytest.mark.parametrize(
    "storage_type", [ListStorage, ArrayStorage, ByteBufferStorage]
)
def test_storage_rejects_invalid_indices_consistently(storage_type):
    storage = storage_type([1.0, 2.0])

    with pytest.raises(IndexError):
        storage.read(2)
    with pytest.raises(IndexError):
        storage.write(-1, 4.0)
    with pytest.raises(TypeError):
        storage.read(0.5)
    with pytest.raises(TypeError):
        storage.read(True)


def test_byte_buffer_accepts_unsized_iterables():
    storage = ByteBufferStorage(value for value in (1.5, -2.0, 3.25))

    assert storage.to_list() == [1.5, -2.0, 3.25]


def test_empty_storage_is_supported():
    for storage_type in (ListStorage, ArrayStorage, ByteBufferStorage):
        storage = storage_type([])
        assert len(storage) == 0
        assert storage.to_list() == []
        assert storage.memory_bytes >= 0


def test_reference_matrix_multiplication():
    left = ListStorage([1.0, 2.0, 3.0, 4.0])
    right = ListStorage([5.0, 6.0, 7.0, 8.0])
    output = ListStorage([0.0] * 4)

    _matmul_into(left, right, output, 2)

    assert output.to_list() == [19.0, 22.0, 43.0, 50.0]


def test_comparison_harness_returns_all_candidates():
    result = run_comparison((0, 8), warmups=0, repetitions=1)

    assert set(result) == {"environment", "results"}
    rows = result["results"]
    assert len(rows) == 6
    assert {row["candidate"] for row in rows} == {
        "list",
        "array",
        "bytebuffer",
    }
    assert all(row["memory_bytes"] >= 0 for row in rows)
    assert all(row["matrix_multiply"]["median_seconds"] >= 0 for row in rows)


def test_comparison_rejects_invalid_repetition_count():
    with pytest.raises(ValueError):
        run_comparison((4,), warmups=0, repetitions=0)
