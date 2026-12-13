"""Tests for the initial RID v3 tensor descriptor."""

import math
import sys

import pytest

from prototypes.rid_v3.tensor import DType, Tensor


def test_scalar_tensor():
    tensor = Tensor.from_flat([3.25], ())

    assert tensor.rank == 0
    assert tensor.shape == ()
    assert tensor.strides == ()
    assert tensor.numel == 1
    assert tensor.item() == 3.25
    assert tensor.dtype is DType.FLOAT64
    assert tensor.dtype == "float64"
    assert tensor.device == "cpu"
    with pytest.raises(TypeError):
        len(tensor)


def test_vector_and_matrix_indexing():
    vector = Tensor.from_flat([1.0, 2.0, 3.0], (3,))
    matrix = Tensor.from_flat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))

    assert vector.strides == (1,)
    assert vector.at(2) == 3.0
    assert matrix.strides == (3, 1)
    assert matrix.at(0, 2) == 3.0
    assert matrix.at(1, 0) == 4.0
    assert matrix.at(1, 2) == 6.0


def test_empty_tensor_shapes():
    empty = Tensor.from_flat([], (2, 0, 3))

    assert empty.shape == (2, 0, 3)
    assert empty.numel == 0
    assert empty.strides == (0, 0, 0)
    assert empty.to_flat_list() == []
    with pytest.raises(IndexError):
        empty.at(0, 0, 0)


@pytest.mark.parametrize("shape", [(-1,), (2, -3), (True,), (2.0,), "23"])
def test_invalid_shapes_are_rejected(shape):
    with pytest.raises((TypeError, ValueError)):
        Tensor.from_flat([], shape)


def test_shape_value_count_must_match():
    with pytest.raises(ValueError, match="requires 4 values"):
        Tensor.from_flat([1.0, 2.0, 3.0], (2, 2))
    with pytest.raises(ValueError, match="requires 0 values"):
        Tensor.from_flat([1.0], (0, 2))


def test_scalar_requires_one_value():
    with pytest.raises(ValueError):
        Tensor.from_flat([], ())


def test_index_rank_type_and_bounds():
    tensor = Tensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2))

    with pytest.raises(IndexError):
        tensor.at(0)
    with pytest.raises(IndexError):
        tensor.at(0, 2)
    with pytest.raises(IndexError):
        tensor.at(-1, 0)
    with pytest.raises(TypeError):
        tensor.at(True, 0)
    with pytest.raises(TypeError):
        tensor.at(0.5, 0)


def test_metadata_is_immutable():
    tensor = Tensor.from_flat([1.0, 2.0], (2,))

    with pytest.raises(AttributeError):
        tensor._shape = (1, 2)
    with pytest.raises(AttributeError):
        tensor._strides = (2, 1)


def test_copy_has_independent_storage():
    original = Tensor.from_flat([1.0, 2.0, 3.0], (3,))
    copied = original.copy()

    assert copied is not original
    assert copied.to_flat_list() == original.to_flat_list()
    assert copied._storage is not original._storage


def test_flat_list_is_detached():
    tensor = Tensor.from_flat([1.0, 2.0], (2,))
    values = tensor.to_flat_list()
    values[0] = 99.0

    assert tensor.at(0) == 1.0


def test_overflowing_shape_is_rejected_before_storage_allocation():
    if sys.maxsize < (1 << 100):
        with pytest.raises(OverflowError):
            Tensor.from_flat([], (sys.maxsize, 2))


def test_special_float_values_round_trip():
    tensor = Tensor.from_flat([math.inf, -math.inf, math.nan], (3,))
    values = tensor.to_flat_list()

    assert values[0] == math.inf
    assert values[1] == -math.inf
    assert math.isnan(values[2])
