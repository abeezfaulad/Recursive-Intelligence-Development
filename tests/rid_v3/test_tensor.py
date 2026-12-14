"""Tests for the initial RID v3 tensor descriptor."""

import gc
import math
import sys
import weakref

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


def test_storage_is_not_exposed_as_an_instance_attribute():
    tensor = Tensor.from_flat([1.0, 2.0], (2,))

    assert not hasattr(tensor, "_storage")
    assert "_storage" not in Tensor.__slots__
    with pytest.raises(AttributeError):
        tensor._storage = [99.0]
    assert tensor.to_flat_list() == [1.0, 2.0]


def test_copy_has_independent_values_and_descriptor():
    original = Tensor.from_flat([1.0, 2.0, 3.0], (3,))
    copied = original.copy()

    assert copied is not original
    assert copied.to_flat_list() == original.to_flat_list()
    assert copied.shape == original.shape


def test_flat_list_is_detached():
    tensor = Tensor.from_flat([1.0, 2.0], (2,))
    values = tensor.to_flat_list()
    values[0] = 99.0

    assert tensor.at(0) == 1.0


def test_constructor_copies_input_values():
    source = [1, 2, 3]
    tensor = Tensor.from_flat(source, (3,))
    source[0] = 100

    assert tensor.to_flat_list() == [1.0, 2.0, 3.0]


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


@pytest.mark.parametrize("value", [True, False, "1.5", b"2.0", None, object()])
def test_ambiguous_or_non_numeric_input_values_are_rejected(value):
    with pytest.raises(TypeError, match="Python int or float"):
        Tensor.from_flat([value], (1,))


def test_python_integer_conversion_overflow_is_rejected():
    with pytest.raises(OverflowError, match="cannot be represented"):
        Tensor.from_flat([10**10000], (1,))


def test_infinite_iterable_is_not_fully_consumed():
    consumed = 0

    def values():
        nonlocal consumed
        while True:
            consumed += 1
            yield 1.0

    with pytest.raises(ValueError, match="requires 2 values"):
        Tensor.from_flat(values(), (2,))
    assert consumed == 3


def test_empty_shape_consumes_at_most_one_value():
    consumed = 0

    def values():
        nonlocal consumed
        while True:
            consumed += 1
            yield 1.0

    with pytest.raises(ValueError, match="requires 0 values"):
        Tensor.from_flat(values(), (0,))
    assert consumed == 1



def test_deterministic_shape_and_index_round_trips():
    from itertools import product

    for shape in ((1,), (2,), (3, 2), (2, 1, 3), (2, 2, 2, 2)):
        count = math.prod(shape)
        values = [float(index) - 0.25 for index in range(count)]
        tensor = Tensor.from_flat(values, shape)
        for indices in product(*(range(size) for size in shape)):
            flat_index = 0
            for index, size in zip(indices, shape, strict=True):
                flat_index = flat_index * size + index
            assert tensor.at(*indices) == values[flat_index]


def test_empty_shape_with_huge_unreachable_dimensions_is_valid():
    tensor = Tensor.from_flat([], (sys.maxsize, 0, sys.maxsize))

    assert tensor.numel == 0
    assert tensor.strides == (0, 0, 0)
    assert tensor.to_flat_list() == []



def test_tensor_storage_lifetime_is_tied_to_descriptor():
    from prototypes.rid_v3.tensor import TensorEngine

    gc.collect()
    engine = TensorEngine(64)
    baseline = engine.memory_snapshot()["persistent"]
    tensor = engine.tensor([1.0, 2.0], (2,))
    reference = weakref.ref(tensor)
    assert engine.memory_snapshot()["persistent"] == baseline + 16
    del tensor
    gc.collect()
    assert reference() is None
    assert engine.memory_snapshot()["persistent"] == baseline


def test_constructor_consumes_single_use_iterable_exactly_once():
    calls = 0
    def source():
        nonlocal calls
        calls += 1
        yield 1
        yield 2
    tensor = Tensor.from_flat(source(), (2,))
    assert tensor.to_flat_list() == [1.0, 2.0]
    assert calls == 1


def test_copy_preserves_autograd_as_an_identity_operation():
    original = Tensor.from_flat([1.0, 2.0], (2,), requires_grad=True)
    copied = original.copy()
    from prototypes.rid_v3.ops import sum
    sum(copied).backward()
    assert original.grad.to_flat_list() == [1.0, 1.0]


def test_requires_grad_metadata_is_immutable_and_strict():
    tensor = Tensor.from_flat([1.0], (1,), requires_grad=True)
    assert tensor.requires_grad is True
    with pytest.raises(AttributeError):
        tensor._requires_grad = False
    with pytest.raises(TypeError, match="requires_grad"):
        Tensor.from_flat([1.0], (1,), requires_grad=1)



def test_shape_rank_limit_bounds_infinite_shape_iterables():
    consumed = 0
    def dimensions():
        nonlocal consumed
        while True:
            consumed += 1
            yield 1
    with pytest.raises(ValueError, match="rank exceeds"):
        Tensor.from_flat([], dimensions())
    assert consumed == 65
