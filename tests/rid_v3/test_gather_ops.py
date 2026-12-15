"""Tests for axis gather, repeated indices and scatter-add VJPs."""

import pytest

from prototypes.rid_v3.ops import gather
from prototypes.rid_v3.tensor import Tensor


def test_gather_along_each_axis():
    source = Tensor.from_flat(range(1, 13), (3, 4))
    columns = gather(source, [3, 1], axis=1)
    assert columns.shape == (3, 2)
    assert columns.to_flat_list() == [4, 2, 8, 6, 12, 10]
    rows = gather(source, [2, 0], axis=0)
    assert rows.shape == (2, 4)
    assert rows.to_flat_list() == [9, 10, 11, 12, 1, 2, 3, 4]


def test_gather_supports_negative_indices_and_empty_index_list():
    source = Tensor.from_flat([1, 2, 3, 4], (2, 2))
    assert gather(source, [-1], axis=0).to_flat_list() == [3, 4]
    empty = gather(source, [], axis=1)
    assert empty.shape == (2, 0)
    assert empty.to_flat_list() == []


def test_gather_vjp_scatter_adds_duplicate_indices():
    source = Tensor.from_flat([10, 20, 30, 40], (2, 2), requires_grad=True)
    selected = gather(source, [1, 1, 0], axis=1)
    selected.backward(Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3)))
    assert source.grad.to_flat_list() == [3, 3, 6, 9]


@pytest.mark.parametrize(
    "indices",
    [
        [True],
        [1.5],
        [3],
        [-3],
        "01",
    ],
)
def test_gather_rejects_invalid_indices(indices):
    source = Tensor.from_flat([1, 2], (2,))
    with pytest.raises((TypeError, IndexError)):
        gather(source, indices)


def test_gather_requires_valid_axis_and_non_scalar_input():
    source = Tensor.from_flat([1, 2], (2,))
    with pytest.raises(ValueError):
        gather(source, [0], axis=1)
    scalar = Tensor.from_flat([1], ())
    with pytest.raises(ValueError):
        gather(scalar, [0], axis=0)


def test_gather_preserves_engine_owned_gradient():
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(4096)
    source = engine.tensor([1, 2, 3], (3,), requires_grad=True)
    selected = gather(source, [2, 0, 2])
    selected.backward(engine.tensor([1, 2, 3], (3,)))
    assert source.grad.to_flat_list() == [2, 0, 4]
    assert source.grad.engine is engine
