"""Tests for safe, copy-based tensor shape transformations and their VJPs."""

import pytest

from prototypes.rid_v3.ops import (
    flatten, permute, reshape, squeeze, transpose, unsqueeze,
)
from prototypes.rid_v3.tensor import Tensor


def test_reshape_preserves_row_major_values_and_returns_independent_storage():
    source = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3))
    result = reshape(source, (3, 2))
    assert result.shape == (3, 2)
    assert result.strides == (2, 1)
    assert result.to_flat_list() == [1, 2, 3, 4, 5, 6]
    assert result._allocation is not source._allocation


@pytest.mark.parametrize("shape", [(7,), (2, 4), (2, -1), (True, 6), "23"])
def test_reshape_rejects_invalid_or_different_element_count(shape):
    source = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3))
    with pytest.raises((TypeError, ValueError, OverflowError)):
        reshape(source, shape)


def test_permute_reorders_three_dimensions_in_row_major_order():
    source = Tensor.from_flat(range(1, 25), (2, 3, 4))
    result = permute(source, (2, 0, 1))
    assert result.shape == (4, 2, 3)
    assert result.to_flat_list() == [
        1, 5, 9, 13, 17, 21,
        2, 6, 10, 14, 18, 22,
        3, 7, 11, 15, 19, 23,
        4, 8, 12, 16, 20, 24,
    ]


@pytest.mark.parametrize(
    "dims",
    [(0,), (0, 0), (0, 1, 2), (1, -1), (True, 0)],
)
def test_permute_rejects_non_permutations(dims):
    source = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3))
    with pytest.raises((TypeError, ValueError)):
        permute(source, dims)


def test_transpose_swaps_selected_axes_and_supports_negative_axes():
    source = Tensor.from_flat(range(1, 25), (2, 3, 4))
    result = transpose(source, 0, -1)
    assert result.shape == (4, 3, 2)
    assert result.at(0, 0, 0) == 1
    assert result.at(3, 2, 1) == 24


def test_flatten_merges_selected_dimension_range():
    source = Tensor.from_flat(range(1, 25), (2, 3, 4))
    result = flatten(source, 1, 2)
    assert result.shape == (2, 12)
    assert result.to_flat_list() == list(map(float, range(1, 25)))


def test_flatten_scalar_and_squeeze_unsqueeze_round_trip():
    scalar = Tensor.from_flat([9.0], ())
    assert flatten(scalar).shape == (1,)
    source = Tensor.from_flat([1, 2, 3, 4], (1, 2, 1, 2))
    expanded = unsqueeze(source, 2)
    assert expanded.shape == (1, 2, 1, 1, 2)
    restored = squeeze(expanded)
    assert restored.shape == (2, 2)
    assert restored.to_flat_list() == [1.0, 2.0, 3.0, 4.0]


def test_squeeze_rejects_selected_non_singleton_axis_and_invalid_axis():
    source = Tensor.from_flat([1, 2, 3, 4], (2, 2))
    with pytest.raises(ValueError, match="cannot squeeze"):
        squeeze(source, 0)
    with pytest.raises(ValueError):
        squeeze(source, 2)


def test_shape_operations_preserve_engine_ownership_and_gradient_contract():
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(4096)
    source = engine.tensor([1, 2, 3, 4, 5, 6], (2, 3), requires_grad=True)
    result = permute(reshape(source, (3, 2)), (1, 0))
    assert result.engine is engine
    assert result.requires_grad
    result.backward(Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3)))
    assert source.grad.to_flat_list() == [1, 2, 3, 4, 5, 6]


def test_permute_vjp_is_inverse_permutation_for_asymmetric_shape():
    source = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3), requires_grad=True)
    output = permute(source, (1, 0))
    output.backward(Tensor.from_flat([1, 2, 3, 4, 5, 6], (3, 2)))
    assert source.grad.to_flat_list() == [1, 3, 5, 2, 4, 6]


def test_transpose_vjp_matches_transposed_upstream():
    source = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3), requires_grad=True)
    output = transpose(source)
    output.backward(Tensor.from_flat([1, 2, 3, 4, 5, 6], (3, 2)))
    assert source.grad.to_flat_list() == [1, 3, 5, 2, 4, 6]


def test_reshape_and_flatten_vjp_preserve_flat_gradient_order():
    source = Tensor.from_flat([1, 2, 3, 4], (2, 2), requires_grad=True)
    output = flatten(reshape(source, (4,)))
    output.backward(Tensor.from_flat([0.5, 1.5, 2.5, 3.5], (4,)))
    assert source.grad.to_flat_list() == [0.5, 1.5, 2.5, 3.5]


def test_empty_tensor_permutation_is_valid():
    source = Tensor.from_flat([], (2, 0, 3), requires_grad=True)
    output = permute(source, (2, 0, 1))
    assert output.shape == (3, 2, 0)
    output.backward(Tensor.from_flat([], output.shape))
    assert source.grad is not None
    assert source.grad.to_flat_list() == []
