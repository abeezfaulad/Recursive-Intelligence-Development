"""Deterministic property checks for shape, view, and broadcasting semantics."""

import random

from prototypes.rid_v3.ops import (
    add, broadcast_to_view, permute, permute_view, slice_tensor, slice_view,
)
from prototypes.rid_v3.tensor import Tensor


def test_randomized_permutations_match_independent_coordinate_reference():
    generator = random.Random(20261215)
    for shape in ((2, 3), (2, 3, 4), (1, 2, 2, 3)):
        count = 1
        for dimension in shape:
            count *= dimension
        values = [generator.uniform(-5.0, 5.0) for _ in range(count)]
        source = Tensor.from_flat(values, shape)
        axes = list(range(len(shape)))
        generator.shuffle(axes)
        output_shape = tuple(shape[axis] for axis in axes)
        copied = permute(source, axes)
        viewed = permute_view(source, axes)
        assert copied.shape == output_shape
        assert copied.to_flat_list() == viewed.to_flat_list()


def test_randomized_positive_and_negative_slices_match_copy_and_view():
    generator = random.Random(20261215)
    source = Tensor.from_flat(range(1, 61), (3, 4, 5))
    for _ in range(50):
        selectors = []
        for dimension in source.shape:
            start = generator.choice([None, 0, 1, -1])
            stop = generator.choice([None, dimension, -1])
            step = generator.choice([-2, -1, 1, 2])
            selectors.append(slice(start, stop, step))
        key = tuple(selectors)
        copied = slice_tensor(source, key)
        viewed = slice_view(source, key)
        assert copied.shape == viewed.shape
        assert copied.to_flat_list() == viewed.to_flat_list()


def test_randomized_broadcast_views_match_materialized_reference():
    generator = random.Random(20261215)
    for source_shape, target_shape in [
        ((3,), (2, 3)),
        ((1, 3), (4, 3)),
        ((2, 1, 3), (2, 5, 3)),
        ((), (2, 3)),
        ((1, 1), (3, 4)),
    ]:
        count = 1
        for dimension in source_shape:
            count *= dimension
        values = [generator.uniform(-2.0, 2.0) for _ in range(count)]
        source = Tensor.from_flat(values, source_shape)
        materialized = __import__(
            "prototypes.rid_v3.ops", fromlist=["broadcast_to"]
        ).broadcast_to(source, target_shape)
        viewed = broadcast_to_view(source, target_shape)
        assert materialized.to_flat_list() == viewed.to_flat_list()


def test_randomized_broadcasted_add_matches_explicit_reference():
    left = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3))
    right = Tensor.from_flat([10, 20, 30], (3,))
    result = add(left, right)
    expected = [
        left.to_flat_list()[index] + right.to_flat_list()[index % 3]
        for index in range(6)
    ]
    assert result.to_flat_list() == expected
