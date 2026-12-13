"""Independent scalar-loop references for RID v3 reductions and vector dot."""

import math
import random

import pytest

from prototypes.rid_v3.ops import dot, mean, sum
from prototypes.rid_v3.tensor import Tensor


def _coordinates(shape):
    if not shape:
        return [()]
    result = [()]
    for size in shape:
        result = [prefix + (index,) for prefix in result for index in range(size)]
    return result


def _flat_index(coordinate, shape):
    offset = 0
    for index, size in zip(coordinate, shape, strict=True):
        offset = offset * size + index
    return offset


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("reduction", [sum, mean])
def test_reduction_forward_and_vjp_match_independent_coordinate_reference(
    axis, keepdims, reduction
):
    shape = (2, 3, 2)
    coordinates = _coordinates(shape)
    values = [float(index - 4) / 3.0 for index in range(math.prod(shape))]
    variable = Tensor.from_flat(values, shape, requires_grad=True)
    output = reduction(variable, axis=axis, keepdims=keepdims)

    output_coordinates = _coordinates(output.shape)
    seed_values = [float(index + 1) / 5.0 for index in range(output.numel)]
    output.backward(Tensor.from_flat(seed_values, output.shape))

    groups = {}
    for coordinate in coordinates:
        reduced_coordinate = coordinate[:axis] + coordinate[axis + 1:]
        groups.setdefault(reduced_coordinate, []).append(values[_flat_index(coordinate, shape)])

    expected_output = []
    expected_grad = [0.0] * len(values)
    for out_coordinate in output_coordinates:
        group_key = (
            out_coordinate[:axis] + out_coordinate[axis + 1:]
            if keepdims
            else out_coordinate
        )
        group = groups[group_key]
        result = 0.0
        for item in group:
            result += item
        if reduction is mean:
            result /= len(group)
        expected_output.append(result)

    for coordinate in coordinates:
        reduced_coordinate = coordinate[:axis] + coordinate[axis + 1:]
        output_coordinate = (
            coordinate[:axis] + (0,) + coordinate[axis + 1:]
            if keepdims
            else reduced_coordinate
        )
        upstream = seed_values[_flat_index(output_coordinate, output.shape)]
        expected_grad[_flat_index(coordinate, shape)] = (
            upstream / len(groups[reduced_coordinate])
            if reduction is mean
            else upstream
        )

    assert output.to_flat_list() == pytest.approx(expected_output, rel=1e-13, abs=1e-13)
    assert variable.grad.to_flat_list() == pytest.approx(
        expected_grad, rel=1e-13, abs=1e-13
    )


@pytest.mark.parametrize("length", [0, 1, 2, 7, 19])
def test_vector_dot_forward_and_vjp_match_independent_loop(length):
    generator = random.Random(8800 + length)
    left_values = [generator.uniform(-3.0, 3.0) for _ in range(length)]
    right_values = [generator.uniform(-3.0, 3.0) for _ in range(length)]

    left = Tensor.from_flat(left_values, (length,), requires_grad=True)
    right = Tensor.from_flat(right_values, (length,), requires_grad=True)
    output = dot(left, right)
    output.backward()

    expected = 0.0
    for index in range(length):
        expected += left_values[index] * right_values[index]

    assert output.item() == pytest.approx(expected, rel=1e-13, abs=1e-13)
    assert left.grad.to_flat_list() == pytest.approx(right_values)
    assert right.grad.to_flat_list() == pytest.approx(left_values)
