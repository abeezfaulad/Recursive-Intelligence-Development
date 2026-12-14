"""Topology-randomized reverse-mode checks against an independent dual-number oracle."""

import random

import pytest

from prototypes.rid_v3.ops import add, divide, multiply, negate, subtract, sum
from prototypes.rid_v3.tensor import Tensor


def _tensor(value: float, *, requires_grad: bool) -> Tensor:
    return Tensor.from_flat([value], (), requires_grad=requires_grad)


def _dual_add(left, right):
    return left[0] + right[0], [a + b for a, b in zip(left[1], right[1], strict=True)]


def _dual_subtract(left, right):
    return left[0] - right[0], [a - b for a, b in zip(left[1], right[1], strict=True)]


def _dual_multiply(left, right):
    return (
        left[0] * right[0],
        [
            a * right[0] + left[0] * b
            for a, b in zip(left[1], right[1], strict=True)
        ],
    )


def _dual_divide(left, right):
    denominator = right[0]
    return (
        left[0] / denominator,
        [
            (a * denominator - left[0] * b) / (denominator * denominator)
            for a, b in zip(left[1], right[1], strict=True)
        ],
    )


def _build_random_dag(seed: int, case: int):
    rng = random.Random(seed + case * 104729)
    leaf_count = rng.randint(2, 5)
    values = []
    tensors = []

    for index in range(leaf_count):
        magnitude = rng.uniform(0.4, 0.8)
        value = magnitude if rng.getrandbits(1) else -magnitude
        tangent = [0.0] * leaf_count
        tangent[index] = 1.0
        values.append((value, tangent))
        tensors.append(_tensor(value, requires_grad=True))

    differentiable_indices = list(range(leaf_count))

    # Constants are graph inputs too, but are deliberately non-differentiable.
    constant_count = rng.randint(2, 4)
    for _ in range(constant_count):
        value = rng.uniform(0.8, 1.8)
        values.append((value, [0.0] * leaf_count))
        tensors.append(_tensor(value, requires_grad=False))

    constant_start = leaf_count
    constant_end = leaf_count + constant_count

    dual_operations = {
        "add": _dual_add,
        "subtract": _dual_subtract,
        "multiply": _dual_multiply,
        "divide": _dual_divide,
    }

    # Force both operands of multiplication and division to be trainable in
    # every graph. This complements the constant-right-operand cases below.
    for operation_name in ("multiply", "divide"):
        left_index, right_index = 0, 1
        left_dual, right_dual = values[left_index], values[right_index]
        values.append(dual_operations[operation_name](left_dual, right_dual))
        operation = multiply if operation_name == "multiply" else divide
        tensors.append(operation(tensors[left_index], tensors[right_index]))
        differentiable_indices.append(len(values) - 1)

    # The operation list is a DAG program: every edge points to an earlier node.
    # Random parent reuse creates shared subgraphs and gradient fan-in.
    for _ in range(rng.randint(8, 16)):
        operation_name = rng.choice(("add", "subtract", "multiply", "divide", "negate"))
        # Every generated node descends from at least one trainable leaf.
        left_index = rng.choice(differentiable_indices)
        if operation_name == "negate":
            left_dual = values[left_index]
            values.append((-left_dual[0], [-g for g in left_dual[1]]))
            tensors.append(negate(tensors[left_index]))
            differentiable_indices.append(len(values) - 1)
            continue

        if operation_name in ("multiply", "divide"):
            # Mix trainable/trainable and trainable/constant binary paths.
            # Candidate denominators stay bounded away from zero and extreme
            # magnitudes so this tests graph composition, not overflow policy.
            safe_trainable = [
                index for index in differentiable_indices
                if 0.3 <= abs(values[index][0]) <= 2.0
            ]
            if safe_trainable and rng.random() < 0.5:
                right_index = rng.choice(safe_trainable)
            else:
                right_index = rng.randrange(constant_start, constant_end)
        else:
            right_index = rng.randrange(len(values))

        left_dual, right_dual = values[left_index], values[right_index]
        values.append(dual_operations[operation_name](left_dual, right_dual))
        operation = {
            "add": add,
            "subtract": subtract,
            "multiply": multiply,
            "divide": divide,
        }[operation_name]
        tensors.append(operation(tensors[left_index], tensors[right_index]))
        differentiable_indices.append(len(values) - 1)

    return leaf_count, values[-1], tensors[:leaf_count], tensors[-1]


@pytest.mark.parametrize("case", range(64))
def test_randomized_dag_vjps_match_independent_forward_dual_oracle(case):
    leaf_count, expected, leaves, result = _build_random_dag(20261214, case)

    # sum(scalar) is the identity map, and gives backward its scalar-loss API.
    loss = sum(result)
    loss.backward()

    actual = [
        leaf.grad.item() if leaf.grad is not None else 0.0
        for leaf in leaves
    ]
    assert result.item() == pytest.approx(expected[0], rel=2e-13, abs=2e-13)
    assert actual == pytest.approx(expected[1], rel=2e-11, abs=2e-11)
    assert len(actual) == leaf_count
