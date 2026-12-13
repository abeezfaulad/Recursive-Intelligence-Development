"""Transparent RID v3 CPU reference operations.

Research-only operations over the initial immutable owning float64 Tensor.
No broadcasting, views, mutation, or autodiff are implemented here.
"""

from __future__ import annotations

from prototypes.rid_v3.tensor import Tensor


def _require_tensor(value: Tensor, argument_name: str) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{argument_name} must be a Tensor")


def add(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise addition for tensors with exactly equal shapes."""
    _require_tensor(left, "left")
    _require_tensor(right, "right")
    if left.shape != right.shape:
        raise ValueError(
            f"add requires equal shapes; got {left.shape} and {right.shape}"
        )
    values = [
        a + b
        for a, b in zip(
            left.to_flat_list(), right.to_flat_list(), strict=True
        )
    ]
    return Tensor.from_flat(values, left.shape)


def multiply(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise multiplication for tensors with exactly equal shapes."""
    _require_tensor(left, "left")
    _require_tensor(right, "right")
    if left.shape != right.shape:
        raise ValueError(
            f"multiply requires equal shapes; got {left.shape} and {right.shape}"
        )
    values = [
        a * b
        for a, b in zip(
            left.to_flat_list(), right.to_flat_list(), strict=True
        )
    ]
    return Tensor.from_flat(values, left.shape)


def matmul(left: Tensor, right: Tensor) -> Tensor:
    """Reference rank-two matrix multiplication using explicit CPU loops."""
    _require_tensor(left, "left")
    _require_tensor(right, "right")
    if left.rank != 2 or right.rank != 2:
        raise ValueError("matmul currently requires two rank-two tensors")

    rows, inner_left = left.shape
    inner_right, columns = right.shape
    if inner_left != inner_right:
        raise ValueError(
            "matmul inner dimensions must match; "
            f"got {left.shape} and {right.shape}"
        )

    if rows == 0 or columns == 0:
        return Tensor.from_flat([], (rows, columns))

    left_values = left.to_flat_list()
    right_values = right.to_flat_list()

    def output_values():
        for row in range(rows):
            for column in range(columns):
                total = 0.0
                for inner in range(inner_left):
                    total += (
                        left_values[row * inner_left + inner]
                        * right_values[inner * columns + column]
                    )
                yield total

    return Tensor.from_flat(output_values(), (rows, columns))
