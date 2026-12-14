"""RID-owned CPU reference operations for contiguous float64 tensors.

No broadcasting, views, mutation, fused kernels, or external numerical runtime.
"""
from __future__ import annotations

from collections.abc import Iterator
import math

from prototypes.rid_v3.autograd import record_operation
from prototypes.rid_v3.tensor import Tensor, TensorEngine, _Float64Workspace, _element_count


def _require_tensor(value: Tensor, argument_name: str) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{argument_name} must be a Tensor")


def _same_engine(*tensors: Tensor) -> TensorEngine | None:
    """Require every operand to share one explicit engine owner."""
    engine = tensors[0].engine
    if any(tensor.engine is not engine for tensor in tensors[1:]):
        raise ValueError("tensor operands must belong to the same TensorEngine")
    return engine


def _workspace_pair(
    left: Tensor,
    right: Tensor,
    size: int,
    first_values,
    second_values,
) -> tuple[_Float64Workspace | None, _Float64Workspace | None]:
    """Allocate only required parent gradients, rolling back partial creation."""
    first = (
        _Float64Workspace.from_values(left.engine, size, first_values)
        if left.requires_grad
        else None
    )
    try:
        second = (
            _Float64Workspace.from_values(right.engine, size, second_values)
            if right.requires_grad
            else None
        )
    except BaseException:
        if first is not None:
            first.release()
        raise
    return first, second


def _same_shape(left: Tensor, right: Tensor, operation: str) -> None:
    if left.shape != right.shape:
        raise ValueError(
            f"{operation} requires equal shapes; got {left.shape} and {right.shape}"
        )


def _binary(
    left: Tensor, right: Tensor, operation: str, function, vjp
) -> Tensor:
    _require_tensor(left, "left")
    _require_tensor(right, "right")
    _same_shape(left, right, operation)
    engine = _same_engine(left, right)
    result = Tensor.from_flat(
        (
            function(left._read_flat(index), right._read_flat(index))
            for index in range(left.numel)
        ),
        left.shape,
        requires_grad=left.requires_grad or right.requires_grad,
        engine=engine,
    )
    if result.requires_grad:
        record_operation(
            result,
            (left, right),
            lambda upstream: vjp(upstream, left, right),
        )
    return result


def add(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise addition; operands must have identical shapes."""
    return _binary(
        left, right, "add", lambda a, b: a + b,
        lambda g, a, b: _workspace_pair(a, b, len(g), g, g),
    )


def subtract(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise subtraction; operands must have identical shapes."""
    return _binary(
        left, right, "subtract", lambda a, b: a - b,
        lambda g, a, b: _workspace_pair(
            a, b, len(g), g, (-value for value in g)
        ),
    )


def multiply(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise multiplication; operands must have identical shapes."""
    return _binary(
        left, right, "multiply", lambda a, b: a * b,
        lambda g, a, b: _workspace_pair(
            a,
            b,
            len(g),
            (up * b._read_flat(index) for index, up in enumerate(g)),
            (up * a._read_flat(index) for index, up in enumerate(g)),
        ),
    )


def _division_denominator_gradient(
    upstream: float, numerator: float, denominator: float
) -> float:
    """Evaluate -upstream*numerator/denominator**2 without avoidable range loss."""
    if not all(math.isfinite(value) for value in (upstream, numerator, denominator)):
        return -(upstream * numerator / denominator) / denominator

    upstream_mantissa, upstream_exponent = math.frexp(upstream)
    numerator_mantissa, numerator_exponent = math.frexp(numerator)
    denominator_mantissa, denominator_exponent = math.frexp(denominator)
    mantissa = (
        upstream_mantissa
        * numerator_mantissa
        / (denominator_mantissa * denominator_mantissa)
    )
    exponent = upstream_exponent + numerator_exponent - 2 * denominator_exponent
    try:
        return -math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.copysign(math.inf, -mantissa)


def divide(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise division; any positive or negative zero divisor is rejected."""
    def quotient(a: float, b: float) -> float:
        if b == 0.0:
            raise ZeroDivisionError("division by a zero tensor element")
        return a / b

    def quotient_vjp(g, a, b):
        if any(b._read_flat(index) == 0.0 for index in range(b.numel)):
            raise ZeroDivisionError("division backward encountered a zero divisor")
        return _workspace_pair(
            a,
            b,
            len(g),
            (up / b._read_flat(index) for index, up in enumerate(g)),
            (
                _division_denominator_gradient(
                    up,
                    a._read_flat(index),
                    b._read_flat(index),
                )
                for index, up in enumerate(g)
            ),
        )

    return _binary(left, right, "divide", quotient, quotient_vjp)


def negate(tensor: Tensor) -> Tensor:
    """Elementwise negation."""
    _require_tensor(tensor, "tensor")
    result = Tensor.from_flat(
        (-tensor._read_flat(index) for index in range(tensor.numel)),
        tensor.shape,
        requires_grad=tensor.requires_grad,
        engine=tensor.engine,
    )
    if result.requires_grad:
        record_operation(
            result,
            (tensor,),
            lambda g: (
                _Float64Workspace.from_values(
                    tensor.engine, len(g), (-value for value in g)
                ),
            ),
        )
    return result


def _coordinates(shape: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
    if not shape:
        yield ()
        return
    if any(size == 0 for size in shape):
        return
    coordinates: list[int] = [0] * len(shape)
    while True:
        yield tuple(coordinates)
        for axis in range(len(shape) - 1, -1, -1):
            coordinates[axis] += 1
            if coordinates[axis] < shape[axis]:
                break
            coordinates[axis] = 0
        else:
            return


def _flat_index(coordinates: tuple[int, ...], shape: tuple[int, ...]) -> int:
    offset = 0
    for index, size in zip(coordinates, shape, strict=True):
        offset = offset * size + index
    return offset


def _normalize_axis(axis: int, rank: int) -> int:
    if type(axis) is not int:
        raise TypeError("axis must be an integer or None")
    normalized = axis + rank if axis < 0 else axis
    if normalized < 0 or normalized >= rank:
        raise ValueError(f"axis {axis} is out of range for rank {rank}")
    return normalized


def _reduce(tensor: Tensor, axis: int | None, keepdims: bool, mean: bool) -> Tensor:
    _require_tensor(tensor, "tensor")
    if type(keepdims) is not bool:
        raise TypeError("keepdims must be a boolean")
    engine = tensor.engine
    if axis is None:
        if mean and tensor.numel == 0:
            raise ValueError("mean of an empty tensor is undefined")
        total = 0.0
        for index in range(tensor.numel):
            total += tensor._read_flat(index)
        result_values = [total / tensor.numel] if mean else [total]
        result_shape = (1,) * tensor.rank if keepdims else ()
        result = Tensor.from_flat(
            result_values,
            result_shape,
            requires_grad=tensor.requires_grad,
            engine=engine,
        )
        if result.requires_grad:
            divisor = tensor.numel if mean else 1
            record_operation(
                result, (tensor,),
                lambda g: (
                    _Float64Workspace.from_values(
                        engine,
                        tensor.numel,
                        (g[0] / divisor for _ in range(tensor.numel)),
                    ),
                ),
            )
        return result

    normalized_axis = _normalize_axis(axis, tensor.rank)
    reduced_size = tensor.shape[normalized_axis]
    result_shape = (
        tensor.shape[:normalized_axis] + (1,) + tensor.shape[normalized_axis + 1:]
        if keepdims
        else tensor.shape[:normalized_axis] + tensor.shape[normalized_axis + 1:]
    )
    output_count = _element_count(result_shape)
    if mean and reduced_size == 0 and output_count > 0:
        raise ValueError("mean of an empty reduction is undefined")

    def output_values():
        for output_coordinate in _coordinates(result_shape):
            base = (
                output_coordinate[:normalized_axis] + output_coordinate[normalized_axis + 1:]
                if keepdims else output_coordinate
            )
            total = 0.0
            for reduced_index in range(reduced_size):
                source = base[:normalized_axis] + (reduced_index,) + base[normalized_axis:]
                total += tensor._read_flat(_flat_index(source, tensor.shape))
            yield total / reduced_size if mean else total

    result = Tensor.from_flat(
        output_values(),
        result_shape,
        requires_grad=tensor.requires_grad,
        engine=engine,
    )
    if result.requires_grad:
        divisor = reduced_size if mean else 1
        def reduction_vjp(upstream):
            gradients = _Float64Workspace.zeros(engine, tensor.numel)
            try:
                for output_coordinate, upstream_value in zip(
                    _coordinates(result_shape), upstream, strict=True
                ):
                    base = (
                        output_coordinate[:normalized_axis]
                        + output_coordinate[normalized_axis + 1:]
                        if keepdims else output_coordinate
                    )
                    contribution = (
                        upstream_value / divisor if mean and divisor else upstream_value
                    )
                    for reduced_index in range(reduced_size):
                        source = (
                            base[:normalized_axis]
                            + (reduced_index,)
                            + base[normalized_axis:]
                        )
                        gradients[_flat_index(source, tensor.shape)] += contribution
                return (gradients,)
            except BaseException:
                gradients.release()
                raise
        record_operation(result, (tensor,), reduction_vjp)
    return result


def sum(tensor: Tensor, axis: int | None = None, *, keepdims: bool = False) -> Tensor:
    """Sequential float64 sum; empty reductions return the additive identity 0."""
    return _reduce(tensor, axis, keepdims, False)


def mean(tensor: Tensor, axis: int | None = None, *, keepdims: bool = False) -> Tensor:
    """Sequential float64 mean; may overflow before division for large finite inputs."""
    return _reduce(tensor, axis, keepdims, True)


def dot(left: Tensor, right: Tensor) -> Tensor:
    """Left-to-right float64 dot product of equal-length rank-one tensors."""
    _require_tensor(left, "left")
    _require_tensor(right, "right")
    if left.rank != 1 or right.rank != 1:
        raise ValueError("dot requires two rank-one tensors")
    if left.shape != right.shape:
        raise ValueError("dot requires vectors with equal lengths")
    engine = _same_engine(left, right)
    total = 0.0
    for index in range(left.numel):
        total += left._read_flat(index) * right._read_flat(index)
    result = Tensor.from_flat(
        [total],
        (),
        requires_grad=left.requires_grad or right.requires_grad,
        engine=engine,
    )
    if result.requires_grad:
        record_operation(
            result, (left, right),
            lambda g: _workspace_pair(
                left,
                right,
                right.numel,
                (g[0] * right._read_flat(index) for index in range(right.numel)),
                (g[0] * left._read_flat(index) for index in range(left.numel)),
            ),
        )
    return result


def matmul(left: Tensor, right: Tensor) -> Tensor:
    """Reference rank-two matrix multiplication with left-to-right accumulation."""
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
    engine = _same_engine(left, right)
    def output_values():
        for row in range(rows):
            for column in range(columns):
                total = 0.0
                for inner in range(inner_left):
                    total += (
                        left._read_flat(row * inner_left + inner)
                        * right._read_flat(inner * columns + column)
                    )
                yield total
    result = Tensor.from_flat(
        output_values(),
        (rows, columns),
        requires_grad=left.requires_grad or right.requires_grad,
        engine=engine,
    )
    if result.requires_grad:
        def matmul_vjp(upstream):
            grad_a = (
                _Float64Workspace.zeros(engine, left.numel)
                if left.requires_grad else None
            )
            try:
                grad_b = (
                    _Float64Workspace.zeros(engine, right.numel)
                    if right.requires_grad else None
                )
            except BaseException:
                if grad_a is not None:
                    grad_a.release()
                raise
            try:
                for row in range(rows):
                    for column in range(columns):
                        g = upstream[row * columns + column]
                        for inner in range(inner_left):
                            if grad_a is not None:
                                grad_a[row * inner_left + inner] += (
                                    g * right._read_flat(inner * columns + column)
                                )
                            if grad_b is not None:
                                grad_b[inner * columns + column] += (
                                    g * left._read_flat(row * inner_left + inner)
                                )
                return grad_a, grad_b
            except BaseException:
                if grad_a is not None:
                    grad_a.release()
                if grad_b is not None:
                    grad_b.release()
                raise
        record_operation(result, (left, right), matmul_vjp)
    return result
