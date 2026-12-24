"""RID-owned CPU reference operations for typed RID tensors.

Supports right-aligned broadcasting and validated read-only strided views.
No in-place mutation, fused kernels, or external numerical runtime is used.
"""
from __future__ import annotations

from collections.abc import Iterator
import math

from rid_v3.autograd import record_operation
from rid_v3.dtype import DType, accumulation_dtype, promote_types
from rid_v3.kernels import (
    execute_binary, execute_dot, execute_matmul, execute_reduce_sum, execute_unary,
)
from rid_v3.tensor import (
    Tensor, TensorEngine, _Float64Workspace, _element_count, _normalize_shape,
)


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


def _broadcast_shape(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    """Return the right-aligned broadcast shape or reject incompatible dimensions."""
    rank = max(len(left), len(right))
    padded_left = (1,) * (rank - len(left)) + left
    padded_right = (1,) * (rank - len(right)) + right
    result = []
    for axis, (a, b) in enumerate(zip(padded_left, padded_right, strict=True)):
        if a != b and a != 1 and b != 1:
            raise ValueError(
                f"shapes {left} and {right} are not broadcast-compatible "
                f"(axis {axis}: {a} versus {b})"
            )
        result.append(b if a == 1 else a)
    return tuple(result)


def _binary(
    left: Tensor, right: Tensor, operation: str, function, vjp,
    differentiable_vjp=None,
    differentiable_jvp=None,
) -> Tensor:
    _require_tensor(left, "left")
    _require_tensor(right, "right")
    engine = _same_engine(left, right)
    output_shape = _broadcast_shape(left.shape, right.shape)
    output_dtype = DType.FLOAT64 if operation == "divide" and left.dtype not in (DType.FLOAT32, DType.FLOAT64) and right.dtype not in (DType.FLOAT32, DType.FLOAT64) else promote_types(left.dtype, right.dtype)
    if left.shape != output_shape:
        left = broadcast_to_view(left, output_shape)
    if right.shape != output_shape:
        right = broadcast_to_view(right, output_shape)
    result = Tensor.from_flat(
        execute_binary(left, right, function),
        output_shape,
        requires_grad=left.requires_grad or right.requires_grad,
        engine=engine,
        dtype=output_dtype,
    )
    if result.requires_grad:
        def binary_jvp(tangents):
            left_tangent, right_tangent = tangents
            values = []
            for index in range(_element_count(output_shape)):
                a, b = left._read_flat(index), right._read_flat(index)
                da = 0.0 if left_tangent is None else left_tangent[index]
                db = 0.0 if right_tangent is None else right_tangent[index]
                if operation == "add":
                    value = da + db
                elif operation == "subtract":
                    value = da - db
                elif operation == "multiply":
                    value = da * b + a * db
                elif operation == "divide":
                    if b == 0.0:
                        raise ZeroDivisionError("division JVP encountered a zero divisor")
                    value = da / b + _division_denominator_gradient(db, a, b)
                else:
                    raise RuntimeError(f"missing binary JVP rule for {operation}")
                values.append(value)
            return _Float64Workspace.from_values(engine, _element_count(output_shape), values)
        record_operation(
            result, (left, right),
            lambda upstream: vjp(upstream, left, right),
            binary_jvp,
            differentiable_vjp=(
                None if differentiable_vjp is None else
                lambda upstream: differentiable_vjp(upstream, left, right)
            ),
            differentiable_jvp=(
                None if differentiable_jvp is None else
                lambda tangents: differentiable_jvp(tangents, left, right)
            ),
        )
    return result



def _zero_tangent_like(tensor: Tensor) -> Tensor:
    return Tensor.from_flat(
        (0.0 for _ in range(tensor.numel)), tensor.shape,
        engine=tensor.engine, dtype=tensor.dtype,
    )



def _binary_graph_jvp(operation, tangents, left, right):
    """Compose a differentiable binary JVP from RID Tensor operations."""
    from rid_v3.ops import add as tensor_add, subtract as tensor_subtract
    from rid_v3.ops import multiply as tensor_multiply, divide as tensor_divide
    left_tangent, right_tangent = tangents
    if left_tangent is None:
        left_tangent = Tensor.from_flat(
            [0.0] * left.numel, left.shape, engine=left.engine, dtype=left.dtype,
        )
    if right_tangent is None:
        right_tangent = Tensor.from_flat(
            [0.0] * right.numel, right.shape, engine=right.engine, dtype=right.dtype,
        )
    if operation == "add":
        return tensor_add(left_tangent, right_tangent)
    if operation == "subtract":
        return tensor_subtract(left_tangent, right_tangent)
    if operation == "multiply":
        if tangents[0] is None:
            return tensor_multiply(left, right_tangent)
        if tangents[1] is None:
            return tensor_multiply(left_tangent, right)
        return tensor_add(
            tensor_multiply(left_tangent, right),
            tensor_multiply(left, right_tangent),
        )
    if operation == "divide":
        if tangents[1] is None:
            return tensor_divide(left_tangent, right)
        denominator = tensor_multiply(right, right)
        if tangents[0] is None:
            return tensor_divide(
                negate(tensor_multiply(left, right_tangent)), denominator,
            )
        numerator = tensor_subtract(
            tensor_multiply(left_tangent, right),
            tensor_multiply(left, right_tangent),
        )
        return tensor_divide(numerator, denominator)
    raise RuntimeError(f"missing differentiable binary JVP rule for {operation}")


def add(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise addition with right-aligned broadcasting."""
    return _binary(
        left, right, "add", lambda a, b: a + b,
        lambda g, a, b: _workspace_pair(a, b, len(g), g, g),
        lambda g, a, b: (g if a.requires_grad else None, g if b.requires_grad else None),
        lambda tangents, a, b: _binary_graph_jvp("add", tangents, a, b),
    )


def subtract(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise subtraction with right-aligned broadcasting."""
    return _binary(
        left, right, "subtract", lambda a, b: a - b,
        lambda g, a, b: _workspace_pair(
            a, b, len(g), g, (-value for value in g)
        ),
        lambda g, a, b: (
            g if a.requires_grad else None,
            negate(g) if b.requires_grad else None,
        ),
        lambda tangents, a, b: _binary_graph_jvp("subtract", tangents, a, b),
    )


def multiply(left: Tensor, right: Tensor) -> Tensor:
    """Elementwise multiplication with right-aligned shape broadcasting."""
    return _binary(
        left, right, "multiply", lambda a, b: a * b,
        lambda g, a, b: _workspace_pair(
            a,
            b,
            len(g),
            (up * b._read_flat(index) for index, up in enumerate(g)),
            (up * a._read_flat(index) for index, up in enumerate(g)),
        ),
        lambda g, a, b: (
            multiply(g, b) if a.requires_grad else None,
            multiply(g, a) if b.requires_grad else None,
        ),
        lambda tangents, a, b: _binary_graph_jvp("multiply", tangents, a, b),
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

    return _binary(
        left, right, "divide", quotient, quotient_vjp,
        lambda g, a, b: (
            divide(g, b) if a.requires_grad else None,
            negate(divide(multiply(g, a), multiply(b, b))) if b.requires_grad else None,
        ),
        lambda tangents, a, b: _binary_graph_jvp("divide", tangents, a, b),
    )


def negate(tensor: Tensor) -> Tensor:
    """Elementwise negation."""
    _require_tensor(tensor, "tensor")
    result = Tensor.from_flat(
        execute_unary(tensor, lambda value: -value),
        tensor.shape,
        requires_grad=tensor.requires_grad,
        engine=tensor.engine,
        dtype=DType.INT64 if tensor.dtype is DType.BOOL else tensor.dtype,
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
            lambda tangents: _Float64Workspace.from_values(
                tensor.engine, tensor.numel,
                (0.0 if tangents[0] is None else -tangents[0][i]
                 for i in range(tensor.numel)),
            ),
            differentiable_vjp=lambda upstream: (negate(upstream),),
            differentiable_jvp=lambda tangents: negate(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0]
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


def _gather_by_source(
    source: Tensor, parent: Tensor, output_shape: tuple[int, ...],
    source_flat, coordinates,
) -> Tensor:
    """Gather a Tensor through an explicit logical-index map with graph rules."""
    result = Tensor.from_flat(
        (source._read_flat(source_flat(coordinate)) for coordinate in coordinates),
        output_shape, requires_grad=source.requires_grad,
        engine=source.engine, dtype=source.dtype,
    )
    if result.requires_grad:
        def gather_vjp(upstream):
            values = [0.0] * parent.numel
            for coordinate in coordinates:
                values[source_flat(coordinate)] += upstream._read_flat(
                    _flat_index(coordinate, output_shape)
                )
            return (_Float64Workspace.from_values(parent.engine, parent.numel, values),)

        def gather_jvp(tangents):
            tangent = tangents[0]
            return _Float64Workspace.from_values(
                source.engine, result.numel,
                (0.0 if tangent is None else
                 tangent[source_flat(coordinate)] for coordinate in coordinates),
            )

        record_operation(
            result, (source,), gather_vjp, gather_jvp,
            differentiable_vjp=lambda upstream: (
                _scatter_gradient(upstream, source, source_flat),
            ),
            differentiable_jvp=lambda tangents: _gather_by_source(
                _zero_tangent_like(source) if tangents[0] is None else tangents[0],
                source, output_shape, source_flat, coordinates,
            ),
        )
    return result


def _scatter_gradient(upstream: Tensor, parent: Tensor, source_flat) -> Tensor:
    """Scatter a Tensor-valued cotangent and retain its graph for higher derivatives."""
    values = [0.0] * parent.numel
    coordinates = tuple(_coordinates(upstream.shape))
    for index, coordinate in enumerate(coordinates):
        values[source_flat(coordinate)] += upstream._read_flat(index)
    result = Tensor.from_flat(
        values, parent.shape, requires_grad=upstream.requires_grad,
        engine=parent.engine, dtype=parent.dtype,
    )
    if result.requires_grad:
        def scatter_vjp(cotangent):
            return (_Float64Workspace.from_values(
                upstream.engine, upstream.numel,
                (cotangent[source_flat(coordinate)] for coordinate in coordinates),
            ),)

        def scatter_jvp(tangents):
            tangent = tangents[0]
            return _Float64Workspace.from_values(
                parent.engine, parent.numel,
                (0.0 for _ in range(parent.numel)) if tangent is None else
                _scatter_values(tangent, parent.numel, source_flat, coordinates),
            )

        def scatter_differentiable_vjp(cotangent):
            return (_gather_by_source(
                cotangent, upstream, upstream.shape, source_flat, coordinates,
            ),)

        record_operation(
            result, (upstream,), scatter_vjp, scatter_jvp,
            differentiable_vjp=scatter_differentiable_vjp,
            differentiable_jvp=lambda tangents: _scatter_gradient(
                _zero_tangent_like(upstream) if tangents[0] is None else tangents[0],
                parent, source_flat,
            ),
        )
    return result


def _scatter_values(tangent, size, source_flat, coordinates):
    values = [0.0] * size
    for index, coordinate in enumerate(coordinates):
        values[source_flat(coordinate)] += tangent[index]
    return values


def broadcast_to(tensor: Tensor, shape) -> Tensor:
    """Materialize NumPy-style right-aligned broadcasting as independent storage."""
    _require_tensor(tensor, "tensor")
    output_shape = _normalize_shape(shape)
    if len(output_shape) < tensor.rank:
        raise ValueError("broadcast target rank cannot be smaller than input rank")
    padded = (1,) * (len(output_shape) - tensor.rank) + tensor.shape
    for axis, (source, target) in enumerate(zip(padded, output_shape, strict=True)):
        if source != target and source != 1:
            raise ValueError(
                f"cannot broadcast input shape {tensor.shape} to {output_shape}: "
                f"axis {axis} has size {source}, target {target}"
            )
    _element_count(output_shape)
    def source_index(output_coordinate):
        aligned = tuple(
            0 if source_dimension == 1 else coordinate
            for source_dimension, coordinate in zip(padded, output_coordinate, strict=True)
        )
        return _flat_index(aligned[len(padded) - tensor.rank:], tensor.shape)
    result = Tensor.from_flat(
        (
            tensor._read_flat(source_index(coordinate))
            for coordinate in _coordinates(output_shape)
        ),
        output_shape,
        requires_grad=tensor.requires_grad,
        engine=tensor.engine,
        dtype=tensor.dtype,
    )
    if result.requires_grad:
        def broadcast_vjp(upstream):
            gradient = _Float64Workspace.zeros(tensor.engine, tensor.numel)
            try:
                for coordinate, value in zip(_coordinates(output_shape), upstream, strict=True):
                    gradient[source_index(coordinate)] += value
                return (gradient,)
            except BaseException:
                gradient.release()
                raise
        def broadcast_jvp(tangents):
            tangent = tangents[0]
            return _Float64Workspace.from_values(
                tensor.engine, _element_count(output_shape),
                (0.0 if tangent is None else tangent[source_index(coordinate)]
                 for coordinate in _coordinates(output_shape)),
            )
        record_operation(
            result, (tensor,), broadcast_vjp, broadcast_jvp,
            differentiable_vjp=lambda upstream: (
                _scatter_gradient(upstream, tensor, source_index),
            ),
            differentiable_jvp=lambda tangents: broadcast_to(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0], output_shape
            ),
        )
    return result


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
        totals = execute_reduce_sum(tensor, (range(tensor.numel),))
        total = next(totals)
        result_values = [total / tensor.numel] if mean else [total]
        result_shape = (1,) * tensor.rank if keepdims else ()
        result = Tensor.from_flat(
            result_values,
            result_shape,
            requires_grad=tensor.requires_grad,
            engine=engine,
            dtype=DType.FLOAT64 if mean else accumulation_dtype(tensor.dtype),
        )
        if result.requires_grad:
            divisor = tensor.numel if mean else 1
            def reduction_jvp(tangents):
                tangent = tangents[0]
                total = 0.0
                if tangent is not None:
                    for tangent_value in tangent:
                        total += tangent_value
                value = total / divisor
                return _Float64Workspace.from_values(
                    engine, _element_count(result_shape), (value for _ in range(_element_count(result_shape)))
                )
            record_operation(
                result, (tensor,),
                lambda g: (
                    _Float64Workspace.from_values(
                        engine, tensor.numel,
                        (g[0] / divisor for _ in range(tensor.numel)),
                    ),
                ),
                reduction_jvp,
                differentiable_jvp=lambda tangents: (
                    divide(
                        sum(_zero_tangent_like(tensor) if tangents[0] is None else tangents[0], keepdims=keepdims),
                        Tensor.from_flat([divisor], (), engine=engine),
                    ) if mean and divisor else
                    sum(_zero_tangent_like(tensor) if tangents[0] is None else tangents[0], keepdims=keepdims)
                ),
                differentiable_vjp=lambda upstream: (
                    divide(
                        broadcast_to(upstream, tensor.shape),
                        Tensor.from_flat([divisor], (), engine=engine),
                    ) if mean and divisor else broadcast_to(upstream, tensor.shape),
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

    def index_groups():
        for output_coordinate in _coordinates(result_shape):
            base = (
                output_coordinate[:normalized_axis] + output_coordinate[normalized_axis + 1:]
                if keepdims else output_coordinate
            )
            if tensor.is_contiguous and normalized_axis == tensor.rank - 1:
                output_flat = _flat_index(output_coordinate, result_shape)
                start = output_flat * reduced_size
                yield range(start, start + reduced_size)
            else:
                yield (
                    _flat_index(
                        base[:normalized_axis] + (reduced_index,) + base[normalized_axis:],
                        tensor.shape,
                    )
                    for reduced_index in range(reduced_size)
                )

    def output_values():
        totals = execute_reduce_sum(tensor, index_groups())
        for total in totals:
            yield total / reduced_size if mean and reduced_size else total

    result = Tensor.from_flat(
        output_values(),
        result_shape,
        requires_grad=tensor.requires_grad,
        engine=engine,
        dtype=DType.FLOAT64 if mean else accumulation_dtype(tensor.dtype),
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
        def reduction_jvp(tangents):
            tangent = tangents[0]
            def values():
                for output_coordinate in _coordinates(result_shape):
                    base = (
                        output_coordinate[:normalized_axis]
                        + output_coordinate[normalized_axis + 1:]
                        if keepdims else output_coordinate
                    )
                    group = []
                    for reduced_index in range(reduced_size):
                        source = (
                            base[:normalized_axis] + (reduced_index,)
                            + base[normalized_axis:]
                        )
                        flat = _flat_index(source, tensor.shape)
                        group.append(0.0 if tangent is None else tangent[flat])
                    total = 0.0
                    for tangent_value in group:
                        total += tangent_value
                    yield total / divisor if mean and divisor else total
            return _Float64Workspace.from_values(engine, _element_count(result_shape), values())
        def reduction_differentiable_vjp(upstream):
            expanded = upstream if keepdims else unsqueeze(upstream, normalized_axis)
            expanded = broadcast_to(expanded, tensor.shape)
            if mean and divisor:
                expanded = divide(
                    expanded, Tensor.from_flat([divisor], (), engine=engine),
                )
            return (expanded,)
        record_operation(
            result, (tensor,), reduction_vjp, reduction_jvp,
            differentiable_vjp=reduction_differentiable_vjp,
            differentiable_jvp=lambda tangents: (
                divide(
                    sum(_zero_tangent_like(tensor) if tangents[0] is None else tangents[0], axis=normalized_axis, keepdims=keepdims),
                    Tensor.from_flat([divisor], (), engine=engine),
                ) if mean and divisor else
                sum(_zero_tangent_like(tensor) if tangents[0] is None else tangents[0], axis=normalized_axis, keepdims=keepdims)
            ),
        )
    return result


def sum(tensor: Tensor, axis: int | None = None, *, keepdims: bool = False) -> Tensor:
    """Sum using dtype-specific accumulation; empty reductions return additive identity 0."""
    return _reduce(tensor, axis, keepdims, False)


def mean(tensor: Tensor, axis: int | None = None, *, keepdims: bool = False) -> Tensor:
    """Sequential float64 mean; a non-empty reduction group is required."""
    return _reduce(tensor, axis, keepdims, True)


def dot(left: Tensor, right: Tensor) -> Tensor:
    """Left-to-right dot product with promoted, dtype-specific accumulation."""
    _require_tensor(left, "left")
    _require_tensor(right, "right")
    if left.rank != 1 or right.rank != 1:
        raise ValueError("dot requires two rank-one tensors")
    if left.shape != right.shape:
        raise ValueError("dot requires vectors with equal lengths")
    engine = _same_engine(left, right)
    total = execute_dot(left, right)
    result = Tensor.from_flat(
        [total],
        (),
        requires_grad=left.requires_grad or right.requires_grad,
        engine=engine,
        dtype=accumulation_dtype(promote_types(left.dtype, right.dtype)),
    )
    if result.requires_grad:
        def dot_tangent(tangents):
            da, db = tangents
            total = 0.0
            for index in range(left.numel):
                da_value = 0.0 if da is None else da[index]
                db_value = 0.0 if db is None else db[index]
                total += (
                    da_value * right._read_flat(index)
                    + left._read_flat(index) * db_value
                )
            return total
        record_operation(
            result, (left, right),
            lambda g: _workspace_pair(
                left,
                right,
                right.numel,
                (g[0] * right._read_flat(index) for index in range(right.numel)),
                (g[0] * left._read_flat(index) for index in range(left.numel)),
            ),
            lambda tangents: _Float64Workspace.from_values(
                engine, 1, (dot_tangent(tangents),),
            ),
            differentiable_jvp=lambda tangents: add(
                dot(_zero_tangent_like(left) if tangents[0] is None else tangents[0], right),
                dot(left, _zero_tangent_like(right) if tangents[1] is None else tangents[1]),
            ),
            differentiable_vjp=lambda upstream: (
                multiply(right, broadcast_to_view(upstream, left.shape))
                if left.requires_grad else None,
                multiply(left, broadcast_to_view(upstream, right.shape))
                if right.requires_grad else None,
            ),
        )
    return result


def matmul(left: Tensor, right: Tensor) -> Tensor:
    """Reference rank-two matrix multiplication with checked dtype-specific outputs."""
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
        yield from execute_matmul(left, right, rows, inner_left, columns)
    result = Tensor.from_flat(
        output_values(),
        (rows, columns),
        requires_grad=left.requires_grad or right.requires_grad,
        engine=engine,
        dtype=accumulation_dtype(promote_types(left.dtype, right.dtype)),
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
        def matmul_jvp(tangents):
            da, db = tangents
            values = []
            for row in range(rows):
                for column in range(columns):
                    total = 0.0
                    for inner in range(inner_left):
                        a_index = row * inner_left + inner
                        b_index = inner * columns + column
                        da_value = 0.0 if da is None else da[a_index]
                        db_value = 0.0 if db is None else db[b_index]
                        total += (
                            da_value * right._read_flat(b_index)
                            + left._read_flat(a_index) * db_value
                        )
                    values.append(total)
            return _Float64Workspace.from_values(engine, rows * columns, values)
        def matmul_differentiable_vjp(upstream):
            left_gradient = (
                matmul(upstream, permute_view(right, (1, 0)))
                if left.requires_grad else None
            )
            right_gradient = (
                matmul(permute_view(left, (1, 0)), upstream)
                if right.requires_grad else None
            )
            return left_gradient, right_gradient
        record_operation(
            result, (left, right), matmul_vjp, matmul_jvp,
            differentiable_vjp=matmul_differentiable_vjp,
            differentiable_jvp=lambda tangents: add(
                matmul(_zero_tangent_like(left) if tangents[0] is None else tangents[0], right),
                matmul(left, _zero_tangent_like(right) if tangents[1] is None else tangents[1]),
            ),
        )
    return result


def _normalize_axis(axis: int, rank: int, argument_name: str = "axis") -> int:
    if type(axis) is not int:
        raise TypeError(f"{argument_name} must be an integer")
    if axis < -rank or axis >= rank:
        raise ValueError(f"{argument_name} {axis} is out of range for rank-{rank} tensor")
    return axis % rank


def _permuted_flat_values(values, input_shape: tuple[int, ...], permutation: tuple[int, ...]):
    """Yield a copy in permuted row-major order without materializing coordinates."""
    output_shape = tuple(input_shape[axis] for axis in permutation)
    rank = len(input_shape)
    output_count = _element_count(output_shape)
    for output_flat in range(output_count):
        remainder = output_flat
        output_coordinates = [0] * rank
        for axis in range(rank - 1, -1, -1):
            dimension = output_shape[axis]
            output_coordinates[axis] = remainder % dimension
            remainder //= dimension
        input_coordinates = [0] * rank
        for output_axis, input_axis in enumerate(permutation):
            input_coordinates[input_axis] = output_coordinates[output_axis]
        input_flat = 0
        for coordinate, dimension in zip(input_coordinates, input_shape, strict=True):
            input_flat = input_flat * dimension + coordinate
        yield values._read_flat(input_flat) if isinstance(values, Tensor) else values[input_flat]


def reshape(tensor: Tensor, shape) -> Tensor:
    """Return an independent row-major copy with a new shape and identical values."""
    _require_tensor(tensor, "tensor")
    normalized_shape = _normalize_shape(shape)
    if _element_count(normalized_shape) != tensor.numel:
        raise ValueError(
            f"reshape cannot change element count from {tensor.numel} "
            f"to {_element_count(normalized_shape)}"
        )
    result = Tensor.from_flat(
        (tensor._read_flat(index) for index in range(tensor.numel)),
        normalized_shape,
        requires_grad=tensor.requires_grad,
        engine=tensor.engine,
        dtype=tensor.dtype,
    )
    if result.requires_grad:
        record_operation(
            result, (tensor,), lambda upstream: (upstream.copy(),),
            lambda tangents: (
                _Float64Workspace.zeros(tensor.engine, tensor.numel)
                if tangents[0] is None else tangents[0].copy()
            ),
            differentiable_vjp=lambda upstream: (reshape(upstream, tensor.shape),),
            differentiable_jvp=lambda tangents: reshape(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0], normalized_shape
            ),
        )
    return result


def flatten(tensor: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    """Flatten an inclusive dimension range into one dimension; result owns a copy."""
    _require_tensor(tensor, "tensor")
    if type(start_dim) is not int or type(end_dim) is not int:
        raise TypeError("flatten dimensions must be integers, not booleans")
    if tensor.rank == 0:
        if start_dim == 0 and end_dim == -1:
            return reshape(tensor, (1,))
        raise ValueError("flatten dimension range is invalid for a scalar tensor")
    start = _normalize_axis(start_dim, tensor.rank, "start_dim")
    end = _normalize_axis(end_dim, tensor.rank, "end_dim")
    if start > end:
        raise ValueError("flatten start_dim must not follow end_dim")
    merged = 1
    for dimension in tensor.shape[start : end + 1]:
        merged *= dimension
    shape = tensor.shape[:start] + (merged,) + tensor.shape[end + 1 :]
    return reshape(tensor, shape)


def permute(tensor: Tensor, dims) -> Tensor:
    """Return an independent copy with dimensions reordered by a full permutation."""
    _require_tensor(tensor, "tensor")
    if isinstance(dims, (str, bytes)):
        raise TypeError("dims must be an iterable of integer axes")
    try:
        permutation = tuple(dims)
    except TypeError as exc:
        raise TypeError("dims must be an iterable of integer axes") from exc
    if len(permutation) != tensor.rank:
        raise ValueError(
            f"permute requires {tensor.rank} axes; received {len(permutation)}"
        )
    if any(type(axis) is not int for axis in permutation):
        raise TypeError("permutation axes must be integers, not booleans")
    if sorted(permutation) != list(range(tensor.rank)):
        raise ValueError("dims must contain each tensor axis exactly once")
    output_shape = tuple(tensor.shape[axis] for axis in permutation)
    result = Tensor.from_flat(
        _permuted_flat_values(tensor, tensor.shape, permutation),
        output_shape,
        requires_grad=tensor.requires_grad,
        engine=tensor.engine,
        dtype=tensor.dtype,
    )
    if result.requires_grad:
        inverse = tuple(permutation.index(axis) for axis in range(tensor.rank))

        def permute_vjp(upstream):
            return (
                _Float64Workspace.from_values(
                    tensor.engine,
                    tensor.numel,
                    _permuted_flat_values(upstream, output_shape, inverse),
                ),
            )

        def permute_jvp(tangents):
            tangent = tangents[0]
            if tangent is None:
                return _Float64Workspace.zeros(tensor.engine, _element_count(output_shape))
            return _Float64Workspace.from_values(
                tensor.engine, _element_count(output_shape),
                _permuted_flat_values(tangent, tensor.shape, permutation),
            )
        record_operation(
            result, (tensor,), permute_vjp, permute_jvp,
            differentiable_vjp=lambda upstream: (permute(upstream, inverse),),
            differentiable_jvp=lambda tangents: permute(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0], permutation
            ),
        )
    return result


def transpose(tensor: Tensor, dim0: int = 0, dim1: int = 1) -> Tensor:
    """Swap two axes and return an independent copy."""
    _require_tensor(tensor, "tensor")
    if tensor.rank < 2:
        raise ValueError("transpose requires a tensor of rank at least two")
    first = _normalize_axis(dim0, tensor.rank, "dim0")
    second = _normalize_axis(dim1, tensor.rank, "dim1")
    permutation = list(range(tensor.rank))
    permutation[first], permutation[second] = permutation[second], permutation[first]
    return permute(tensor, permutation)


def unsqueeze(tensor: Tensor, axis: int) -> Tensor:
    """Insert a length-one dimension and return an independent copy."""
    _require_tensor(tensor, "tensor")
    if type(axis) is not int:
        raise TypeError("axis must be an integer")
    if axis < -(tensor.rank + 1) or axis > tensor.rank:
        raise ValueError(f"axis {axis} is out of range for unsqueeze")
    normalized = axis if axis >= 0 else axis + tensor.rank + 1
    shape = tensor.shape[:normalized] + (1,) + tensor.shape[normalized:]
    return reshape(tensor, shape)


def squeeze(tensor: Tensor, axis: int | None = None) -> Tensor:
    """Remove singleton dimensions; a selected non-singleton axis is an error."""
    _require_tensor(tensor, "tensor")
    if axis is None:
        shape = tuple(dimension for dimension in tensor.shape if dimension != 1)
        return reshape(tensor, shape)
    normalized = _normalize_axis(axis, tensor.rank)
    if tensor.shape[normalized] != 1:
        raise ValueError(f"cannot squeeze axis {normalized} with size {tensor.shape[normalized]}")
    shape = tensor.shape[:normalized] + tensor.shape[normalized + 1 :]
    return reshape(tensor, shape)


def _unary(tensor: Tensor, operation: str, function, derivative, differentiable_vjp=None, differentiable_jvp=None) -> Tensor:
    _require_tensor(tensor, "tensor")
    result = Tensor.from_flat(
        execute_unary(tensor, function),
        tensor.shape,
        requires_grad=tensor.requires_grad,
        engine=tensor.engine,
        dtype=tensor.dtype if tensor.dtype in (DType.FLOAT32, DType.FLOAT64) else DType.FLOAT64,
    )
    if result.requires_grad:
        def unary_vjp(upstream):
            return (
                _Float64Workspace.from_values(
                    tensor.engine,
                    tensor.numel,
                    (
                        upstream[index] * derivative(
                            tensor._read_flat(index), function(tensor._read_flat(index))
                        )
                        for index in range(tensor.numel)
                    ),
                ),
            )
        def unary_jvp(tangents):
            tangent = tangents[0]
            return _Float64Workspace.from_values(
                tensor.engine, tensor.numel,
                (0.0 if tangent is None else
                 tangent[index] * derivative(
                     tensor._read_flat(index), function(tensor._read_flat(index))
                 ) for index in range(tensor.numel)),
            )
        record_operation(
            result, (tensor,), unary_vjp, unary_jvp,
            differentiable_vjp=(
                None if differentiable_vjp is None else
                lambda upstream: (differentiable_vjp(upstream, tensor, result),)
            ),
            differentiable_jvp=(
                None if differentiable_jvp is None else
                lambda tangents: differentiable_jvp(
                    _zero_tangent_like(tensor) if tangents[0] is None else tangents[0],
                    tensor, result,
                )
            ),
        )
    return result


def exp(tensor: Tensor) -> Tensor:
    """Elementwise exponential; finite overflow follows IEEE-754 and yields +infinity."""
    def exponential(value):
        try:
            return math.exp(value)
        except OverflowError:
            return math.inf
    return _unary(
        tensor, "exp", exponential, lambda _x, y: y,
        lambda upstream, _input, output: multiply(upstream, output),
        lambda tangent, _input, output: multiply(tangent, output),
    )


def log(tensor: Tensor) -> Tensor:
    """Elementwise natural logarithm; negative values and zero are domain errors."""
    def logarithm(value):
        if value <= 0.0:
            raise ValueError("log is undefined for zero or negative tensor elements")
        return math.log(value)
    def logarithm_derivative(value, _result):
        return 1.0 / value
    return _unary(
        tensor, "log", logarithm, logarithm_derivative,
        lambda upstream, input_tensor, _output: divide(upstream, input_tensor),
        lambda tangent, input_tensor, _output: divide(tangent, input_tensor),
    )


def sqrt(tensor: Tensor) -> Tensor:
    """Elementwise square root; negative values are domain errors.

    The reverse-mode derivative at exactly zero is undefined and is rejected
    during backward rather than silently assigning an arbitrary subgradient.
    """
    def square_root(value):
        if value < 0.0:
            raise ValueError("sqrt is undefined for negative tensor elements")
        return math.sqrt(value)
    def square_root_derivative(_value, result):
        if result == 0.0:
            raise ValueError("sqrt derivative is undefined at zero")
        return 0.5 / result
    return _unary(
        tensor, "sqrt", square_root, square_root_derivative,
        lambda upstream, _input, output: divide(
            upstream,
            multiply(
                Tensor.from_flat([2.0], (), engine=output.engine), output,
            ),
        ),
        lambda tangent, _input, output: divide(
            tangent,
            multiply(Tensor.from_flat([2.0], (), engine=output.engine), output),
        ),
    )


def slice_tensor(tensor: Tensor, key) -> Tensor:
    """Materialize basic integer/slice indexing; negative steps are copy-only.

    Exactly one ellipsis is accepted. New-axis indexing and advanced indexing
    are intentionally handled by separate operations rather than guessed.
    """
    _require_tensor(tensor, "tensor")
    if not isinstance(key, tuple):
        key = (key,)
    if key.count(Ellipsis) > 1:
        raise IndexError("an index can only have one ellipsis")
    if any(item is None for item in key):
        raise IndexError("new-axis indexing is not supported; use unsqueeze")
    consuming = len(key) - (1 if Ellipsis in key else 0)
    if consuming > tensor.rank:
        raise IndexError("too many indices for tensor")
    if Ellipsis in key:
        position = key.index(Ellipsis)
        fill = tensor.rank - consuming
        key = key[:position] + (slice(None),) * fill + key[position + 1:]
    else:
        key = key + (slice(None),) * (tensor.rank - len(key))

    selectors = []
    output_shape = []
    for axis, (selector, dimension) in enumerate(zip(key, tensor.shape, strict=True)):
        if type(selector) is int:
            normalized = selector + dimension if selector < 0 else selector
            if normalized < 0 or normalized >= dimension:
                raise IndexError(
                    f"index {selector} is out of bounds for axis {axis} with size {dimension}"
                )
            selectors.append(normalized)
        elif isinstance(selector, slice):
            try:
                selected = range(*selector.indices(dimension))
            except (TypeError, ValueError) as exc:
                raise TypeError(f"invalid slice for axis {axis}") from exc
            selectors.append(selected)
            output_shape.append(len(selected))
        else:
            raise IndexError("basic indexing accepts only integers, slices, and one ellipsis")

    normalized_output_shape = tuple(output_shape)
    _element_count(normalized_output_shape)

    def source_flat(output_coordinate):
        source_coordinate = []
        output_axis = 0
        for selector in selectors:
            if isinstance(selector, int):
                source_coordinate.append(selector)
            else:
                source_coordinate.append(selector[output_coordinate[output_axis]])
                output_axis += 1
        return _flat_index(tuple(source_coordinate), tensor.shape)

    result = Tensor.from_flat(
        (
            tensor._read_flat(source_flat(coordinate))
            for coordinate in _coordinates(normalized_output_shape)
        ),
        normalized_output_shape,
        requires_grad=tensor.requires_grad,
        engine=tensor.engine,
        dtype=tensor.dtype,
    )
    if result.requires_grad:
        def slice_vjp(upstream):
            gradient = _Float64Workspace.zeros(tensor.engine, tensor.numel)
            try:
                for coordinate, value in zip(
                    _coordinates(normalized_output_shape), upstream, strict=True
                ):
                    gradient[source_flat(coordinate)] += value
                return (gradient,)
            except BaseException:
                gradient.release()
                raise
        record_operation(
            result, (tensor,), slice_vjp,
            lambda tangents: _Float64Workspace.from_values(
                tensor.engine, _element_count(normalized_output_shape),
                (0.0 if tangents[0] is None else tangents[0][source_flat(coordinate)]
                 for coordinate in _coordinates(normalized_output_shape)),
            ),
            differentiable_vjp=lambda upstream: (
                _scatter_gradient(upstream, tensor, source_flat),
            ),
            differentiable_jvp=lambda tangents: slice_tensor(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0], key
            ),
        )
    return result


def gather(tensor: Tensor, indices, axis: int = 0) -> Tensor:
    """Gather integer positions along one axis; repeated indices accumulate in VJP."""
    _require_tensor(tensor, "tensor")
    normalized_axis = _normalize_axis(axis, tensor.rank)
    if isinstance(indices, (str, bytes)):
        raise TypeError("gather indices must be an iterable of integers")
    try:
        raw_indices = tuple(indices)
    except TypeError as exc:
        raise TypeError("gather indices must be an iterable of integers") from exc
    normalized_indices = []
    axis_size = tensor.shape[normalized_axis]
    for position, index in enumerate(raw_indices):
        if type(index) is not int:
            raise TypeError(f"gather index at position {position} must be an integer")
        normalized = index + axis_size if index < 0 else index
        if normalized < 0 or normalized >= axis_size:
            raise IndexError(
                f"gather index {index} is out of bounds for axis {normalized_axis} "
                f"with size {axis_size}"
            )
        normalized_indices.append(normalized)
    output_shape = (
        tensor.shape[:normalized_axis]
        + (len(normalized_indices),)
        + tensor.shape[normalized_axis + 1:]
    )
    _element_count(output_shape)

    def source_flat(output_coordinate):
        source_coordinate = (
            output_coordinate[:normalized_axis]
            + (normalized_indices[output_coordinate[normalized_axis]],)
            + output_coordinate[normalized_axis + 1:]
        )
        return _flat_index(source_coordinate, tensor.shape)

    result = Tensor.from_flat(
        (
            tensor._read_flat(source_flat(coordinate))
            for coordinate in _coordinates(output_shape)
        ),
        output_shape,
        requires_grad=tensor.requires_grad,
        engine=tensor.engine,
        dtype=tensor.dtype,
    )
    if result.requires_grad:
        def gather_vjp(upstream):
            gradient = _Float64Workspace.zeros(tensor.engine, tensor.numel)
            try:
                for coordinate, value in zip(
                    _coordinates(output_shape), upstream, strict=True
                ):
                    gradient[source_flat(coordinate)] += value
                return (gradient,)
            except BaseException:
                gradient.release()
                raise
        record_operation(
            result, (tensor,), gather_vjp,
            lambda tangents: _Float64Workspace.from_values(
                tensor.engine, _element_count(output_shape),
                (0.0 if tangents[0] is None else tangents[0][source_flat(coordinate)]
                 for coordinate in _coordinates(output_shape)),
            ),
            differentiable_vjp=lambda upstream: (
                _scatter_gradient(upstream, tensor, source_flat),
            ),
            differentiable_jvp=lambda tangents: gather(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0],
                normalized_indices, axis=normalized_axis,
            ),
        )
    return result


def permute_view(tensor: Tensor, dims) -> Tensor:
    """Return a read-only strided alias; the allocation owner is retained."""
    _require_tensor(tensor, "tensor")
    if isinstance(dims, (str, bytes)):
        raise TypeError("dims must be an iterable of integer axes")
    try:
        permutation = tuple(dims)
    except TypeError as exc:
        raise TypeError("dims must be an iterable of integer axes") from exc
    if len(permutation) != tensor.rank:
        raise ValueError("permutation rank must match tensor rank")
    if any(type(axis) is not int for axis in permutation):
        raise TypeError("permutation axes must be integers, not booleans")
    if sorted(permutation) != list(range(tensor.rank)):
        raise ValueError("dims must contain each tensor axis exactly once")
    view_shape = tuple(tensor.shape[axis] for axis in permutation)
    result = Tensor._from_view(
        tensor, view_shape,
        tuple(tensor.strides[axis] for axis in permutation),
        tensor.storage_offset,
    )
    if result.requires_grad:
        inverse = tuple(permutation.index(axis) for axis in range(tensor.rank))
        def permute_view_jvp(tangents):
            tangent = tangents[0]
            if tangent is None:
                return _Float64Workspace.zeros(tensor.engine, _element_count(view_shape))
            return _Float64Workspace.from_values(
                tensor.engine, _element_count(view_shape),
                _permuted_flat_values(tangent, tensor.shape, permutation),
            )
        record_operation(
            result, (tensor,),
            lambda upstream: (
                _Float64Workspace.from_values(
                    tensor.engine, tensor.numel,
                    _permuted_flat_values(upstream, view_shape, inverse),
                ),
            ),
            permute_view_jvp,
            differentiable_vjp=lambda upstream: (permute_view(upstream, inverse),),
            differentiable_jvp=lambda tangents: permute_view(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0], permutation
            ),
        )
    return result


def slice_view(tensor: Tensor, key) -> Tensor:
    """Return a read-only basic slice view with checked signed-stride reachability."""
    _require_tensor(tensor, "tensor")
    if not isinstance(key, tuple):
        key = (key,)
    if key.count(Ellipsis) > 1:
        raise IndexError("an index can only have one ellipsis")
    if any(item is None for item in key):
        raise IndexError("new-axis indexing is not supported; use unsqueeze")
    consuming = len(key) - (1 if Ellipsis in key else 0)
    if consuming > tensor.rank:
        raise IndexError("too many indices for tensor")
    if Ellipsis in key:
        position = key.index(Ellipsis)
        key = key[:position] + (slice(None),) * (tensor.rank - consuming) + key[position + 1:]
    else:
        key = key + (slice(None),) * (tensor.rank - len(key))

    shape = []
    strides = []
    offset = tensor.storage_offset
    selectors = []
    for axis, (selector, dimension, stride) in enumerate(
        zip(key, tensor.shape, tensor.strides, strict=True)
    ):
        if type(selector) is int:
            normalized = selector + dimension if selector < 0 else selector
            if normalized < 0 or normalized >= dimension:
                raise IndexError(
                    f"index {selector} is out of bounds for axis {axis} with size {dimension}"
                )
            offset += normalized * stride
            selectors.append(normalized)
        elif isinstance(selector, slice):
            start, stop, step = selector.indices(dimension)
            selected_length = len(range(start, stop, step))
            offset += start * stride
            shape.append(selected_length)
            strides.append(stride * step)
            selectors.append(range(start, stop, step))
        else:
            raise IndexError("basic indexing accepts only integers, slices, and one ellipsis")

    output_shape = tuple(shape)
    if _element_count(output_shape) == 0:
        storage_size = len(tensor._allocation.storage)
        offset = min(max(offset, 0), storage_size)
    result = Tensor._from_view(tensor, output_shape, tuple(strides), offset)

    def source_flat(output_coordinate):
        source_coordinate = []
        output_axis = 0
        for selector in selectors:
            if type(selector) is int:
                source_coordinate.append(selector)
            else:
                source_coordinate.append(selector[output_coordinate[output_axis]])
                output_axis += 1
        return _flat_index(tuple(source_coordinate), tensor.shape)

    if result.requires_grad:
        def slice_view_vjp(upstream):
            gradient = _Float64Workspace.zeros(tensor.engine, tensor.numel)
            try:
                for coordinate, value in zip(
                    _coordinates(output_shape), upstream, strict=True
                ):
                    gradient[source_flat(coordinate)] += value
                return (gradient,)
            except BaseException:
                gradient.release()
                raise
        record_operation(
            result, (tensor,), slice_view_vjp,
            lambda tangents: _Float64Workspace.from_values(
                tensor.engine, _element_count(output_shape),
                (0.0 if tangents[0] is None else tangents[0][source_flat(coordinate)]
                 for coordinate in _coordinates(output_shape)),
            ),
            differentiable_vjp=lambda upstream: (
                _scatter_gradient(upstream, tensor, source_flat),
            ),
            differentiable_jvp=lambda tangents: slice_view(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0], key
            ),
        )
    return result


def broadcast_to_view(tensor: Tensor, shape) -> Tensor:
    """Return a read-only zero-stride broadcast alias with owner-span validation."""
    _require_tensor(tensor, "tensor")
    output_shape = _normalize_shape(shape)
    if len(output_shape) < tensor.rank:
        raise ValueError("broadcast target rank cannot be smaller than input rank")
    padded_shape = (1,) * (len(output_shape) - tensor.rank) + tensor.shape
    padded_strides = (0,) * (len(output_shape) - tensor.rank) + tensor.strides
    output_strides = []
    for axis, (source, target, stride) in enumerate(
        zip(padded_shape, output_shape, padded_strides, strict=True)
    ):
        if source != target and source != 1:
            raise ValueError(
                f"cannot broadcast input shape {tensor.shape} to {output_shape}: "
                f"axis {axis} has size {source}, target {target}"
            )
        output_strides.append(0 if source == 1 and target != 1 else stride)
    result = Tensor._from_view(
        tensor, output_shape, tuple(output_strides), tensor.storage_offset
    )
    if result.requires_grad:
        def broadcast_view_vjp(upstream):
            gradient = _Float64Workspace.zeros(tensor.engine, tensor.numel)
            try:
                padded = (1,) * (len(output_shape) - tensor.rank) + tensor.shape
                for coordinate, value in zip(_coordinates(output_shape), upstream, strict=True):
                    source_coordinate = tuple(
                        0 if dimension == 1 else item
                        for dimension, item in zip(padded, coordinate, strict=True)
                    )
                    gradient[_flat_index(source_coordinate[len(padded) - tensor.rank:], tensor.shape)] += value
                return (gradient,)
            except BaseException:
                gradient.release()
                raise
        def broadcast_view_jvp(tangents):
            tangent = tangents[0]
            if tangent is None:
                return _Float64Workspace.zeros(tensor.engine, _element_count(output_shape))
            padded = (1,) * (len(output_shape) - tensor.rank) + tensor.shape
            return _Float64Workspace.from_values(
                tensor.engine, _element_count(output_shape),
                (tangent[_flat_index(tuple(
                    0 if dimension == 1 else item
                    for dimension, item in zip(padded, coordinate, strict=True)
                )[len(padded) - tensor.rank:], tensor.shape)]
                 for coordinate in _coordinates(output_shape)),
            )
        def broadcast_view_differentiable_vjp(upstream):
            padded = (1,) * (len(output_shape) - tensor.rank) + tensor.shape
            def source_flat(coordinate):
                source_coordinate = tuple(
                    0 if dimension == 1 else item
                    for dimension, item in zip(padded, coordinate, strict=True)
                )
                return _flat_index(
                    source_coordinate[len(padded) - tensor.rank:], tensor.shape
                )
            return (_scatter_gradient(upstream, tensor, source_flat),)
        record_operation(
            result, (tensor,), broadcast_view_vjp, broadcast_view_jvp,
            differentiable_vjp=broadcast_view_differentiable_vjp,
            differentiable_jvp=lambda tangents: broadcast_to_view(
                _zero_tangent_like(tensor) if tangents[0] is None else tangents[0], output_shape
            ),
        )
    return result
