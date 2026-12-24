"""RID-owned batched matrix multiplication for the v3 typed tensor prototype.

The operation follows NumPy-style matmul rank promotion and right-aligned
broadcasting, but all indexing, arithmetic, and differentiation are RID-owned.
It accepts rank >= 1 operands; rank-zero scalar operands are invalid.
"""
from __future__ import annotations

from itertools import product

from rid_v3.autograd import record_operation
from rid_v3.kernels import _MATMUL_COLUMN_TILE, execute_contract
from rid_v3.dtype import DType, accumulation_dtype, promote_types
from rid_v3.tensor import Tensor, _Float64Workspace, _element_count


def _zero_like(tensor: Tensor) -> Tensor:
    return Tensor.from_flat((0.0 for _ in range(tensor.numel)), tensor.shape, engine=tensor.engine, dtype=tensor.dtype)


def _require_tensor(value: Tensor, name: str) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor")


def _same_engine(left: Tensor, right: Tensor):
    if left.engine is not right.engine:
        raise ValueError("tensor operands must belong to the same TensorEngine")
    return left.engine


def _broadcast_batch_shape(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    rank = max(len(left), len(right))
    a = (1,) * (rank - len(left)) + left
    b = (1,) * (rank - len(right)) + right
    result = []
    for axis, (x, y) in enumerate(zip(a, b, strict=True)):
        if x != y and x != 1 and y != 1:
            raise ValueError(
                f"batch dimensions {left} and {right} are incompatible "
                f"at aligned axis {axis}: {x} versus {y}"
            )
        result.append(y if x == 1 else x)
    return tuple(result)


def _coords(shape: tuple[int, ...]):
    if not shape:
        yield ()
    elif not any(size == 0 for size in shape):
        yield from product(*(range(size) for size in shape))


def _flat(coords: tuple[int, ...], shape: tuple[int, ...]) -> int:
    index = 0
    for coordinate, size in zip(coords, shape, strict=True):
        index = index * size + coordinate
    return index


def _batch_source(batch: tuple[int, ...], source_shape: tuple[int, ...]) -> tuple[int, ...]:
    pad = len(batch) - len(source_shape)
    aligned = (1,) * pad + source_shape
    mapped = tuple(0 if size == 1 else coordinate
                   for coordinate, size in zip(batch, aligned, strict=True))
    return mapped[pad:]


def _layout(left: Tensor, right: Tensor):
    if left.rank == 0 or right.rank == 0:
        raise ValueError("matmul does not accept rank-zero scalar operands")
    left_vector = left.rank == 1
    right_vector = right.rank == 1
    lshape = (1, left.shape[0]) if left_vector else left.shape
    rshape = (right.shape[0], 1) if right_vector else right.shape
    if lshape[-1] != rshape[-2]:
        raise ValueError(
            f"matmul core dimensions must match; got {lshape[-1]} and {rshape[-2]}"
        )
    batch = _broadcast_batch_shape(lshape[:-2], rshape[:-2])
    m, k, n = lshape[-2], lshape[-1], rshape[-1]
    shape = batch + (() if left_vector else (m,)) + (() if right_vector else (n,))
    _element_count(shape)
    return left_vector, right_vector, lshape, rshape, batch, m, k, n, shape


def _operand_coords(batch_coord, row, col, vector, original_shape, promoted_shape, is_left):
    source_batch = _batch_source(batch_coord, promoted_shape[:-2])
    if vector:
        return (col if is_left else row,)
    return source_batch + (row, col)


def matmul(left: Tensor, right: Tensor) -> Tensor:
    """Multiply vectors, matrices, or batches using right-aligned batch broadcasting.

    Shape rules:
      (K,) @ (K,)       -> ()
      (K,) @ (...,K,N)  -> (...,N)
      (...,M,K) @ (K,)  -> (...,M)
      (...,M,K) @ (...,K,N) -> broadcast(...),M,N

    Accumulation follows RID dtype promotion and checked result conversion.
    The contraction dimension K must match. Batch dimensions follow NumPy
    broadcasting. Scalar operands are rejected. Zero-sized batch, row, column,
    and contraction dimensions are supported. Reads honor arbitrary Tensor
    strides, including negative-stride and non-contiguous views.
    """
    _require_tensor(left, "left")
    _require_tensor(right, "right")
    engine = _same_engine(left, right)
    (lv, rv, ls, rs, batch, m, k, n, out_shape) = _layout(left, right)

    def contraction_groups():
        for bc in _coords(batch):
            for row in range(m if not lv else 1):
                for col in range(n if not rv else 1):
                    yield (
                        (
                            _flat(_operand_coords(bc, row, inner, lv, left.shape, ls, True), left.shape),
                            _flat(_operand_coords(bc, inner, col, rv, right.shape, rs, False), right.shape),
                        )
                        for inner in range(k)
                    )

    def output_values():
        if left.is_contiguous and right.is_contiguous:
            # Bypass per-element logical-index decoding and generic pair
            # generators for contiguous operands. Offsets are still relative
            # to each view's retained storage owner.
            left_values = left._allocation.storage._values
            right_values = right._allocation.storage._values
            left_batch_shape = ls[:-2]
            right_batch_shape = rs[:-2]
            left_matrix_size = m * k
            right_matrix_size = k * n
            left_rows = m if not lv else 1
            right_columns = n if not rv else 1
            accumulator = accumulation_dtype(promote_types(left.dtype, right.dtype))
            zero = 0.0 if accumulator is DType.FLOAT64 else 0

            for bc in _coords(batch):
                left_source = _batch_source(bc, left_batch_shape)
                right_source = _batch_source(bc, right_batch_shape)
                left_base = (
                    left.storage_offset
                    + _flat(left_source, left_batch_shape) * left_matrix_size
                )
                right_base = (
                    right.storage_offset
                    + _flat(right_source, right_batch_shape) * right_matrix_size
                )

                for row in range(left_rows):
                    left_row_base = left_base + (row * k if not lv else 0)
                    for tile_start in range(0, right_columns, _MATMUL_COLUMN_TILE):
                        tile_width = min(
                            _MATMUL_COLUMN_TILE, right_columns - tile_start
                        )
                        row_totals = [zero] * tile_width
                        for inner in range(k):
                            left_value = left_values[left_row_base + inner]
                            right_row_base = right_base + inner * n
                            for tile_column in range(tile_width):
                                column = tile_start + tile_column
                                right_column = column if not rv else 0
                                row_totals[tile_column] += (
                                    left_value
                                    * right_values[right_row_base + right_column]
                                )
                        yield from row_totals
            return

        yield from execute_contract(left, right, contraction_groups())

    requires_grad = left.requires_grad or right.requires_grad
    result = Tensor.from_flat(
        output_values(), out_shape, requires_grad=requires_grad, engine=engine,
        dtype=accumulation_dtype(promote_types(left.dtype, right.dtype)),
    )
    if not requires_grad:
        return result

    def upstream_index(batch_coord, row, col):
        out_coords = batch_coord + (() if lv else (row,)) + (() if rv else (col,))
        return _flat(out_coords, out_shape)

    def vjp(upstream):
        gl = _Float64Workspace.zeros(engine, left.numel) if left.requires_grad else None
        try:
            gr = _Float64Workspace.zeros(engine, right.numel) if right.requires_grad else None
        except BaseException:
            if gl is not None:
                gl.release()
            raise
        try:
            for bc in _coords(batch):
                for row in range(m if not lv else 1):
                    for col in range(n if not rv else 1):
                        g = upstream[upstream_index(bc, row, col)]
                        for inner in range(k):
                            lc = _operand_coords(bc, row, inner, lv, left.shape, ls, True)
                            rc = _operand_coords(bc, inner, col, rv, right.shape, rs, False)
                            li = _flat(lc, left.shape)
                            ri = _flat(rc, right.shape)
                            if gl is not None:
                                gl[li] += g * right._read_flat(ri)
                            if gr is not None:
                                gr[ri] += g * left._read_flat(li)
            return gl, gr
        except BaseException:
            if gl is not None:
                gl.release()
            if gr is not None:
                gr.release()
            raise

    def jvp(tangents):
        # Reserve the complete output workspace before computing any tangent
        # values. Write directly into its packed buffer rather than building an
        # unaccounted Python list that temporarily duplicates the output.
        tl, tr = tangents
        workspace = _Float64Workspace.zeros(engine, _element_count(out_shape))
        output_index = 0
        try:
            for bc in _coords(batch):
                for row in range(m if not lv else 1):
                    for col in range(n if not rv else 1):
                        total = 0.0
                        for inner in range(k):
                            lc = _operand_coords(bc, row, inner, lv, left.shape, ls, True)
                            rc = _operand_coords(bc, inner, col, rv, right.shape, rs, False)
                            li, ri = _flat(lc, left.shape), _flat(rc, right.shape)
                            a, b = left._read_flat(li), right._read_flat(ri)
                            da = 0.0 if tl is None else tl[li]
                            db = 0.0 if tr is None else tr[ri]
                            total += da * b + a * db
                        workspace[output_index] = total
                        output_index += 1
            return workspace
        except BaseException:
            workspace.release()
            raise

    def differentiable_matmul_vjp(upstream):
        from .ops import permute, reshape, sum as tensor_sum, unsqueeze

        if lv and rv:
            expanded = reshape(upstream, (1, 1))
        elif lv:
            expanded = unsqueeze(upstream, -2)
        elif rv:
            expanded = unsqueeze(upstream, -1)
        else:
            expanded = upstream

        def transpose_last_two(value):
            axes = tuple(range(value.rank - 2)) + (value.rank - 1, value.rank - 2)
            return permute(value, axes)

        def sum_to_shape(value, target):
            while value.rank > len(target):
                value = tensor_sum(value, axis=0)
            for axis, (actual, wanted) in enumerate(zip(value.shape, target, strict=True)):
                if wanted == 1 and actual != 1:
                    value = tensor_sum(value, axis=axis, keepdims=True)
            if value.shape != target:
                value = reshape(value, target)
            return value

        grad_left = None
        grad_right = None
        if left.requires_grad:
            grad_left = batched_product(expanded, transpose_last_two(right))
            grad_left = sum_to_shape(grad_left, ls)
            if lv:
                grad_left = reshape(grad_left, left.shape)
        if right.requires_grad:
            grad_right = batched_product(transpose_last_two(left), expanded)
            grad_right = sum_to_shape(grad_right, rs)
            if rv:
                grad_right = reshape(grad_right, right.shape)
        return grad_left, grad_right

    from .ops import add
    record_operation(
        result, (left, right), vjp, jvp,
        differentiable_vjp=differentiable_matmul_vjp,
        differentiable_jvp=lambda tangents: add(
            matmul(_zero_like(left) if tangents[0] is None else tangents[0], right),
            matmul(left, _zero_like(right) if tangents[1] is None else tangents[1]),
        ),
    )
    return result


def batched_product(left: Tensor, right: Tensor) -> Tensor:
    """Internal name avoids shadowing the current linalg.matmul definition."""
    return matmul(left, right)


__all__ = ["matmul"]
