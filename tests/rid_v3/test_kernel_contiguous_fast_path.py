"""Tests for contiguous CPU kernel fast paths and offset views."""
from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.kernels import execute_binary, execute_unary
from prototypes.rid_v3.tensor import Tensor


def test_contiguous_offset_view_fast_path_preserves_logical_values():
    base = Tensor.from_flat([99, 1, 2, 3, 4], (5,), dtype=DType.INT32)
    view = base[1:4]
    assert view.is_contiguous
    assert view.storage_offset == 1
    assert list(execute_unary(view, lambda value: value * 2)) == [2, 4, 6]
    assert list(execute_binary(view, view, lambda left, right: left + right)) == [2, 4, 6]


def test_contiguous_bool_fast_path_restores_boolean_scalars():
    values = Tensor.from_flat([True, False, True], (3,), dtype=DType.BOOL)
    assert list(execute_unary(values, lambda value: not value)) == [False, True, False]
    assert list(execute_binary(values, values, lambda left, right: left and right)) == [
        True, False, True
    ]


def test_noncontiguous_view_still_uses_correct_logical_order():
    values = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3), dtype=DType.INT32)
    transposed = values.permute((1, 0)) if hasattr(values, "permute") else None
    if transposed is None:
        from prototypes.rid_v3.ops import permute_view
        transposed = permute_view(values, (1, 0))
    assert not transposed.is_contiguous
    assert list(execute_unary(transposed, lambda value: value + 10)) == [
        11, 14, 12, 15, 13, 16
    ]
