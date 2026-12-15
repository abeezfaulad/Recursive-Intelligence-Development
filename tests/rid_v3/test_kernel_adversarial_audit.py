"""Adversarial, independently written checks for RID v3 kernel contracts.

These tests intentionally exercise public backend entry points and compare
results with Python scalar arithmetic rather than reusing RID operation code.
"""
import pytest

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.kernels import (
    execute_contract,
    execute_dot,
    execute_matmul,
    execute_reduce_sum,
)
from prototypes.rid_v3.tensor import Tensor, TensorEngine


def make(values, shape, dtype=DType.FLOAT64, *, engine=None):
    return Tensor.from_flat(values, shape, dtype=dtype, engine=engine)


def test_empty_dot_is_zero_for_each_supported_numeric_dtype():
    for dtype in (DType.INT32, DType.INT64, DType.FLOAT32, DType.FLOAT64):
        left = make([], (0,), dtype)
        right = make([], (0,), dtype)
        assert execute_dot(left, right) == 0


def test_empty_reduction_groups_and_empty_input_are_zero():
    x = make([], (0,), DType.INT64)
    assert list(execute_reduce_sum(x, ((), (), ()))) == [0, 0, 0]


def test_backend_rejects_invalid_reduction_indices_lazily():
    x = make([1, 2], (2,), DType.INT64)
    with pytest.raises(IndexError):
        list(execute_reduce_sum(x, ((0, 2),)))


@pytest.mark.parametrize("pair", [(0, 2), (-1, 0), (0, -1)])
def test_backend_rejects_out_of_range_contraction_indices(pair):
    left = make([2], (1,), DType.INT64)
    right = make([3], (1,), DType.INT64)
    with pytest.raises(IndexError):
        list(execute_contract(left, right, ((pair,),)))


def test_backend_rejects_cross_engine_contractions():
    left = make([1.0], (1,))
    right = make([2.0], (1,), engine=TensorEngine(1024))
    with pytest.raises(ValueError, match="share a TensorEngine"):
        list(execute_contract(left, right, (((0, 0),),)))


def test_mixed_dtype_contraction_uses_promoted_float64_accumulation():
    left = make([16_777_217], (1,), DType.INT32)
    right = make([1.0], (1,), DType.FLOAT32)
    assert list(execute_contract(left, right, (((0, 0),),))) == [16_777_217.0]


def test_matrix_kernel_zero_output_dimensions_and_zero_inner_dimension():
    left = make([], (0, 3), DType.FLOAT64)
    right = make([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 2), DType.FLOAT64)
    assert list(execute_matmul(left, right, 0, 3, 2)) == []

    left = make([], (2, 0), DType.INT64)
    right = make([], (0, 4), DType.INT64)
    assert list(execute_matmul(left, right, 2, 0, 4)) == [0] * 8


def test_integer_contraction_preserves_exact_python_integer_before_materialization():
    maximum = (1 << 63) - 1
    left = make([maximum, maximum], (2,), DType.INT64)
    right = make([2, 2], (2,), DType.INT64)
    exact = execute_dot(left, right)
    assert exact == 4 * maximum
    with pytest.raises(OverflowError):
        Tensor.from_flat([exact], (), dtype=DType.INT64)


def test_float32_contraction_materializes_once_to_binary32():
    left = make([1.0, 2.0], (2,), DType.FLOAT32)
    right = make([1.0, 1.0], (2,), DType.FLOAT32)
    assert execute_dot(left, right) == 3.0
    result = Tensor.from_flat([execute_dot(left, right)], (), dtype=DType.FLOAT32)
    assert result.dtype is DType.FLOAT32
    assert result.to_flat_list() == [3.0]
