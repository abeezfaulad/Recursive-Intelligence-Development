"""Independent conformance tests for reduction and contraction kernel dispatch."""
import random\n\nimport pytest\nfrom builtins import sum as py_sum

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.kernels import execute_contract, execute_dot, execute_matmul, execute_reduce_sum
from prototypes.rid_v3.ops import dot, matmul, mean, permute_view, slice_view, sum as rid_sum\nfrom prototypes.rid_v3.linalg import matmul as batched_matmul
from prototypes.rid_v3.tensor import Tensor


def tensor(values, shape, dtype=DType.FLOAT64):
    return Tensor.from_flat(values, shape, dtype=dtype)


@pytest.mark.parametrize(
    "dtype, values, expected",
    [
        (DType.BOOL, [True, False, True], 2),
        (DType.INT32, [2, -3, 4], 3),
        (DType.INT64, [2, -3, 4], 3),
        (DType.FLOAT32, [0.25, 1.5, 2.0], 3.75),
        (DType.FLOAT64, [0.25, 1.5, 2.0], 3.75),
    ],
)
def test_reduce_sum_dispatches_every_dtype(dtype, values, expected):
    x = tensor(values, (3,), dtype)
    result = rid_sum(x)
    assert result.to_flat_list()[0] == expected
    assert result.dtype is (DType.INT64 if dtype in (DType.BOOL, DType.INT32, DType.INT64) else DType.FLOAT64)
    assert list(execute_reduce_sum(x, ([0, 2], [1]))) == [
        values[0] + values[2], values[1]
    ]


def test_axis_reduction_dispatch_preserves_group_order_and_keepdims():
    x = tensor([1, 2, 3, 4, 5, 6], (2, 3), DType.INT32)
    assert rid_sum(x, axis=0).to_flat_list() == [5, 7, 9]
    assert rid_sum(x, axis=1, keepdims=True).shape == (2, 1)
    assert rid_sum(x, axis=1).to_flat_list() == [6, 15]
    assert mean(x, axis=0).to_flat_list() == pytest.approx([2.5, 3.5, 4.5])


def test_reductions_handle_empty_sum_and_reject_undefined_mean():
    x = tensor([], (0, 3), DType.FLOAT64)
    assert rid_sum(x, axis=0).to_flat_list() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="mean of an empty"):
        mean(x, axis=0)


@pytest.mark.parametrize("dtype", [DType.INT32, DType.INT64, DType.FLOAT32, DType.FLOAT64])
def test_dot_dispatch_matches_scalar_reference_for_typed_strided_views(dtype):
    a = tensor([1, 2, 3, 4, 5, 6], (2, 3), dtype)
    b = tensor([2, 3, 4, 5, 6, 7], (2, 3), dtype)
    av, bv = permute_view(a, (1, 0)), permute_view(b, (1, 0))
    left = slice_view(av, (slice(None), 0))
    right = slice_view(bv, (slice(None), 0))
    expected = py_sum(a_value * b_value for a_value, b_value in zip(left.to_flat_list(), right.to_flat_list(), strict=True))
    assert execute_dot(left, right) == expected
    assert dot(left, right).to_flat_list()[0] == expected


def test_matrix_kernel_handles_strided_reads_and_empty_contraction():
    a = tensor([1, 2, 3, 4, 5, 6], (2, 3), DType.INT32)
    b = tensor([1, 2, 3, 4, 5, 6], (3, 2), DType.INT32)
    at = permute_view(a, (1, 0))
    bt = permute_view(b, (1, 0))
    # Use logical matrix views, not their physical storage order.
    result = matmul(at, bt)
    expected = []
    for i in range(3):
        for j in range(3):
            expected.append(py_sum(
                at.to_flat_list()[i * 2 + k] * bt.to_flat_list()[k * 3 + j]
                for k in range(2)
            ))
    assert result.to_flat_list() == expected
    assert list(execute_matmul(tensor([], (2, 0)), tensor([], (0, 3)), 2, 0, 3)) == [0.0] * 6


def test_dot_and_matmul_keep_autograd_primal_and_gradients():
    a = Tensor.from_flat([1.0, 2.0], (2,), requires_grad=True)
    b = Tensor.from_flat([3.0, 4.0], (2,), requires_grad=True)
    dot(a, b).backward()
    assert a.grad.to_flat_list() == [3.0, 4.0]
    assert b.grad.to_flat_list() == [1.0, 2.0]

    left = Tensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    right = Tensor.from_flat([5.0, 6.0, 7.0, 8.0], (2, 2), requires_grad=True)
    matmul(left, right).sum().backward()
    assert left.grad.to_flat_list() == [11.0, 15.0, 11.0, 15.0]
    assert right.grad.to_flat_list() == [4.0, 4.0, 6.0, 6.0]


def test_batched_matmul_uses_generic_contraction_kernel_with_batch_broadcast():
    left = tensor([1, 2, 3, 4, 5, 6, 7, 8], (2, 2, 2), DType.INT32)
    right = tensor([2, 0, 0, 3], (2, 2), DType.INT32)
    result = batched_matmul(left, right)
    assert result.shape == (2, 2, 2)
    assert result.to_flat_list() == [2, 6, 6, 12, 10, 18, 14, 24]

    # Explicit generic backend contract: each group is one output contraction.
    a = tensor([1, 2, 3], (3,), DType.INT32)
    b = tensor([4, 5, 6], (3,), DType.INT32)
    assert list(execute_contract(a, b, (((0, 0), (1, 1)), ((2, 2),)))) == [14, 18]


def test_randomized_reductions_and_matrix_products_match_independent_python_reference():
    rng = random.Random(7319)
    for rows in range(1, 4):
        for inner in range(1, 4):
            for columns in range(1, 4):
                left_values = [rng.randint(-7, 7) for _ in range(rows * inner)]
                right_values = [rng.randint(-7, 7) for _ in range(inner * columns)]
                left = tensor(left_values, (rows, inner), DType.INT64)
                right = tensor(right_values, (inner, columns), DType.INT64)
                actual = matmul(left, right).to_flat_list()
                expected = [
                    py_sum(
                        left_values[row * inner + k] * right_values[k * columns + column]
                        for k in range(inner)
                    )
                    for row in range(rows)
                    for column in range(columns)
                ]
                assert actual == expected

                reduced = rid_sum(left, axis=1).to_flat_list()
                expected_reduced = [
                    py_sum(left_values[row * inner:(row + 1) * inner])
                    for row in range(rows)
                ]
                assert reduced == expected_reduced
