"""Deterministic and randomized tests for the isolated RID v3 linalg module."""
import math
import random

import pytest

from prototypes.rid_v3.autograd import jvp
from prototypes.rid_v3.linalg import matmul
from prototypes.rid_v3.tensor import Tensor, TensorEngine


def t(values, shape, *, grad=False, engine=None):
    return Tensor.from_flat(values, shape, requires_grad=grad, engine=engine)


def test_vector_dot_and_vector_matrix_shapes():
    a = t([1, 2, 3], (3,))
    b = t([4, 5, 6], (3,))
    dot = matmul(a, b)
    assert dot.shape == ()
    assert dot.item() == 32.0

    matrix = t([1, 2, 3, 4, 5, 6], (3, 2))
    assert matmul(a, matrix).shape == (2,)
    assert matmul(a, matrix).to_flat_list() == [22.0, 28.0]


def test_matrix_vector_and_matrix_matrix():
    a = t([1, 2, 3, 4, 5, 6], (2, 3))
    b = t([1, 2, 3], (3,))
    assert matmul(a, b).shape == (2,)
    assert matmul(a, b).to_flat_list() == [14.0, 32.0]
    c = t([1, 2, 3, 4, 5, 6], (3, 2))
    assert matmul(a, c).shape == (2, 2)
    assert matmul(a, c).to_flat_list() == [22.0, 28.0, 49.0, 64.0]


def test_batched_broadcasting_and_zero_dimensions():
    a = t(range(2 * 2 * 3), (2, 2, 3))
    b = t(range(3 * 4), (3, 4))
    out = matmul(a, b)
    assert out.shape == (2, 2, 4)
    assert out.to_flat_list() == [20, 23, 26, 29, 56, 68, 80, 92,
                                  92, 113, 134, 155, 128, 158, 188, 218]
    assert matmul(t([], (0, 2, 3)), t(range(12), (1, 3, 4))).shape == (0, 2, 4)
    assert matmul(t([], (2, 0)), t([], (0, 3))).to_flat_list() == [0.0] * 6


def test_vector_promotions_and_invalid_shapes():
    assert matmul(t([1, 2], (2,)), t([3, 4], (2,))).shape == ()
    with pytest.raises(ValueError):
        matmul(t([1, 2], (2,)), t([1], (1, 1)))
    with pytest.raises(ValueError):
        matmul(t([1], (1,)), t([1, 2], (2,)))
    with pytest.raises(ValueError):
        matmul(t([1], (1,)), t([1], ()))


def test_broadcast_batch_axes():
    a = t([1, 0, 0, 1, 1, 0, 0, 1], (2, 1, 2, 2))
    b = t([1, 2, 3, 4, 5, 6, 7, 8], (1, 2, 2, 2))
    assert matmul(a, b).shape == (2, 2, 2, 2)


def test_engine_ownership():
    e1, e2 = TensorEngine(1_000_000), TensorEngine(1_000_000)
    with pytest.raises(ValueError, match="same TensorEngine"):
        matmul(e1.tensor([1], (1, 1)), e2.tensor([1], (1, 1)))


def test_reverse_mode_matrix_gradients():
    a = t([1, 2, 3, 4], (2, 2), grad=True)
    b = t([5, 6, 7, 8], (2, 2), grad=True)
    out = matmul(a, b)
    out.backward(t([1, 1, 1, 1], (2, 2)))
    assert a.grad.to_flat_list() == [11.0, 15.0, 11.0, 15.0]
    assert b.grad.to_flat_list() == [4.0, 4.0, 6.0, 6.0]


def test_forward_mode_matches_directional_formula():
    a = t([1, 2, 3, 4], (2, 2), grad=True)
    b = t([5, 6, 7, 8], (2, 2), grad=True)
    out = matmul(a, b)
    da, db = t([1, 0, 0, 1], (2, 2)), t([0, 1, 1, 0], (2, 2))
    tangent = jvp(out, (a, b), (da, db))
    assert tangent.to_flat_list() == [7.0, 7.0, 11.0, 11.0]


def test_broadcast_gradient_reduction():
    a = t([1, 2, 3, 4], (2, 2), grad=True)
    b = t([1, 0, 0, 1, 2, 1, 1, 2], (2, 2, 2), grad=True)
    out = matmul(a, b)
    assert out.shape == (2, 2, 2)
    out.backward(t([1] * 8, out.shape))
    assert a.grad.shape == (2, 2)
    assert b.grad.shape == (2, 2, 2)


def test_strided_and_negative_stride_views():
    base = t([1, 2, 3, 4, 5, 6], (2, 3))
    from prototypes.rid_v3.tensor import Tensor
    reversed_columns = Tensor._from_view(base, (2, 3), (3, -1), 2)
    transposed = Tensor._from_view(base, (3, 2), (1, 3), 0)
    assert matmul(reversed_columns, t([1, 1, 1], (3, 1))).to_flat_list() == [6.0, 15.0]
    assert matmul(transposed, t([1, 1], (2, 1))).to_flat_list() == [5.0, 7.0, 9.0]


def test_deterministic_randomized_reference():
    rng = random.Random(20261215)
    for _ in range(80):
        m, k, n = (rng.randint(1, 4) for _ in range(3))
        av = [rng.uniform(-2, 2) for _ in range(m * k)]
        bv = [rng.uniform(-2, 2) for _ in range(k * n)]
        actual = matmul(t(av, (m, k)), t(bv, (k, n))).to_flat_list()
        expected = [
            sum(av[i * k + q] * bv[q * n + j] for q in range(k))
            for i in range(m) for j in range(n)
        ]
        assert actual == pytest.approx(expected, rel=1e-13, abs=1e-13)


def test_batched_broadcast_jvp_vjp_adjoint_identity():
    engine = TensorEngine(1 << 16)
    a_values = [0.2, -0.4, 0.7, 1.1, -0.3, 0.8, 1.2, -0.6]
    b_values = [0.5, -0.2, 0.9, 0.3, -0.7, 1.0, 0.4, 0.6]
    da_values = [0.1, 0.2, -0.1, 0.3, -0.2, 0.4, 0.5, -0.3]
    db_values = [-0.3, 0.1, 0.2, -0.4, 0.6, -0.2, 0.3, 0.5]
    a = t(a_values, (2, 1, 2, 2), grad=True, engine=engine)
    b = t(b_values, (1, 2, 2, 2), grad=True, engine=engine)
    da = t(da_values, a.shape, engine=engine)
    db = t(db_values, b.shape, engine=engine)
    out = matmul(a, b)
    tangent = jvp(out, (a, b), (da, db))
    cotangent_values = [0.2, -0.1, 0.4, 0.3, -0.5, 0.7, 0.6, -0.2,
                        0.1, 0.8, -0.4, 0.5, 0.3, -0.6, 0.9, -0.7]
    cotangent = t(cotangent_values, out.shape, engine=engine)
    lhs = math.fsum(x * y for x, y in zip(tangent.to_flat_list(), cotangent_values))
    out.backward(cotangent)
    rhs = (
        math.fsum(x * y for x, y in zip(a.grad.to_flat_list(), da_values))
        + math.fsum(x * y for x, y in zip(b.grad.to_flat_list(), db_values))
    )
    assert lhs == pytest.approx(rhs, rel=2e-13, abs=2e-13)
