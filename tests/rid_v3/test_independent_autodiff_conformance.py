"""Independent first-order derivative checks for RID v3's native tensor graph."""
import math

import pytest

from prototypes.rid_v3.tensor import TensorEngine
from prototypes.rid_v3.ops import add, divide, matmul, multiply, sum as tensor_sum
from prototypes.rid_v3.autograd import jvp


def inner(a, b):
    return math.fsum(x * y for x, y in zip(a.to_flat_list(), b.to_flat_list()))


def test_broadcasted_multiply_jvp_vjp_adjoint_identity_with_independent_pairing():
    engine = TensorEngine(1 << 16)
    x = engine.tensor([0.7, -1.2, 2.1], (3, 1), requires_grad=True)
    y = engine.tensor([1.3, -0.4], (1, 2), requires_grad=True)
    dx = engine.tensor([0.2, -0.3, 0.5], (3, 1))
    dy = engine.tensor([-0.6, 0.8], (1, 2))
    output = multiply(x, y)
    tangent = jvp(output, (x, y), (dx, dy))
    cotangent = engine.tensor([0.4, -0.9, 1.1, 0.3, -0.2, 0.7], (3, 2))
    lhs = inner(tangent, cotangent)
    output.backward(cotangent)
    rhs = inner(x.grad, dx) + inner(y.grad, dy)
    assert lhs == pytest.approx(rhs, rel=2e-13, abs=2e-13)


def test_rectangular_matmul_jvp_matches_independent_directional_difference():
    engine = TensorEngine(1 << 16)
    a0 = [0.4, -0.7, 1.2, 0.3, 0.8, -1.1]
    b0 = [0.2, 1.3, -0.5, 0.9, 0.6, -0.4]
    da = [0.1, -0.2, 0.3, -0.4, 0.2, 0.5]
    db = [-0.3, 0.2, 0.1, 0.5, -0.2, 0.4]
    a = engine.tensor(a0, (2, 3), requires_grad=True)
    b = engine.tensor(b0, (3, 2), requires_grad=True)
    ta, tb = engine.tensor(da, (2, 3)), engine.tensor(db, (3, 2))
    out = matmul(a, b)
    observed = jvp(out, (a, b), (ta, tb)).to_flat_list()

    def product(av, bv):
        return [sum(av[r*3+k] * bv[k*2+c] for k in range(3))
                for r in range(2) for c in range(2)]
    h = 2e-6
    plus = product([x+h*d for x, d in zip(a0, da)],
                   [x+h*d for x, d in zip(b0, db)])
    minus = product([x-h*d for x, d in zip(a0, da)],
                    [x-h*d for x, d in zip(b0, db)])
    reference = [(p-m)/(2*h) for p, m in zip(plus, minus)]
    assert observed == pytest.approx(reference, rel=2e-8, abs=2e-9)


def test_shared_subgraph_fan_in_and_repeated_backward_accumulate_exactly():
    engine = TensorEngine(1 << 16)
    x = engine.tensor([1.5, -2.0, 0.25], (3,), requires_grad=True)
    square = multiply(x, x)
    joined = add(square, square)
    loss = tensor_sum(joined)
    loss.backward(retain_graph=True)
    first = x.grad.to_flat_list()
    assert first == pytest.approx([6.0, -8.0, 1.0])
    loss.backward()
    assert x.grad.to_flat_list() == pytest.approx([12.0, -16.0, 2.0])
    with pytest.raises(RuntimeError):
        loss.backward()


def test_division_jvp_matches_closed_form_on_non_singular_inputs():
    engine = TensorEngine(1 << 16)
    x = engine.tensor([1.2, -0.8, 2.5], (3,), requires_grad=True)
    y = engine.tensor([0.7, 1.4, -2.0], (3,), requires_grad=True)
    dx = engine.tensor([-0.2, 0.3, 0.4], (3,))
    dy = engine.tensor([0.5, -0.1, 0.2], (3,))
    observed = jvp(divide(x, y), (x, y), (dx, dy)).to_flat_list()
    expected = [u/v - a*w/(v*v)
                for a, v, u, w in zip(x.to_flat_list(), y.to_flat_list(),
                                      dx.to_flat_list(), dy.to_flat_list())]
    assert observed == pytest.approx(expected, rel=2e-14, abs=2e-14)


def test_nonfinite_derivative_propagation_is_not_silently_finite():
    engine = TensorEngine(1 << 16)
    x = engine.tensor([math.inf], (1,), requires_grad=True)
    y = multiply(x, x)
    y.backward(engine.tensor([1.0], (1,)))
    assert math.isinf(x.grad.to_flat_list()[0])
