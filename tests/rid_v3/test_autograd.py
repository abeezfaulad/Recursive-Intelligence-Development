"""Analytic tests for the initial RID-owned reverse-mode engine."""
import gc
import weakref
import pytest

from prototypes.rid_v3.tensor import Tensor
from prototypes.rid_v3.ops import add, dot, divide, matmul, mean, multiply, negate, subtract, sum


def scalar(value, *, grad=True):
    return Tensor.from_flat([value], (), requires_grad=grad)


def test_scalar_chain_rule_and_gradient_accumulation():
    x = scalar(3.0)
    constant = scalar(2.0, grad=False)
    loss = sum(multiply(add(x, constant), subtract(x, constant)))
    loss.backward()
    assert x.grad.item() == pytest.approx(6.0)
    assert constant.grad is None
    multiply(x, x).backward()
    assert x.grad.item() == pytest.approx(12.0)
    x.zero_grad()
    assert x.grad is None


def test_vector_dot_gradient():
    x = Tensor.from_flat([1.0, 2.0, 3.0], (3,), requires_grad=True)
    y = Tensor.from_flat([4.0, 5.0, 6.0], (3,), requires_grad=True)
    dot(x, y).backward()
    assert x.grad.to_flat_list() == [4.0, 5.0, 6.0]
    assert y.grad.to_flat_list() == [1.0, 2.0, 3.0]


def test_elementwise_and_division_gradients():
    x = Tensor.from_flat([2.0, 4.0], (2,), requires_grad=True)
    y = Tensor.from_flat([5.0, 8.0], (2,), requires_grad=True)
    sum(divide(multiply(x, y), y)).backward()
    assert x.grad.to_flat_list() == [1.0, 1.0]
    assert y.grad.to_flat_list() == pytest.approx([0.0, 0.0])


def test_negation_subtraction_and_mean_gradients():
    x = Tensor.from_flat([1.0, 2.0, 3.0], (3,), requires_grad=True)
    zeros = Tensor.from_flat([0.0, 0.0, 0.0], (3,))
    mean(negate(subtract(x, zeros))).backward()
    assert x.grad.to_flat_list() == pytest.approx([-1 / 3] * 3)


def test_axis_reduction_gradient():
    x = Tensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    sum(mean(x, axis=1)).backward()
    assert x.grad.to_flat_list() == pytest.approx([0.5] * 4)


def test_matmul_gradient():
    a = Tensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    b = Tensor.from_flat([5.0, 6.0, 7.0, 8.0], (2, 2), requires_grad=True)
    sum(matmul(a, b)).backward()
    assert a.grad.to_flat_list() == pytest.approx([11.0, 15.0, 11.0, 15.0])
    assert b.grad.to_flat_list() == pytest.approx([4.0, 4.0, 6.0, 6.0])


def test_non_scalar_backward_requires_explicit_seed():
    x = Tensor.from_flat([1.0, 2.0], (2,), requires_grad=True)
    y = negate(x)
    with pytest.raises(ValueError, match="non-scalar"):
        y.backward()
    y.backward(Tensor.from_flat([3.0, 4.0], (2,)))
    assert x.grad.to_flat_list() == [-3.0, -4.0]


def test_graph_release_and_retain_semantics():
    x = scalar(2.0)
    y = multiply(x, x)
    y.backward()
    with pytest.raises(RuntimeError, match="freed"):
        y.backward()
    a = scalar(3.0)
    b = multiply(a, a)
    b.backward(retain_graph=True)
    b.backward(retain_graph=True)
    assert a.grad.item() == pytest.approx(12.0)


def test_leaf_backward_can_accumulate_repeatedly():
    x = scalar(5.0)
    x.backward()
    x.backward()
    assert x.grad.item() == pytest.approx(2.0)


def test_gradient_descriptor_lifetime_is_weak():
    x = scalar(2.0)
    ref = weakref.ref(x)
    del x
    gc.collect()
    assert ref() is None



def test_reverse_mode_gradient_matches_central_finite_difference():
    point = [0.4, -1.2, 2.5]
    variable = Tensor.from_flat(point, (3,), requires_grad=True)
    sum(multiply(variable, variable)).backward()
    analytic = variable.grad.to_flat_list()

    def objective(values):
        tensor = Tensor.from_flat(values, (3,))
        return sum(multiply(tensor, tensor)).item()

    step = 1e-5
    numerical = []
    for index in range(len(point)):
        plus = point.copy()
        minus = point.copy()
        plus[index] += step
        minus[index] -= step
        numerical.append((objective(plus) - objective(minus)) / (2 * step))
    assert analytic == pytest.approx(numerical, rel=2e-8, abs=2e-8)


def test_backward_rejects_invalid_retention_and_higher_order_seed():
    x = Tensor.from_flat([1.0], (1,), requires_grad=True)
    y = negate(x)
    with pytest.raises(TypeError, match="retain_graph"):
        y.backward(Tensor.from_flat([1.0], (1,)), retain_graph=1)
    with pytest.raises(ValueError, match="higher-order"):
        y.backward(Tensor.from_flat([1.0], (1,), requires_grad=True))
