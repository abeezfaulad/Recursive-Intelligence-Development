"""Tests for native elementary tensor operations and their derivatives."""

import math
import pytest

from prototypes.rid_v3.ops import exp, log, sqrt, sum
from prototypes.rid_v3.tensor import Tensor


def test_exp_log_sqrt_values():
    x = Tensor.from_flat([1.0, math.e, 4.0], (3,))
    assert log(x).to_flat_list() == pytest.approx([0.0, 1.0, math.log(4.0)])
    assert sqrt(x).to_flat_list() == pytest.approx([1.0, math.sqrt(math.e), 2.0])
    assert exp(Tensor.from_flat([0.0, 1.0], (2,))).to_flat_list() == pytest.approx(
        [1.0, math.e]
    )


def test_elementary_operation_gradients():
    x = Tensor.from_flat([1.0, 2.0, 4.0], (3,), requires_grad=True)
    sum(log(x)).backward()
    assert x.grad.to_flat_list() == pytest.approx([1.0, 0.5, 0.25])

    y = Tensor.from_flat([0.0, 1.0, -1.0], (3,), requires_grad=True)
    sum(exp(y)).backward()
    assert y.grad.to_flat_list() == pytest.approx([1.0, math.e, math.exp(-1.0)])

    z = Tensor.from_flat([1.0, 4.0, 9.0], (3,), requires_grad=True)
    sum(sqrt(z)).backward()
    assert z.grad.to_flat_list() == pytest.approx([0.5, 0.25, 1.0 / 6.0])


@pytest.mark.parametrize(
    "operation,values",
    [
        (log, [0.0, -1.0]),
        (sqrt, [-1.0, -0.1]),
    ],
)
def test_elementary_operations_reject_out_of_domain_inputs(operation, values):
    with pytest.raises(ValueError):
        operation(Tensor.from_flat(values, (len(values),)))


def test_sqrt_backward_rejects_undefined_zero_derivative_atomically():
    x = Tensor.from_flat([0.0, 4.0], (2,), requires_grad=True)
    output = sum(sqrt(x))
    with pytest.raises(ValueError, match="undefined at zero"):
        output.backward()
    assert x.grad is None
    assert output.grad is None


def test_exp_overflow_follows_ieee_infinity():
    result = exp(Tensor.from_flat([1000.0], (1,)))
    assert math.isinf(result.to_flat_list()[0])
