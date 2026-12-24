import math

import pytest

from rid_v3 import (
    TensorEngine, add, batched_matmul, broadcast_to, broadcast_to_view,
    dot, exp, gather, log, matmul, mean, multiply, permute, permute_view,
    reshape, slice_tensor, slice_view, sqrt, sum,
)
from rid_v3.autograd import grad, jvp


def _engine():
    return TensorEngine(8_000_000)


def _tensor(engine, values, shape, *, grad_enabled=True):
    return engine.tensor(values, shape, requires_grad=grad_enabled)


def _graph_jvp(output, primal, tangent):
    return jvp(output, (primal,), (tangent,), create_graph=True)


@pytest.mark.parametrize(
    ("operation", "value", "tangent", "expected"),
    [
        (exp, 0.4, 1.7, math.exp(0.4) * 1.7),
        (log, 2.5, 1.7, 1.7 / 2.5),
        (sqrt, 4.0, 1.7, 1.7 / 4.0),
    ],
)
def test_unary_graph_jvp_and_second_derivative(operation, value, tangent, expected):
    engine = _engine()
    x = _tensor(engine, [value], (), grad_enabled=True)
    v = _tensor(engine, [tangent], (), grad_enabled=True)
    y = operation(x)
    directional = _graph_jvp(y, x, v)
    assert directional.item() == pytest.approx(expected, rel=1e-10)
    assert grad(directional, x, create_graph=True).item() == pytest.approx(
        (tangent * math.exp(value) if operation is exp else
         -tangent / value**2 if operation is log else
         -tangent / (4.0 * value**1.5)),
        rel=1e-9,
    )
    assert grad(directional, v, create_graph=True).item() == pytest.approx(
        math.exp(value) if operation is exp else
        1.0 / value if operation is log else
        1.0 / (2.0 * math.sqrt(value)),
        rel=1e-9,
    )


def test_reduction_graph_jvp_axis_keepdims_and_mean():
    engine = _engine()
    x = _tensor(engine, [1., 2., 3., 4., 5., 6.], (2, 3))
    v = _tensor(engine, [0.5, 1., 1.5, 2., 2.5, 3.], (2, 3), grad_enabled=True)
    y = sum(x, axis=1, keepdims=True)
    dy = _graph_jvp(y, x, v)
    assert dy.shape == (2, 1)
    assert dy.to_flat_list() == pytest.approx([3., 7.5])
    m = mean(x, axis=0)
    dm = _graph_jvp(m, x, v)
    assert dm.shape == (3,)
    assert dm.to_flat_list() == pytest.approx([1.25, 1.75, 2.25])
    total = mean(x)
    dtotal = _graph_jvp(total, x, v)
    assert dtotal.item() == pytest.approx(1.75)


def test_dot_and_rank_two_matmul_graph_jvp_and_mixed_modes():
    engine = _engine()
    x = _tensor(engine, [1., 2., 3.], (3,))
    v = _tensor(engine, [0.5, -1., 2.], (3,), grad_enabled=True)
    w = _tensor(engine, [2., 3., 4.], (3,))
    dot_y = dot(x, w)
    dot_dy = _graph_jvp(dot_y, x, v)
    assert dot_dy.item() == pytest.approx(6.0)

    a = _tensor(engine, [1., 2., 3., 4.], (2, 2))
    b = _tensor(engine, [2., 0., 1., 3.], (2, 2))
    da = _tensor(engine, [0.5, 1., -1., 2.], (2, 2), grad_enabled=True)
    c = matmul(a, b)
    dc = _graph_jvp(c, a, da)
    expected = [
        0.5*2 + 1.*1, 0.5*0 + 1.*3,
        -1.*2 + 2.*1, -1.*0 + 2.*3,
    ]
    assert dc.to_flat_list() == pytest.approx(expected)

    # Forward-over-reverse: directional derivative of df/dx for f=sum(exp(x*x)).
    z = _tensor(engine, [0.2, -0.3], (2,))
    direction = _tensor(engine, [1.5, -0.5], (2,), grad_enabled=True)
    scalar = sum(exp(multiply(z, z)))
    first = grad(scalar, z, create_graph=True)
    second_direction = _graph_jvp(first, z, direction)
    assert second_direction.to_flat_list() == pytest.approx([
        1.5 * math.exp(0.2**2) * (2 + 4 * 0.2**2),
        -0.5 * math.exp(0.3**2) * (2 + 4 * 0.3**2),
    ], rel=1e-8)

    # Reverse-over-forward: differentiate a graph-building JVP with respect to x.
    x2 = _tensor(engine, [0.25], (), grad_enabled=True)
    t2 = _tensor(engine, [2.0], (), grad_enabled=True)
    f2 = exp(multiply(x2, x2))
    j2 = _graph_jvp(f2, x2, t2)
    assert grad(j2, x2, create_graph=True).item() == pytest.approx(
        2.0 * math.exp(0.25**2) * (2 + 4 * 0.25**2), rel=1e-8
    )
    assert grad(j2, t2, create_graph=True).item() == pytest.approx(
        2 * 0.25 * math.exp(0.25**2), rel=1e-8
    )


def test_batched_matmul_graph_jvp_with_broadcasted_batch_dimensions():
    engine = _engine()
    left = _tensor(engine, [1., 2., 3., 4.], (1, 2, 2))
    right = _tensor(engine, [2., 0., 1., 3., 4., 1., 2., 2.], (2, 2, 2))
    tangent = _tensor(engine, [0.5, 1., -1., 2.], (1, 2, 2), grad_enabled=True)
    output = batched_matmul(left, right)
    derivative = _graph_jvp(output, left, tangent)
    assert derivative.shape == (2, 2, 2)
    assert derivative.to_flat_list() == pytest.approx([
        0.5*2 + 1*1, 0.5*0 + 1*3,
        -1*2 + 2*1, -1*0 + 2*3,
        0.5*4 + 1*2, 0.5*1 + 1*2,
        -1*4 + 2*2, -1*1 + 2*2,
    ])


def test_materialized_and_strided_views_and_broadcast_graph_jvp():
    engine = _engine()
    x = _tensor(engine, [1., 2., 3., 4., 5., 6.], (2, 3))
    tangent = _tensor(engine, [10., 20., 30., 40., 50., 60.], (2, 3), grad_enabled=True)

    operations = [
        (reshape(x, (3, 2)), reshape(tangent, (3, 2))),
        (permute(x, (1, 0)), permute(tangent, (1, 0))),
        (permute_view(x, (1, 0)), permute_view(tangent, (1, 0))),
        (slice_tensor(x, (slice(None), slice(1, None))), slice_tensor(tangent, (slice(None), slice(1, None)))),
        (slice_view(x, (slice(None), slice(1, None))), slice_view(tangent, (slice(None), slice(1, None)))),
        (gather(x, [2, 0], axis=1), gather(tangent, [2, 0], axis=1)),
        (broadcast_to(x[:1, :], (4, 3)), broadcast_to(tangent[:1, :], (4, 3))),
        (broadcast_to_view(x[:1, :], (4, 3)), broadcast_to_view(tangent[:1, :], (4, 3))),
    ]
    for primal_output, expected_tangent in operations:
        result = _graph_jvp(primal_output, x, tangent)
        assert result.shape == expected_tangent.shape
        assert result.to_flat_list() == pytest.approx(expected_tangent.to_flat_list())


def test_graph_jvp_matches_centered_finite_difference_for_composite_function():
    engine = _engine()
    x = _tensor(engine, [0.3, 0.7], (2,))
    tangent = _tensor(engine, [1.2, -0.4], (2,))
    output = sum(log(add(multiply(x, x), _tensor(engine, [1., 1.], (2,)))))
    analytic = _graph_jvp(output, x, tangent).item()

    epsilon = 1e-6
    plus = _tensor(engine, [0.3 + epsilon*1.2, 0.7 - epsilon*0.4], (2,), grad_enabled=False)
    minus = _tensor(engine, [0.3 - epsilon*1.2, 0.7 + epsilon*0.4], (2,), grad_enabled=False)
    constant = _tensor(engine, [1., 1.], (2,), grad_enabled=False)
    f_plus = sum(log(add(multiply(plus, plus), constant))).item()
    f_minus = sum(log(add(multiply(minus, minus), constant))).item()
    numerical = (f_plus - f_minus) / (2 * epsilon)
    assert analytic == pytest.approx(numerical, rel=1e-7, abs=1e-8)
