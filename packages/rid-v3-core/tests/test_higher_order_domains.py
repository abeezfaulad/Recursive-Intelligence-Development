from rid_v3 import TensorEngine, divide, log, sqrt
from rid_v3.autograd import grad


def _derivatives(function, engine, value):
    x = engine.tensor([value], (), requires_grad=True)
    y = function(x)
    first = grad(y, x, create_graph=True)
    second = grad(first, x, create_graph=True)
    third = grad(second, x, create_graph=True)
    return first.item(), second.item(), third.item()


def test_log_second_and_third_derivatives():
    engine = TensorEngine(1_000_000)
    first, second, third = _derivatives(log, engine, 2.0)
    assert abs(first - 0.5) < 1e-12
    assert abs(second + 0.25) < 1e-12
    assert abs(third - 0.25) < 1e-12


def test_sqrt_second_and_third_derivatives():
    engine = TensorEngine(1_000_000)
    first, second, third = _derivatives(sqrt, engine, 4.0)
    assert abs(first - 0.25) < 1e-12
    assert abs(second + 1.0 / 32.0) < 1e-12
    assert abs(third - 3.0 / 256.0) < 1e-12


def test_division_second_and_third_derivatives():
    engine = TensorEngine(1_000_000)
    one = engine.tensor([1.0], ())
    first, second, third = _derivatives(lambda x: divide(one, x), engine, 2.0)
    assert abs(first + 0.25) < 1e-12
    assert abs(second - 0.25) < 1e-12
    assert abs(third + 0.375) < 1e-12


def test_slice_view_second_derivative_scatter():
    from rid_v3 import multiply, slice_view, sum

    engine = TensorEngine(1_000_000)
    value = engine.tensor([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    selected = slice_view(value, (0, slice(None)))
    first = grad(sum(multiply(selected, selected)), value, create_graph=True)
    second = grad(sum(first), value, create_graph=True)
    assert first.to_flat_list() == [2.0, 4.0, 0.0, 0.0]
    assert second.to_flat_list() == [2.0, 2.0, 0.0, 0.0]


def test_broadcast_view_second_derivative_reduces_repeated_indices():
    from rid_v3 import broadcast_to_view, multiply, sum

    engine = TensorEngine(1_000_000)
    value = engine.tensor([2.0, 3.0], (1, 2), requires_grad=True)
    expanded = broadcast_to_view(value, (3, 2))
    first = grad(sum(multiply(expanded, expanded)), value, create_graph=True)
    second = grad(sum(first), value, create_graph=True)
    assert first.to_flat_list() == [12.0, 18.0]
    assert second.to_flat_list() == [6.0, 6.0]


def test_permute_view_second_derivative_preserves_axis_mapping():
    from rid_v3 import multiply, permute_view, sum

    engine = TensorEngine(1_000_000)
    value = engine.tensor([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    transposed = permute_view(value, (1, 0))
    first = grad(sum(multiply(transposed, transposed)), value, create_graph=True)
    second = grad(sum(first), value, create_graph=True)
    assert first.to_flat_list() == [2.0, 4.0, 6.0, 8.0]
    assert second.to_flat_list() == [2.0, 2.0, 2.0, 2.0]


def test_rank_two_matmul_second_derivative():
    from rid_v3 import matmul, multiply, sum

    engine = TensorEngine(1_000_000)
    left = engine.tensor([1.0, 2.0], (1, 2), requires_grad=True)
    right = engine.tensor([3.0, 4.0], (2, 1))
    product = matmul(left, right)
    first = grad(sum(multiply(product, product)), left, create_graph=True)
    second = grad(sum(first), left, create_graph=True)
    assert first.to_flat_list() == [66.0, 88.0]
    assert second.to_flat_list() == [42.0, 56.0]


def test_batched_matmul_broadcast_second_derivative():
    from rid_v3 import batched_matmul, multiply, sum

    engine = TensorEngine(2_000_000)
    left = engine.tensor([1.0, 2.0, 2.0, 1.0], (2, 1, 2), requires_grad=True)
    right = engine.tensor([3.0, 4.0], (1, 2, 1))
    product = batched_matmul(left, right)
    first = grad(sum(multiply(product, product)), left, create_graph=True)
    second = grad(sum(first), left, create_graph=True)
    assert first.to_flat_list() == [66.0, 88.0, 60.0, 80.0]
    assert second.to_flat_list() == [42.0, 56.0, 42.0, 56.0]


def test_materialized_slice_and_broadcast_support_second_derivatives():
    from rid_v3 import broadcast_to, multiply, slice_tensor, sum

    engine = TensorEngine(2_000_000)
    sliced_input = engine.tensor([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    selected = slice_tensor(sliced_input, (0, slice(None)))
    first_slice = grad(sum(multiply(selected, selected)), sliced_input, create_graph=True)
    second_slice = grad(sum(first_slice), sliced_input, create_graph=True)
    assert second_slice.to_flat_list() == [2.0, 2.0, 0.0, 0.0]

    broadcast_input = engine.tensor([2.0, 3.0], (1, 2), requires_grad=True)
    expanded = broadcast_to(broadcast_input, (3, 2))
    first_broadcast = grad(sum(multiply(expanded, expanded)), broadcast_input, create_graph=True)
    second_broadcast = grad(sum(first_broadcast), broadcast_input, create_graph=True)
    assert second_broadcast.to_flat_list() == [6.0, 6.0]


def test_dot_product_second_derivative():
    from rid_v3 import dot, sum

    engine = TensorEngine(1_000_000)
    value = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    output = dot(value, value)
    first = grad(output, value, create_graph=True)
    second = grad(sum(first), value, create_graph=True)
    assert first.to_flat_list() == [4.0, 6.0]
    assert second.to_flat_list() == [2.0, 2.0]
