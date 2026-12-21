"""Analytic tests for the initial RID-owned reverse-mode engine."""
import gc
import random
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



def test_diamond_graph_accumulates_shared_intermediate_gradients():
    x = scalar(2.0)
    shared = multiply(x, x)
    left = multiply(shared, scalar(3.0, grad=False))
    right = multiply(shared, scalar(5.0, grad=False))
    loss = sum(add(left, right))
    loss.backward()
    assert x.grad.item() == pytest.approx(32.0)
    assert shared.grad.item() == pytest.approx(8.0)


def test_long_graph_uses_iterative_traversal():
    x = scalar(1.25)
    result = x
    for _ in range(1500):
        result = negate(negate(result))
    sum(result).backward()
    assert x.grad.item() == pytest.approx(1.0)


def test_vjp_failure_does_not_partially_commit_gradients_or_free_graph(monkeypatch):
    from prototypes.rid_v3 import autograd

    x = scalar(2.0)
    intermediate = multiply(x, x)
    loss = sum(intermediate)
    original_node = autograd._NODES[loss]

    def failing_vjp(upstream):
        raise ArithmeticError("injected VJP failure")

    autograd._NODES[loss] = autograd._Node(original_node.parents, failing_vjp)
    with pytest.raises(ArithmeticError, match="injected"):
        loss.backward()
    assert x.grad is None
    assert intermediate.grad is None
    assert loss.grad is None
    assert loss not in autograd._FREED

    autograd._NODES[loss] = original_node
    loss.backward()
    assert x.grad.item() == pytest.approx(4.0)


def test_invalid_vjp_parent_count_is_rejected_without_gradient_commit():
    from prototypes.rid_v3 import autograd

    x = scalar(2.0)
    loss = sum(multiply(x, x))
    node = autograd._NODES[loss]
    autograd._NODES[loss] = autograd._Node(node.parents, lambda upstream: ())
    with pytest.raises(RuntimeError, match="parent count"):
        loss.backward()
    assert x.grad is None
    assert loss not in autograd._FREED


def test_backward_on_non_differentiable_intermediate_does_not_change_leaf_grad():
    x = scalar(3.0)
    y = multiply(x, x)
    y.backward(retain_graph=True)
    prior = x.grad.item()
    with pytest.raises(RuntimeError, match="without requires_grad"):
        scalar(7.0, grad=False).backward()
    assert x.grad.item() == prior


def test_zero_grad_on_intermediate_does_not_clear_leaf_gradient():
    x = scalar(4.0)
    intermediate = multiply(x, x)
    sum(intermediate).backward(retain_graph=True)
    intermediate.zero_grad()
    assert intermediate.grad is None
    assert x.grad.item() == pytest.approx(8.0)



def test_retained_graph_can_be_extended_then_released():
    x = scalar(2.0)
    first = multiply(x, x)
    first.backward(retain_graph=True)
    second = multiply(first, x)
    second.backward()
    assert x.grad.item() == pytest.approx(16.0)
    with pytest.raises(RuntimeError, match="freed"):
        second.backward()


def test_backward_seed_validation_is_atomic():
    x = Tensor.from_flat([1.0, 2.0], (2,), requires_grad=True)
    output = negate(x)
    with pytest.raises(ValueError, match="shape"):
        output.backward(Tensor.from_flat([1.0], (1,)))
    assert x.grad is None
    output.backward(Tensor.from_flat([1.0, 1.0], (2,)))
    assert x.grad.to_flat_list() == [-1.0, -1.0]



def test_deterministic_randomized_computation_graphs_match_finite_differences():
    generator = random.Random(20261213)

    def objective(values, requires_grad):
        x = Tensor.from_flat(values[:2], (2,), requires_grad=requires_grad)
        y = Tensor.from_flat(values[2:], (2,), requires_grad=requires_grad)
        mixed = add(multiply(x, y), divide(x, y))
        shifted = subtract(negate(mixed), y)
        return sum(multiply(shifted, shifted))

    for _ in range(12):
        point = [
            generator.uniform(-1.5, 1.5),
            generator.uniform(-1.5, 1.5),
            generator.uniform(0.7, 2.0),
            generator.uniform(0.7, 2.0),
        ]
        analytic = differentiable_graph_leaf_gradients(point, objective)
        assert len(analytic) == 4

        step = 1e-5
        numerical = []
        for index in range(4):
            plus, minus = point.copy(), point.copy()
            plus[index] += step
            minus[index] -= step
            numerical.append(
                (objective(plus, False).item() - objective(minus, False).item())
                / (2 * step)
            )
        assert analytic == pytest.approx(numerical, rel=3e-5, abs=3e-5)


def differentiable_graph_leaf_gradients(point, objective):
    x = Tensor.from_flat(point[:2], (2,), requires_grad=True)
    y = Tensor.from_flat(point[2:], (2,), requires_grad=True)
    mixed = add(multiply(x, y), divide(x, y))
    shifted = subtract(negate(mixed), y)
    sum(multiply(shifted, shifted)).backward()
    return x.grad.to_flat_list() + y.grad.to_flat_list()



def test_gradient_allocation_failure_does_not_partially_commit(monkeypatch):
    x = scalar(2.0)
    intermediate = multiply(x, x)
    loss = sum(intermediate)
    original = Tensor.from_flat.__func__
    calls = 0

    def fail_second_allocation(cls, values, shape, *, requires_grad=False):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise MemoryError("injected gradient allocation failure")
        return original(cls, values, shape, requires_grad=requires_grad)

    monkeypatch.setattr(Tensor, "from_flat", classmethod(fail_second_allocation))
    with pytest.raises(MemoryError, match="injected"):
        loss.backward()
    assert x.grad is None
    assert intermediate.grad is None
    assert loss.grad is None


@pytest.mark.parametrize(
    ("name", "inputs", "directions", "operation", "seed"),
    [
        ("add", [([1.2, -0.7], (2,)), ([0.4, 2.1], (2,))],
         [[0.3, -0.2], [-0.5, 0.8]], lambda x, y: add(x, y), [0.7, -1.1]),
        ("subtract", [([1.2, -0.7], (2,)), ([0.4, 2.1], (2,))],
         [[0.3, -0.2], [-0.5, 0.8]], lambda x, y: subtract(x, y), [0.7, -1.1]),
        ("multiply", [([1.2, -0.7], (2,)), ([0.4, 2.1], (2,))],
         [[0.3, -0.2], [-0.5, 0.8]], lambda x, y: multiply(x, y), [0.7, -1.1]),
        ("divide", [([1.2, -0.7], (2,)), ([0.4, 2.1], (2,))],
         [[0.3, -0.2], [-0.5, 0.8]], lambda x, y: divide(x, y), [0.7, -1.1]),
        ("negate", [([1.2, -0.7], (2,))],
         [[0.3, -0.2]], lambda x: negate(x), [0.7, -1.1]),
        ("sum-axis", [([1.2, -0.7, 0.4, 2.1], (2, 2))],
         [[0.3, -0.2, -0.5, 0.8]], lambda x: sum(x, axis=0), [0.7, -1.1]),
        ("mean-axis", [([1.2, -0.7, 0.4, 2.1], (2, 2))],
         [[0.3, -0.2, -0.5, 0.8]], lambda x: mean(x, axis=1), [0.7, -1.1]),
        ("dot", [([1.2, -0.7], (2,)), ([0.4, 2.1], (2,))],
         [[0.3, -0.2], [-0.5, 0.8]], lambda x, y: dot(x, y), [0.7]),
        ("matmul", [([1.2, -0.7, 0.4, 2.1], (2, 2)),
                    ([0.4, 2.1, -1.3, 0.8], (2, 2))],
         [[0.3, -0.2, -0.5, 0.8], [0.2, 0.1, -0.4, 0.6]],
         lambda x, y: matmul(x, y), [0.7, -1.1, 0.2, 0.5]),
        ("copy", [([1.2, -0.7], (2,))],
         [[0.3, -0.2]], lambda x: x.copy(), [0.7, -1.1]),
    ],
)
def test_primitive_vjps_match_directional_finite_difference(
    name, inputs, directions, operation, seed
):
    import math

    variables = [
        Tensor.from_flat(values, shape, requires_grad=True)
        for values, shape in inputs
    ]
    output = operation(*variables)
    seed_tensor = Tensor.from_flat(seed, output.shape)
    output.backward(seed_tensor)

    analytic = math.fsum(
        gradient * delta
        for variable, direction in zip(variables, directions, strict=True)
        for gradient, delta in zip(
            variable.grad.to_flat_list(), direction, strict=True
        )
    )

    step = 1e-6
    perturbed_outputs = []
    for sign in (1.0, -1.0):
        perturbed_inputs = []
        for (values, shape), direction in zip(inputs, directions, strict=True):
            moved = [
                value + sign * step * delta
                for value, delta in zip(values, direction, strict=True)
            ]
            perturbed_inputs.append(Tensor.from_flat(moved, shape))
        perturbed = operation(*perturbed_inputs).to_flat_list()
        perturbed_outputs.append(math.fsum(
            upstream * value
            for upstream, value in zip(seed, perturbed, strict=True)
        ))
    numerical = (perturbed_outputs[0] - perturbed_outputs[1]) / (2.0 * step)
    assert analytic == pytest.approx(numerical, rel=2e-5, abs=2e-6), name


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("reduction", [sum, mean])
def test_axis_reduction_vjp_shape_matrix(axis, keepdims, reduction):
    from itertools import product

    shape = (2, 3, 2)
    normalized_axis = axis % len(shape)
    source_values = [float(index + 1) for index in range(12)]
    variable = Tensor.from_flat(source_values, shape, requires_grad=True)
    output = reduction(variable, axis=axis, keepdims=keepdims)
    seed_values = [float(index + 2) / 3.0 for index in range(output.numel)]
    output.backward(Tensor.from_flat(seed_values, output.shape))

    expected = [0.0] * len(source_values)
    output_shape = output.shape
    reduced_size = shape[normalized_axis]
    for coordinate in product(*(range(size) for size in shape)):
        if keepdims:
            output_coordinate = (
                coordinate[:normalized_axis] + (0,)
                + coordinate[normalized_axis + 1:]
            )
        else:
            output_coordinate = (
                coordinate[:normalized_axis] + coordinate[normalized_axis + 1:]
            )
        flat_output = 0
        for index, size in zip(output_coordinate, output_shape, strict=True):
            flat_output = flat_output * size + index
        flat_source = 0
        for index, size in zip(coordinate, shape, strict=True):
            flat_source = flat_source * size + index
        contribution = seed_values[flat_output]
        if reduction is mean:
            contribution /= reduced_size
        expected[flat_source] = contribution

    assert variable.grad.to_flat_list() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("shape", "axis", "keepdims", "expected_output_shape"),
    [
        ((2, 0, 3), 1, False, (2, 3)),
        ((2, 0, 3), 1, True, (2, 1, 3)),
        ((0, 2), 1, False, (0,)),
        ((2, 0), 0, False, (0,)),
    ],
)
def test_empty_axis_sum_vjp_is_well_defined(
    shape, axis, keepdims, expected_output_shape
):
    import math

    variable = Tensor.from_flat([], shape, requires_grad=True)
    output = sum(variable, axis=axis, keepdims=keepdims)
    assert output.shape == expected_output_shape
    seed = Tensor.from_flat(
        [1.0] * math.prod(expected_output_shape), expected_output_shape
    )
    output.backward(seed)
    assert variable.grad is not None
    assert variable.grad.shape == shape
    assert variable.grad.to_flat_list() == []


@pytest.mark.parametrize(
    ("shape", "axis", "keepdims", "output_shape"),
    [
        ((2, 0, 3), 1, False, (2, 3)),
        ((2, 0, 3), 1, True, (2, 1, 3)),
    ],
)
def test_empty_axis_mean_rejects_nonempty_output_before_graph_creation(
    shape, axis, keepdims, output_shape
):
    variable = Tensor.from_flat([], shape, requires_grad=True)
    with pytest.raises(ValueError, match="empty reduction"):
        mean(variable, axis=axis, keepdims=keepdims)
    assert variable.grad is None


@pytest.mark.parametrize(
    ("left_shape", "right_shape", "expected_left_grad", "expected_right_grad"),
    [
        ((0, 2), (2, 3), [], [0.0] * 6),
        ((2, 0), (0, 3), [], []),
        ((2, 3), (3, 0), [0.0] * 6, []),
        ((0, 0), (0, 4), [], []),
    ],
)
def test_degenerate_matmul_vjp_shapes(
    left_shape, right_shape, expected_left_grad, expected_right_grad
):
    import math

    left = Tensor.from_flat(
        [float(i + 1) for i in range(math.prod(left_shape))],
        left_shape,
        requires_grad=True,
    )
    right = Tensor.from_flat(
        [float(i + 1) for i in range(math.prod(right_shape))],
        right_shape,
        requires_grad=True,
    )
    output = matmul(left, right)
    seed = Tensor.from_flat([1.0] * output.numel, output.shape)
    output.backward(seed)
    assert left.grad.shape == left_shape
    assert right.grad.shape == right_shape
    assert left.grad.to_flat_list() == pytest.approx(expected_left_grad)
    assert right.grad.to_flat_list() == pytest.approx(expected_right_grad)



def test_forward_mode_jvp_matches_analytic_elementwise_chain_rule():
    from prototypes.rid_v3.autograd import jvp

    x = Tensor.from_flat([0.4, -1.2, 2.5], (3,), requires_grad=True)
    y = Tensor.from_flat([1.3, 0.8, 1.7], (3,), requires_grad=True)
    dx = Tensor.from_flat([0.2, -0.3, 0.7], (3,))
    dy = Tensor.from_flat([-0.4, 0.5, 0.1], (3,))
    output = sum(multiply(add(x, y), subtract(x, y)))
    tangent = jvp(output, (x, y), (dx, dy))

    expected = [
        (dx._read_flat(i) + dy._read_flat(i)) * (x._read_flat(i) - y._read_flat(i))
        + (x._read_flat(i) + y._read_flat(i)) * (dx._read_flat(i) - dy._read_flat(i))
        for i in range(3)
    ]
    assert tangent.shape == ()
    import math
    assert tangent.item() == pytest.approx(math.fsum(expected), rel=1e-12, abs=1e-12)


def test_forward_mode_jvp_matches_directional_finite_difference():
    from prototypes.rid_v3.autograd import jvp

    point = [0.4, -1.2, 2.5]
    direction = [0.2, -0.3, 0.7]
    primal = Tensor.from_flat(point, (3,), requires_grad=True)
    tangent = Tensor.from_flat(direction, (3,))
    output = sum(multiply(primal, primal))
    analytic = jvp(output, (primal,), (tangent,)).item()

    def objective(values):
        value = Tensor.from_flat(values, (3,))
        return sum(multiply(value, value)).item()

    step = 1e-6
    plus = [x + step * dx for x, dx in zip(point, direction, strict=True)]
    minus = [x - step * dx for x, dx in zip(point, direction, strict=True)]
    numerical = (objective(plus) - objective(minus)) / (2 * step)
    assert analytic == pytest.approx(numerical, rel=2e-8, abs=2e-8)


def test_forward_mode_jvp_supports_non_differentiable_constant_direction():
    from prototypes.rid_v3.autograd import jvp

    x = Tensor.from_flat([2.0, 3.0], (2,), requires_grad=True)
    constant = Tensor.from_flat([5.0, 7.0], (2,))
    dx = Tensor.from_flat([0.1, 0.2], (2,))
    dc = Tensor.from_flat([0.3, -0.4], (2,))
    output = sum(multiply(x, constant))
    result = jvp(output, (x, constant), (dx, dc))
    assert result.item() == pytest.approx(0.1 * 5.0 + 2.0 * 0.3 + 0.2 * 7.0 + 3.0 * -0.4)



@pytest.mark.parametrize("operation_name", ["dot", "matmul"])
def test_forward_mode_jvp_linear_algebra_directional_checks(operation_name):
    import math
    from prototypes.rid_v3.autograd import jvp

    if operation_name == "dot":
        a_values, b_values = [0.4, -1.2], [1.3, 0.8]
        da_values, db_values = [0.2, -0.3], [-0.4, 0.5]
        shape_a = shape_b = (2,)
        operation = dot
    else:
        a_values = [0.4, -1.2, 2.5, 0.7]
        b_values = [1.3, 0.8, -0.4, 1.7]
        da_values = [0.2, -0.3, 0.7, 0.1]
        db_values = [-0.4, 0.5, 0.1, -0.2]
        shape_a = shape_b = (2, 2)
        operation = matmul

    a = Tensor.from_flat(a_values, shape_a, requires_grad=True)
    b = Tensor.from_flat(b_values, shape_b, requires_grad=True)
    da = Tensor.from_flat(da_values, shape_a)
    db = Tensor.from_flat(db_values, shape_b)
    output = operation(a, b)
    analytic = jvp(output, (a, b), (da, db)).to_flat_list()

    def evaluate(sign, step):
        moved_a = [x + sign * step * dx for x, dx in zip(a_values, da_values, strict=True)]
        moved_b = [x + sign * step * dx for x, dx in zip(b_values, db_values, strict=True)]
        value = operation(
            Tensor.from_flat(moved_a, shape_a),
            Tensor.from_flat(moved_b, shape_b),
        )
        return value.to_flat_list()

    step = 1e-6
    plus, minus = evaluate(1.0, step), evaluate(-1.0, step)
    numerical = [(x - y) / (2 * step) for x, y in zip(plus, minus, strict=True)]
    assert analytic == pytest.approx(numerical, rel=2e-6, abs=2e-7)



def test_forward_mode_jvp_for_reshape_permute_slice_and_gather():
    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.ops import gather, permute, slice_tensor

    x = Tensor.from_flat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3), requires_grad=True)
    dx = Tensor.from_flat([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (2, 3))

    y = gather(slice_tensor(permute(x, (1, 0)), (slice(None), slice(0, 2))),
               [1, 0], axis=0)
    dy = jvp(y, (x,), (dx,))
    assert dy.shape == y.shape
    assert dy.to_flat_list() == pytest.approx([0.2, 0.5, 0.1, 0.4])


def test_forward_mode_jvp_for_read_only_views_and_broadcast():
    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.ops import broadcast_to_view, permute_view, slice_view

    x = Tensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    dx = Tensor.from_flat([0.1, 0.2, 0.3, 0.4], (2, 2))
    view = broadcast_to_view(slice_view(permute_view(x, (1, 0)), (slice(None), 0)), (3, 2))
    tangent = jvp(view, (x,), (dx,))
    assert tangent.shape == (3, 2)
    assert tangent.to_flat_list() == pytest.approx([0.1, 0.2, 0.1, 0.2, 0.1, 0.2])



def test_forward_mode_jvp_for_elementary_functions():
    import math
    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.ops import exp, log, sqrt

    x = Tensor.from_flat([0.7, 1.4, 2.2], (3,), requires_grad=True)
    dx = Tensor.from_flat([0.2, -0.3, 0.5], (3,))
    output = exp(log(sqrt(x)))
    actual = jvp(output, (x,), (dx,)).to_flat_list()
    expected = [
        math.exp(math.log(math.sqrt(xv)))
        * (0.5 / math.sqrt(xv)) / math.sqrt(xv) * dv
        for xv, dv in zip(x.to_flat_list(), dx.to_flat_list(), strict=True)
    ]
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)



def test_forward_mode_jvp_for_copy_and_broadcasted_binary_operation():
    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.ops import broadcast_to

    x = Tensor.from_flat([1.0, 2.0], (2,), requires_grad=True)
    y = Tensor.from_flat([3.0], (1,), requires_grad=True)
    dx = Tensor.from_flat([0.1, 0.2], (2,))
    dy = Tensor.from_flat([0.3], (1,))
    copied = x.copy()
    output = multiply(copied, broadcast_to(y, (2,)))
    result = jvp(output, (x, y), (dx, dy))
    assert result.to_flat_list() == pytest.approx([0.6, 1.2])



def test_forward_mode_jvp_for_axis_sum_and_mean_reductions():
    from prototypes.rid_v3.autograd import jvp

    x = Tensor.from_flat([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    dx = Tensor.from_flat([0.1, 0.2, 0.3, 0.4], (2, 2))
    row_sums = sum(x, axis=1, keepdims=True)
    row_tangents = jvp(row_sums, (x,), (dx,))
    assert row_tangents.shape == (2, 1)
    assert row_tangents.to_flat_list() == pytest.approx([0.3, 0.7])

    column_means = mean(x, axis=0)
    column_tangents = jvp(column_means, (x,), (dx,))
    assert column_tangents.shape == (2,)
    assert column_tangents.to_flat_list() == pytest.approx([0.2, 0.3])



@pytest.mark.parametrize(
    "operation_name",
    [
        "add", "subtract", "multiply", "divide", "negate",
        "exp", "log", "sqrt", "sum_all", "sum_axis", "mean_all",
        "mean_axis", "dot", "matmul", "copy", "reshape", "flatten",
        "permute", "transpose", "squeeze", "unsqueeze",
        "slice_copy", "gather_repeated", "broadcast_copy",
        "permute_view", "slice_view_negative", "broadcast_view",
    ],
)
def test_jvp_vjp_adjoint_identity_for_every_registered_primitive(operation_name):
    """Compare the analytic JVP and VJP through their Euclidean adjoint identity."""
    import math
    import random

    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.ops import (
        broadcast_to,
        broadcast_to_view,
        exp,
        flatten,
        gather,
        log,
        permute,
        permute_view,
        reshape,
        slice_tensor,
        slice_view,
        squeeze,
        sqrt,
        transpose,
        unsqueeze,
    )

    rng = random.Random(20261215 + 97 * len(operation_name))

    def make(shape, *, positive=False):
        count = math.prod(shape) if shape else 1
        values = [
            rng.uniform(0.5, 1.5) if positive else rng.uniform(-1.2, 1.2)
            for _ in range(count)
        ]
        direction = [rng.uniform(-0.4, 0.4) for _ in range(count)]
        return (
            Tensor.from_flat(values, shape, requires_grad=True),
            Tensor.from_flat(direction, shape),
        )

    if operation_name in {"add", "subtract", "multiply", "divide"}:
        from prototypes.rid_v3.ops import add, divide, multiply, subtract
        left, dleft = make((2, 1), positive=operation_name == "divide")
        right, dright = make((1, 3), positive=operation_name == "divide")
        operation = {
            "add": add, "subtract": subtract,
            "multiply": multiply, "divide": divide,
        }[operation_name]
        primals, directions = (left, right), (dleft, dright)
        output = operation(left, right)
    elif operation_name in {"negate", "exp", "log", "sqrt"}:
        from prototypes.rid_v3.ops import negate
        primal, direction = make((2, 3), positive=operation_name in {"exp", "log", "sqrt"})
        operation = {
            "negate": negate, "exp": exp, "log": log, "sqrt": sqrt,
        }[operation_name]
        primals, directions = (primal,), (direction,)
        output = operation(primal)
    elif operation_name in {"sum_all", "sum_axis", "mean_all", "mean_axis"}:
        from prototypes.rid_v3.ops import sum, mean
        primal, direction = make((2, 3, 2))
        reduction = mean if operation_name.startswith("mean") else sum
        if operation_name.endswith("all"):
            output = reduction(primal)
        else:
            output = reduction(primal, axis=-2, keepdims=True)
        primals, directions = (primal,), (direction,)
    elif operation_name == "dot":
        from prototypes.rid_v3.ops import dot
        left, dleft = make((5,))
        right, dright = make((5,))
        primals, directions = (left, right), (dleft, dright)
        output = dot(left, right)
    elif operation_name == "matmul":
        from prototypes.rid_v3.ops import matmul
        left, dleft = make((2, 3))
        right, dright = make((3, 4))
        primals, directions = (left, right), (dleft, dright)
        output = matmul(left, right)
    else:
        primal_shape = {
            "copy": (2, 3),
            "reshape": (2, 3),
            "flatten": (2, 3, 2),
            "permute": (2, 3, 4),
            "transpose": (2, 3),
            "squeeze": (2, 1, 3),
            "unsqueeze": (2, 3),
            "slice_copy": (3, 4),
            "gather_repeated": (2, 4),
            "broadcast_copy": (1, 3),
            "permute_view": (2, 3, 4),
            "slice_view_negative": (3, 4),
            "broadcast_view": (1, 3),
        }[operation_name]
        primal, direction = make(primal_shape)
        primals, directions = (primal,), (direction,)
        if operation_name == "copy":
            output = primal.copy()
        elif operation_name == "reshape":
            output = reshape(primal, (3, 2))
        elif operation_name == "flatten":
            output = flatten(primal, 1, 2)
        elif operation_name == "permute":
            output = permute(primal, (2, 0, 1))
        elif operation_name == "transpose":
            output = transpose(primal)
        elif operation_name == "squeeze":
            output = squeeze(primal, axis=1)
        elif operation_name == "unsqueeze":
            output = unsqueeze(primal, axis=1)
        elif operation_name == "slice_copy":
            output = slice_tensor(primal, (slice(None, None, -1), slice(1, None, 2)))
        elif operation_name == "gather_repeated":
            output = gather(primal, (3, 1, 3, 0), axis=1)
        elif operation_name == "broadcast_copy":
            output = broadcast_to(primal, (4, 3))
        elif operation_name == "permute_view":
            output = permute_view(primal, (2, 0, 1))
        elif operation_name == "slice_view_negative":
            output = slice_view(primal, (slice(None, None, -1), slice(1, None, 2)))
        else:
            output = broadcast_to_view(primal, (4, 3))

    output_tangent = jvp(output, primals, directions)
    output_cotangent = Tensor.from_flat(
        [rng.uniform(-0.8, 0.8) for _ in range(output.numel)],
        output.shape,
    )
    lhs = math.fsum(
        cotangent * tangent
        for cotangent, tangent in zip(
            output_cotangent.to_flat_list(),
            output_tangent.to_flat_list(),
            strict=True,
        )
    )

    output.backward(output_cotangent)
    rhs = math.fsum(
        gradient * delta
        for primal, direction in zip(primals, directions, strict=True)
        for gradient, delta in zip(
            primal.grad.to_flat_list(), direction.to_flat_list(), strict=True
        )
    )
    assert lhs == pytest.approx(rhs, rel=2e-10, abs=2e-10), operation_name



def _assert_jvp_vjp_adjoint(output, primals, directions, *, seed_values):
    import math
    from prototypes.rid_v3.autograd import jvp

    tangent_output = jvp(output, primals, directions)
    cotangent = Tensor.from_flat(seed_values, output.shape)
    lhs = math.fsum(
        a * b
        for a, b in zip(
            cotangent.to_flat_list(), tangent_output.to_flat_list(), strict=True
        )
    )
    output.backward(cotangent)
    rhs = math.fsum(
        grad * direction
        for primal, tangent in zip(primals, directions, strict=True)
        for grad, direction in zip(
            primal.grad.to_flat_list(), tangent.to_flat_list(), strict=True
        )
    )
    assert lhs == pytest.approx(rhs, rel=5e-10, abs=5e-10)


def test_randomized_broadcast_jvp_vjp_adjoint_identity():
    import random
    from prototypes.rid_v3.ops import add, multiply, subtract

    for seed in range(24):
        rng = random.Random(81000 + seed)
        rows, columns = rng.randint(1, 4), rng.randint(1, 5)
        left_values = [rng.uniform(-1.0, 1.0) for _ in range(rows)]
        right_values = [rng.uniform(0.2, 1.5) for _ in range(columns)]
        left_direction = [rng.uniform(-0.5, 0.5) for _ in range(rows)]
        right_direction = [rng.uniform(-0.5, 0.5) for _ in range(columns)]
        left = Tensor.from_flat(left_values, (rows, 1), requires_grad=True)
        right = Tensor.from_flat(right_values, (1, columns), requires_grad=True)
        dl = Tensor.from_flat(left_direction, (rows, 1))
        dr = Tensor.from_flat(right_direction, (1, columns))
        operation = (add, subtract, multiply)[seed % 3]
        output = operation(left, right)
        cotangent = [rng.uniform(-0.7, 0.7) for _ in range(rows * columns)]
        _assert_jvp_vjp_adjoint(
            output, (left, right), (dl, dr), seed_values=cotangent
        )


def test_randomized_view_slice_and_repeated_gather_jvp_vjp_adjoint_identity():
    import random
    from prototypes.rid_v3.ops import gather, permute_view, slice_view

    for seed in range(20):
        rng = random.Random(82000 + seed)
        values = [rng.uniform(-2.0, 2.0) for _ in range(20)]
        direction = [rng.uniform(-0.5, 0.5) for _ in range(20)]
        primal = Tensor.from_flat(values, (4, 5), requires_grad=True)
        tangent = Tensor.from_flat(direction, (4, 5))
        view = permute_view(primal, (1, 0))
        view = slice_view(view, (slice(None, None, -1), slice(0, None, 2)))
        indices = [rng.randrange(5) for _ in range(4)]
        output = gather(view, indices, axis=0)
        cotangent = [rng.uniform(-1.0, 1.0) for _ in range(output.numel)]
        _assert_jvp_vjp_adjoint(
            output, (primal,), (tangent,), seed_values=cotangent
        )


@pytest.mark.parametrize("reduction", [sum, mean])
def test_randomized_axis_reduction_jvp_vjp_adjoint_identity(reduction):
    import random

    for seed in range(24):
        rng = random.Random(83000 + seed)
        shape = (2, 3, 4)
        values = [rng.uniform(-2.0, 2.0) for _ in range(24)]
        direction = [rng.uniform(-0.5, 0.5) for _ in range(24)]
        primal = Tensor.from_flat(values, shape, requires_grad=True)
        tangent = Tensor.from_flat(direction, shape)
        axis = (0, 1, 2, -1, -2, -3)[seed % 6]
        keepdims = bool(seed % 2)
        output = reduction(primal, axis=axis, keepdims=keepdims)
        cotangent = [rng.uniform(-0.8, 0.8) for _ in range(output.numel)]
        _assert_jvp_vjp_adjoint(
            output, (primal,), (tangent,), seed_values=cotangent
        )


def test_empty_dimension_sum_and_zero_sized_broadcast_jvp_vjp_identity():
    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.ops import broadcast_to_view

    primal = Tensor.from_flat([], (2, 0, 3), requires_grad=True)
    tangent = Tensor.from_flat([], (2, 0, 3))
    reduced = sum(primal, axis=1)
    reduced_tangent = jvp(reduced, (primal,), (tangent,))
    seed = Tensor.from_flat([1.0] * reduced.numel, reduced.shape)
    assert reduced_tangent.to_flat_list() == [0.0] * reduced.numel
    reduced.backward(seed)
    assert primal.grad.to_flat_list() == []

    source = Tensor.from_flat([1.0, 2.0, 3.0], (1, 3), requires_grad=True)
    source_tangent = Tensor.from_flat([0.2, -0.1, 0.4], (1, 3))
    empty_view = broadcast_to_view(source, (0, 3))
    empty_tangent = jvp(empty_view, (source,), (source_tangent,))
    assert empty_tangent.shape == (0, 3)
    assert empty_tangent.to_flat_list() == []
    empty_view.backward(Tensor.from_flat([], (0, 3)))
    assert source.grad.to_flat_list() == [0.0, 0.0, 0.0]



def test_jvp_preserves_retained_graph_and_rejects_released_graph():
    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(512)
    primal = engine.tensor([2.0], (), requires_grad=True)
    direction = engine.tensor([0.5], ())
    output = multiply(primal, primal)

    first = jvp(output, (primal,), (direction,))
    assert first.item() == pytest.approx(2.0)
    output.backward(retain_graph=True)
    second = jvp(output, (primal,), (direction,))
    assert second.item() == pytest.approx(2.0)
    output.backward()

    with pytest.raises(RuntimeError, match="freed"):
        jvp(output, (primal,), (direction,))
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


def test_jvp_output_allocation_failure_releases_all_tangent_workspaces():
    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.tensor import TensorEngine

    # Inputs and primal output consume 24 bytes. The JVP's two 8-byte
    # workspaces fit exactly; its 8-byte result tensor must fail to allocate.
    engine = TensorEngine(40)
    primal = engine.tensor([2.0], (), requires_grad=True)
    direction = engine.tensor([0.5], ())
    output = multiply(primal, primal)

    with pytest.raises(MemoryError, match="budget exceeded"):
        jvp(output, (primal,), (direction,))

    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 24
    assert snapshot["temporary"] == 0
    assert snapshot["autodiff"] == 0
    assert snapshot["pending"] == 0



def test_jvp_rejects_undefined_sqrt_derivative_at_zero():
    from prototypes.rid_v3.autograd import jvp
    from prototypes.rid_v3.tensor import TensorEngine
    from prototypes.rid_v3.ops import sqrt

    engine = TensorEngine(256)
    primal = engine.tensor([0.0, 1.0], (2,), requires_grad=True)
    direction = engine.tensor([1.0, 0.5], (2,))
    output = sqrt(primal)

    with pytest.raises(ValueError, match="sqrt derivative is undefined at zero"):
        jvp(output, (primal,), (direction,))
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


def test_repeated_graph_finalization_failures_leave_backward_retryable(monkeypatch):
    import gc

    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(4096)
    x = engine.tensor([2.0], (), requires_grad=True)
    intermediate = multiply(x, x)
    loss = sum(intermediate)
    original_nodes = autograd._NODES
    original_freed = autograd._FREED
    original_gradients = autograd._GRADIENTS
    baseline = engine.memory_snapshot()

    def fail_freed_publication(*_args, **_kwargs):
        raise MemoryError("injected repeated graph-finalization failure")

    for attempt in range(3):
        with monkeypatch.context() as patch:
            patch.setattr(
                autograd._LockedWeakSet, "add", fail_freed_publication
            )
            with pytest.raises(
                MemoryError, match="repeated graph-finalization"
            ):
                loss.backward()

        gc.collect()
        assert autograd._NODES is original_nodes
        assert autograd._FREED is original_freed
        assert autograd._GRADIENTS is original_gradients
        assert loss in autograd._NODES
        assert loss not in autograd._FREED
        assert x.grad is None
        assert intermediate.grad is None
        assert loss.grad is None
        snapshot = engine.memory_snapshot()
        assert snapshot["persistent"] == baseline["persistent"]
        assert snapshot["autodiff"] == baseline["autodiff"]
        assert snapshot["temporary"] == 0
        assert snapshot["pending"] == 0

    # A clean retry after repeated failed publications must still finalize.
    loss.backward()
    assert x.grad.item() == pytest.approx(4.0)
    assert loss in autograd._FREED
    assert loss not in autograd._NODES
    final = engine.memory_snapshot()
    assert final["temporary"] == 0
    assert final["pending"] == 0


def test_gradient_replacement_failure_preserves_existing_gradients_and_budget(monkeypatch):
    """A failed second backward must not replace any previously published gradient."""
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(4096)
    x = engine.tensor([2.0], (), requires_grad=True)
    intermediate = multiply(x, x)
    loss = sum(intermediate)
    loss.backward(retain_graph=True)

    previous_gradients = (x.grad, intermediate.grad, loss.grad)
    previous_values = tuple(
        gradient.to_flat_list() for gradient in previous_gradients
    )
    baseline = engine.memory_snapshot()
    original = Tensor.from_flat.__func__
    calls = 0

    def fail_second_allocation(
        cls, values, shape, *, requires_grad=False, engine=None,
        dtype=None, _allocation_category=None,
    ):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise MemoryError("injected replacement gradient allocation failure")
        kwargs = {"requires_grad": requires_grad}
        if engine is not None:
            kwargs["engine"] = engine
        if dtype is not None:
            kwargs["dtype"] = dtype
        if _allocation_category is not None:
            kwargs["_allocation_category"] = _allocation_category
        return original(cls, values, shape, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(
            Tensor, "from_flat", classmethod(fail_second_allocation)
        )
        with pytest.raises(MemoryError, match="injected replacement"):
            loss.backward(retain_graph=True)

    assert (x.grad, intermediate.grad, loss.grad) == previous_gradients
    assert tuple(
        gradient.to_flat_list()
        for gradient in (x.grad, intermediate.grad, loss.grad)
    ) == previous_values
    after_failure = engine.memory_snapshot()
    assert after_failure["persistent"] == baseline["persistent"]
    assert after_failure["autodiff"] == baseline["autodiff"]
    assert after_failure["temporary"] == 0
    assert after_failure["pending"] == 0

    # The failed pass did not finalize the graph; a subsequent pass still works.
    loss.backward(retain_graph=True)
    assert x.grad.item() == pytest.approx(8.0)
    after_success = engine.memory_snapshot()
    assert after_success["pending"] == 0
    assert after_success["temporary"] == 0


def test_graph_finalization_failure_preserves_published_gradients_and_retry_accumulates(
    monkeypatch,
):
    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(4096)
    x = engine.tensor([2.0], (), requires_grad=True)
    intermediate = multiply(x, x)
    loss = sum(intermediate)

    # Publish a first gradient set while retaining the graph.
    loss.backward(retain_graph=True)
    previous_gradients = (x.grad, intermediate.grad, loss.grad)
    previous_values = tuple(
        gradient.to_flat_list() for gradient in previous_gradients
    )
    baseline = engine.memory_snapshot()
    original_nodes = autograd._NODES
    original_freed = autograd._FREED
    original_gradient_registry = autograd._GRADIENTS

    def fail_freed_publication(*_args, **_kwargs):
        raise MemoryError("injected finalization after published gradients")

    with monkeypatch.context() as patch:
        patch.setattr(
            autograd._LockedWeakSet, "add", fail_freed_publication
        )
        with pytest.raises(
            MemoryError, match="finalization after published gradients"
        ):
            loss.backward()

    assert (x.grad, intermediate.grad, loss.grad) == previous_gradients
    assert tuple(
        gradient.to_flat_list()
        for gradient in (x.grad, intermediate.grad, loss.grad)
    ) == previous_values
    assert autograd._NODES is original_nodes
    assert autograd._FREED is original_freed
    assert autograd._GRADIENTS is original_gradient_registry
    assert loss in autograd._NODES
    assert loss not in autograd._FREED

    after_failure = engine.memory_snapshot()
    assert after_failure["persistent"] == baseline["persistent"]
    assert after_failure["autodiff"] == baseline["autodiff"]
    assert after_failure["temporary"] == 0
    assert after_failure["pending"] == 0

    # The retry accumulates onto the original published gradients and finalizes.
    loss.backward()
    assert x.grad.item() == pytest.approx(8.0)
    assert intermediate.grad.item() == pytest.approx(2.0)
    assert loss.grad.item() == pytest.approx(2.0)
    assert loss in autograd._FREED
    assert loss not in autograd._NODES
    after_success = engine.memory_snapshot()
    assert after_success["temporary"] == 0
    assert after_success["pending"] == 0


def test_jvp_rejects_derivative_rule_returning_live_parent_workspace(monkeypatch):
    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(256)
    primal = engine.tensor([2.0], (), requires_grad=True)
    direction = engine.tensor([0.5], ())
    output = multiply(primal, primal)
    node = autograd._NODES.get(output)
    assert node is not None

    # Malformed rule: return the input tangent instead of a fresh workspace.
    monkeypatch.setitem(
        autograd._NODES,
        output,
        autograd._Node(node.parents, node.vjp, lambda parent_tangents: parent_tangents[0]),
    )
    with pytest.raises(RuntimeError, match="must return a new workspace"):
        autograd.jvp(output, (primal,), (direction,))

    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


def test_vjp_rejects_derivative_rule_returning_live_upstream_workspace(monkeypatch):
    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(256)
    primal = engine.tensor([2.0], (), requires_grad=True)
    output = multiply(primal, primal)
    node = autograd._NODES.get(output)
    assert node is not None

    # Malformed rule: return the upstream workspace instead of a fresh buffer.
    monkeypatch.setitem(
        autograd._NODES,
        output,
        autograd._Node(
            node.parents,
            lambda upstream: (
                upstream, autograd._Float64Workspace.zeros(engine, len(upstream))
            ),
            node.jvp,
        ),
    )
    with pytest.raises(RuntimeError, match="not alias live gradients"):
        output.backward()

    assert primal.grad is None
    assert output.grad is None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["autodiff"] == 0


@pytest.mark.parametrize(
    ("parents", "vjp_rule", "jvp_rule", "message"),
    [
        ((object(),), lambda _upstream: (), None, "every autograd parent"),
        ((), None, None, "VJP rule must be callable"),
        ((), lambda _upstream: (), object(), "JVP rule must be callable"),
    ],
)
def test_record_operation_rejects_malformed_derivative_registration(
    parents, vjp_rule, jvp_rule, message
):
    from prototypes.rid_v3.autograd import record_operation

    output = Tensor.from_flat([2.0], (), requires_grad=True)
    with pytest.raises(TypeError, match=message):
        record_operation(output, parents, vjp_rule, jvp_rule)


def test_vjp_rejects_duplicate_workspace_contributions_and_releases_them(monkeypatch):
    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(512)
    left = engine.tensor([2.0], (), requires_grad=True)
    right = engine.tensor([3.0], (), requires_grad=True)
    output = multiply(left, right)
    node = autograd._NODES.get(output)
    assert node is not None
    baseline = engine.memory_snapshot()

    def duplicate_contribution(upstream):
        shared = autograd._Float64Workspace.from_values(
            engine, len(upstream), (1.0 for _ in range(len(upstream)))
        )
        return shared, shared

    monkeypatch.setitem(
        autograd._NODES,
        output,
        autograd._Node(node.parents, duplicate_contribution, node.jvp),
    )
    with pytest.raises(RuntimeError, match="distinct workspace buffers"):
        output.backward()

    assert left.grad is None
    assert right.grad is None
    assert output.grad is None
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == baseline["persistent"]
    assert snapshot["autodiff"] == baseline["autodiff"]
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0



@pytest.mark.parametrize("failure", ["wrong-engine", "wrong-size"])
def test_jvp_rejects_invalid_callback_workspace_and_releases_it(failure):
    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine, _Float64Workspace

    engine = TensorEngine(256)
    foreign_engine = TensorEngine(256)
    primal = engine.tensor([2.0], (), requires_grad=True)
    direction = engine.tensor([0.5], ())
    output = negate(primal)
    node = autograd._NODES[output]
    invalid = (
        _Float64Workspace.zeros(foreign_engine, 1)
        if failure == "wrong-engine"
        else _Float64Workspace.zeros(engine, 2)
    )
    autograd._NODES[output] = autograd._Node(
        node.parents, node.vjp, lambda _tangents: invalid
    )

    try:
        with pytest.raises(RuntimeError, match="invalid tangent workspace"):
            autograd.jvp(output, (primal,), (direction,))
    finally:
        autograd._NODES[output] = node

    assert engine.memory_snapshot()["temporary"] == 0
    assert engine.memory_snapshot()["pending"] == 0
    assert foreign_engine.memory_snapshot()["temporary"] == 0
    with pytest.raises(RuntimeError, match="released"):
        len(invalid)


@pytest.mark.parametrize("failure", ["wrong-engine", "wrong-size"])
def test_vjp_rejects_invalid_callback_workspace_and_releases_it(failure):
    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine, _Float64Workspace

    engine = TensorEngine(256)
    foreign_engine = TensorEngine(256)
    primal = engine.tensor([2.0], (), requires_grad=True)
    output = negate(primal)
    node = autograd._NODES[output]
    invalid = (
        _Float64Workspace.zeros(foreign_engine, 1)
        if failure == "wrong-engine"
        else _Float64Workspace.zeros(engine, 2)
    )
    autograd._NODES[output] = autograd._Node(
        node.parents, lambda _upstream: (invalid,), node.jvp
    )

    try:
        with pytest.raises(RuntimeError, match="valid workspace"):
            output.backward()
    finally:
        autograd._NODES[output] = node

    assert engine.memory_snapshot()["temporary"] == 0
    assert engine.memory_snapshot()["autodiff"] == 0
    assert engine.memory_snapshot()["pending"] == 0
    assert foreign_engine.memory_snapshot()["temporary"] == 0
    with pytest.raises(RuntimeError, match="released"):
        len(invalid)



def test_vjp_callback_exception_releases_workspaces_from_earlier_graph_nodes(monkeypatch):
    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine, _Float64Workspace

    engine = TensorEngine(512)
    primal = engine.tensor([2.0], (), requires_grad=True)
    intermediate = negate(primal)
    output = negate(intermediate)
    first_node = autograd._NODES[intermediate]
    output_node = autograd._NODES[output]
    baseline = engine.memory_snapshot()

    def allocate_then_return(_upstream):
        return (_Float64Workspace.from_values(engine, 1, (7.0,)),)

    def fail_after_prior_workspace(_upstream):
        raise ArithmeticError("injected downstream VJP callback failure")

    monkeypatch.setitem(
        autograd._NODES, output,
        autograd._Node(output_node.parents, allocate_then_return, output_node.jvp),
    )
    monkeypatch.setitem(
        autograd._NODES, intermediate,
        autograd._Node(first_node.parents, fail_after_prior_workspace, first_node.jvp),
    )

    with pytest.raises(ArithmeticError, match="injected downstream"):
        output.backward()

    assert primal.grad is None
    assert intermediate.grad is None
    assert output.grad is None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["autodiff"] == baseline["autodiff"]
    assert snapshot["persistent"] == baseline["persistent"]


def test_vjp_mixed_valid_and_invalid_contributions_release_every_workspace(monkeypatch):
    from prototypes.rid_v3 import autograd
    from prototypes.rid_v3.tensor import TensorEngine, _Float64Workspace

    engine = TensorEngine(512)
    left = engine.tensor([2.0], (), requires_grad=True)
    right = engine.tensor([3.0], (), requires_grad=True)
    output = multiply(left, right)
    node = autograd._NODES[output]
    baseline = engine.memory_snapshot()
    returned = []

    def malformed_mixed_contributions(_upstream):
        valid = _Float64Workspace.from_values(engine, 1, (5.0,))
        returned.append(valid)
        return valid, object()

    monkeypatch.setitem(
        autograd._NODES, output,
        autograd._Node(node.parents, malformed_mixed_contributions, node.jvp),
    )
    with pytest.raises(RuntimeError, match="valid workspace"):
        output.backward()

    assert left.grad is None
    assert right.grad is None
    assert output.grad is None
    assert len(returned) == 1
    with pytest.raises(RuntimeError, match="released"):
        len(returned[0])
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == baseline["persistent"]
    assert snapshot["autodiff"] == baseline["autodiff"]
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
