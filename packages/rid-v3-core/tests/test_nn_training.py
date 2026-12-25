import pytest
from rid_v3 import TensorEngine, jvp, sum
from rid_v3.nn import Linear, MSELoss, ReLU, Sequential, Tanh
from rid_v3.optim import SGD
from rid_v3.custom import custom_op
from rid_v3.ops import multiply
from rid_v3.training import train_step


def test_linear_sgd_training_reduces_regression_loss():
    engine = TensorEngine(1_000_000)
    model = Sequential(Linear(1, 1, engine=engine, seed=17))
    optimizer = SGD(model.parameters(), learning_rate=0.08)
    inputs = engine.tensor([1.0, 2.0, 3.0, 4.0], (4, 1))
    targets = engine.tensor([2.0, 4.0, 6.0, 8.0], (4, 1))
    loss_fn = MSELoss()

    first = train_step(model, optimizer, inputs, targets, loss_fn)
    last = first
    for _ in range(39):
        last = train_step(model, optimizer, inputs, targets, loss_fn)

    assert last < first
    assert all(parameter.grad is None or parameter.grad.shape == parameter.tensor.shape
               for parameter in model.parameters())


def test_native_activations_propagate_first_order_gradients():
    engine = TensorEngine(100_000)
    x = engine.tensor([-2.0, 0.0, 3.0], (3,), requires_grad=True)
    relu = ReLU()(x)
    assert relu.to_flat_list() == [0.0, 0.0, 3.0]
    sum(relu).backward()
    assert x.grad.to_flat_list() == [0.0, 0.0, 1.0]

    y = engine.tensor([0.0, 0.5], (2,), requires_grad=True)
    sum(Tanh()(y)).backward()
    assert y.grad is not None
    assert abs(y.grad.to_flat_list()[0] - 1.0) < 1e-12


def test_custom_operation_validates_and_applies_vjp_and_jvp():
    engine = TensorEngine(100_000)
    scale = engine.tensor([3.0], (1,))

    @custom_op(
        vjp=lambda upstream, inputs, output: (multiply(upstream, scale),),
        jvp=lambda tangents, inputs, output: multiply(tangents[0], scale),
        name="triple",
    )
    def triple(value):
        return multiply(value, scale)

    x = engine.tensor([2.0], (1,), requires_grad=True)
    result = triple(x)
    sum(result).backward(retain_graph=True)
    assert x.grad.to_flat_list() == [3.0]

    tangent = engine.tensor([4.0], (1,))
    assert jvp(result, (x,), (tangent,)).to_flat_list() == [12.0]


def test_tanh_supports_second_derivative():
    from rid_v3.autograd import grad
    import math

    engine = TensorEngine(1_000_000)
    value = engine.tensor([0.5], (), requires_grad=True)
    output = Tanh()(value)
    first = grad(output, value, create_graph=True)
    second = grad(first, value, create_graph=True)
    expected_first = 1.0 - math.tanh(0.5) ** 2
    expected_second = -2.0 * math.tanh(0.5) * expected_first
    assert abs(first.item() - expected_first) < 1e-12
    assert abs(second.item() - expected_second) < 1e-12



def test_native_sigmoid_leaky_relu_gelu_and_flatten_shapes_and_gradients():
    from rid_v3.nn import Flatten, GELU, LeakyReLU, Sigmoid

    engine = TensorEngine(1_000_000)
    values = engine.tensor([-2.0, 0.0, 2.0], (3,), requires_grad=True)
    sigmoid = Sigmoid()(values)
    assert sigmoid.to_flat_list() == pytest.approx([0.119202922, 0.5, 0.880797078])
    sum(sigmoid).backward()
    assert values.grad is not None
    assert values.grad.to_flat_list() == pytest.approx(
        [0.104993585, 0.25, 0.104993585], rel=1e-6,
    )

    slopes = engine.tensor([-2.0, 0.0, 2.0], (3,))
    assert LeakyReLU(0.2)(slopes).to_flat_list() == pytest.approx([-0.4, 0.0, 2.0])
    assert GELU()(slopes).to_flat_list()[0] < 0.0
    assert GELU()(slopes).to_flat_list()[2] == pytest.approx(1.954597694087775, abs=1e-12)

    matrix = engine.tensor([float(i) for i in range(24)], (2, 3, 4))
    assert Flatten()(matrix).shape == (2, 12)
    assert Flatten(0, 1)(matrix).shape == (6, 4)


def test_native_leaky_relu_rejects_invalid_slope():
    from rid_v3.nn import LeakyReLU
    with pytest.raises(ValueError):
        LeakyReLU(-0.1)


def test_gelu_rejects_non_floating_tensor_inputs():
    from rid_v3.nn import GELU

    engine = TensorEngine(100_000)
    integer_values = engine.tensor([1, 2, 3], (3,), dtype=__import__("rid_v3").DType.INT64)
    with pytest.raises(TypeError, match="floating-point"):
        GELU()(integer_values)
