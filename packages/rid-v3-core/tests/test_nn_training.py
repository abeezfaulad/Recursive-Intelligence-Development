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
    Tanh()(y).sum().backward()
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
    result.sum().backward(retain_graph=True)
    assert x.grad.to_flat_list() == [3.0]

    tangent = engine.tensor([4.0], (1,))
    assert jvp(result, (x,), (tangent,)).to_flat_list() == [12.0]
