"""Phase 61 numerical-gradient and end-to-end NN qualification."""

from __future__ import annotations

import pytest

from rid_v3 import TensorEngine
from rid_v3.nn import Linear, MSELoss, Sequential, Tanh
from rid_v3.optim import Adam
from rid_v3.training_system import NativeTrainer, load_checkpoint, save_checkpoint


def test_linear_parameter_gradients_match_central_finite_differences():
    engine = TensorEngine(4 * 1024 * 1024)
    model = Linear(2, 2, engine=engine, seed=101)
    loss_fn = MSELoss()
    inputs = engine.tensor([0.25, -0.75, 1.5, 0.5], (2, 2))
    targets = engine.tensor([0.1, -0.2, 0.7, 0.3], (2, 2))

    loss = loss_fn(model(inputs), targets)
    loss.backward()
    parameters = model.parameters()
    analytical = [parameter.grad.to_flat_list() for parameter in parameters]
    originals = [parameter.tensor for parameter in parameters]

    def objective():
        return float(loss_fn(model(inputs), targets).item())

    epsilon = 1e-6
    try:
        for parameter_index, parameter in enumerate(parameters):
            base = originals[parameter_index].to_flat_list()
            for element_index, value in enumerate(base):
                plus = list(base)
                minus = list(base)
                plus[element_index] = value + epsilon
                minus[element_index] = value - epsilon
                parameter._tensor = engine.tensor(
                    plus, originals[parameter_index].shape, requires_grad=True,
                )
                upper = objective()
                parameter._tensor = engine.tensor(
                    minus, originals[parameter_index].shape, requires_grad=True,
                )
                lower = objective()
                numerical = (upper - lower) / (2.0 * epsilon)
                assert numerical == pytest.approx(
                    analytical[parameter_index][element_index], rel=2e-5, abs=2e-7,
                )
    finally:
        for parameter, original in zip(parameters, originals, strict=True):
            parameter._tensor = original


def _regression_model(engine):
    return Sequential(
        Linear(1, 4, engine=engine, seed=211),
        Tanh(),
        Linear(4, 1, engine=engine, seed=212),
    )


def test_mlp_training_converges_and_checkpoint_resume_is_equivalent():
    engine = TensorEngine(16 * 1024 * 1024)
    inputs = engine.tensor([0.0, 0.5, 1.0, 1.5], (4, 1))
    targets = engine.tensor([1.0, 2.0, 3.0, 4.0], (4, 1))
    loss_fn = MSELoss()

    uninterrupted = _regression_model(engine)
    uninterrupted_optimizer = Adam(uninterrupted.parameters(), learning_rate=0.03)
    uninterrupted_trainer = NativeTrainer(
        uninterrupted, uninterrupted_optimizer, loss_fn,
    )
    initial_loss = float(loss_fn(uninterrupted(inputs), targets).item())
    for _ in range(100):
        uninterrupted_trainer.train_batch(inputs, targets)
    final_loss = float(loss_fn(uninterrupted(inputs), targets).item())

    partial = _regression_model(engine)
    partial_optimizer = Adam(partial.parameters(), learning_rate=0.03)
    partial_trainer = NativeTrainer(partial, partial_optimizer, loss_fn)
    for _ in range(40):
        partial_trainer.train_batch(inputs, targets)
    checkpoint = save_checkpoint(
        partial, partial_optimizer, epoch=0, step=40,
    )

    resumed = _regression_model(engine)
    resumed_optimizer = Adam(resumed.parameters(), learning_rate=0.03)
    progress = load_checkpoint(checkpoint, resumed, resumed_optimizer)
    assert progress == {"epoch": 0, "step": 40}
    resumed_trainer = NativeTrainer(resumed, resumed_optimizer, loss_fn)
    for _ in range(60):
        resumed_trainer.train_batch(inputs, targets)

    # Require strong relative convergence without overfitting the assertion
    # to a particular floating-point platform's last decimal places.
    assert final_loss < initial_loss * 0.05
    assert final_loss < 0.03
    for expected, actual in zip(
        uninterrupted.parameters(), resumed.parameters(), strict=True,
    ):
        assert actual.tensor.to_flat_list() == pytest.approx(
            expected.tensor.to_flat_list(), rel=1e-10, abs=1e-10,
        )
    assert float(loss_fn(resumed(inputs), targets).item()) == pytest.approx(
        final_loss, rel=1e-10, abs=1e-10,
    )
