import numpy as np
import pytest

from rid.benchmarks.retention_bounds import smoothness_retention_bound


def test_smoothness_bound_covers_quadratic_old_task_loss_with_gradient_error():
    hessian = np.array([[2.0, 0.3], [0.3, 1.0]])
    theta = np.array([0.4, -0.7])
    delta = np.array([-0.08, 0.11])
    offset = np.array([0.2, -0.1])

    def loss(value):
        return 0.5 * value @ hessian @ value + offset @ value

    true_gradient = hessian @ theta + offset
    gradient_error = np.array([0.01, -0.015])
    estimated_gradient = true_gradient + gradient_error
    eta = float(np.linalg.norm(gradient_error))
    beta = float(np.linalg.norm(hessian, ord=2))

    result = smoothness_retention_bound(
        estimated_gradient,
        delta,
        gradient_error_bound=eta,
        smoothness_bound=beta,
    )
    observed_increase = loss(theta + delta) - loss(theta)
    assert observed_increase <= result["bound"] + 1e-12
    assert result["gradient_estimation_term"] == pytest.approx(eta * np.linalg.norm(delta))
    assert result["curvature_term"] == pytest.approx(0.5 * beta * np.linalg.norm(delta) ** 2)


def test_zero_update_has_zero_retention_bound():
    result = smoothness_retention_bound(
        np.array([1.0, -2.0]),
        np.zeros(2),
        gradient_error_bound=0.3,
        smoothness_bound=4.0,
    )
    assert result["bound"] == 0.0


@pytest.mark.parametrize(
    "gradient, update, eta, beta",
    [
        ([1.0], [1.0, 2.0], 0.0, 1.0),
        ([np.nan], [0.0], 0.0, 1.0),
        ([1.0], [0.0], -0.1, 1.0),
        ([1.0], [0.0], 0.0, -1.0),
    ],
)
def test_retention_bound_rejects_invalid_inputs(gradient, update, eta, beta):
    with pytest.raises(ValueError):
        smoothness_retention_bound(
            gradient,
            update,
            gradient_error_bound=eta,
            smoothness_bound=beta,
        )
