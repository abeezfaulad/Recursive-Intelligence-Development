import numpy as np
import pytest

from rid.benchmarks.gnn_lab.stability import quadratic_adaptation_diagnostics


def test_quadratic_diagnostic_satisfies_finite_step_bound():
    rng = np.random.default_rng(20261208)
    raw = rng.normal(size=(7, 7))
    hessian = raw.T @ raw + 2.0 * np.eye(7)
    largest = float(np.linalg.eigvalsh(hessian).max())
    theta_c = rng.normal(size=7)
    theta_d = theta_c + 0.1 * rng.normal(size=7)
    direction = rng.normal(size=7)
    direction /= np.linalg.norm(direction)
    b_c = np.zeros(7)
    b_d = 0.025 * direction

    result = quadratic_adaptation_diagnostics(
        hessian, theta_c, theta_d, b_c, b_d,
        step_size=1.0 / largest,
        structural_distance=0.2,
        steps=25,
    )

    assert result["contractive_for_supplied_quadratic"]
    assert result["recurrence_bound_holds"]
    assert result["empirical_local_K_g"] == pytest.approx(0.125)
    assert len(result["observed_parameter_gaps"]) == 26
    assert all(
        actual <= bound + 1e-10
        for actual, bound in zip(
            result["observed_parameter_gaps"],
            result["theoretical_recurrence_bounds"],
        )
    )


def test_noncontractive_quadratic_is_reported_not_hidden():
    hessian = np.diag([1.0, 3.0])
    result = quadratic_adaptation_diagnostics(
        hessian, [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.1, 0.0],
        step_size=1.0,
        structural_distance=0.1,
        steps=4,
    )
    assert result["local_contraction_factor_q"] == pytest.approx(2.0)
    assert not result["contractive_for_supplied_quadratic"]
    assert result["recurrence_bound_holds"]


def test_zero_graph_distance_with_nonzero_gradient_gap_flags_assumption_failure():
    result = quadratic_adaptation_diagnostics(
        np.eye(2), [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.1, 0.0],
        step_size=0.2,
        structural_distance=0.0,
        steps=2,
    )
    assert not result["structural_ratio_defined"]
    assert result["empirical_local_K_g"] is None


def test_rejects_asymmetric_hessian():
    with pytest.raises(ValueError, match="symmetric"):
        quadratic_adaptation_diagnostics(
            [[1.0, 1.0], [0.0, 1.0]],
            [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
            step_size=0.1,
            structural_distance=0.1,
        )
