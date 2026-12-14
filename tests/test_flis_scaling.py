"""Tests for exact-versus-approximate FLIS scaling audits."""
import pytest

from rid.benchmarks.flis_scaling import run_scaling, run_scaling_case


def test_exact_coalition_count_is_exponential_and_approximation_is_certified():
    rows = run_scaling(6)
    assert [row["interventions"] for row in rows] == [1, 2, 3, 4, 5, 6]
    assert [row["coalition_evaluations"] for row in rows] == [
        2, 4, 8, 16, 32, 64
    ]
    assert all(
        row["certified_interactions_checked"] == row["requested_approximation_interactions"]
        for row in rows
    )
    assert all(
        "bound_verified" not in row
        and "local_bound_verified" not in row
        and "global_bound_verified" not in row
        for row in rows
    )
    assert all(
        row["max_abs_error"] <= row["max_certified_error_bound"] + 1e-12
        for row in rows
    )
    assert all(
        row["max_abs_error"] <= row["max_global_certified_error_bound"] + 1e-12
        for row in rows
    )
    assert rows[-1]["max_certified_error_bound"] == pytest.approx(0.002)
    expected_global = (
        0.002 * (6 * 20) ** 0.5
        * (3 + 3 * 2 ** 1.5 + 3 ** 1.5) / 6
    )
    assert rows[-1]["max_global_certified_error_bound"] == pytest.approx(expected_global)
    expected_direct_ftc = 0.002 * (6 * 20) ** 0.5
    assert rows[-1]["max_direct_ftc_certified_error_bound"] == pytest.approx(expected_direct_ftc)
    assert rows[-1]["max_direct_ftc_certified_error_bound"] < (
        rows[-1]["max_global_certified_error_bound"]
    )
    assert rows[-1]["max_global_certified_error_bound"] > (
        rows[-1]["max_certified_error_bound"]
    )


def test_quadratic_objective_has_exact_hessian_interactions():
    row = run_scaling_case(2)
    assert row["max_abs_error"] < 1e-12
    assert row["max_certified_error_bound"] == 0.0
