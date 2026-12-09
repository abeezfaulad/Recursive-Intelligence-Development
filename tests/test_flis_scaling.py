"""Tests for exact-versus-approximate FLIS scaling audits."""
from rid.benchmarks.flis_scaling import run_scaling, run_scaling_case


def test_exact_coalition_count_is_exponential_and_approximation_is_certified():
    rows = run_scaling(6)
    assert [row["interventions"] for row in rows] == [1, 2, 3, 4, 5, 6]
    assert [row["coalition_evaluations"] for row in rows] == [
        2, 4, 8, 16, 32, 64
    ]
    assert all(row["bound_verified"] for row in rows)
    assert all(row["local_bound_verified"] for row in rows)
    assert all(row["global_bound_verified"] for row in rows)
    assert all(
        row["max_abs_error"] <= row["max_certified_error_bound"] + 1e-12
        for row in rows
    )
    assert all(
        row["max_abs_error"] <= row["max_global_certified_error_bound"] + 1e-12
        for row in rows
    )
    assert rows[-1]["max_certified_error_bound"] == 0.002
    assert rows[-1]["max_global_certified_error_bound"] > (
        100 * rows[-1]["max_certified_error_bound"]
    )


def test_quadratic_objective_has_exact_hessian_interactions():
    row = run_scaling_case(2)
    assert row["max_abs_error"] < 1e-12
    assert row["max_certified_error_bound"] == 0.0
