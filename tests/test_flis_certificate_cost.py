import math

import pytest

from rid.benchmarks.flis_certificate_cost import (
    run_certificate_cost_case,
    run_certificate_cost_scaling,
)


def test_certificate_cost_audit_counts_derivatives_and_faces_separately():
    row = run_certificate_cost_case(6)

    assert row["requested_interaction_count"] == 2**6 - 1
    assert row["baseline_gradient_entries"] == 6
    assert row["baseline_hessian_entries"] == 36
    assert row["distinct_nonzero_third_partials"] == math.comb(6, 3) == 20
    assert row["third_tensor_nonzero_ordered_entries"] == 120
    assert row["full_face_certificate_count"] == (
        math.comb(6, 4) + math.comb(6, 5) + math.comb(6, 6)
    ) == 22
    assert row["full_face_partial_candidates_considered"] == 110
    assert row["low_order_exact_coalition_evaluations"] == 42
    assert row["full_exact_coalition_evaluations"] == 64
    assert row["all_exact_interactions_within_both_reported_bounds"]
    assert row["mean_face_certified_error_bound"] <= row["mean_global_error_bound"]
    assert row["max_face_certified_error_bound"] <= row["max_global_error_bound"]
    assert row["mean_face_to_global_bound_ratio"] <= 1.0
    assert row["bound_summary_by_order"]["4"]["interaction_count"] == 15
    for field in (
        "derivative_construction_seconds",
        "global_m3_certificate_construction_seconds",
        "full_face_certificate_construction_seconds",
        "global_p2_processing_seconds",
        "face_local_p2_processing_seconds",
        "low_order_exact_seconds",
        "full_exact_seconds",
    ):
        assert math.isfinite(row[field])
        assert row[field] >= 0.0


def test_three_interventions_need_no_higher_order_full_face_records():
    row = run_certificate_cost_case(3)

    assert row["full_face_certificate_count"] == 0
    assert row["full_face_partial_candidates_considered"] == 0
    assert row["distinct_nonzero_third_partials"] == 1
    assert row["low_order_exact_coalition_evaluations"] == 8
    assert row["full_exact_coalition_evaluations"] == 8
    assert row["all_exact_interactions_within_both_reported_bounds"]


def test_certificate_cost_scaling_reports_each_dimension():
    rows = run_certificate_cost_scaling(4)

    assert [row["interventions"] for row in rows] == [1, 2, 3, 4]
    assert rows[-1]["full_face_certificate_count"] == 1
    assert all(
        row["all_exact_interactions_within_both_reported_bounds"]
        for row in rows
    )


@pytest.mark.parametrize("dimension", [0, -1, 11, True, 1.5])
def test_certificate_cost_audit_rejects_invalid_dimensions(dimension):
    with pytest.raises(ValueError, match="dimension"):
        run_certificate_cost_case(dimension)


@pytest.mark.parametrize("dimension", [0, 11, True, 1.5])
def test_certificate_cost_scaling_rejects_invalid_limits(dimension):
    with pytest.raises(ValueError, match="max_interventions"):
        run_certificate_cost_scaling(dimension)
