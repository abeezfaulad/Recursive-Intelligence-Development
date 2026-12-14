import pytest

from rid.benchmarks.flis_low_order import run_low_order_case, run_low_order_scaling


def test_low_order_benchmark_reports_exact_corner_reduction_and_agreement():
    row = run_low_order_case(8, max_order=3)

    assert row["low_order_coalition_evaluations"] == 1 + 8 + 28 + 56
    assert row["full_exact_coalition_evaluations"] == 2**8
    assert row["low_order_interactions"] == 8 + 28 + 56
    assert row["low_order_interactions_checked"] == row["low_order_interactions"]
    assert row["full_to_low_order_evaluation_ratio"] == pytest.approx(256 / 93)
    assert row["max_abs_interaction_difference"] < 1e-10
    assert row["low_order_candidate_count"] == row["low_order_interactions"]
    assert row["low_order_rank_correlation"] == pytest.approx(1.0)
    assert row["low_order_top_candidate_agreement"]
    assert row["low_order_selection_regret"] == 0.0
    assert row["low_order_estimated_to_exact_call_ratio"] == pytest.approx(93 / 256)


def test_low_order_benchmark_respects_requested_interaction_order():
    row = run_low_order_case(6, max_order=2)

    assert row["max_order"] == 2
    assert row["low_order_coalition_evaluations"] == 1 + 6 + 15
    assert row["low_order_interactions"] == 6 + 15
    assert row["full_exact_coalition_evaluations"] == 64
    assert row["max_abs_interaction_difference"] < 1e-10
    assert row["low_order_top_candidate_agreement"]
    assert row["low_order_selection_regret"] == 0.0
    assert row["low_order_estimated_to_exact_call_ratio"] == pytest.approx(21 / 64)


def test_low_order_scaling_emits_each_requested_dimension():
    rows = run_low_order_scaling(5, max_order=3)

    assert [row["interventions"] for row in rows] == [1, 2, 3, 4, 5]
    assert all(row["max_abs_interaction_difference"] < 1e-10 for row in rows)


@pytest.mark.parametrize("dimension", [0, -1, True, 1.5])
def test_low_order_benchmark_rejects_invalid_dimension(dimension):
    with pytest.raises(ValueError, match="dimension"):
        run_low_order_case(dimension)


@pytest.mark.parametrize("max_order", [0, 4, -1, True, 1.5])
def test_low_order_benchmark_rejects_invalid_order(max_order):
    with pytest.raises(ValueError, match="max_order"):
        run_low_order_case(3, max_order=max_order)
