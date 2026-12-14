import pytest

from rid.benchmarks.flis_decision_quality import audit_flis_decision_quality


def test_small_average_error_can_hide_top_candidate_reversal_and_regret():
    result = audit_flis_decision_quality(
        {"A": 1.0, "B": 0.98, "C": 0.5},
        {"A": 0.99, "B": 1.0, "C": 0.49},
        exact_evaluations=256,
        estimated_evaluations=93,
    )

    assert result.mean_absolute_error == pytest.approx(0.0133333333333333)
    assert result.spearman_rank_correlation == pytest.approx(0.5)
    assert result.exact_top_candidate == "A"
    assert result.estimated_top_candidate == "B"
    assert not result.top_candidate_agreement
    assert result.selection_regret == pytest.approx(0.02)
    assert result.estimated_to_exact_call_ratio == pytest.approx(93 / 256)


def test_interval_coverage_and_useful_coverage_are_reported_separately():
    result = audit_flis_decision_quality(
        {"A": 1.0, "B": 0.98, "C": 0.5},
        {"A": 0.99, "B": 1.0, "C": 0.49},
        intervals={
            "A": (0.99, 1.01),
            "B": (0.97, 0.99),
            "C": (0.49, 0.51),
        },
        max_useful_interval_width=0.025,
    )

    assert result.interval_coverage == 1.0
    assert result.useful_coverage == 1.0
    assert result.mean_interval_width == pytest.approx(0.02)


def test_wide_intervals_can_cover_everything_but_have_zero_useful_coverage():
    result = audit_flis_decision_quality(
        {"A": 1.0, "B": 0.0},
        {"A": 0.8, "B": 0.2},
        intervals={"A": (-1.0, 2.0), "B": (-1.0, 2.0)},
        max_useful_interval_width=0.5,
    )

    assert result.interval_coverage == 1.0
    assert result.useful_coverage == 0.0
    assert result.mean_interval_width == 3.0


def test_top_candidate_ties_use_exact_mapping_insertion_order():
    result = audit_flis_decision_quality(
        {"first": 1.0, "second": 1.0, "third": 0.0},
        {"first": 0.9, "second": 1.1, "third": 0.0},
    )

    assert result.exact_top_candidate == "first"
    assert result.estimated_top_candidate == "second"
    assert not result.top_candidate_agreement
    assert result.selection_regret == 0.0


def test_rank_correlation_is_none_when_one_vector_is_constant():
    result = audit_flis_decision_quality(
        {"A": 1.0, "B": 1.0, "C": 1.0},
        {"A": 0.1, "B": 0.2, "C": 0.3},
    )

    assert result.spearman_rank_correlation is None


def test_rank_correlation_is_one_for_identical_ranking_with_ties():
    result = audit_flis_decision_quality(
        {"A": 0.0, "B": 1.0, "C": 1.0, "D": 3.0},
        {"A": -2.0, "B": 4.0, "C": 4.0, "D": 8.0},
    )

    assert result.spearman_rank_correlation == pytest.approx(1.0)


def test_relative_error_floor_handles_zero_exact_scores():
    result = audit_flis_decision_quality(
        {"A": 0.0, "B": 1.0},
        {"A": 1e-8, "B": 1.0},
        relative_error_floor=1e-6,
    )

    assert result.mean_relative_error == pytest.approx(0.005)


@pytest.mark.parametrize(
    "exact,estimated",
    [
        ({}, {}),
        ({"A": 1.0}, {"B": 1.0}),
        ({"A": float("nan")}, {"A": 1.0}),
        ({"A": 1.0}, {"A": float("inf")}),
        ({"A": True}, {"A": 1.0}),
    ],
)
def test_invalid_or_mismatched_candidate_scores_are_rejected(exact, estimated):
    with pytest.raises(ValueError):
        audit_flis_decision_quality(exact, estimated)


def test_invalid_intervals_and_missing_useful_width_are_rejected():
    exact = {"A": 1.0, "B": 0.0}
    estimated = {"A": 0.9, "B": 0.1}

    with pytest.raises(ValueError, match="required"):
        audit_flis_decision_quality(
            exact, estimated, intervals={"A": (0.9, 1.1), "B": (-0.1, 0.1)}
        )
    with pytest.raises(ValueError, match="exactly the scored candidates"):
        audit_flis_decision_quality(
            exact,
            estimated,
            intervals={"A": (0.9, 1.1)},
            max_useful_interval_width=0.5,
        )
    with pytest.raises(ValueError, match="must not exceed"):
        audit_flis_decision_quality(
            exact,
            estimated,
            intervals={"A": (1.1, 0.9), "B": (-0.1, 0.1)},
            max_useful_interval_width=0.5,
        )


def test_evaluation_counts_must_be_positive_and_paired():
    scores = {"A": 1.0}
    with pytest.raises(ValueError, match="supplied together"):
        audit_flis_decision_quality(scores, scores, exact_evaluations=4)
    with pytest.raises(ValueError, match="positive integer"):
        audit_flis_decision_quality(
            scores, scores, exact_evaluations=4, estimated_evaluations=0
        )


def test_relative_error_floor_must_be_positive():
    with pytest.raises(ValueError, match="must be positive"):
        audit_flis_decision_quality(
            {"A": 0.0}, {"A": 0.0}, relative_error_floor=0.0
        )


def test_arithmetic_overflow_is_rejected_instead_of_returning_non_finite_metrics():
    with pytest.raises(ValueError, match="absolute error"):
        audit_flis_decision_quality(
            {"A": 1.7e308}, {"A": -1.7e308}
        )
