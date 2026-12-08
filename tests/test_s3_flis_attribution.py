import pytest

from rid.benchmarks.s3_flis_attribution import (
    _approximation_audit,
    _null_attribution,
    run_s3,
)


def test_exact_flis_recovers_planted_pair_against_no_interaction_null():
    row = _permutation_attribution(17, permutations=128)
    assert row["observed_true_pair_dividend"] > 0
    assert row["true_pair_positive"] == 1
    assert 0.0 < row["no_interaction_null_p_value"] <= 0.05


def test_hessian_intervals_contain_exact_interactions_under_analytic_bound():
    row = _approximation_audit(23)
    assert row["intervals_containing_exact"] == row["intervals_checked"]
    assert row["max_abs_error"] <= row["max_certified_bound"] + 1e-12


def test_s3_rejects_underpowered_configuration():
    with pytest.raises(ValueError, match="null replicates"):
        run_s3(seeds=2, null_replicates=10)


def test_shuffled_relation_selection_is_present_as_learner_negative_control():
    from rid.benchmarks.structural_transfer import run_one

    rows = run_one(
        19, discovery_episodes=4, validation_episodes=5,
        support_size=32, query_size=32, noise=0.05,
    )
    by_method = {row["method"]: row for row in rows}
    assert "shuffled_flis" in by_method
    assert by_method["shuffled_flis"]["selected_relationships"] != by_method["exact_flis"]["selected_relationships"]
