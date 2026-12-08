import math
import pytest

from rid.benchmarks.milestone_experiments import (
    S2_METHODS, S6_FAMILIES, run_s2, run_s4, run_s6,
)


def test_s2_sequential_experiment_is_deterministic_and_reports_all_controls():
    first, summary = run_s2(seeds=2, n_tasks=3, n_features=8,
                            train_size=24, eval_size=32, updates=8,
                            batch_size=12, replay_per_task=4)
    second, _ = run_s2(seeds=2, n_tasks=3, n_features=8,
                       train_size=24, eval_size=32, updates=8,
                       batch_size=12, replay_per_task=4)
    assert len(first) == 2 * len(S2_METHODS)
    assert [row["mean_forgetting"] for row in first] == pytest.approx(
        [row["mean_forgetting"] for row in second]
    )
    assert {row["method"] for row in summary} == set(S2_METHODS)
    assert all(row["seeds"] == 2 for row in summary)
    by_method = {row["method"]: row for row in first}
    assert by_method["rid_flis_structural_update"]["selected_relation_count"] >= 0
    assert by_method["rid_flis_structural_update"]["structural_selection_json"] != "{}"
    assert (
        by_method["rid_flis_structural_update"]["rid_added_feature_count"]
        == by_method["rid_flis_structural_update"]["matched_control_added_feature_count"]
    )
    assert by_method["rid_flis_structural_update"]["selected_relation_count"] <= 4
    for method in (
        "rid_flis_structural_update", "matched_nonrelational_capacity_control",
        "rid_flis_structural_relation_replay",
        "matched_nonrelational_relation_replay_control",
        "rid_flis_structural_ewc", "matched_nonrelational_ewc_control",
    ):
        assert math.isfinite(by_method[method]["mean_forgetting"])
        assert math.isfinite(by_method[method]["mean_final_old_task_risk"])
        assert math.isfinite(by_method[method]["mean_acquisition_risk"])


def test_s4_fixed_workload_profiles_quality_and_resource_cost():
    rows = run_s4(repetitions=3, seed=5)
    assert {row["method"] for row in rows} == {
        "plain_linear", "six_relation_features"
    }
    assert all(row["mean_wall_seconds"] >= 0 for row in rows)
    assert all(row["peak_traced_python_bytes"] >= 0 for row in rows)
    assert all(row["query_mse"] >= 0 for row in rows)


def test_s6_uses_one_shared_core_across_all_families():
    runs, summary = run_s6(seeds=2, discovery_episodes_per_family=2,
                           query_episodes_per_family=2)
    assert {row["family"] for row in runs} == set(S6_FAMILIES)
    for seed in range(2):
        assert len({row["frozen_core_id"] for row in runs if row["seed"] == seed}) == 1
    assert len(summary) == len(S6_FAMILIES) * 2


def test_s2_real_digits_pilot_is_deterministic_and_feature_matched():
    pytest.importorskip("sklearn")
    from rid.benchmarks.s2_real_digits import METHODS, run_real_digits_s2

    rows, summary, paired = run_real_digits_s2(seeds=2, epochs=1, batch_size=128)
    assert len(rows) == 2 * len(METHODS)
    assert {row["method"] for row in summary} == set(METHODS)
    assert all(row["seeds"] == 2 for row in summary)
    assert len(paired) == 5 * 3
    assert all(row["n_independent_seeds"] == 2 for row in paired)
    for row in rows:
        assert math.isfinite(row["mean_forgetting"])
        assert math.isfinite(row["final_old_task_risk"])
        assert math.isfinite(row["acquisition_risk"])
        assert row["rid_added_features"] == row["control_added_features"]
        assert row["selected_relation_count"] <= 4
        matrix = row["risk_matrix"]
        assert all(matrix[i][j] is None for i in range(4) for j in range(i + 1, 4))
        assert all(math.isfinite(matrix[i][j]) for i in range(4) for j in range(i + 1))
