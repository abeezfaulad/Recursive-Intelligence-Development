import pytest

from rid.benchmarks.milestone_harness import (
    FamilyEpisode,
    TaskStream,
    RELIABILITY_STRESS_SCENARIOS,
    audit_relational_attribution,
    make_task_stream,
    measure_efficiency,
    paired_family_effects,
    summarize_reliability,
    summarize_retention,
    validate_cross_family_suite,
)


# S2: deterministic stream, fixed-bank matrix, forgetting and transfer accounting.
def test_task_stream_is_deterministic_and_seeded():
    first = make_task_stream(8, seed=7, evaluation_reference_id="fixed-bank-v1")
    second = make_task_stream(8, seed=7, evaluation_reference_id="fixed-bank-v1")
    other = make_task_stream(8, seed=8, evaluation_reference_id="fixed-bank-v1")
    assert first == second
    assert first.task_ids != other.task_ids
    assert len(set(first.task_ids)) == 8


def test_retention_metrics_separate_acquisition_from_forgetting():
    result = summarize_retention(
        ("A", "B"),
        [
            {"A": 0.8, "B": 0.9},  # before stream
            {"A": 0.5, "B": 0.7},  # after first acquisition
            {"A": 0.6, "B": 0.4},  # after second acquisition
        ],
        evaluation_reference_id="same-old-task-bank-v1",
    )
    assert result.forgetting_by_task == {"A": pytest.approx(0.1), "B": pytest.approx(0.0)}
    assert result.mean_forgetting == pytest.approx(0.05)
    assert result.backward_transfer == pytest.approx(-0.35)
    assert result.acquisition_gain == pytest.approx(0.4)


def test_retention_rejects_missing_tasks_or_nonfinite_risks():
    with pytest.raises(ValueError, match="exactly"):
        summarize_retention(("A", "B"), [{"A": 1.0}, {"A": 0.5, "B": 0.6}],
                            evaluation_reference_id="bank")
    with pytest.raises(ValueError, match="finite"):
        summarize_retention(("A",), [{"A": 1.0}, {"A": float("nan")}],
                            evaluation_reference_id="bank")


# S3: exact FLIS decomposition and explicit shuffled-control provenance.
def test_flis_attribution_reconstructs_and_counts_orders():
    losses = {
        frozenset(): 10.0,
        frozenset({"A"}): 8.0,
        frozenset({"B"}): 8.0,
        frozenset({"A", "B"}): 5.0,
    }
    result = audit_relational_attribution(losses, ("A", "B"))
    assert result.exact_interactions[frozenset({"A", "B"})] == pytest.approx(1.0)
    assert result.reconstruction_error == pytest.approx(0.0)
    assert result.intervention_order_count == 2
    assert result.shuffled_interactions is None


# S4: instrumentation shape and validation; no hardware claims.
def test_efficiency_measurement_reports_wall_clock_and_traced_memory():
    result = measure_efficiency(lambda: sum(range(100)), warmups=1, repetitions=3)
    assert result.repetitions == 3
    assert result.mean_seconds >= 0.0
    assert result.median_seconds >= 0.0
    assert result.peak_traced_bytes >= 0
    assert "wall-clock" in result.measurement_scope


def test_efficiency_measurement_rejects_too_few_repetitions():
    with pytest.raises(ValueError, match="at least two"):
        measure_efficiency(lambda: None, repetitions=1)


# S5: all-abstain is visible, not misclassified as perfect reliability.
def test_reliability_metrics_expose_false_admission_coverage_and_abstention():
    result = summarize_reliability(
        [True, False, True, False],
        [True, True, False, None],
        [1.0, -1.0, 0.5, 0.0],
    )
    assert result.admissions == 2
    assert result.false_admissions == 1
    assert result.false_admission_rate == pytest.approx(0.5)
    assert result.coverage == pytest.approx(0.75)
    assert result.mean_net_utility == pytest.approx(0.125)
    assert not result.all_abstain


def test_reliability_metrics_flag_all_abstain_and_list_stress_cases():
    result = summarize_reliability([True, False], [None, None], [0.0, 0.0])
    assert result.false_admission_rate is None
    assert result.coverage == 0.0
    assert result.all_abstain
    assert "missing_not_at_random" in RELIABILITY_STRESS_SCENARIOS
    assert "corrupted_checkpoint" in RELIABILITY_STRESS_SCENARIOS


# S6: identical frozen core, disjoint partitions, explicit task families.
def test_cross_family_suite_requires_all_domains_and_one_frozen_core():
    families = ("molecular_graph", "non_molecular_graph", "tabular", "sequence")
    episodes = [
        FamilyEpisode(family, f"{family}-task", ("s1", "s2"), ("q1",),
                      frozen_core_id="core-sha-1", adapter_id=f"{family}-adapter")
        for family in families
    ]
    assert validate_cross_family_suite(episodes) == {family: 1 for family in sorted(families)}


def test_cross_family_suite_rejects_overlap_missing_family_and_core_drift():
    with pytest.raises(ValueError, match="disjoint"):
        FamilyEpisode("tabular", "t1", ("same",), ("same",), "core", "adapter")
    incomplete = [
        FamilyEpisode("tabular", "t", ("s",), ("q",), "core", "tabular-adapter")
    ]
    with pytest.raises(ValueError, match="missing required"):
        validate_cross_family_suite(incomplete)
    full = [
        FamilyEpisode(family, family, ("s",), ("q",),
                      "core-a" if index == 0 else "core-b", family)
        for index, family in enumerate(
            ("molecular_graph", "non_molecular_graph", "tabular", "sequence")
        )
    ]
    with pytest.raises(ValueError, match="frozen core"):
        validate_cross_family_suite(full)


def test_family_effects_are_reported_separately_not_pooled():
    result = paired_family_effects({
        "graph": [0.1, -0.1],
        "tabular": [0.3, 0.5],
    })
    assert result["graph"]["mean"] == pytest.approx(0.0)
    assert result["tabular"]["mean"] == pytest.approx(0.4)
    assert result["graph"]["n"] == 2


def test_task_stream_rejects_invalid_direct_construction():
    with pytest.raises(ValueError, match="non-empty strings"):
        TaskStream(("", "B"), 1, "bank")
    with pytest.raises(ValueError, match="non-negative"):
        TaskStream(("A",), -1, "bank")


def test_retention_risk_values_reject_booleans():
    with pytest.raises(ValueError, match="not booleans"):
        summarize_retention(("A",), [{"A": True}, {"A": 0.5}],
                            evaluation_reference_id="bank")


def test_family_episode_rejects_empty_partition_identifiers():
    with pytest.raises(ValueError, match="non-empty strings"):
        FamilyEpisode("tabular", "task", ("",), ("query",), "core", "adapter")


def test_retention_consecutive_changes_telescope_to_total_change():
    result = summarize_retention(
        ("A",),
        [{"A": 1.0}, {"A": 0.8}, {"A": 0.9}, {"A": 0.7}],
        evaluation_reference_id="fixed-bank",
    )
    increments = result.consecutive_risk_changes["A"]
    assert increments == pytest.approx((-0.2, 0.1, -0.2))
    assert sum(increments) == pytest.approx(
        result.final_risk["A"] - result.baseline_risk["A"]
    )
