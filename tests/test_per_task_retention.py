"""Regression tests for task-wise retention gates."""
import math

import pytest

from rid.core.evaluation import (
    Candidate,
    evaluate_candidate,
    validate_candidate_evaluation_decision,
)


def _candidate():
    return Candidate("candidate-task-retention", "task-wise retention test")


def test_task_wise_gate_rejects_damage_hidden_by_aggregate_mean():
    result = evaluate_candidate(
        _candidate(),
        [1.0] * 20,
        [0.1] * 20,
        retention_budget=0.15,
        per_task_old_task_damage_samples={
            "task-a": [0.30] * 20,
            "task-b": [-0.10] * 20,
        },
        per_task_retention_budgets={"task-a": 0.15, "task-b": 0.15},
    )

    assert result.mean_old_task_damage == pytest.approx(0.1)
    assert result.old_task_damage_ucb < 0.15
    assert not result.accepted
    assert "per_task_retention_budget_exceeded:task-a" in result.reasons
    assert {row[0] for row in result.per_task_retention} == {"task-a", "task-b"}


def test_task_wise_gate_accepts_when_every_task_is_within_budget():
    result = evaluate_candidate(
        _candidate(),
        [1.0] * 20,
        [0.0] * 20,
        retention_budget=0.15,
        per_task_old_task_damage_samples={
            "task-a": [0.02] * 20,
            "task-b": [0.03] * 20,
        },
        per_task_retention_budgets={"task-a": 0.15, "task-b": 0.15},
    )

    assert result.accepted
    validate_candidate_evaluation_decision(
        result, retention_weight=1.0, retention_budget=0.15
    )


def test_task_wise_hoeffding_bounds_use_declared_ranges():
    result = evaluate_candidate(
        _candidate(),
        [1.0] * 40,
        [0.0] * 40,
        retention_budget=0.5,
        confidence_method="hoeffding",
        confidence_alpha=0.02,
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(-1.0, 1.0),
        per_task_old_task_damage_samples={"task-a": [0.0] * 40},
        per_task_retention_budgets={"task-a": 0.5},
        per_task_old_task_damage_bounds={"task-a": (-1.0, 1.0)},
    )

    assert result.per_task_retention[0][3] > 0.0
    assert result.per_task_retention[0][4] == 40


def test_task_samples_and_budgets_must_have_identical_task_ids():
    with pytest.raises(ValueError, match="identical"):
        evaluate_candidate(
            _candidate(),
            [1.0, 1.0],
            [0.0, 0.0],
            per_task_old_task_damage_samples={"task-a": [0.0, 0.0]},
            per_task_retention_budgets={"task-b": 0.1},
        )


def test_task_ids_must_be_canonical_and_unique():
    with pytest.raises(ValueError, match="trimmed"):
        evaluate_candidate(
            _candidate(),
            [1.0, 1.0],
            [0.0, 0.0],
            per_task_old_task_damage_samples={" task-a": [0.0, 0.0]},
            per_task_retention_budgets={" task-a": 0.1},
        )


def test_task_wise_evidence_is_revalidated_at_store_gate():
    result = evaluate_candidate(
        _candidate(),
        [1.0] * 20,
        [0.0] * 20,
        retention_budget=0.5,
        per_task_old_task_damage_samples={"task-a": [0.4] * 20},
        per_task_retention_budgets={"task-a": 0.2},
    )
    assert not result.accepted
    validate_candidate_evaluation_decision(
        result, retention_weight=1.0, retention_budget=0.5
    )
    assert "per_task_retention_budget_exceeded:task-a" in result.reasons


def test_engine_wires_task_identified_samples_into_candidate_gate():
    from rid.engine import RIDFramework

    engine = RIDFramework(
        {},
        retention_budget=0.15,
        per_task_retention_budgets={"task-a": 0.15, "task-b": 0.15},
    )
    result = engine._evaluate(
        [_candidate()],
        lambda _candidate: {
            "future_gains": [1.0] * 20,
            "old_task_damages": [0.1] * 20,
            "old_task_damage_by_task": {
                "task-a": [0.30] * 20,
                "task-b": [-0.10] * 20,
            },
        },
    )[0]
    assert not result.accepted
    assert "per_task_retention_budget_exceeded:task-a" in result.reasons


def test_store_refuses_commit_when_any_protected_task_exceeds_its_budget():
    from rid.lkr.store import VersionedKnowledgeStore

    store = VersionedKnowledgeStore({"stable": True})
    result = evaluate_candidate(
        _candidate(),
        [1.0] * 20,
        [0.0] * 20,
        retention_budget=0.5,
        per_task_old_task_damage_samples={"task-a": [0.4] * 20},
        per_task_retention_budgets={"task-a": 0.2},
    )
    with pytest.raises(ValueError, match="failed evaluation gates"):
        store.apply(result, {"changed": True})
    assert store.current.version == 0


def test_store_commits_when_all_protected_tasks_pass():
    from rid.lkr.store import VersionedKnowledgeStore

    store = VersionedKnowledgeStore({"stable": True})
    result = evaluate_candidate(
        _candidate(),
        [1.0] * 20,
        [0.0] * 20,
        retention_budget=0.5,
        per_task_old_task_damage_samples={"task-a": [0.02] * 20},
        per_task_retention_budgets={"task-a": 0.2},
    )
    committed = store.apply(result, {"changed": True})
    assert committed.version == 1


def test_commit_gate_preserves_reason_order_when_multiple_task_and_net_gates_fail():
    result = evaluate_candidate(
        _candidate(),
        [0.0] * 20,
        [0.0] * 20,
        retention_budget=0.5,
        per_task_old_task_damage_samples={"task-a": [0.4] * 20},
        per_task_retention_budgets={"task-a": 0.2},
    )
    assert not result.accepted
    assert "future_gain_not_confidently_positive" in result.reasons
    assert "per_task_retention_budget_exceeded:task-a" in result.reasons
    assert "conservative_net_gain_not_positive" in result.reasons
    validate_candidate_evaluation_decision(
        result, retention_weight=1.0, retention_budget=0.5
    )


def test_per_task_hoeffding_supports_subnormal_confidence_alpha():
    result = evaluate_candidate(
        _candidate(),
        [0.8] * 8,
        [0.0] * 8,
        retention_budget=1.0,
        confidence_method="hoeffding",
        confidence_alpha=1e-309,
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(-1.0, 1.0),
        per_task_old_task_damage_samples={"task-a": [0.1] * 8},
        per_task_retention_budgets={"task-a": 1.0},
        per_task_old_task_damage_bounds={"task-a": (-1.0, 1.0)},
    )
    assert math.isfinite(result.per_task_retention[0][3])
