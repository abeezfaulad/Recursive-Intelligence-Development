import pytest

from rid import (
    Candidate,
    RIDFramework,
    RetentionBudgetExceeded,
    append_retention_record,
    evaluate_candidate,
)
from rid.core.retention import LEDGER_KEY


def test_ledger_accumulates_upper_bounds_against_fixed_reference():
    state = {"knowledge": "v0"}
    first = append_retention_record(
        state, candidate_id="a", damage_upper_bound=0.02,
        reference_id="old-task-set-v1", budget=0.05, committed_version=1,
    )
    second = append_retention_record(
        first, candidate_id="b", damage_upper_bound=0.02,
        reference_id="old-task-set-v1", budget=0.05, committed_version=2,
    )
    ledger = second[LEDGER_KEY]
    assert ledger["cumulative_upper_bound"] == pytest.approx(0.04)
    assert ledger["remaining_budget"] == pytest.approx(0.01)
    assert len(ledger["entries"]) == 2
    assert LEDGER_KEY not in state


def test_ledger_rejects_cumulative_budget_overrun():
    first = append_retention_record(
        {}, candidate_id="a", damage_upper_bound=0.04,
        reference_id="fixed-reference", budget=0.05, committed_version=1,
    )
    with pytest.raises(RetentionBudgetExceeded):
        append_retention_record(
            first, candidate_id="b", damage_upper_bound=0.02,
            reference_id="fixed-reference", budget=0.05, committed_version=2,
        )


def test_ledger_rejects_reference_or_budget_changes():
    first = append_retention_record(
        {}, candidate_id="a", damage_upper_bound=0.01,
        reference_id="reference-a", budget=0.1, committed_version=1,
    )
    with pytest.raises(ValueError, match="reference_id"):
        append_retention_record(
            first, candidate_id="b", damage_upper_bound=0.01,
            reference_id="reference-b", budget=0.1, committed_version=2,
        )
    with pytest.raises(ValueError, match="budget cannot change"):
        append_retention_record(
            first, candidate_id="b", damage_upper_bound=0.01,
            reference_id="reference-a", budget=0.2, committed_version=2,
        )


def test_engine_enforces_cumulative_retention_on_validated_commits():
    rid = RIDFramework(
        {"knowledge": "initial"},
        retention_budget=0.2,
        cumulative_retention_budget=0.05,
        retention_reference_id="frozen-old-task-set-v1",
    )

    def evaluator(_candidate):
        return {
            "future_gains": [0.8, 0.8, 0.8],
            "old_task_damages": [0.04, 0.04, 0.04],
        }

    first = rid.evaluate_and_apply(
        [Candidate("first", "first structural update")], evaluator
    )
    assert first.committed_version == 1
    ledger = rid.knowledge.current.state[LEDGER_KEY]
    assert ledger["cumulative_upper_bound"] == pytest.approx(0.04)

    second = rid.evaluate_and_apply(
        [Candidate("second", "second structural update")], evaluator
    )
    assert second.selected is None
    assert second.committed_version is None
    assert "cumulative_retention_budget_exceeded" in second.evaluations[0].reasons
    assert rid.knowledge.current.version == 1
    assert rid.knowledge.current.state[LEDGER_KEY]["cumulative_upper_bound"] == pytest.approx(0.04)


def test_cumulative_budget_requires_fixed_reference_identifier():
    with pytest.raises(ValueError, match="retention_reference_id is required"):
        RIDFramework({}, cumulative_retention_budget=0.1)


def test_candidate_cost_and_upper_bound_can_be_audited():
    report = evaluate_candidate(
        Candidate("costed", "costed update", cost=0.02),
        [0.5, 0.5],
        [0.01, 0.01],
        retention_budget=0.1,
    )
    assert report.accepted



def test_cumulative_ledger_survives_postgres_reopen(tmp_path):
    from tests.pg_helpers import PostgresTestStore

    path = tmp_path / "rid-ledger.postgres"
    store = PostgresTestStore(path, {"knowledge": "initial"})
    rid = RIDFramework(
        {},
        knowledge_store=store,
        retention_budget=0.2,
        cumulative_retention_budget=0.08,
        retention_reference_id="old-tasks-v2",
    )
    evaluator = lambda _candidate: {
        "future_gains": [0.7, 0.7],
        "old_task_damages": [0.03, 0.03],
    }
    committed = rid.evaluate_and_apply(
        [Candidate("postgres-first", "first update")], evaluator
    )
    assert committed.committed_version == 1
    store.close()

    reopened = PostgresTestStore(path)
    state = reopened.current.state
    assert state[LEDGER_KEY]["cumulative_upper_bound"] == pytest.approx(0.03)
    assert state[LEDGER_KEY]["entries"][0]["candidate_id"] == "postgres-first"
    reopened.close()



def test_retention_ledger_restarts_from_rolled_back_version_without_reusing_ids():
    rid = RIDFramework(
        {"knowledge": "initial"},
        retention_budget=0.2,
        cumulative_retention_budget=0.1,
        retention_reference_id="fixed-reference",
    )
    evaluator = lambda _candidate: {
        "future_gains": [0.8, 0.8],
        "old_task_damages": [0.02, 0.02],
    }
    first = rid.evaluate_and_apply([Candidate("branch-a", "first")], evaluator)
    assert first.committed_version == 1
    second = rid.evaluate_and_apply([Candidate("branch-b", "second")], evaluator)
    assert second.committed_version == 2
    rid.knowledge.rollback(0)
    third = rid.evaluate_and_apply([Candidate("branch-c", "new branch")], evaluator)
    assert third.committed_version == 3
    ledger = rid.knowledge.current.state[LEDGER_KEY]
    assert ledger["cumulative_upper_bound"] == pytest.approx(0.02)
    assert [entry["committed_version"] for entry in ledger["entries"]] == [3]
