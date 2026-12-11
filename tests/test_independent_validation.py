from rid import RIDFramework
from rid.core.evaluation import Candidate


def _good(_candidate):
    return {"future_gains": [0.8, 0.9, 0.85, 0.88],
            "old_task_damages": [0.0, 0.01, 0.0, 0.01]}


def _bad(_candidate):
    return {"future_gains": [-0.2, -0.1, -0.15, -0.12],
            "old_task_damages": [0.0, 0.01, 0.0, 0.01]}


def test_validated_api_commits_only_after_validation_passes():
    rid = RIDFramework({"version": "initial"}, retention_budget=0.1)
    candidate = Candidate("candidate-1", "test candidate")
    run = rid.evaluate_and_apply_validated([candidate], _good, _good)
    assert run.selected is not None
    assert run.committed_version == 1
    assert rid.knowledge.current.state["last_applied_candidate"] == "candidate-1"


def test_validated_api_abstains_when_validation_fails():
    rid = RIDFramework({"version": "initial"}, retention_budget=0.1)
    candidate = Candidate("candidate-1", "test candidate")
    run = rid.evaluate_and_apply_validated([candidate], _good, _bad)
    assert run.selected is None
    assert run.committed_version is None
    assert rid.knowledge.current.version == 0


def test_validation_is_not_run_when_discovery_rejects_all_candidates():
    rid = RIDFramework({"version": "initial"}, retention_budget=0.1)
    candidate = Candidate("candidate-1", "test candidate")
    called = []
    def validation(_candidate):
        called.append(True)
        return _good(_candidate)
    run = rid.evaluate_and_apply_validated([candidate], _bad, validation)
    assert run.selected is None
    assert called == []
    assert rid.knowledge.current.version == 0


def test_empty_candidate_set_does_not_call_evaluators():
    rid = RIDFramework({"version": "initial"})
    run = rid.evaluate_and_apply_validated([], _good, _good)
    assert run.evaluations == ()
    assert run.selected is None
    assert run.committed_version is None



def test_validation_uses_joint_critical_value_for_two_gate_bounds():
    rid = RIDFramework(
        {"version": "initial"},
        retention_budget=0.1,
        confidence_z=1.645,
        familywise_alpha=0.05,
    )
    candidate = Candidate("candidate-borderline", "borderline validation")
    borderline = {
        "future_gains": [0.2, 0.8],
        "old_task_damages": [0.0, 0.0],
    }
    run = rid.evaluate_and_apply_validated(
        [candidate], _good, lambda _candidate: borderline
    )
    # With z=1.645 the future-gain lower bound is just positive; with
    # the joint two-bound Bonferroni z=1.96 it is negative and must abstain.
    assert run.selected is None
    assert run.committed_version is None
    assert rid.knowledge.current.version == 0
    assert "future_gain_not_confidently_positive" in run.evaluations[-1].reasons


def test_validated_api_enforces_per_task_retention_on_fresh_validation():
    rid = RIDFramework(
        {"version": "initial"},
        retention_budget=0.15,
        per_task_retention_budgets={"task-a": 0.15, "task-b": 0.15},
    )
    candidate = Candidate("candidate-task-validation", "fresh task-wise validation")

    def discovery(_candidate):
        return {
            **_good(_candidate),
            "old_task_damage_by_task": {
                "task-a": [0.02] * 20,
                "task-b": [0.03] * 20,
            },
        }

    def fresh_validation(_candidate):
        return {
            "future_gains": [0.8, 0.9, 0.85, 0.88],
            "old_task_damages": [0.1] * 20,
            "old_task_damage_by_task": {
                "task-a": [0.30] * 20,
                "task-b": [-0.10] * 20,
            },
        }

    run = rid.evaluate_and_apply_validated(
        [candidate], discovery, fresh_validation
    )
    validation = run.evaluations[-1]
    assert validation.old_task_damage_ucb < 0.15
    assert not validation.accepted
    assert "per_task_retention_budget_exceeded:task-a" in validation.reasons
    assert run.selected is None
    assert run.committed_version is None
    assert rid.knowledge.current.version == 0


def test_validated_api_rejects_missing_fresh_per_task_evidence_without_commit():
    rid = RIDFramework(
        {"version": "initial"},
        retention_budget=0.15,
        per_task_retention_budgets={"task-a": 0.15},
    )
    candidate = Candidate("candidate-missing-task-validation", "missing fresh evidence")

    def discovery(_candidate):
        return {
            **_good(_candidate),
            "old_task_damage_by_task": {"task-a": [0.02] * 20},
        }

    run_before = rid.knowledge.current.version
    try:
        rid.evaluate_and_apply_validated([candidate], discovery, _good)
    except ValueError as exc:
        assert "per-task samples and budgets" in str(exc)
    else:
        raise AssertionError("missing task-wise validation evidence must be rejected")
    assert rid.knowledge.current.version == run_before
