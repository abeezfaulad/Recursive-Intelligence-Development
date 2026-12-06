import math

import pytest

from rid import Candidate, RIDFramework
from rid.core.evaluation import evaluate_candidate


def test_hoeffding_candidate_bounds_match_closed_form():
    candidate = Candidate("bounded", "bounded outcome test")
    gains = [0.7, 0.8, 0.9, 0.8]
    damages = [0.01, 0.02, 0.01, 0.02]
    alpha = 0.025
    result = evaluate_candidate(
        candidate,
        gains,
        damages,
        retention_budget=0.2,
        confidence_method="hoeffding",
        confidence_alpha=alpha,
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(0.0, 0.2),
    )
    gain_radius = math.sqrt(math.log(1 / alpha) / (2 * len(gains)))
    damage_radius = 0.2 * gain_radius
    assert result.future_gain_lcb == pytest.approx(sum(gains) / 4 - gain_radius)
    assert result.old_task_damage_ucb == pytest.approx(sum(damages) / 4 + damage_radius)
    assert result.confidence_method == "hoeffding"
    assert result.confidence_alpha == alpha


def test_hoeffding_rejects_missing_or_invalid_ranges():
    candidate = Candidate("bounded-invalid", "invalid bounds")
    args = dict(
        candidate=candidate,
        future_gain_samples=[0.5, 0.6],
        old_task_damage_samples=[0.01, 0.02],
        confidence_method="hoeffding",
    )
    with pytest.raises(ValueError, match="future_gain_bounds is required"):
        evaluate_candidate(**args)
    with pytest.raises(ValueError, match="ordered bounds"):
        evaluate_candidate(
            **args,
            future_gain_bounds=(1.0, 0.0),
            old_task_damage_bounds=(0.0, 0.1),
        )
    with pytest.raises(ValueError, match="outside declared"):
        evaluate_candidate(
            **args,
            future_gain_bounds=(0.0, 0.55),
            old_task_damage_bounds=(0.0, 0.1),
        )


def test_hoeffding_requires_iid_range_assumptions_at_framework_setup():
    with pytest.raises(ValueError, match="requires future_gain_bounds"):
        RIDFramework({}, confidence_method="hoeffding")


def test_framework_uses_bonferroni_per_bound_alpha_for_candidates():
    rid = RIDFramework(
        {},
        confidence_method="hoeffding",
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(0.0, 0.01),
        familywise_alpha=0.05,
        retention_budget=0.1,
    )
    candidates = [
        Candidate("a", "candidate a"),
        Candidate("b", "candidate b"),
    ]
    def evaluator(_candidate):
        return {
            "future_gains": [0.9] * 10,
            "old_task_damages": [0.001] * 10,
        }

    run = rid.evaluate_and_apply(candidates, evaluator)
    assert run.selected is not None
    assert run.committed_version == 1
    assert all(item.confidence_alpha == pytest.approx(0.05 / 4) for item in run.evaluations)
    assert all(item.confidence_method == "hoeffding" for item in run.evaluations)


def test_validated_framework_uses_two_claim_hoeffding_allocation():
    rid = RIDFramework(
        {},
        confidence_method="hoeffding",
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(0.0, 0.2),
        familywise_alpha=0.05,
        retention_budget=0.2,
    )
    candidate = Candidate("validated-bounded", "validated bounded candidate")
    def evaluator(_candidate):
        return {
            "future_gains": [0.8, 0.9, 0.85, 0.88],
            "old_task_damages": [0.01, 0.01, 0.02, 0.01],
        }

    run = rid.evaluate_and_apply_validated([candidate], evaluator, evaluator)
    assert run.selected is not None
    assert run.committed_version == 1
    validation = run.evaluations[-1]
    assert validation.confidence_method == "hoeffding"
    assert validation.confidence_alpha == pytest.approx(0.025)


def test_candidate_evaluation_accepts_distinct_future_and_retention_sample_sizes():
    candidate = Candidate("unequal", "distinct populations")
    result = evaluate_candidate(
        candidate,
        future_gain_samples=[0.4, 0.5, 0.6, 0.7],
        old_task_damage_samples=[0.01, 0.02],
        retention_budget=0.2,
    )
    assert result.observations == 4
    assert result.future_observations == 4
    assert result.retention_observations == 2
    assert result.mean_future_gain == pytest.approx(0.55)
    assert result.mean_old_task_damage == pytest.approx(0.015)
