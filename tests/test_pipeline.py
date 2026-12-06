import pytest

from rid import Candidate, Hypothesis, RIDPipeline, ScenarioOutcome


def _positive(_candidate):
    return {"future_gains": [0.8, 0.9, 0.85, 0.88],
            "old_task_damages": [0.0, 0.01, 0.0, 0.01]}


def _negative(_candidate):
    return {"future_gains": [-0.2, -0.1, -0.15, -0.12],
            "old_task_damages": [0.0, 0.01, 0.0, 0.01]}


def _registered_pipeline():
    pipeline = RIDPipeline({"knowledge": "initial"})
    proposal = pipeline.register_proposal(
        Candidate("candidate-a", "add a tested relation"),
        Hypothesis("hypothesis-a", "relation improves transfer"),
        ["experiment:run-01", "dataset:version-2"],
    )
    return pipeline, proposal


def test_pipeline_links_evidence_runs_validated_and_commits():
    pipeline, proposal = _registered_pipeline()
    assert proposal.evidence_refs == ("experiment:run-01", "dataset:version-2")
    assert pipeline.hypotheses.list()[0].status == "proposed"
    pipeline.review_hypothesis(
        "hypothesis-a", accepted=True, note="Evidence reviewed by researcher"
    )

    result = pipeline.run_validated(_positive, _positive)
    assert result.proposal_ids == ("candidate-a",)
    assert result.engine_run.selected.candidate.candidate_id == "candidate-a"
    assert result.engine_run.committed_version == 1


def test_pipeline_rejects_proposal_without_evidence():
    pipeline = RIDPipeline({})
    with pytest.raises(ValueError, match="evidence reference"):
        pipeline.register_proposal(
            Candidate("candidate-a", "candidate"),
            Hypothesis("hypothesis-a", "claim"),
            [],
        )


def test_pipeline_requires_explicit_researcher_review():
    pipeline, _ = _registered_pipeline()
    called = []
    def evaluator(candidate):
        called.append(candidate)
        return _positive(candidate)
    with pytest.raises(ValueError, match="researcher-supported review"):
        pipeline.run_validated(evaluator, evaluator)
    assert called == []
    assert pipeline.framework.knowledge.current.version == 0


def test_pipeline_does_not_commit_if_validation_fails():
    pipeline, _ = _registered_pipeline()
    pipeline.review_hypothesis(
        "hypothesis-a", accepted=True, note="Reviewed by researcher"
    )
    result = pipeline.run_validated(_positive, _negative)
    assert result.engine_run.selected is None
    assert result.engine_run.committed_version is None
    assert pipeline.framework.knowledge.current.version == 0


def test_pipeline_requires_unique_candidate_and_hypothesis_ids():
    pipeline, _ = _registered_pipeline()
    with pytest.raises(ValueError, match="candidate_id"):
        pipeline.register_proposal(
            Candidate("candidate-a", "another candidate"),
            Hypothesis("hypothesis-b", "another claim"),
            ["evidence:2"],
        )
    with pytest.raises(ValueError, match="hypothesis_id"):
        pipeline.register_proposal(
            Candidate("candidate-b", "another candidate"),
            Hypothesis("hypothesis-a", "duplicate claim"),
            ["evidence:2"],
        )


def test_pipeline_scenario_comparison_is_explicitly_descriptive():
    result = RIDPipeline.compare_scenarios(
        ScenarioOutcome("base", "baseline", 0.2),
        ScenarioOutcome("alt", "alternative", 0.5),
    )
    assert result.utility_difference == pytest.approx(0.3)
    assert "not a causal estimate" in result.interpretation
