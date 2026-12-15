"""Shared conformance tests for RID's five-module integration boundary."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rid.asse import rank_candidates
from rid.ckee import ScenarioOutcome, compare_scenarios
from rid.core.evaluation import CandidateEvaluation
from rid.engine import RIDFramework
from rid.lkr import (
    KnowledgeStoreProtocol,
    VersionedKnowledgeStore,
)
from rid.pipeline import RIDPipeline
from tests.pg_helpers import PostgresTestStore
from rid import KnowledgeStoreProtocol as RootKnowledgeStoreProtocol
from rid.sdpe import Hypothesis, HypothesisRegistry
from rid.sfs import Candidate, evaluate_candidate


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "five_module_contract.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _evaluator(samples):
    return lambda _candidate: {
        "future_gains": samples["future_gains"],
        "old_task_damages": samples["old_task_damages"],
    }


@pytest.fixture(params=("memory", "postgres"))
def knowledge_store(request, tmp_path):
    initial = {"knowledge_revision": 0}
    if request.param == "memory":
        yield VersionedKnowledgeStore(initial)
    else:
        with PostgresTestStore(tmp_path / "five-module.postgres3", initial) as store:
            yield store


def test_sfs_and_asse_share_one_candidate_evaluation_contract():
    candidate_data = FIXTURE["candidate"]
    candidate = Candidate(**candidate_data)
    good = evaluate_candidate(
        candidate,
        future_gain_samples=FIXTURE["discovery"]["future_gains"],
        old_task_damage_samples=FIXTURE["discovery"]["old_task_damages"],
    )
    rejected = evaluate_candidate(
        Candidate("candidate-rejected", "known negative fixture"),
        FIXTURE["rejected"]["future_gains"],
        FIXTURE["rejected"]["old_task_damages"],
    )

    assert isinstance(good, CandidateEvaluation)
    assert good.accepted is True
    assert rejected.accepted is False
    assert rank_candidates([rejected, good]) == [good, rejected]


def test_sdpe_requires_reference_sequences_and_freezes_reviewed_evidence():
    registry = HypothesisRegistry()
    with pytest.raises(ValueError, match="sequence of reference strings"):
        registry.add(Hypothesis("bad-refs", "claim", evidence_refs="dataset:single"))

    registry.add(Hypothesis("reviewed-hypothesis", "the relation helps transfer"))
    for reference in FIXTURE["evidence_refs"]:
        registry.attach_evidence("reviewed-hypothesis", reference)
    reviewed = registry.review(
        "reviewed-hypothesis",
        accepted=True,
        note="Reviewed against the declared evidence references",
    )
    assert reviewed.status == "supported"
    assert tuple(reviewed.evidence_refs) == tuple(FIXTURE["evidence_refs"])

    with pytest.raises(ValueError, match="cannot be changed after hypothesis review"):
        registry.attach_evidence("reviewed-hypothesis", "dataset:post-review")


def test_lkr_backends_conform_and_return_defensive_snapshots(knowledge_store):
    assert RootKnowledgeStoreProtocol is KnowledgeStoreProtocol
    assert isinstance(knowledge_store, KnowledgeStoreProtocol)
    accepted = evaluate_candidate(
        Candidate("store-commit", "test guarded commit"),
        [0.8, 0.9],
        [0.0, 0.01],
    )

    committed = knowledge_store.apply(accepted, {"knowledge_revision": 1})
    assert committed.version == 1
    committed.state["knowledge_revision"] = 999
    assert knowledge_store.current.state["knowledge_revision"] == 1

    exposed_current = knowledge_store.current
    exposed_current.state["knowledge_revision"] = 500
    exposed_history = knowledge_store.history
    exposed_history[1].state["knowledge_revision"] = 600
    assert knowledge_store.current.state["knowledge_revision"] == 1
    assert knowledge_store.history[1].state["knowledge_revision"] == 1

    restored = knowledge_store.rollback(0)
    assert restored.version == 0
    assert knowledge_store.current.state["knowledge_revision"] == 0
    assert len(knowledge_store.history) == 2


def test_lkr_rejects_invalid_store_inputs_consistently(knowledge_store):
    with pytest.raises(TypeError, match="CandidateEvaluation"):
        knowledge_store.apply(object(), {})
    with pytest.raises(TypeError, match="patch must be a mapping"):
        knowledge_store.apply(
            evaluate_candidate(Candidate("valid", "valid"), [0.8, 0.9], [0.0, 0.0]),
            [("key", "value")],
        )
    with pytest.raises(ValueError, match="version must be a non-negative integer"):
        knowledge_store.rollback(True)


def test_five_module_pipeline_conforms_with_both_lkr_backends(knowledge_store):
    framework = RIDFramework({}, knowledge_store=knowledge_store, retention_budget=0.1)
    pipeline = RIDPipeline({}, framework=framework)
    candidate = Candidate(**FIXTURE["candidate"])
    hypothesis = Hypothesis("pipeline-hypothesis", "the candidate improves future tasks")

    pipeline.register_proposal(candidate, hypothesis, FIXTURE["evidence_refs"])
    pipeline.review_hypothesis(
        "pipeline-hypothesis",
        accepted=True,
        note="Reviewed before evaluation",
    )
    run = pipeline.run_validated(
        _evaluator(FIXTURE["discovery"]),
        _evaluator(FIXTURE["validation"]),
    )

    assert run.proposal_ids == (candidate.candidate_id,)
    assert run.engine_run.selected is not None
    assert run.engine_run.selected.candidate.candidate_id == candidate.candidate_id
    assert run.engine_run.committed_version == 1
    assert knowledge_store.current.state["last_applied_candidate"] == candidate.candidate_id


def test_ckee_preserves_provenance_and_never_claims_a_causal_effect():
    baseline = ScenarioOutcome(**FIXTURE["scenarios"]["baseline"])
    alternative = ScenarioOutcome(**FIXTURE["scenarios"]["alternative"])
    result = compare_scenarios(baseline, alternative)

    assert result.utility_difference == pytest.approx(0.06)
    assert result.baseline_is_observed is True
    assert result.alternative_is_observed is False
    assert "mixed observed/simulated" in result.interpretation
    assert "not a causal estimate" in result.interpretation


@pytest.mark.parametrize("value", (True, "0.4", float("nan"), float("inf")))
def test_ckee_rejects_non_real_or_non_finite_utility(value):
    with pytest.raises(ValueError, match="finite real number"):
        ScenarioOutcome("invalid", "invalid utility", value)


@pytest.mark.parametrize("backend", ("memory", "postgres"))
def test_engine_rejects_stale_evaluation_after_concurrent_commit(backend, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    path = tmp_path / "stale-engine.postgres"
    if backend == "memory":
        shared_store = VersionedKnowledgeStore({"count": 0})
    else:
        with PostgresTestStore(path, {"count": 0}):
            pass
        shared_store = None

    entered = Event()
    release = Event()

    def evaluator(_candidate):
        entered.set()
        assert release.wait(timeout=10)
        return {"future_gains": [0.8, 0.9], "old_task_damages": [0.0, 0.0]}

    candidate = Candidate("stale-engine-candidate", "stale update")

    def run_engine():
        engine_store = (
            shared_store
            if backend == "memory"
            else PostgresTestStore(path)
        )
        framework = RIDFramework({}, knowledge_store=engine_store, retention_budget=0.1)
        try:
            return framework.evaluate_and_apply([candidate], evaluator)
        finally:
            if backend == "postgres":
                engine_store.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_engine)
        assert entered.wait(timeout=10)
        concurrent_store = (
            shared_store
            if backend == "memory"
            else PostgresTestStore(path)
        )
        try:
            concurrent = evaluate_candidate(
                Candidate("concurrent-store-candidate", "concurrent update"),
                [0.8, 0.9],
                [0.0, 0.0],
            )
            concurrent_store.apply(concurrent, {"count": 1}, expected_version=0)
        finally:
            if backend == "postgres":
                concurrent_store.close()
        release.set()
        result = future.result(timeout=10)

    if backend == "memory":
        final_state = shared_store.current
        history = shared_store.history
    else:
        with PostgresTestStore(path) as final_store:
            final_state = final_store.current
            history = final_store.history

    assert result.committed_version is None
    assert result.selected is None
    stale_report = next(
        item for item in result.evaluations
        if item.candidate.candidate_id == "stale-engine-candidate"
    )
    assert stale_report.accepted is False
    assert "concurrent_knowledge_update" in stale_report.reasons
    assert final_state.version == 1
    assert final_state.state["count"] == 1
    assert len(history) == 2
