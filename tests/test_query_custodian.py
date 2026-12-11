import json

import pytest

from rid.benchmarks.resource_accounting import ExecutionBudget, ResourceBudgetExceeded
from rid.benchmarks.query_custodian import (
    QueryCustodianReceipt,
    QueryCustodyReference,
    run_custodied_confirmatory_structural_episode,
)
from rid.benchmarks.structural_episode import StructuralEpisode
from rid.benchmarks.structural_intervention import Relationship, StructuralGraph
from rid.benchmarks.structural_ridge_adapter import RegressionBatch, StructuralRidgeAdapter
from rid.core.evaluation import Candidate


def _budget(**overrides):
    values = {
        "max_wall_seconds": 60.0,
        "max_cpu_seconds": 60.0,
        "max_candidate_count": 4,
        "max_measure_calls": 20,
        "max_query_calls": 4,
    }
    values.update(overrides)
    return ExecutionBudget(**values)


def _fixture():
    graph = StructuralGraph(
        ("a", "b", "c"),
        (Relationship("a", "b", "related", 1.0),),
    )
    adapter = StructuralRidgeAdapter(
        graph, relation_vocabulary=("related", "supports"), alpha=0.5
    )
    support = RegressionBatch(
        ("s1", "s2", "s3", "s4"),
        ((0.0,), (1.0,), (2.0,), (3.0,)),
        (0.5, 1.4, 1.7, 3.2),
    )
    future = (
        RegressionBatch(("f1", "f2"), ((0.5,), (2.5,)), (0.9, 2.6)),
        RegressionBatch(("f3", "f4"), ((0.25,), (2.25,)), (0.7, 2.2)),
    )
    validation = (
        RegressionBatch(("v1", "v2"), ((0.6,), (2.6,)), (1.0, 2.7)),
        RegressionBatch(("v3", "v4"), ((0.3,), (2.3,)), (0.8, 2.3)),
    )
    retention = (
        RegressionBatch(("r1", "r2"), ((0.75,), (1.75,)), (1.0, 1.8)),
        RegressionBatch(("r3", "r4"), ((1.25,), (2.75,)), (1.2, 2.8)),
    )
    payload = json.dumps({
        "operations": [{
            "operation_id": "add-c",
            "action": "add",
            "source": "b",
            "target": "c",
            "relation": "supports",
            "weight": 1.5,
        }]
    })
    candidates = (
        Candidate("no-change", "fixed graph", payload=""),
        Candidate("add-support", "add a support relationship", cost=0.0, payload=payload),
    )
    reference = QueryCustodyReference(
        "opaque-query-episode-1",
        "independent-lab-custodian",
        "a" * 64,
    )
    identity = {
        "support": {"graph_ids": ["g-s"], "cluster_ids": ["c-s"]},
        "discovery": {"graph_ids": ["g-d1", "g-d2"], "cluster_ids": ["c-d1", "c-d2"]},
        "validation": {"graph_ids": ["g-v1", "g-v2"], "cluster_ids": ["c-v1", "c-v2"]},
        "query": {"graph_ids": ["g-q"], "cluster_ids": ["c-q"]},
        "retention": {"graph_ids": ["g-r1", "g-r2"], "cluster_ids": ["c-r1", "c-r2"]},
    }
    episode = StructuralEpisode(
        "custodied-episode-1",
        support=support,
        discovery=future,
        validation=validation,
        query=reference,
        retention=retention,
        partition_identity=identity,
    )
    return adapter, support, future, retention, candidates, reference, episode


class _SyntheticCustodian:
    custodian_id = "independent-lab-custodian"

    def __init__(self, losses, events):
        self._private_query_labels = {"held-out-targets": "never-returned"}
        self.losses = losses
        self.events = events
        self.receipts = []
        self.selections = []

    def evaluate(self, reference, selection):
        self.events.append(("custodian", selection.candidate_id))
        self.selections.append(selection)
        receipt = QueryCustodianReceipt(
            receipt_id="receipt-" + selection.candidate_id,
            reference_id=reference.reference_id,
            candidate_id=selection.candidate_id,
            selection_manifest_sha256=selection.selection_manifest_sha256,
            query_loss=self.losses[selection.candidate_id],
            signature="synthetic-test-signature",
        )
        self.receipts.append(receipt)
        return receipt


class _SyntheticVerifier:
    custodian_id = "independent-lab-custodian"

    def verify(self, reference, selection, receipt):
        return (
            receipt.signature == "synthetic-test-signature"
            and receipt.reference_id == reference.reference_id
            and receipt.candidate_id == selection.candidate_id
            and receipt.selection_manifest_sha256 == selection.selection_manifest_sha256
        )


def test_custodied_runner_freezes_all_choices_before_query_release():
    adapter, support, future, retention, candidates, reference, episode = _fixture()
    events = []
    custodian = _SyntheticCustodian(
        {"no-change": 0.4, "add-support": 0.3}, events
    )
    budget = _budget()

    def measure(candidate, support_set, future_set, retention_set):
        events.append(("measure", candidate.candidate_id))
        assert support_set is support
        assert future_set in (future, episode.validation)
        assert retention_set is retention
        return adapter.measure_candidate(
            candidate, support_set, future_set, retention_set
        )

    result = run_custodied_confirmatory_structural_episode(
        episode,
        candidates,
        no_change_candidate_id="no-change",
        measure_candidate=measure,
        query_custodian=custodian,
        receipt_verifier=_SyntheticVerifier(),
        protocol_sha256="b" * 64,
        execution_budget=budget,
        random_seed=17,
    )

    first_custodian = next(i for i, item in enumerate(events) if item[0] == "custodian")
    assert all(item[0] == "measure" for item in events[:first_custodian])
    assert len(custodian.receipts) >= 1
    assert len({r.selection_manifest_sha256 for r in custodian.receipts}) == 1
    assert all(len(r.selection_manifest_sha256) == 64 for r in custodian.receipts)
    assert result.partition_audit == episode.partition_audit
    assert result.resource_usage is not None
    assert result.resource_usage.budget_enforced
    assert result.resource_usage.budget_sha256 == budget.sha256
    assert all(item.compute_budget_sha256 == budget.sha256 for item in custodian.selections)
    assert all(item.compute_budget == budget for item in custodian.selections)
    assert result.resource_usage.candidate_count == len(candidates)
    assert result.resource_usage.query_calls == len(custodian.receipts)
    assert result.resource_usage.measure_calls >= 2
    assert result.outcome("no_change").query_loss == pytest.approx(0.4)
    assert result.outcome("random").query_loss in (0.3, 0.4)
    assert all(not hasattr(receipt, "query_labels") for receipt in custodian.receipts)
    assert not hasattr(reference, "query_labels")
    assert not hasattr(reference, "path")


def test_custodied_runner_rejects_labelled_query_batch():
    adapter, support, future, retention, candidates, _reference, episode = _fixture()
    labelled_query = RegressionBatch(("q1", "q2"), ((0.4,), (2.4,)), (0.8, 2.4))
    episode_with_labels = StructuralEpisode(
        episode.episode_id,
        support=support,
        discovery=future,
        validation=episode.validation,
        query=labelled_query,
        retention=retention,
        partition_identity={
            "support": {"graph_ids": ["g-s"], "cluster_ids": ["c-s"]},
            "discovery": {"graph_ids": ["g-d1", "g-d2"], "cluster_ids": ["c-d1", "c-d2"]},
            "validation": {"graph_ids": ["g-v1", "g-v2"], "cluster_ids": ["c-v1", "c-v2"]},
            "query": {"graph_ids": ["g-q"], "cluster_ids": ["c-q"]},
            "retention": {"graph_ids": ["g-r1", "g-r2"], "cluster_ids": ["c-r1", "c-r2"]},
        },
    )
    custodian = _SyntheticCustodian({"no-change": 0.4, "add-support": 0.3}, [])
    with pytest.raises(TypeError, match="opaque QueryCustodyReference"):
        run_custodied_confirmatory_structural_episode(
            episode_with_labels,
            candidates,
            no_change_candidate_id="no-change",
            measure_candidate=adapter.measure_candidate,
            query_custodian=custodian,
            receipt_verifier=_SyntheticVerifier(),
            protocol_sha256="b" * 64,
            execution_budget=_budget(),
            random_seed=1,
        )


def test_custodied_runner_rejects_unverified_receipt():
    adapter, _support, _future, _retention, candidates, _reference, episode = _fixture()
    class BadVerifier:
        custodian_id = "independent-lab-custodian"

        def verify(self, reference, selection, receipt):
            return False

    custodian = _SyntheticCustodian({"no-change": 0.4, "add-support": 0.3}, [])
    with pytest.raises(ValueError, match="signature verification failed"):
        run_custodied_confirmatory_structural_episode(
            episode,
            candidates,
            no_change_candidate_id="no-change",
            measure_candidate=adapter.measure_candidate,
            query_custodian=custodian,
            receipt_verifier=BadVerifier(),
            protocol_sha256="b" * 64,
            execution_budget=_budget(),
            random_seed=1,
        )


def test_custody_reference_requires_a_valid_manifest_digest():
    with pytest.raises(ValueError, match="SHA-256"):
        QueryCustodyReference("ref", "custodian", "not-a-digest")


def test_custodied_runner_rejects_mismatched_custodian_identity():
    adapter, _support, _future, _retention, candidates, _reference, episode = _fixture()

    class WrongCustodian(_SyntheticCustodian):
        custodian_id = "different-custodian"

    custodian = WrongCustodian({"no-change": 0.4, "add-support": 0.3}, [])
    with pytest.raises(ValueError, match="identity does not match"):
        run_custodied_confirmatory_structural_episode(
            episode,
            candidates,
            no_change_candidate_id="no-change",
            measure_candidate=adapter.measure_candidate,
            query_custodian=custodian,
            receipt_verifier=_SyntheticVerifier(),
            protocol_sha256="b" * 64,
            execution_budget=_budget(),
            random_seed=1,
        )


def test_custodian_protocols_are_exported_from_benchmarks_package():
    from rid.benchmarks import QueryCustodian, QueryReceiptVerifier

    assert QueryCustodian.__name__ == "QueryCustodian"
    assert QueryReceiptVerifier.__name__ == "QueryReceiptVerifier"


def test_compute_budget_rejects_candidate_overflow_before_callbacks():
    adapter, _support, _future, _retention, candidates, _reference, episode = _fixture()
    events = []
    custodian = _SyntheticCustodian({"no-change": 0.4, "add-support": 0.3}, events)

    def measure(*args):
        events.append(("measure", args[0].candidate_id))
        return adapter.measure_candidate(*args)

    with pytest.raises(ResourceBudgetExceeded, match="candidate count") as exc:
        run_custodied_confirmatory_structural_episode(
            episode,
            candidates,
            no_change_candidate_id="no-change",
            measure_candidate=measure,
            query_custodian=custodian,
            receipt_verifier=_SyntheticVerifier(),
            protocol_sha256="b" * 64,
            execution_budget=_budget(max_candidate_count=1),
            random_seed=1,
        )
    assert events == []
    assert custodian.receipts == []
    assert exc.value.usage is not None
    assert exc.value.usage.candidate_count == len(candidates)


def test_compute_budget_preflights_all_query_calls_before_release():
    adapter, _support, _future, _retention, candidates, _reference, episode = _fixture()
    custodian = _SyntheticCustodian({"no-change": 0.4, "add-support": 0.3}, [])

    with pytest.raises(ResourceBudgetExceeded, match="frozen selection requires") as exc:
        run_custodied_confirmatory_structural_episode(
            episode,
            candidates,
            no_change_candidate_id="no-change",
            measure_candidate=adapter.measure_candidate,
            query_custodian=custodian,
            receipt_verifier=_SyntheticVerifier(),
            protocol_sha256="b" * 64,
            execution_budget=_budget(max_query_calls=1),
            random_seed=1,
        )
    assert custodian.receipts == []
    assert exc.value.usage is not None
    assert exc.value.usage.query_calls == 0


def test_measure_call_budget_aborts_before_query_release():
    adapter, _support, _future, _retention, candidates, _reference, episode = _fixture()
    custodian = _SyntheticCustodian({"no-change": 0.4, "add-support": 0.3}, [])

    with pytest.raises(ResourceBudgetExceeded, match="measurement callback count") as exc:
        run_custodied_confirmatory_structural_episode(
            episode,
            candidates,
            no_change_candidate_id="no-change",
            measure_candidate=adapter.measure_candidate,
            query_custodian=custodian,
            receipt_verifier=_SyntheticVerifier(),
            protocol_sha256="b" * 64,
            execution_budget=_budget(max_measure_calls=1),
            random_seed=1,
        )
    assert custodian.receipts == []
    assert exc.value.usage is not None
    assert exc.value.usage.measure_calls > 1
    assert exc.value.usage.query_calls == 0


def test_execution_budget_rejects_nonpositive_or_nonfinite_limits():
    with pytest.raises(ValueError, match="max_wall_seconds"):
        ExecutionBudget(0.0, 1.0, 1, 1, 1)
    with pytest.raises(ValueError, match="max_cpu_seconds"):
        ExecutionBudget(1.0, float("inf"), 1, 1, 1)
