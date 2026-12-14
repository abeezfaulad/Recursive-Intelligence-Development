import inspect
import json
from decimal import Decimal
from math import sqrt

import pytest

from rid.benchmarks.structural_episode import (
    StructuralEpisode,
    run_matched_structural_episode,
)
from rid.benchmarks.structural_intervention import Relationship, StructuralGraph
from rid.benchmarks.structural_ridge_adapter import (
    RegressionBatch,
    StructuralRidgeAdapter,
)
from rid.core.evaluation import Candidate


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
    future_a = RegressionBatch(("fa1", "fa2"), ((0.5,), (2.5,)), (0.9, 2.6))
    future_b = RegressionBatch(("fb1", "fb2"), ((0.25,), (2.25,)), (0.7, 2.2))
    retention_a = RegressionBatch(("ra1", "ra2"), ((0.75,), (1.75,)), (1.0, 1.8))
    retention_b = RegressionBatch(("rb1", "rb2"), ((1.25,), (2.75,)), (1.2, 2.8))
    query = RegressionBatch(("q1", "q2"), ((0.4,), (2.4,)), (0.8, 2.4))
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
    no_change = Candidate("no-change", "fixed graph", payload="")
    edited = Candidate("add-support", "add a support relationship", cost=0.0, payload=payload)
    return graph, adapter, support, (future_a, future_b), (retention_a, retention_b), query, no_change, edited


def test_candidate_edit_changes_graph_conditioned_inputs_and_adaptation_state():
    graph, adapter, support, _, _, query, no_change, edited = _fixture()
    base_hash = graph.canonical_hash()

    baseline = adapter.adapt_and_score(no_change, support, query)
    changed = adapter.adapt_and_score(edited, support, query)

    assert changed.before_graph_hash == baseline.before_graph_hash == base_hash
    assert changed.adapted_graph_hash != baseline.adapted_graph_hash
    assert changed.adapted_input_hash != baseline.adapted_input_hash
    assert changed.support_input_hash != baseline.support_input_hash
    assert changed.initial_model_hash == baseline.initial_model_hash
    assert changed.adapted_model_hash != baseline.adapted_model_hash
    assert changed.support_example_ids == support.example_ids
    assert changed.fit_calls == baseline.fit_calls == 1
    assert graph.canonical_hash() == base_hash  # candidate evaluation never mutates the base


def test_measurement_uses_paired_support_and_never_receives_query():
    graph, adapter, support, future, retention, _, no_change, edited = _fixture()
    signature = inspect.signature(adapter.measure_candidate)
    assert "query" not in signature.parameters

    baseline = adapter.measure_candidate(no_change, support, future, retention)
    changed = adapter.measure_candidate(edited, support, future, retention)
    assert len(baseline["future_gains"]) == len(changed["future_gains"]) == 2
    assert len(baseline["old_task_damages"]) == len(changed["old_task_damages"]) == 2
    assert baseline["future_gains"] == (0.0, 0.0)
    assert baseline["old_task_damages"] == (0.0, 0.0)
    assert graph.canonical_hash() == adapter.base_graph.canonical_hash()


def test_unknown_relation_and_overlapping_support_evaluation_fail_closed():
    _, adapter, support, _, _, query, _, edited = _fixture()
    with pytest.raises(ValueError, match="outside the frozen vocabulary"):
        graph = StructuralGraph(
            ("a", "b"), (Relationship("a", "b", "unseen", 1.0),)
        )
        adapter.graph_features(graph)
    overlapping = RegressionBatch(("s1",), ((1.0,),), (1.0,))
    with pytest.raises(ValueError, match="disjoint"):
        adapter.adapt_and_score(edited, support, overlapping)


def test_malformed_or_mismatched_candidate_payload_is_rejected():
    _, adapter, support, _, _, query, _, _ = _fixture()
    malformed = Candidate("bad", "bad payload", payload='{"operations": [], "extra": true}')
    with pytest.raises(ValueError):
        adapter.adapt_and_score(malformed, support, query)


def test_episode_runner_executes_real_adapter_before_query_evaluation():
    _, adapter, support, future, retention, query, no_change, edited = _fixture()
    # Validation is a separate task partition from discovery. Reusing the
    # discovery tasks here would turn the selection check into resubstitution.
    validation = (
        RegressionBatch(("va1", "va2"), ((0.6,), (2.6,)), (1.0, 2.7)),
        RegressionBatch(("vb1", "vb2"), ((0.3,), (2.3,)), (0.8, 2.3)),
    )
    calls = []

    def measure(candidate, support_set, future_set, retention_set):
        calls.append((
            "measure",
            candidate.candidate_id,
            tuple(example_id for batch in future_set for example_id in batch.example_ids),
            tuple(example_id for batch in retention_set for example_id in batch.example_ids),
        ))
        return adapter.measure_candidate(candidate, support_set, future_set, retention_set)

    def evaluate_query(candidate, support_set, query_set):
        calls.append(("query", candidate.candidate_id))
        return adapter.query_evaluator(candidate, support_set, query_set)

    episode = StructuralEpisode(
        "adapter-integration-episode",
        support=support,
        discovery=future,
        validation=validation,
        query=query,
        retention=retention,
    )
    result = run_matched_structural_episode(
        episode,
        (no_change, edited),
        no_change_candidate_id="no-change",
        measure_candidate=measure,
        query_evaluator=evaluate_query,
        random_seed=7,
    )

    first_query = next(i for i, item in enumerate(calls) if item[0] == "query")
    assert all(item[0] == "measure" for item in calls[:first_query])

    discovery_ids = {example_id for batch in future for example_id in batch.example_ids}
    validation_ids = {example_id for batch in validation for example_id in batch.example_ids}
    assert discovery_ids.isdisjoint(validation_ids)
    measured_partitions = [item[2] for item in calls if item[0] == "measure"]
    assert measured_partitions
    assert all(set(ids) == discovery_ids for ids in measured_partitions[:len((no_change, edited)) - 1])
    assert all(set(ids) == validation_ids for ids in measured_partitions[len((no_change, edited)) - 1:])
    assert {item.method for item in result.outcomes} == {"no_change", "random", "greedy", "rid"}
    assert all(result.outcome(method).query_loss is not None for method in ("no_change", "random", "greedy"))
    rid_outcome = result.outcome("rid")
    assert (rid_outcome.query_loss is None) == rid_outcome.abstained
    assert result.outcome("no_change").query_loss >= 0.0
    assert result.outcome("random").query_loss >= 0.0


def test_adapter_emits_stability_certificate_for_one_shared_support_batch():
    _, adapter, support, _, _, _, no_change, edited = _fixture()
    result = adapter.certify_stability_pair(edited, no_change, support)
    assert result["certified"] is True
    assert result["support_count"] == len(support.example_ids)
    assert result["continuous_candidate_id"] == edited.candidate_id
    assert result["reference_candidate_id"] == no_change.candidate_id
    assert len(result["support_ids_sha256"]) == 64
    assert Decimal(result["coefficient_distance_upper"]) >= 0

    from rid.adapt import RidgeFewShotRegressor

    continuous_x = adapter._model_inputs(adapter.materialize(edited), support)
    reference_x = adapter._model_inputs(adapter.materialize(no_change), support)
    continuous_fit = RidgeFewShotRegressor(adapter.alpha).fit(continuous_x, support.targets)
    reference_fit = RidgeFewShotRegressor(adapter.alpha).fit(reference_x, support.targets)
    observed = sqrt(sum(
        (left - right) ** 2
        for left, right in zip(continuous_fit.coef_, reference_fit.coef_)
    ))
    assert Decimal(str(observed)) <= Decimal(result["coefficient_distance_upper"])



def test_regression_batch_normalizes_oversized_integer_conversion_failure():
    huge_integer = 10**10000
    with pytest.raises(ValueError, match="finite real numbers"):
        RegressionBatch(("oversized",), ((huge_integer,),), (0.0,))
    with pytest.raises(ValueError, match="finite real numbers"):
        RegressionBatch(("oversized-target",), ((1.0,),), (huge_integer,))
