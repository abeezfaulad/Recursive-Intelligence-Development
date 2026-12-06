import pytest

from rid.benchmarks.structural_episode import (
    StructuralEpisode,
    run_matched_structural_episode,
)
from rid.core.evaluation import Candidate


def _episode():
    return StructuralEpisode(
        episode_id="episode-1",
        support=("support",),
        discovery=("discovery",),
        validation=("validation",),
        query=("query",),
        retention=("retention",),
    )


def _candidates():
    return (
        Candidate("none", "unchanged structure"),
        Candidate("mild", "small structural edit", cost=0.1, payload="edit:mild"),
        Candidate("aggressive", "large structural edit", cost=0.2, payload="edit:large"),
    )


def _measure(candidate, support, future_partition, retention):
    assert support == ("support",)
    assert retention == ("retention",)
    assert future_partition in (("discovery",), ("validation",))
    values = {
        "none": (0.0, 0.0),
        "mild": (0.55, 0.02),
        "aggressive": (0.90, 0.45),
    }
    gain, damage = values[candidate.candidate_id]
    return {
        "future_gains": [gain, gain + 0.01],
        "old_task_damages": [damage, damage + 0.01],
    }


def test_runner_uses_matched_partitions_and_calls_query_after_validation():
    events = []

    def measure(candidate, support, future_partition, retention):
        events.append(("measure", future_partition[0], candidate.candidate_id))
        return _measure(candidate, support, future_partition, retention)

    def query(candidate, support, query_partition):
        events.append(("query", query_partition[0], candidate.candidate_id))
        assert query_partition == ("query",)
        return {"none": 0.4, "mild": 0.3, "aggressive": 0.2}[candidate.candidate_id]

    result = run_matched_structural_episode(
        _episode(), _candidates(), no_change_candidate_id="none",
        measure_candidate=measure, query_evaluator=query, random_seed=17,
        retention_budget=0.1,
    )

    assert len(result.discovery_evaluations) == 2
    assert all(item.candidate.candidate_id != "none" for item in result.discovery_evaluations)
    assert ("measure", "discovery", "none") not in events
    assert result.outcome("no_change").candidate_id == "none"
    assert result.outcome("greedy").candidate_id == "aggressive"
    assert result.outcome("rid").candidate_id == "mild"
    assert result.outcome("rid").query_loss == pytest.approx(0.3)
    first_query = next(i for i, event in enumerate(events) if event[0] == "query")
    assert all(event[0] == "measure" for event in events[:first_query])
    assert all(event[1] != "query" for event in events if event[0] == "measure")


def test_random_policy_is_reproducible():
    def query(candidate, support, query_partition):
        return float(len(candidate.candidate_id))

    kwargs = dict(
        episode=_episode(), candidates=_candidates(),
        no_change_candidate_id="none", measure_candidate=_measure,
        query_evaluator=query, random_seed=123, retention_budget=0.1,
    )
    first = run_matched_structural_episode(**kwargs)
    second = run_matched_structural_episode(**kwargs)
    assert first.outcome("random").candidate_id == second.outcome("random").candidate_id
    assert first.outcomes == second.outcomes


def test_rid_abstains_when_no_candidate_passes_gate():
    def measure(candidate, support, future_partition, retention):
        return {
            "future_gains": [-0.2, -0.1],
            "old_task_damages": [0.0, 0.0],
        }

    calls = []

    def query(candidate, support, query_partition):
        calls.append(candidate.candidate_id)
        return 0.5

    result = run_matched_structural_episode(
        _episode(), _candidates(), no_change_candidate_id="none",
        measure_candidate=measure, query_evaluator=query, random_seed=1,
    )
    assert result.outcome("rid").abstained
    assert result.outcome("rid").query_loss is None
    assert "none" in calls
    assert "rid" not in calls
    assert len(calls) <= 3


def test_rejects_duplicate_candidate_ids():
    candidates = (Candidate("none", "none"), Candidate("none", "duplicate"))
    with pytest.raises(ValueError, match="unique"):
        run_matched_structural_episode(
            _episode(), candidates, no_change_candidate_id="none",
            measure_candidate=_measure, query_evaluator=lambda *args: 1.0,
            random_seed=0,
        )


def test_requires_an_intervention_in_addition_to_no_change():
    with pytest.raises(ValueError, match="non-no-change"):
        run_matched_structural_episode(
            _episode(), (Candidate("none", "none"),),
            no_change_candidate_id="none", measure_candidate=_measure,
            query_evaluator=lambda *args: 1.0, random_seed=0,
        )


def test_query_loss_must_be_finite():
    with pytest.raises(ValueError, match="finite scalar"):
        run_matched_structural_episode(
            _episode(), _candidates(), no_change_candidate_id="none",
            measure_candidate=_measure, query_evaluator=lambda *args: float("nan"),
            random_seed=0, retention_budget=0.1,
        )



def test_runner_accepts_distinct_future_and_retention_sample_counts():
    def measure(candidate, support, future_partition, retention):
        return {
            "future_gains": [0.3, 0.35, 0.4],
            "old_task_damages": [0.01, 0.02],
        }

    result = run_matched_structural_episode(
        _episode(), _candidates(), no_change_candidate_id="none",
        measure_candidate=measure,
        query_evaluator=lambda candidate, support, query: 0.2,
        random_seed=5,
        retention_budget=0.1,
    )
    assert len(result.discovery_evaluations) == 2
    assert result.outcome("rid").abstained is False



def _valid_partition_identity():
    return {
        "support": {"graph_ids": ["g1"], "cluster_ids": ["s1"]},
        "discovery": {"graph_ids": ["g2"], "cluster_ids": ["d1"]},
        "validation": {"graph_ids": ["g3"], "cluster_ids": ["v1"]},
        "query": {"graph_ids": ["g4"], "cluster_ids": ["q1"]},
        "retention": {"graph_ids": ["g5"], "cluster_ids": ["r1"]},
    }


def test_structural_episode_runs_optional_partition_integrity_audit():
    episode = StructuralEpisode(
        episode_id="audited-episode",
        support=("support",),
        discovery=("discovery",),
        validation=("validation",),
        query=("query",),
        retention=("retention",),
        partition_identity=_valid_partition_identity(),
    )
    assert episode.partition_audit is not None
    assert episode.partition_audit.for_role("query").graph_count == 1


def test_structural_episode_rejects_cross_role_scaffold_overlap():
    identities = _valid_partition_identity()
    identities["query"]["cluster_ids"] = ["d1"]
    with pytest.raises(ValueError, match="crosses discovery and query"):
        StructuralEpisode(
            episode_id="overlapping-episode",
            support=("support",),
            discovery=("discovery",),
            validation=("validation",),
            query=("query",),
            retention=("retention",),
            partition_identity=identities,
        )


def test_structural_episode_checks_identity_count_against_known_partition_size():
    identities = _valid_partition_identity()
    identities["support"]["graph_ids"] = ["g1", "g1b"]
    identities["support"]["cluster_ids"] = ["s1", "s2"]
    with pytest.raises(ValueError, match="identity count"):
        StructuralEpisode(
            episode_id="wrong-count",
            support=("support",),
            discovery=("discovery",),
            validation=("validation",),
            query=("query",),
            retention=("retention",),
            partition_identity=identities,
        )



def test_matched_episode_result_retains_partition_identity_audit():
    episode = StructuralEpisode(
        episode_id="audit-preserved",
        support=("support",),
        discovery=("discovery",),
        validation=("validation",),
        query=("query",),
        retention=("retention",),
        partition_identity=_valid_partition_identity(),
    )
    result = run_matched_structural_episode(
        episode,
        _candidates(),
        no_change_candidate_id="none",
        measure_candidate=_measure,
        query_evaluator=lambda candidate, support, query: 0.25,
        random_seed=17,
        retention_budget=0.1,
    )
    assert result.partition_audit == episode.partition_audit
    assert result.partition_audit.for_role("query").graph_count == 1
