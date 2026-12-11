import pytest

from rid.benchmarks.confirmatory_episode import run_confirmatory_structural_episode
from rid.benchmarks.structural_episode import StructuralEpisode
from rid.core.evaluation import Candidate


def _identity():
    return {
        "support": {"graph_ids": ["g1"], "cluster_ids": ["c1"]},
        "discovery": {"graph_ids": ["g2"], "cluster_ids": ["c2"]},
        "validation": {"graph_ids": ["g3"], "cluster_ids": ["c3"]},
        "query": {"graph_ids": ["g4"], "cluster_ids": ["c4"]},
        "retention": {"graph_ids": ["g5"], "cluster_ids": ["c5"]},
    }


def _episode(*, audited=True, alias_query=False):
    discovery = ("discovery",)
    validation = ("validation",)
    query = validation if alias_query else ("query",)
    kwargs = {}
    if audited:
        kwargs["partition_identity"] = _identity()
    return StructuralEpisode(
        "confirmatory-1",
        support=("support",),
        discovery=discovery,
        validation=validation,
        query=query,
        retention=("retention",),
        **kwargs,
    )


def _measure(candidate, support, future, retention):
    return {"future_gains": (1.0, 1.0), "old_task_damages": (0.0, 0.0)}


def _query(candidate, support, query):
    return 0.25


def _candidates():
    return (
        Candidate("none", "no-change"),
        Candidate("edit", "candidate edit", cost=0.0, payload="{}"),
    )


def test_confirmatory_runner_requires_identity_audit():
    with pytest.raises(ValueError, match="require partition_identity"):
        run_confirmatory_structural_episode(
            _episode(audited=False),
            _candidates(),
            no_change_candidate_id="none",
            measure_candidate=_measure,
            query_evaluator=_query,
            random_seed=1,
        )


def test_confirmatory_runner_rejects_direct_query_payload_alias():
    with pytest.raises(ValueError, match="same object"):
        run_confirmatory_structural_episode(
            _episode(alias_query=True),
            _candidates(),
            no_change_candidate_id="none",
            measure_candidate=_measure,
            query_evaluator=_query,
            random_seed=1,
        )


def test_confirmatory_runner_accepts_disjoint_audited_episode():
    result = run_confirmatory_structural_episode(
        _episode(),
        _candidates(),
        no_change_candidate_id="none",
        measure_candidate=_measure,
        query_evaluator=_query,
        random_seed=1,
    )
    assert result.partition_audit is not None
    assert result.outcome("no_change").query_loss == 0.25
    assert result.outcome("rid").abstained is False


def test_confirmatory_runner_rejects_support_payload_alias():
    episode = _episode()
    object.__setattr__(episode, "query", episode.support)
    with pytest.raises(ValueError, match="same object"):
        run_confirmatory_structural_episode(
            episode,
            _candidates(),
            no_change_candidate_id="none",
            measure_candidate=_measure,
            query_evaluator=_query,
            random_seed=1,
        )


def test_confirmatory_runner_rejects_duck_typed_audit():
    episode = _episode()
    object.__setattr__(episode, "partition_audit", object())
    with pytest.raises(TypeError, match="EpisodePartitionAudit"):
        run_confirmatory_structural_episode(
            episode,
            _candidates(),
            no_change_candidate_id="none",
            measure_candidate=_measure,
            query_evaluator=_query,
            random_seed=1,
        )
