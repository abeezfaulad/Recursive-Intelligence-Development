from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import pytest

from rid.core.evaluation import Candidate, evaluate_candidate
from rid.lkr.store import ConcurrentKnowledgeUpdate, VersionedKnowledgeStore


def _evaluation(candidate_id):
    return evaluate_candidate(Candidate(candidate_id, candidate_id), [0.5, 0.6], [0.0, 0.0])


def test_concurrent_commits_against_same_version_fail_closed():
    store = VersionedKnowledgeStore({"counter": 0})
    barrier = Barrier(2)

    def commit(candidate_id):
        barrier.wait()
        return store.apply_transaction(
            _evaluation(candidate_id),
            lambda state, _version: {"counter": state["counter"] + 1},
            expected_version=0,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(commit, "candidate-a"), pool.submit(commit, "candidate-b")]
        outcomes = []
        for future in futures:
            try:
                outcomes.append(future.result())
            except ConcurrentKnowledgeUpdate as exc:
                outcomes.append(exc)

    assert sum(not isinstance(item, Exception) for item in outcomes) == 1
    assert sum(isinstance(item, ConcurrentKnowledgeUpdate) for item in outcomes) == 1
    assert store.current.version == 1
    assert store.current.state["counter"] == 1


def test_duplicate_candidate_cannot_be_committed_twice():
    store = VersionedKnowledgeStore({"value": 0})
    evaluation = _evaluation("same-candidate")

    store.apply(evaluation, {"value": 1}, expected_version=0)

    with pytest.raises(ValueError, match="already been committed"):
        store.apply(evaluation, {"value": 2}, expected_version=1)

    assert store.current.version == 1
    assert store.current.state["value"] == 1


def test_postgres_concurrent_commits_against_same_version_fail_closed(tmp_path):
    from tests.pg_helpers import PostgresTestStore

    database = tmp_path / "concurrent-postgres"
    PostgresTestStore(database, {"counter": 0}).close()
    barrier = Barrier(2)

    def commit(candidate_id):
        store = PostgresTestStore(database)
        try:
            barrier.wait()
            return store.apply_transaction(
                _evaluation(candidate_id),
                lambda state, _version: {"counter": state["counter"] + 1},
                expected_version=0,
            )
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(commit, "postgres-a"), pool.submit(commit, "postgres-b")]
        outcomes = []
        for future in futures:
            try:
                outcomes.append(future.result())
            except ConcurrentKnowledgeUpdate as exc:
                outcomes.append(exc)

    assert sum(not isinstance(item, Exception) for item in outcomes) == 1
    assert sum(isinstance(item, ConcurrentKnowledgeUpdate) for item in outcomes) == 1
    final = PostgresTestStore(database)
    try:
        assert final.current.version == 1
        assert final.current.state["counter"] == 1
        assert len(final.history) == 2
        assert final.verify_integrity()
    finally:
        final.close()

def test_committed_snapshot_cannot_mutate_in_memory_history():
    store = VersionedKnowledgeStore({"nested": {"value": 1}})
    committed = store.apply(_evaluation("snapshot"), {"nested": {"value": 2}})
    committed.state["nested"]["value"] = 999
    assert store.current.state["nested"]["value"] == 2
    assert store.history[1].state["nested"]["value"] == 2


@pytest.mark.parametrize("bad_version", [True, -1, 1.0, "1"])
def test_in_memory_rollback_rejects_non_integer_or_negative_versions(bad_version):
    store = VersionedKnowledgeStore({"value": 0})
    with pytest.raises(ValueError, match="non-negative integer"):
        store.rollback(bad_version)


@pytest.mark.parametrize("bad_version", [True, -1, 1.0, "1"])
def test_in_memory_expected_version_rejects_non_integer_or_negative_values(bad_version):
    store = VersionedKnowledgeStore({"value": 0})
    with pytest.raises(ValueError, match="expected_version"):
        store.apply_transaction(
            _evaluation("bad-version"),
            lambda state, _version: state,
            expected_version=bad_version,
        )


def test_in_memory_store_requires_initial_mapping():
    with pytest.raises(TypeError, match="initial_state must be a mapping"):
        VersionedKnowledgeStore([("not", "a mapping")])
