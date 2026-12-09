from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from rid.lkr.store import ConcurrentKnowledgeUpdate, VersionedKnowledgeStore


def _evaluation(candidate_id):
    return SimpleNamespace(
        accepted=True,
        candidate=SimpleNamespace(candidate_id=candidate_id, payload={}),
    )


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
