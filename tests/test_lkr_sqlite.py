import pytest
from rid.core.evaluation import Candidate,evaluate_candidate
from rid.lkr.sqlite_store import SQLiteKnowledgeStore

def _accepted():
    return evaluate_candidate(Candidate("add","add"),[.5,.6],[0,0])

def test_sqlite_store_persists_versions_and_reopens(tmp_path):
    path=tmp_path/"rid.sqlite"
    store=SQLiteKnowledgeStore(path,{"items":1})
    assert store.apply(_accepted(),{"items":2}).version==1
    store.close()
    with SQLiteKnowledgeStore(path) as reopened:
        assert reopened.current.state["items"]==2
        assert reopened.verify_integrity()

def test_sqlite_store_rollback_preserves_history(tmp_path):
    with SQLiteKnowledgeStore(tmp_path/"rid.sqlite",{"items":1}) as store:
        store.apply(_accepted(),{"items":2})
        store.rollback(0)
        assert store.current.state["items"]==1
        assert len(store.history)==2

def test_sqlite_store_rejects_unsafe_commit(tmp_path):
    with SQLiteKnowledgeStore(tmp_path/"rid.sqlite",{}) as store:
        rejected=evaluate_candidate(Candidate("bad","bad"),[-1,-1],[0,0])
        with pytest.raises(ValueError,match="failed evaluation"):
            store.apply(rejected,{})

def test_sqlite_store_requires_initial_state_for_new_database(tmp_path):
    with pytest.raises(ValueError,match="initial_state"):
        SQLiteKnowledgeStore(tmp_path/"new.sqlite")

def test_sqlite_store_backup(tmp_path):
    path=tmp_path/"rid.sqlite"; backup=tmp_path/"backup.sqlite"
    with SQLiteKnowledgeStore(path,{"items":1}) as store:
        store.apply(_accepted(),{"items":2})
        store.backup(backup)
    with SQLiteKnowledgeStore(backup) as restored:
        assert restored.current.state["items"]==2

def test_engine_can_use_sqlite_store(tmp_path):
    from rid import RIDFramework
    store=SQLiteKnowledgeStore(tmp_path/"engine.sqlite",{"items":1})
    rid=RIDFramework({"ignored":True},retention_budget=.1,knowledge_store=store)
    from rid.sfs import Candidate
    result=rid.evaluate_and_apply(
        [Candidate("persisted","persisted update")],
        lambda _: {"future_gains":[.5,.6,.55],"old_task_damages":[0,0,0]},
    )
    assert result.committed_version==1
    assert store.current.state["last_applied_candidate"]=="persisted"
    store.close()


def test_sqlite_store_serializes_concurrent_writers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = tmp_path / "concurrent.sqlite"
    workers = 6
    barrier = Barrier(workers)

    with SQLiteKnowledgeStore(path, {"count": 0}) as initial:
        assert initial._db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"

    def write_one(index):
        with SQLiteKnowledgeStore(path) as store:
            barrier.wait(timeout=10)
            current = store.current.version
            version = store.apply(
                _accepted(),
                {"count": current + 1, "writer": index},
            )
            return version.version, version.parent_version

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(write_one, range(workers)))

    with SQLiteKnowledgeStore(path) as final:
        assert sorted(version for version, _ in results) == list(range(1, workers + 1))
        assert final.current.version == workers
        assert final.current.state["count"] == workers
        assert len(final.history) == workers + 1
        assert final.verify_integrity()
        # Every committed version has a valid parent, even when writers race.
        versions = {item.version: item.parent_version for item in final.history}
        assert versions[0] is None
        assert all(parent in versions for version, parent in versions.items() if version)


def test_sqlite_store_rolls_back_injected_mid_transaction_failure(tmp_path):
    import sqlite3

    path = tmp_path / "fault.sqlite"
    with SQLiteKnowledgeStore(path, {"items": 1}) as store:
        store._db.execute(
            """
            CREATE TRIGGER injected_insert_failure
            BEFORE INSERT ON versions
            WHEN NEW.version = 1
            BEGIN
                SELECT RAISE(ABORT, 'injected write failure');
            END;
            """
        )
        with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
            store.apply(_accepted(), {"items": 2})

        assert store.current.version == 0
        assert store.current.state == {"items": 1}
        assert len(store.history) == 1

        store._db.execute("DROP TRIGGER injected_insert_failure")
        assert store.apply(_accepted(), {"items": 2}).version == 1
        assert store.current.state == {"items": 2}
