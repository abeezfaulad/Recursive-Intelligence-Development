import pytest
from rid.core.evaluation import Candidate,evaluate_candidate
from rid.lkr.sqlite_store import SQLiteKnowledgeStore

def _accepted(candidate_id="add"):
    return evaluate_candidate(Candidate(candidate_id,candidate_id),[.5,.6],[0,0])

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
            version = store.apply(
                _accepted(f"add-{index}"),
                {f"writer_{index}": True},
            )
            return version.version, version.parent_version

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(write_one, range(workers)))

    with SQLiteKnowledgeStore(path) as final:
        assert sorted(version for version, _ in results) == list(range(1, workers + 1))
        assert final.current.version == workers
        assert all(final.current.state[f"writer_{index}"] is True for index in range(workers))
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


def test_sqlite_store_recovers_after_process_exit_with_uncommitted_write(tmp_path):
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path

    path = tmp_path / "crash-uncommitted.sqlite"
    with SQLiteKnowledgeStore(path, {"stable": True}):
        pass

    payload = '{"crashed":true}'
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    child = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1], isolation_level=None)
db.execute("PRAGMA synchronous=FULL")
db.execute("BEGIN IMMEDIATE")
db.execute(
    "INSERT INTO versions VALUES(1,0,'interrupted',?,?)",
    ('{"crashed":true}', sys.argv[2])
)
db.execute("UPDATE metadata SET value='1' WHERE key='current_version'")
os._exit(23)
"""
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", child, str(path), digest],
        env=env,
        check=False,
        timeout=20,
    )
    assert result.returncode == 23

    with SQLiteKnowledgeStore(path) as recovered:
        assert recovered.current.version == 0
        assert recovered.current.state == {"stable": True}
        assert len(recovered.history) == 1
        assert recovered.verify_integrity()
        assert recovered._db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_sqlite_store_keeps_committed_state_after_process_exit(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    path = tmp_path / "crash-after-commit.sqlite"
    with SQLiteKnowledgeStore(path, {"stable": True}):
        pass

    child = """
import os, sys
from rid.core.evaluation import Candidate, evaluate_candidate
from rid.lkr.sqlite_store import SQLiteKnowledgeStore
store = SQLiteKnowledgeStore(sys.argv[1])
accepted = evaluate_candidate(Candidate("child", "child update"), [0.5, 0.6], [0.0, 0.0])
store.apply(accepted, {"committed": True})
os._exit(0)
"""
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", child, str(path)],
        env=env,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0

    with SQLiteKnowledgeStore(path) as recovered:
        assert recovered.current.version == 1
        assert recovered.current.state == {"stable": True, "committed": True}
        assert recovered.verify_integrity()
        assert recovered._db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_sqlite_store_rejects_non_finite_json_state(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "finite.sqlite", {"ok": True}) as store:
        with pytest.raises(ValueError):
            store.apply(_accepted(), {"bad": float("nan")})
        assert store.current.version == 0


def test_sqlite_store_detects_corrupt_current_version_before_apply(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "corrupt.sqlite", {"stable": True}) as store:
        store._db.execute(
            "UPDATE versions SET state_json=? WHERE version=0", ('{"tampered":true}',)
        )
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            store.apply(_accepted(), {"new": True})
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            store.verify_integrity()


def test_sqlite_store_refuses_rollback_to_corrupt_version(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "rollback-corrupt.sqlite", {"stable": True}) as store:
        store.apply(_accepted(), {"next": True})
        store._db.execute(
            "UPDATE versions SET state_json=? WHERE version=0", ('{"tampered":true}',)
        )
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            store.rollback(0)
        assert store.current.version == 1


def test_sqlite_store_rejects_non_object_state_payload(tmp_path):
    import hashlib
    with SQLiteKnowledgeStore(tmp_path / "object.sqlite", {"stable": True}) as store:
        store._db.execute(
            "UPDATE versions SET state_json=?, checksum=? WHERE version=0",
            ('[]', hashlib.sha256(b"[]").hexdigest()),
        )
        with pytest.raises(RuntimeError, match="not a JSON object"):
            store.verify_integrity()


def test_sqlite_store_enforces_state_size_limit_on_initial_state(tmp_path):
    with pytest.raises(ValueError, match="max_state_bytes"):
        SQLiteKnowledgeStore(tmp_path / "too-large.sqlite", {"payload": "x" * 100}, max_state_bytes=16)


def test_sqlite_store_enforces_state_size_limit_transactionally(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "limited.sqlite", {"ok": True}, max_state_bytes=64) as store:
        with pytest.raises(ValueError, match="max_state_bytes"):
            store.apply(_accepted(), {"large": "x" * 256})
        assert store.current.version == 0
        assert len(store.history) == 1


def test_sqlite_store_rejects_non_string_nested_mapping_keys(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "keys.sqlite", {"ok": True}) as store:
        with pytest.raises(TypeError, match="keys must be strings"):
            store.apply(_accepted(), {"nested": {1: "not a JSON object key"}})
        assert store.current.version == 0


def test_sqlite_store_rejects_backup_over_live_database(tmp_path):
    path = tmp_path / "same.sqlite"
    with SQLiteKnowledgeStore(path, {"ok": True}) as store:
        with pytest.raises(ValueError, match="differ"):
            store.backup(path)


def test_sqlite_store_can_disable_state_size_limit(tmp_path):
    with SQLiteKnowledgeStore(
        tmp_path / "unlimited.sqlite", {"payload": "x" * 100}, max_state_bytes=None
    ) as store:
        assert store.current.state["payload"] == "x" * 100


@pytest.mark.parametrize("bad_version", [True, -1, 1.0, "1"])
def test_sqlite_rollback_rejects_non_integer_or_negative_versions(tmp_path, bad_version):
    with SQLiteKnowledgeStore(tmp_path / "bad-rollback.sqlite", {"value": 0}) as store:
        with pytest.raises(ValueError, match="non-negative integer"):
            store.rollback(bad_version)


@pytest.mark.parametrize("bad_version", [True, -1, 1.0, "1"])
def test_sqlite_expected_version_rejects_non_integer_or_negative_values(tmp_path, bad_version):
    with SQLiteKnowledgeStore(tmp_path / "bad-expected.sqlite", {"value": 0}) as store:
        with pytest.raises(ValueError, match="expected_version"):
            store.apply_transaction(
                _accepted("bad-version"),
                lambda state, _version: state,
                expected_version=bad_version,
            )


def test_sqlite_store_rejects_non_mapping_initial_state(tmp_path):
    with pytest.raises(TypeError, match="initial_state must be a mapping"):
        SQLiteKnowledgeStore(tmp_path / "bad-initial.sqlite", [("not", "a mapping")])
