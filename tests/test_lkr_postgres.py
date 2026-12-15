"""PostgreSQL LKR persistence and transaction integration tests."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest

from rid.core.evaluation import Candidate, evaluate_candidate
from rid.lkr.store import ConcurrentKnowledgeUpdate
from tests.pg_helpers import PostgresTestStore


def _accepted(candidate_id="add"):
    return evaluate_candidate(
        Candidate(candidate_id, candidate_id), [0.5, 0.6], [0.0, 0.0]
    )


def test_postgres_store_persists_versions_and_reopens(tmp_path):
    key = tmp_path / "rid-postgres"
    with PostgresTestStore(key, {"items": 1}) as store:
        assert store.apply(_accepted(), {"items": 2}).version == 1
        assert store.verify_integrity()
    with PostgresTestStore(key) as reopened:
        assert reopened.current.state["items"] == 2
        assert [item.version for item in reopened.history] == [0, 1]
        assert reopened.verify_integrity()


def test_postgres_rollback_preserves_immutable_history(tmp_path):
    with PostgresTestStore(tmp_path / "rollback", {"items": 1}) as store:
        store.apply(_accepted("first"), {"items": 2})
        store.apply(_accepted("second"), {"items": 3})
        restored = store.rollback(0)
        assert restored.state["items"] == 1
        assert store.current.version == 0
        assert [item.version for item in store.history] == [0, 1, 2]
        assert store.verify_integrity()


def test_postgres_store_rejects_unsafe_and_noncanonical_state(tmp_path):
    with PostgresTestStore(tmp_path / "unsafe", {"ok": True}) as store:
        rejected = evaluate_candidate(
            Candidate("bad", "bad"), [-1, -1], [0, 0]
        )
        with pytest.raises(ValueError, match="failed evaluation"):
            store.apply(rejected, {})
        with pytest.raises(ValueError):
            store.apply(_accepted("nan"), {"bad": float("nan")})
        with pytest.raises(TypeError, match="keys must be strings"):
            store.apply(_accepted("nested"), {"nested": {1: "bad"}})
        assert store.current.version == 0




def test_simultaneous_postgres_initialization_is_serialized(tmp_path):
    workers = 4
    key = tmp_path / "simultaneous-initialization"
    barrier = Barrier(workers)

    def initialize(_index):
        barrier.wait(timeout=10)
        with PostgresTestStore(key, {"initialized": True}) as store:
            assert store.verify_integrity()
            return store.current.state

    with ThreadPoolExecutor(max_workers=workers) as pool:
        states = list(pool.map(initialize, range(workers)))

    assert states == [{"initialized": True}] * workers
    with PostgresTestStore(key) as reopened:
        assert reopened.current.version == 0
        assert reopened.current.state == {"initialized": True}
        assert reopened.verify_integrity()


def test_postgres_expected_version_allows_only_one_racing_writer(tmp_path):
    key = tmp_path / "concurrent"
    with PostgresTestStore(key, {"counter": 0}):
        pass
    barrier = Barrier(2)

    def commit(candidate_id):
        with PostgresTestStore(key) as store:
            barrier.wait(timeout=10)
            return store.apply_transaction(
                _accepted(candidate_id),
                lambda state, _version: {"counter": state["counter"] + 1},
                expected_version=0,
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(commit, "writer-a"), pool.submit(commit, "writer-b")]
        outcomes = []
        for future in futures:
            try:
                outcomes.append(future.result(timeout=20))
            except ConcurrentKnowledgeUpdate as exc:
                outcomes.append(exc)

    assert sum(not isinstance(item, Exception) for item in outcomes) == 1
    assert sum(isinstance(item, ConcurrentKnowledgeUpdate) for item in outcomes) == 1
    with PostgresTestStore(key) as final:
        assert final.current.version == 1
        assert final.current.state["counter"] == 1
        assert len(final.history) == 2
        assert final.verify_integrity()


def test_postgres_transaction_rolls_back_partial_version_insert(tmp_path):
    with PostgresTestStore(tmp_path / "fault", {"items": 1}) as store:
        import psycopg

        store._db.execute(
            """
            CREATE OR REPLACE FUNCTION rid_test_reject_version_insert()
            RETURNS trigger LANGUAGE plpgsql AS $body$
            BEGIN
                IF NEW.version = 1 THEN
                    RAISE EXCEPTION 'injected version insert failure';
                END IF;
                RETURN NEW;
            END;
            $body$
            """
        )
        store._db.execute(
            """
            CREATE TRIGGER rid_test_fail_version_insert
            BEFORE INSERT ON versions
            FOR EACH ROW EXECUTE FUNCTION rid_test_reject_version_insert()
            """
        )
        with pytest.raises(psycopg.Error, match="injected version insert failure"):
            store.apply(_accepted("triggered"), {"items": 2})
        assert store.current.version == 0
        assert len(store.history) == 1
        store._db.execute("DROP TRIGGER rid_test_fail_version_insert ON versions")
        store._db.execute("DROP FUNCTION rid_test_reject_version_insert()")
        assert store.apply(_accepted("after-trigger"), {"items": 3}).version == 1
        assert store.verify_integrity()


def test_postgres_store_detects_checksum_tampering_before_commit(tmp_path):
    with PostgresTestStore(tmp_path / "tamper", {"stable": True}) as store:
        store._db.execute(
            "UPDATE versions SET state_json=%s WHERE version=0",
            ('{"tampered":true}',),
        )
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            store.apply(_accepted("blocked"), {"new": True})
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            store.verify_integrity()


def test_postgres_store_refuses_rollback_to_corrupt_version(tmp_path):
    with PostgresTestStore(tmp_path / "rollback-tamper", {"stable": True}) as store:
        store.apply(_accepted("next"), {"stable": False})
        store._db.execute(
            "UPDATE versions SET state_json=%s WHERE version=0",
            ('{"tampered":true}',),
        )
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            store.rollback(0)
        assert store.current.version == 1


def test_postgres_store_enforces_state_size_limits_transactionally(tmp_path):
    with PostgresTestStore(
        tmp_path / "size-limit", {"ok": True}, max_state_bytes=64
    ) as store:
        with pytest.raises(ValueError, match="max_state_bytes"):
            store.apply(_accepted("large"), {"large": "x" * 256})
        assert store.current.version == 0
        assert len(store.history) == 1


@pytest.mark.parametrize("bad_version", [True, -1, 1.0, "1"])
def test_postgres_store_rejects_invalid_rollback_versions(tmp_path, bad_version):
    with PostgresTestStore(tmp_path / f"bad-rollback-{bad_version}", {"value": 0}) as store:
        with pytest.raises(ValueError, match="non-negative integer"):
            store.rollback(bad_version)


@pytest.mark.parametrize("bad_version", [True, -1, 1.0, "1"])
def test_postgres_store_rejects_invalid_expected_versions(tmp_path, bad_version):
    with PostgresTestStore(tmp_path / f"bad-expected-{bad_version}", {"value": 0}) as store:
        with pytest.raises(ValueError, match="expected_version"):
            store.apply_transaction(
                _accepted("bad-expected"),
                lambda state, _version: state,
                expected_version=bad_version,
            )


def test_postgres_integrity_audit_uses_one_snapshot_during_concurrent_commit(tmp_path, monkeypatch):
    key = tmp_path / "integrity-snapshot"
    with PostgresTestStore(key, {"count": 0}) as verifier:
        writer = PostgresTestStore(key)
        read_started = Event()
        resume_read = Event()
        original_check_size = verifier._check_payload_size
        first = {"value": True}

        def pause_after_versions_snapshot(payload):
            original_check_size(payload)
            if first["value"]:
                first["value"] = False
                read_started.set()
                assert resume_read.wait(timeout=10)

        monkeypatch.setattr(verifier, "_check_payload_size", pause_after_versions_snapshot)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                audit = pool.submit(verifier.verify_integrity)
                assert read_started.wait(timeout=10)
                writer.apply(_accepted("concurrent-audit"), {"count": 1})
                resume_read.set()
                assert audit.result(timeout=10) is True
        finally:
            resume_read.set()
            writer.close()

        assert verifier.current.version == 1
        assert verifier.verify_integrity()


def test_postgres_integrity_audit_uses_one_snapshot_during_concurrent_commit(
    tmp_path, monkeypatch
):
    key = tmp_path / "integrity-snapshot"
    with PostgresTestStore(key, {"count": 0}) as verifier:
        writer = PostgresTestStore(key)
        read_started = Event()
        resume_read = Event()
        original_check_size = verifier._check_payload_size
        first = {"value": True}

        def pause_after_versions_snapshot(payload):
            original_check_size(payload)
            if first["value"]:
                first["value"] = False
                read_started.set()
                assert resume_read.wait(timeout=10)

        monkeypatch.setattr(verifier, "_check_payload_size", pause_after_versions_snapshot)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                audit = pool.submit(verifier.verify_integrity)
                assert read_started.wait(timeout=10)
                writer.apply(_accepted("concurrent-audit"), {"count": 1})
                resume_read.set()
                assert audit.result(timeout=10) is True
        finally:
            resume_read.set()
            writer.close()

        assert verifier.current.version == 1
        assert verifier.verify_integrity()


def test_postgres_backup_is_atomic_and_keeps_prior_backup_on_failure(
    tmp_path, monkeypatch
):
    from pathlib import Path
    from types import SimpleNamespace

    from rid.lkr import postgres_store as postgres_store_module

    with PostgresTestStore(tmp_path / "backup-store", {"items": 1}) as store:
        from psycopg.conninfo import conninfo_to_dict

        destination = tmp_path / "rid-backup.dump"
        destination.write_bytes(b"previous-valid-backup")
        captured = {}
        password = conninfo_to_dict(store.conninfo).get("password")

        def successful_dump(command, **kwargs):
            target = Path(command[command.index("--file") + 1])
            assert target != destination
            target.write_bytes(b"new-valid-backup")
            captured["command"] = command
            captured["env"] = kwargs["env"]
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(postgres_store_module.subprocess, "run", successful_dump)
        store.backup(destination)
        assert destination.read_bytes() == b"new-valid-backup"
        assert "--password" not in captured["command"]
        if password is not None:
            assert captured["env"].get("PGPASSWORD") == password
            assert "password=" not in captured["command"][-1]

        destination.write_bytes(b"keep-this-backup")

        def failed_dump(command, **kwargs):
            target = Path(command[command.index("--file") + 1])
            target.write_bytes(b"partial-dump")
            return SimpleNamespace(returncode=1)

        monkeypatch.setattr(postgres_store_module.subprocess, "run", failed_dump)
        with pytest.raises(RuntimeError, match="pg_dump failed"):
            store.backup(destination)
        assert destination.read_bytes() == b"keep-this-backup"
        assert list(tmp_path.glob(".rid-backup.dump.*.pgdump.tmp")) == []




def test_postgres_backup_rejects_inline_sslpassword(tmp_path, monkeypatch):
    from rid.lkr import postgres_store as postgres_store_module

    with PostgresTestStore(tmp_path / "sslpassword-backup", {"items": 1}) as store:
        psycopg_conninfo = pytest.importorskip("psycopg.conninfo")

        destination = tmp_path / "must-not-be-created.dump"

        monkeypatch.setattr(
            psycopg_conninfo,
            "conninfo_to_dict",
            lambda _conninfo: {
                "host": "localhost",
                "dbname": "rid",
                "sslpassword": "private-key-secret",
            },
        )

        def forbidden_dump(*_args, **_kwargs):
            raise AssertionError("pg_dump must not start with inline sslpassword")

        monkeypatch.setattr(postgres_store_module.subprocess, "run", forbidden_dump)
        with pytest.raises(ValueError, match="service file"):
            store.backup(destination)
        assert not destination.exists()


