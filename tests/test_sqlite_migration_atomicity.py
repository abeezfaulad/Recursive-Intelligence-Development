"""Regression tests for atomic upgrades of legacy sequential SQLite ledgers."""

import hashlib
import math
import multiprocessing
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from rid.lkr import sqlite_store as sqlite_store_module
from rid.lkr.sqlite_store import SQLiteKnowledgeStore


ENGINE_DIGEST = hashlib.sha256(b"legacy-engine").hexdigest()
EVALUATOR_DIGEST = hashlib.sha256(b"legacy-evaluator").hexdigest()
STATE_PAYLOAD = "{}"
STATE_DIGEST = hashlib.sha256(STATE_PAYLOAD.encode("utf-8")).hexdigest()


def _legacy_database(path, *, collision, has_alpha_columns=True):
    """Create a pre-protocol/canonical-key database with valid legacy history."""
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute(
            """CREATE TABLE versions(
                version INTEGER PRIMARY KEY,
                parent_version INTEGER,
                change_id TEXT NOT NULL,
                state_json TEXT NOT NULL,
                checksum TEXT NOT NULL,
                FOREIGN KEY(parent_version) REFERENCES versions(version)
            )"""
        )
        db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        alpha_columns = (
            ", familywise_alpha REAL, per_claim_alpha REAL, committed_version INTEGER"
            if has_alpha_columns
            else ""
        )
        db.execute(
            f"""CREATE TABLE sequential_rounds(
                round_index INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_digest TEXT NOT NULL,
                evaluator_digest TEXT NOT NULL,
                validation_source_id TEXT NOT NULL UNIQUE,
                expected_version INTEGER NOT NULL
                {alpha_columns},
                status TEXT NOT NULL CHECK(status IN ('reserved','committed','abstained'))
            )"""
        )
        db.execute(
            """CREATE TABLE sequential_units(
                unit_id TEXT PRIMARY KEY,
                round_index INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('future_gain','old_task_damage')),
                FOREIGN KEY(round_index) REFERENCES sequential_rounds(round_index)
            )"""
        )
        db.execute(
            "INSERT INTO versions VALUES(0,NULL,'initial',?,?)",
            (STATE_PAYLOAD, STATE_DIGEST),
        )
        db.executemany(
            "INSERT INTO metadata(key,value) VALUES(?,?)",
            (
                ("current_version", "0"),
                ("sequential_engine_config_digest", ENGINE_DIGEST),
            ),
        )

        if collision == "source":
            sources = ("Study-Source", "study-source")
            units = (("unit-one", 1, "future_gain"), ("unit-two", 2, "old_task_damage"))
        elif collision == "unit":
            sources = ("source-one", "source-two")
            units = (("Café-Unit", 1, "future_gain"), ("Cafe\u0301-Unit", 2, "old_task_damage"))
        else:
            sources = ("legacy-source-one", "legacy-source-two")
            units = (("legacy-unit-one", 1, "future_gain"), ("legacy-unit-two", 2, "old_task_damage"))

        for index, source in enumerate(sources, start=1):
            if has_alpha_columns:
                per_claim = 3.0 * 0.05 / (math.pi ** 2 * index ** 2)
                db.execute(
                    """INSERT INTO sequential_rounds
                       (round_index,candidate_digest,evaluator_digest,validation_source_id,
                        expected_version,familywise_alpha,per_claim_alpha,committed_version,status)
                       VALUES(?,?,?,?,0,?,?,NULL,'abstained')""",
                    (
                        index,
                        hashlib.sha256(f"candidate-{index}".encode()).hexdigest(),
                        EVALUATOR_DIGEST,
                        source,
                        0.05,
                        per_claim,
                    ),
                )
            else:
                db.execute(
                    """INSERT INTO sequential_rounds
                       (round_index,candidate_digest,evaluator_digest,validation_source_id,
                        expected_version,status)
                       VALUES(?,?,?,?,0,'abstained')""",
                    (
                        index,
                        hashlib.sha256(f"candidate-{index}".encode()).hexdigest(),
                        EVALUATOR_DIGEST,
                        source,
                    ),
                )
        db.executemany(
            "INSERT INTO sequential_units(unit_id,round_index,role) VALUES(?,?,?)",
            units,
        )
        db.commit()
    finally:
        db.close()


def _database_snapshot(path):
    """Capture every schema object and every row in every table."""
    with sqlite3.connect(path) as db:
        database_settings = (
            db.execute("PRAGMA journal_mode").fetchone()[0],
            db.execute("PRAGMA user_version").fetchone()[0],
            db.execute("PRAGMA application_id").fetchone()[0],
            db.execute("PRAGMA auto_vacuum").fetchone()[0],
            db.execute("PRAGMA page_size").fetchone()[0],
            db.execute("PRAGMA encoding").fetchone()[0],
            db.execute("PRAGMA schema_version").fetchone()[0],
            db.execute("PRAGMA freelist_count").fetchone()[0],
            tuple(db.execute("PRAGMA foreign_key_check").fetchall()),
            db.execute("PRAGMA integrity_check").fetchone()[0],
        )
        schema = tuple(
            db.execute(
                "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
            ).fetchall()
        )
        table_names = [
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        tables = {}
        table_info = {}
        for name in table_names:
            quoted = '"' + name.replace('"', '""') + '"'
            table_info[name] = tuple(
                db.execute(f"PRAGMA table_info({quoted})").fetchall()
            )
            # Sorting fetched rows in Python supports WITHOUT ROWID tables
            # and avoids relying on an implicit rowid ordering.
            tables[name] = tuple(
                sorted(db.execute(f"SELECT * FROM {quoted}").fetchall(), key=repr)
            )
        return database_settings, schema, table_info, tables


@pytest.mark.parametrize("collision", ["source", "unit"])
def test_failed_legacy_migration_rolls_back_complete_database_and_can_retry(
    tmp_path, collision
):
    database = tmp_path / f"atomic-{collision}.sqlite"
    _legacy_database(database, collision=collision, has_alpha_columns=True)
    before = _database_snapshot(database)

    with pytest.raises(RuntimeError, match="canonical identifier collision"):
        SQLiteKnowledgeStore(database)

    # This compares all sqlite_master objects, every table row, metadata,
    # sqlite_sequence, and historical evidence—not only the new key columns.
    assert _database_snapshot(database) == before

    # A failed constructor must release its connection; the file can be
    # reopened, repaired explicitly, and migrated again.
    with sqlite3.connect(database) as db:
        if collision == "source":
            db.execute(
                "UPDATE sequential_rounds SET validation_source_id='study-source-fixed' "
                "WHERE round_index=2"
            )
        else:
            db.execute(
                "UPDATE sequential_units SET unit_id='cafe-unit-fixed' "
                "WHERE round_index=2"
            )

    with SQLiteKnowledgeStore(database) as migrated:
        assert migrated.verify_integrity()
        assert "validation_source_key" in {
            row[1] for row in migrated._db.execute("PRAGMA table_info(sequential_rounds)")
        }
        assert "unit_key" in {
            row[1] for row in migrated._db.execute("PRAGMA table_info(sequential_units)")
        }
        assert migrated._db.execute(
            "SELECT value FROM metadata WHERE key='sequential_familywise_alpha'"
        ).fetchone() == ("0.05",)
        assert migrated._db.execute(
            "SELECT value FROM metadata WHERE key='sequential_evaluator_digest'"
        ).fetchone() == (EVALUATOR_DIGEST,)


def test_successful_legacy_migration_is_idempotent_and_preserves_history(tmp_path):
    database = tmp_path / "legacy-idempotent.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=False)
    with SQLiteKnowledgeStore(database) as migrated:
        assert migrated.verify_integrity()
        assert migrated._db.execute(
            "SELECT validation_source_id FROM sequential_rounds ORDER BY round_index"
        ).fetchall() == [("legacy-source-one",), ("legacy-source-two",)]
        assert migrated._db.execute(
            "SELECT unit_id FROM sequential_units ORDER BY unit_id"
        ).fetchall() == [("legacy-unit-one",), ("legacy-unit-two",)]
    after_first = _database_snapshot(database)

    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.verify_integrity()
    after_second = _database_snapshot(database)
    assert after_second == after_first


def test_legacy_schema_with_alpha_columns_migrates_without_changing_allocations(tmp_path):
    database = tmp_path / "legacy-alpha.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    before_rows = _database_snapshot(database)[3]["sequential_rounds"]

    with SQLiteKnowledgeStore(database) as migrated:
        assert migrated.verify_integrity()
        after_rows = migrated._db.execute(
            "SELECT round_index,familywise_alpha,per_claim_alpha,validation_source_id "
            "FROM sequential_rounds ORDER BY round_index"
        ).fetchall()
        assert after_rows == [
            (row[0], row[5], row[6], row[3]) for row in before_rows
        ]


def test_concurrent_canonically_equivalent_reservations_have_one_winner(tmp_path):
    database = tmp_path / "canonical-reservation-race.sqlite"
    with SQLiteKnowledgeStore(database, {}) as initialized:
        assert initialized.verify_integrity()

    barrier = threading.Barrier(2)
    evaluator = hashlib.sha256(b"race-evaluator").hexdigest()
    engine = hashlib.sha256(b"race-engine").hexdigest()
    decision_config = {
        "confidence_method": "hoeffding",
        "confidence_z": 1.645,
        "retention_weight": 1.0,
        "retention_budget": 0.1,
        "future_gain_bounds": (0.0, 1.0),
        "old_task_damage_bounds": (0.0, 0.2),
    }

    def reserve(source, suffix):
        with SQLiteKnowledgeStore(database) as store:
            barrier.wait(timeout=10)
            try:
                return store.reserve_sequential_round(
                    candidate_digest=hashlib.sha256(suffix.encode()).hexdigest(),
                    evaluator_digest=evaluator,
                    engine_config_digest=engine,
                    validation_source_id=source,
                    expected_version=0,
                    sample_units=(
                        (f"future-{suffix}", "future_gain"),
                        (f"old-{suffix}", "old_task_damage"),
                    ),
                    decision_config=decision_config,
                )
            except ValueError as exc:
                return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda args: reserve(*args),
                (("Concurrent-Source", "one"), ("concurrent-source", "two")),
            )
        )

    successes = [result for result in results if isinstance(result, dict)]
    failures = [result for result in results if isinstance(result, ValueError)]
    assert len(successes) == 1
    assert len(failures) == 1
    assert "already been consumed" in str(failures[0])
    with SQLiteKnowledgeStore(database) as final:
        assert len(final.sequential_rounds) == 1
        assert final.verify_integrity()


@pytest.mark.parametrize("bad_index", ["non_unique", "wrong_column", "partial", "wrong_table"])
def test_incompatible_same_named_canonical_index_fails_closed_and_rolls_back(
    tmp_path, bad_index
):
    database = tmp_path / f"bad-index-{bad_index}.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    with sqlite3.connect(database) as db:
        db.execute(
            "ALTER TABLE sequential_rounds ADD COLUMN validation_source_key TEXT"
        )
        db.execute("ALTER TABLE sequential_units ADD COLUMN unit_key TEXT")
        if bad_index == "non_unique":
            db.execute(
                "CREATE INDEX idx_sequential_rounds_source_key "
                "ON sequential_rounds(validation_source_key)"
            )
        elif bad_index == "wrong_column":
            db.execute(
                "CREATE UNIQUE INDEX idx_sequential_rounds_source_key "
                "ON sequential_rounds(validation_source_id)"
            )
        elif bad_index == "partial":
            db.execute(
                "CREATE UNIQUE INDEX idx_sequential_rounds_source_key "
                "ON sequential_rounds(validation_source_key) "
                "WHERE validation_source_key IS NOT NULL"
            )
        else:
            db.execute("CREATE TABLE unrelated_index_owner(value TEXT)")
            db.execute(
                "CREATE UNIQUE INDEX idx_sequential_rounds_source_key "
                "ON unrelated_index_owner(value)"
            )
    before = _database_snapshot(database)

    with pytest.raises(RuntimeError, match="canonical replay index"):
        SQLiteKnowledgeStore(database)

    assert _database_snapshot(database) == before


def test_correct_preexisting_canonical_indexes_are_accepted(tmp_path):
    database = tmp_path / "correct-indexes.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    with sqlite3.connect(database) as db:
        db.execute(
            "ALTER TABLE sequential_rounds ADD COLUMN validation_source_key TEXT"
        )
        db.execute("ALTER TABLE sequential_units ADD COLUMN unit_key TEXT")
        db.execute(
            "UPDATE sequential_rounds SET validation_source_key="
            "lower(trim(validation_source_id))"
        )
        db.execute(
            "UPDATE sequential_units SET unit_key=lower(trim(unit_id))"
        )
        db.execute(
            "CREATE UNIQUE INDEX idx_sequential_rounds_source_key "
            "ON sequential_rounds(validation_source_key)"
        )
        db.execute(
            "CREATE UNIQUE INDEX idx_sequential_units_unit_key "
            "ON sequential_units(unit_key)"
        )

    with SQLiteKnowledgeStore(database) as store:
        assert store.verify_integrity()


class _FailingMigrationConnection(sqlite3.Connection):
    failure_predicate = None

    def execute(self, sql, parameters=()):
        predicate = type(self).failure_predicate
        if predicate is not None and predicate("execute", sql):
            raise sqlite3.OperationalError("injected migration-stage failure")
        return super().execute(sql, parameters)

    def executemany(self, sql, seq_of_parameters):
        predicate = type(self).failure_predicate
        if predicate is not None and predicate("executemany", sql):
            raise sqlite3.OperationalError("injected migration-stage failure")
        return super().executemany(sql, seq_of_parameters)


@pytest.mark.parametrize(
    "stage,has_alpha_columns,empty_database",
    [
        ("legacy_table_creation", True, True),
        ("legacy_column_addition", False, False),
        ("protocol_version_migration", True, False),
        ("source_key_backfill", True, False),
        ("unit_key_backfill", True, False),
        ("source_unique_index_creation", True, False),
        ("unit_unique_index_creation", True, False),
        ("alpha_family_migration", True, False),
        ("evaluator_identity_migration", True, False),
        ("initial_root_creation", True, True),
        ("integrity_verification", True, False),
    ],
)
def test_each_migration_stage_failure_preserves_complete_database(
    tmp_path, monkeypatch, stage, has_alpha_columns, empty_database
):
    database = tmp_path / f"fault-{stage}.sqlite"
    if not empty_database:
        _legacy_database(
            database, collision=None, has_alpha_columns=has_alpha_columns
        )
    # A snapshot opens an otherwise absent SQLite file before the constructor.
    before = _database_snapshot(database)

    execute_fragments = {
        "legacy_table_creation": "CREATE TABLE IF NOT EXISTS versions",
        "legacy_column_addition": "ALTER TABLE sequential_rounds ADD COLUMN familywise_alpha",
        "protocol_version_migration": "ADD COLUMN protocol_version",
        "source_unique_index_creation": "CREATE UNIQUE INDEX IF NOT EXISTS idx_sequential_rounds_source_key",
        "unit_unique_index_creation": "CREATE UNIQUE INDEX IF NOT EXISTS idx_sequential_units_unit_key",
        "alpha_family_migration": "sequential_familywise_alpha",
        "evaluator_identity_migration": "sequential_evaluator_digest",
        "initial_root_creation": "INSERT INTO versions VALUES(0,NULL,?,?,?)",
    }
    executemany_fragments = {
        "source_key_backfill": "UPDATE sequential_rounds SET validation_source_key",
        "unit_key_backfill": "UPDATE sequential_units SET unit_key",
    }

    original_connect = sqlite3.connect
    with monkeypatch.context() as patch:
        if stage == "integrity_verification":
            original_verify = SQLiteKnowledgeStore.verify_integrity

            def fail_after_integrity(self):
                original_verify(self)
                raise sqlite3.OperationalError("injected integrity verification failure")

            patch.setattr(SQLiteKnowledgeStore, "verify_integrity", fail_after_integrity)
        else:
            def predicate(operation, sql):
                if stage in execute_fragments and operation == "execute":
                    return execute_fragments[stage] in sql
                if stage in executemany_fragments and operation == "executemany":
                    return executemany_fragments[stage] in sql
                if stage in {"alpha_family_migration", "evaluator_identity_migration"}:
                    return (
                        operation == "execute"
                        and "INSERT INTO metadata(key,value)" in sql
                        and execute_fragments[stage] in sql
                    )
                return False

            _FailingMigrationConnection.failure_predicate = predicate

            def connect_with_fault(*args, **kwargs):
                kwargs["factory"] = _FailingMigrationConnection
                return original_connect(*args, **kwargs)

            patch.setattr(sqlite3, "connect", connect_with_fault)

        with pytest.raises(sqlite3.OperationalError, match="injected"):
            if stage in {"legacy_table_creation", "initial_root_creation"}:
                SQLiteKnowledgeStore(database, {})
            else:
                SQLiteKnowledgeStore(database)

    _FailingMigrationConnection.failure_predicate = None
    assert _database_snapshot(database) == before
    # A separate connection must be able to reopen the unchanged file.
    with sqlite3.connect(database) as reopened:
        assert reopened.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("failing_pragma", ["PRAGMA journal_mode=WAL", "PRAGMA synchronous=FULL"])
def test_post_commit_constructor_failure_closes_connection_without_undoing_migration(
    tmp_path, monkeypatch, failing_pragma
):
    database = tmp_path / "post-commit-cleanup.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    original_connect = sqlite3.connect

    class CloseTrackingConnection(sqlite3.Connection):
        was_closed = False

        def execute(self, sql, parameters=()):
            if sql.strip().upper() == failing_pragma.upper():
                raise sqlite3.OperationalError("injected post-commit setup failure")
            return super().execute(sql, parameters)

        def close(self):
            type(self).was_closed = True
            return super().close()

    def connect_tracking(*args, **kwargs):
        kwargs["factory"] = CloseTrackingConnection
        return original_connect(*args, **kwargs)

    CloseTrackingConnection.was_closed = False
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect_tracking)
        with pytest.raises(sqlite3.OperationalError, match="post-commit"):
            SQLiteKnowledgeStore(database)

    assert CloseTrackingConnection.was_closed
    # The schema transaction already committed before WAL/synchronous setup.
    # A later connection can reopen the fully migrated, integrity-valid DB.
    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.verify_integrity()


@pytest.mark.parametrize(
    "first,second",
    [
        ("Alpha-Source", "alpha-source"),
        (" source ", "source"),
        ("Café-Source", "Cafe\u0301-Source"),
        ("Straße-Source", "STRASSE-Source"),
        ("ΟΣ-Source", "ος-source"),
        ("İ-Source", "i\u0307-source"),
        ("I-Source", "i-source"),
    ],
)
@pytest.mark.parametrize("identity_kind", ["source", "unit"])
def test_unicode_and_ascii_canonical_equivalences_are_rejected_by_reservation(
    tmp_path, first, second, identity_kind
):
    database = tmp_path / f"canonical-{identity_kind}-{hashlib.sha256(first.encode()).hexdigest()[:8]}.sqlite"
    with SQLiteKnowledgeStore(database, {}) as store:
        evaluator = hashlib.sha256(b"unicode-evaluator").hexdigest()
        engine = hashlib.sha256(b"unicode-engine").hexdigest()
        decision_config = {
            "confidence_method": "hoeffding",
            "confidence_z": 1.645,
            "retention_weight": 1.0,
            "retention_budget": 0.1,
            "future_gain_bounds": (0.0, 1.0),
            "old_task_damage_bounds": (0.0, 0.2),
        }

        def reserve(source, future_unit, suffix):
            return store.reserve_sequential_round(
                candidate_digest=hashlib.sha256(suffix.encode()).hexdigest(),
                evaluator_digest=evaluator,
                engine_config_digest=engine,
                validation_source_id=source,
                expected_version=0,
                sample_units=(
                    (future_unit, "future_gain"),
                    (f"old-unit-{suffix}", "old_task_damage"),
                ),
                decision_config=decision_config,
            )

        if identity_kind == "source":
            reserve(first, "future-unit-one", "first")
            with pytest.raises(ValueError, match="already been consumed"):
                reserve(second, "future-unit-two", "second")
        else:
            reserve("source-one", first, "first")
            with pytest.raises(ValueError, match="already been consumed"):
                reserve("source-two", second, "second")
        assert store.verify_integrity()


def test_verify_integrity_rejects_index_definition_changed_after_open(tmp_path):
    database = tmp_path / "tampered-index-definition.sqlite"
    with SQLiteKnowledgeStore(database, {}):
        pass
    with SQLiteKnowledgeStore(database) as store:
        with sqlite3.connect(database) as db:
            db.execute("DROP INDEX idx_sequential_rounds_source_key")
            db.execute(
                "CREATE INDEX idx_sequential_rounds_source_key "
                "ON sequential_rounds(validation_source_id)"
            )
        with pytest.raises(RuntimeError, match="canonical replay index"):
            store.verify_integrity()


def test_process_termination_mid_migration_restores_pre_migration_database(tmp_path):
    database = tmp_path / "crash-during-migration.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    before = _database_snapshot(database)
    script = r'''
import os
import sqlite3
import sys
from rid.lkr.sqlite_store import SQLiteKnowledgeStore

real_connect = sqlite3.connect

class CrashConnection(sqlite3.Connection):
    def execute(self, sql, parameters=()):
        result = super().execute(sql, parameters)
        if "ADD COLUMN protocol_version" in sql:
            os._exit(73)
        return result

def crash_connect(*args, **kwargs):
    kwargs["factory"] = CrashConnection
    return real_connect(*args, **kwargs)

sqlite3.connect = crash_connect
SQLiteKnowledgeStore(sys.argv[1])
'''
    completed = subprocess.run(
        [sys.executable, "-c", script, str(database)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 73, completed.stderr
    assert _database_snapshot(database) == before
    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.verify_integrity()


def test_migration_waits_for_an_existing_writer_then_completes(tmp_path):
    database = tmp_path / "migration-writer-contention.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    writer = sqlite3.connect(database, timeout=5, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    started = threading.Event()
    finished = threading.Event()
    errors = []

    def migrate():
        started.set()
        try:
            with SQLiteKnowledgeStore(database):
                pass
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    worker = threading.Thread(target=migrate)
    worker.start()
    assert started.wait(timeout=5)
    assert not finished.wait(timeout=0.1)
    writer.execute("ROLLBACK")
    writer.close()
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert not errors
    assert finished.is_set()
    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.verify_integrity()


def test_simultaneous_database_initialization_is_serialized(tmp_path):
    database = tmp_path / "simultaneous-initialization.sqlite"
    barrier = threading.Barrier(2)

    def initialize():
        barrier.wait(timeout=10)
        with SQLiteKnowledgeStore(database, {}) as store:
            return store.verify_integrity()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: initialize(), range(2)))
    assert results == [True, True]
    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.verify_integrity()


@pytest.mark.parametrize("failing_statement", ["PRAGMA foreign_keys=ON", "BEGIN IMMEDIATE"])
def test_pre_transaction_constructor_failure_closes_connection(
    tmp_path, monkeypatch, failing_statement
):
    database = tmp_path / "pre-transaction-cleanup.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    before = _database_snapshot(database)
    original_connect = sqlite3.connect

    class CloseTrackingConnection(sqlite3.Connection):
        was_closed = False

        def execute(self, sql, parameters=()):
            if sql.strip().upper() == failing_statement.upper():
                raise sqlite3.OperationalError("injected pre-transaction failure")
            return super().execute(sql, parameters)

        def close(self):
            type(self).was_closed = True
            return super().close()

    def connect_tracking(*args, **kwargs):
        kwargs["factory"] = CloseTrackingConnection
        return original_connect(*args, **kwargs)

    CloseTrackingConnection.was_closed = False
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect_tracking)
        with pytest.raises(sqlite3.OperationalError, match="pre-transaction"):
            SQLiteKnowledgeStore(database)

    assert CloseTrackingConnection.was_closed
    assert _database_snapshot(database) == before


def _reserve_from_separate_process(
    database, source_id, future_unit_id, suffix, start_event, result_queue
):
    start_event.wait(timeout=15)
    decision_config = {
        "confidence_method": "hoeffding",
        "confidence_z": 1.645,
        "retention_weight": 1.0,
        "retention_budget": 0.1,
        "future_gain_bounds": (0.0, 1.0),
        "old_task_damage_bounds": (0.0, 0.2),
    }
    try:
        with SQLiteKnowledgeStore(database) as store:
            store.reserve_sequential_round(
                candidate_digest=hashlib.sha256(suffix.encode()).hexdigest(),
                evaluator_digest=hashlib.sha256(b"process-evaluator").hexdigest(),
                engine_config_digest=hashlib.sha256(b"process-engine").hexdigest(),
                validation_source_id=source_id,
                expected_version=0,
                sample_units=(
                    (future_unit_id, "future_gain"),
                    (f"old-process-unit-{suffix}", "old_task_damage"),
                ),
                decision_config=decision_config,
            )
        result_queue.put(("accepted", suffix))
    except ValueError as exc:
        result_queue.put(("rejected", str(exc)))
    except BaseException as exc:
        result_queue.put(("error", repr(exc)))


@pytest.mark.parametrize("identity_kind", ["source", "unit"])
def test_separate_processes_cannot_reserve_canonical_equivalent_ids(
    tmp_path, identity_kind
):
    database = str(tmp_path / f"process-reservation-{identity_kind}.sqlite")
    with SQLiteKnowledgeStore(database, {}):
        pass
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    result_queue = context.Queue()
    if identity_kind == "source":
        first = ("Concurrent-Process-Source", "future-process-one", "one")
        second = ("concurrent-process-source", "future-process-two", "two")
    else:
        first = ("process-source-one", "Concurrent-Process-Unit", "one")
        second = ("process-source-two", "concurrent-process-unit", "two")
    processes = [
        context.Process(
            target=_reserve_from_separate_process,
            args=(database, *item, start_event, result_queue),
        )
        for item in (first, second)
    ]
    for process in processes:
        process.start()
    start_event.set()
    results = [result_queue.get(timeout=30) for _ in processes]
    for process in processes:
        process.join(timeout=30)
        assert not process.is_alive()
        assert process.exitcode == 0
    assert sorted(result[0] for result in results) == ["accepted", "rejected"]
    with SQLiteKnowledgeStore(database) as store:
        assert len(store.sequential_rounds) == 1
        assert store.verify_integrity()


def test_rollback_error_still_closes_connection_and_sqlite_reverts_on_close(
    tmp_path, monkeypatch
):
    database = tmp_path / "rollback-error-cleanup.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    before = _database_snapshot(database)
    original_connect = sqlite3.connect

    class RollbackFailingConnection(sqlite3.Connection):
        was_closed = False

        def execute(self, sql, parameters=()):
            normalized = sql.strip().upper()
            if "ADD COLUMN PROTOCOL_VERSION" in normalized:
                raise sqlite3.OperationalError("injected migration failure")
            if normalized == "ROLLBACK":
                raise sqlite3.OperationalError("injected rollback failure")
            return super().execute(sql, parameters)

        def close(self):
            type(self).was_closed = True
            return super().close()

    def connect_tracking(*args, **kwargs):
        kwargs["factory"] = RollbackFailingConnection
        return original_connect(*args, **kwargs)

    RollbackFailingConnection.was_closed = False
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect_tracking)
        with pytest.raises(sqlite3.OperationalError, match="migration failure"):
            SQLiteKnowledgeStore(database)

    assert RollbackFailingConnection.was_closed
    assert _database_snapshot(database) == before


def test_migration_commit_waits_for_existing_reader_to_finish(tmp_path, monkeypatch):
    database = tmp_path / "migration-reader-contention.sqlite"
    _legacy_database(database, collision=None, has_alpha_columns=True)
    reader = sqlite3.connect(database, timeout=5, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM sequential_rounds").fetchall()

    integrity_finished = threading.Event()
    migration_finished = threading.Event()
    errors = []
    original_verify = SQLiteKnowledgeStore.verify_integrity

    def signal_integrity_complete(self):
        result = original_verify(self)
        integrity_finished.set()
        return result

    monkeypatch.setattr(
        SQLiteKnowledgeStore, "verify_integrity", signal_integrity_complete
    )

    def migrate():
        try:
            with SQLiteKnowledgeStore(database):
                pass
        except BaseException as exc:
            errors.append(exc)
        finally:
            migration_finished.set()

    worker = threading.Thread(target=migrate)
    worker.start()
    assert integrity_finished.wait(timeout=5)
    # DDL and validation have run in the write transaction; COMMIT cannot
    # finish until the existing reader releases its shared lock.
    assert not migration_finished.wait(timeout=0.1)
    reader.execute("COMMIT")
    reader.close()
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert not errors
    assert migration_finished.is_set()
    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.verify_integrity()


def test_reservation_opening_during_migration_waits_for_migration_commit(
    tmp_path, monkeypatch
):
    database = tmp_path / "reservation-during-migration.sqlite"
    with SQLiteKnowledgeStore(database, {}):
        pass

    migration_held = threading.Event()
    release_migration = threading.Event()
    reservation_started = threading.Event()
    reservation_finished = threading.Event()
    errors = []
    original_migrate = SQLiteKnowledgeStore._migrate_sequential_identifier_keys

    def pause_after_key_migration(self):
        result = original_migrate(self)
        if threading.current_thread().name == "migration-holder":
            migration_held.set()
            if not release_migration.wait(timeout=10):
                raise TimeoutError("test did not release migration transaction")
        return result

    monkeypatch.setattr(
        SQLiteKnowledgeStore,
        "_migrate_sequential_identifier_keys",
        pause_after_key_migration,
    )

    def migrate():
        try:
            with SQLiteKnowledgeStore(database):
                pass
        except BaseException as exc:
            errors.append(exc)

    def reserve():
        reservation_started.set()
        decision_config = {
            "confidence_method": "hoeffding",
            "confidence_z": 1.645,
            "retention_weight": 1.0,
            "retention_budget": 0.1,
            "future_gain_bounds": (0.0, 1.0),
            "old_task_damage_bounds": (0.0, 0.2),
        }
        try:
            with SQLiteKnowledgeStore(database) as store:
                store.reserve_sequential_round(
                    candidate_digest=hashlib.sha256(b"during-migration").hexdigest(),
                    evaluator_digest=hashlib.sha256(b"migration-race-evaluator").hexdigest(),
                    engine_config_digest=hashlib.sha256(b"migration-race-engine").hexdigest(),
                    validation_source_id="migration-race-source",
                    expected_version=0,
                    sample_units=(
                        ("migration-race-future", "future_gain"),
                        ("migration-race-old", "old_task_damage"),
                    ),
                    decision_config=decision_config,
                )
        except BaseException as exc:
            errors.append(exc)
        finally:
            reservation_finished.set()

    migration_thread = threading.Thread(
        target=migrate, name="migration-holder"
    )
    migration_thread.start()
    assert migration_held.wait(timeout=5)

    reservation_thread = threading.Thread(target=reserve, name="reservation-waiter")
    reservation_thread.start()
    assert reservation_started.wait(timeout=5)
    assert not reservation_finished.wait(timeout=0.1)

    release_migration.set()
    migration_thread.join(timeout=10)
    reservation_thread.join(timeout=10)
    assert not migration_thread.is_alive()
    assert not reservation_thread.is_alive()
    assert not errors
    assert reservation_finished.is_set()
    with SQLiteKnowledgeStore(database) as store:
        assert len(store.sequential_rounds) == 1
        assert store.verify_integrity()



def test_wal_mode_setup_retries_transient_database_lock(tmp_path, monkeypatch):
    database = tmp_path / "wal-pragma-transient-lock.sqlite"
    original_connect = sqlite3.connect
    state = {"injected": False}

    class OneTransientWalLock(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            if (
                sql.strip().upper() == "PRAGMA JOURNAL_MODE=WAL"
                and not state["injected"]
            ):
                state["injected"] = True
                raise sqlite3.OperationalError("database is locked")
            return super().execute(sql, parameters)

    def connect_with_transient_lock(*args, **kwargs):
        kwargs["factory"] = OneTransientWalLock
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect_with_transient_lock)
    with SQLiteKnowledgeStore(database, {}) as store:
        assert store.verify_integrity()

    assert state["injected"] is True
    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.verify_integrity()


def test_wal_mode_setup_does_not_retry_unrelated_operational_errors(
    tmp_path, monkeypatch
):
    database = tmp_path / "wal-pragma-unrelated-error.sqlite"
    original_connect = sqlite3.connect

    class UnrelatedWalFailure(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            if sql.strip().upper() == "PRAGMA JOURNAL_MODE=WAL":
                raise sqlite3.OperationalError("injected invalid pragma")
            return super().execute(sql, parameters)

    def connect_with_failure(*args, **kwargs):
        kwargs["factory"] = UnrelatedWalFailure
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect_with_failure)
    with pytest.raises(sqlite3.OperationalError, match="invalid pragma"):
        SQLiteKnowledgeStore(database, {})


def test_wal_lock_classifier_prefers_numeric_sqlite_error_codes():
    busy = sqlite3.OperationalError("database is busy")
    busy.sqlite_errorcode = getattr(sqlite3, "SQLITE_BUSY", 5) | (1 << 8)
    assert sqlite_store_module._is_sqlite_lock_error(busy)

    unrelated_with_misleading_text = sqlite3.OperationalError(
        "database is locked by an unrelated application error"
    )
    unrelated_with_misleading_text.sqlite_errorcode = getattr(sqlite3, "SQLITE_CONSTRAINT", 19)
    assert not sqlite_store_module._is_sqlite_lock_error(
        unrelated_with_misleading_text
    )


def test_wal_lock_classifier_uses_message_only_without_numeric_code():
    class LegacyOperationalError:
        def __str__(self):
            return "database is locked"

    assert sqlite_store_module._is_sqlite_lock_error(LegacyOperationalError())


def test_wal_retry_deadline_exhaustion_closes_connection(
    tmp_path, monkeypatch
):
    database = tmp_path / "wal-retry-exhaustion.sqlite"
    original_connect = sqlite3.connect

    class AlwaysLockedWalConnection(sqlite3.Connection):
        was_closed = False

        def execute(self, sql, parameters=()):
            if sql.strip().upper() == "PRAGMA JOURNAL_MODE=WAL":
                error = sqlite3.OperationalError("database is locked")
                error.sqlite_errorcode = getattr(sqlite3, "SQLITE_BUSY", 5)
                raise error
            return super().execute(sql, parameters)

        def close(self):
            type(self).was_closed = True
            return super().close()

    def connect_tracking(*args, **kwargs):
        kwargs["factory"] = AlwaysLockedWalConnection
        return original_connect(*args, **kwargs)

    AlwaysLockedWalConnection.was_closed = False
    monkeypatch.setattr(sqlite3, "connect", connect_tracking)
    monkeypatch.setattr(
        sqlite_store_module, "_WAL_MODE_RETRY_TIMEOUT_SECONDS", 0.025
    )
    monkeypatch.setattr(
        sqlite_store_module, "_WAL_MODE_RETRY_SLEEP_SECONDS", 0.005
    )

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        SQLiteKnowledgeStore(database, {})

    assert AlwaysLockedWalConnection.was_closed


def test_concurrent_initializers_synchronize_at_wal_setup_boundary(
    tmp_path, monkeypatch
):
    database = tmp_path / "synchronized-wal-boundary.sqlite"
    original_connect = sqlite3.connect
    wal_boundary = threading.Barrier(2)
    injection_lock = threading.Lock()
    state = {"injected": False, "participants": 0}

    class SynchronizedWalConnection(sqlite3.Connection):
        first_wal_attempt = True

        def execute(self, sql, parameters=()):
            if sql.strip().upper() == "PRAGMA JOURNAL_MODE=WAL":
                if self.first_wal_attempt:
                    self.first_wal_attempt = False
                    with injection_lock:
                        synchronize = state["participants"] < 2
                        if synchronize:
                            state["participants"] += 1
                    if synchronize:
                        wal_boundary.wait(timeout=5)
                        with injection_lock:
                            if not state["injected"]:
                                state["injected"] = True
                                error = sqlite3.OperationalError("database is locked")
                                error.sqlite_errorcode = getattr(sqlite3, "SQLITE_BUSY", 5)
                                raise error
            return super().execute(sql, parameters)

    def connect_synchronized(*args, **kwargs):
        kwargs["factory"] = SynchronizedWalConnection
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect_synchronized)

    def initialize():
        with SQLiteKnowledgeStore(database, {}) as store:
            return store.verify_integrity()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(lambda _: initialize(), range(2))) == [True, True]

    assert state["injected"] is True
    with SQLiteKnowledgeStore(database) as reopened:
        assert reopened.verify_integrity()
