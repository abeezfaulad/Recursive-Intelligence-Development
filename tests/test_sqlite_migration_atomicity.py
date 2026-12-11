"""Regression tests for atomic upgrades of legacy sequential SQLite ledgers."""

import hashlib
import math
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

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
            tables[name] = tuple(
                db.execute(f"SELECT * FROM {quoted} ORDER BY rowid").fetchall()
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
