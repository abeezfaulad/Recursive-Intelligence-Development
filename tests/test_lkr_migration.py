"""Read-only SQLite import and atomic PostgreSQL migration tests."""
from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from rid.lkr.migrate import migrate_sqlite_to_postgres
from rid.lkr import PostgresKnowledgeStore
from tests.pg_helpers import (
    postgres_test_dsn,
    register_test_schema,
    schema_for_test_key,
)


def _digest(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _make_source(path, *, corrupt=False, canonical_collision=False):
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.executescript(
        """
        CREATE TABLE versions(
            version INTEGER PRIMARY KEY,
            parent_version INTEGER,
            change_id TEXT NOT NULL,
            state_json TEXT NOT NULL,
            checksum TEXT NOT NULL,
            FOREIGN KEY(parent_version) REFERENCES versions(version)
        );
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE sequential_rounds(
            round_index INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_digest TEXT NOT NULL,
            evaluator_digest TEXT NOT NULL,
            validation_source_id TEXT NOT NULL UNIQUE,
            expected_version INTEGER NOT NULL,
            familywise_alpha REAL,
            per_claim_alpha REAL,
            committed_version INTEGER,
            protocol_version INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK(status IN ('reserved','committed','abstained'))
        );
        CREATE TABLE sequential_units(
            unit_id TEXT PRIMARY KEY,
            round_index INTEGER NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('future_gain','old_task_damage')),
            FOREIGN KEY(round_index) REFERENCES sequential_rounds(round_index)
        );
        """
    )
    initial = '{"knowledge":{"depth":1}}'
    updated = '{"knowledge":{"depth":2}}'
    connection.execute(
        "INSERT INTO versions VALUES(0,NULL,'initial',?,?)",
        (initial, _digest(initial)),
    )
    connection.execute(
        "INSERT INTO versions VALUES(1,0,'second',?,?)",
        (updated, "0" * 64 if corrupt else _digest(updated)),
    )
    evaluator = _digest("evaluator")
    engine = _digest("engine")
    connection.executemany(
        "INSERT INTO metadata(key,value) VALUES(?,?)",
        [
            ("current_version", "1"),
            ("sequential_evaluator_digest", evaluator),
            ("sequential_engine_config_digest", engine),
        ],
    )
    connection.execute(
        """INSERT INTO sequential_rounds(
               candidate_digest,evaluator_digest,validation_source_id,expected_version,
               familywise_alpha,per_claim_alpha,committed_version,protocol_version,status
           ) VALUES(?,?,?,?,NULL,NULL,NULL,0,'reserved')""",
        (_digest("candidate"), evaluator, "Validation-Source", 1),
    )
    connection.execute(
        "INSERT INTO sequential_units VALUES(1,1,'future_gain')"
    )
    connection.execute(
        "INSERT INTO sequential_units VALUES(2,1,'old_task_damage')"
    )
    if canonical_collision:
        connection.execute(
            "INSERT INTO sequential_units VALUES(3,1,'future_gain')"
        )
        connection.execute(
            "INSERT INTO sequential_units VALUES(4,1,'old_task_damage')"
        )
        connection.execute(
            "UPDATE sequential_units SET unit_id='Café-Unit' WHERE unit_id='1'"
        )
        connection.execute(
            "UPDATE sequential_units SET unit_id='Cafe\u0301-Unit' WHERE unit_id='3'"
        )
    connection.commit()
    connection.close()



def _promote_fixture_round_to_protocol_v1(connection):
    from rid.lkr import PostgresKnowledgeStore

    configuration = {
        "confidence_method": "hoeffding",
        "confidence_z": 1.96,
        "retention_weight": 1.0,
        "retention_budget": 0.0,
        "future_gain_bounds": (0.0, 1.0),
        "old_task_damage_bounds": (0.0, 1.0),
    }
    digest, payload = PostgresKnowledgeStore._sequential_decision_config_fingerprint(
        configuration
    )
    connection.execute(
        "UPDATE sequential_rounds SET protocol_version=1 WHERE round_index=1"
    )
    connection.executemany(
        "INSERT INTO metadata(key,value) VALUES(?,?)",
        [
            ("sequential_decision_config:1", digest),
            ("sequential_decision_config_payload:1", payload),
        ],
    )

def test_migration_preserves_versions_metadata_and_sequential_history(tmp_path):
    source = tmp_path / "legacy.sqlite3"
    _make_source(source)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    schema = schema_for_test_key(tmp_path / "migration-target")
    register_test_schema(schema)

    result = migrate_sqlite_to_postgres(
        source, postgres_test_dsn(), schema=schema
    )
    assert result == {
        "source": str(source),
        "versions": 2,
        "sequential_rounds": 1,
        "sequential_units": 2,
        "metadata_entries": 3,
        "current_version": 1,
        "integrity_verified": True,
    }
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before

    with PostgresKnowledgeStore(postgres_test_dsn(), schema=schema) as target:
        assert target.current.version == 1
        assert target.current.state == {"knowledge": {"depth": 2}}
        assert [item.version for item in target.history] == [0, 1]
        assert target._db.execute(
            "SELECT nextval(pg_get_serial_sequence('sequential_rounds','round_index'))"
        ).fetchone()[0] == 2
        assert target.sequential_rounds[0]["validation_source_id"] == "Validation-Source"
        assert {item["role"] for item in target.sequential_units} == {
            "future_gain", "old_task_damage"
        }
        assert target.verify_integrity()


def test_migration_accepts_legacy_sequential_schema_without_new_columns(tmp_path):
    source = tmp_path / "legacy-pre-alpha.sqlite3"
    connection = sqlite3.connect(source)
    connection.execute("PRAGMA foreign_keys=ON")
    initial = '{"legacy":true}'
    connection.executescript(
        """
        CREATE TABLE versions(
            version INTEGER PRIMARY KEY,
            parent_version INTEGER,
            change_id TEXT NOT NULL,
            state_json TEXT NOT NULL,
            checksum TEXT NOT NULL,
            FOREIGN KEY(parent_version) REFERENCES versions(version)
        );
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE sequential_rounds(
            round_index INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_digest TEXT NOT NULL,
            evaluator_digest TEXT NOT NULL,
            validation_source_id TEXT NOT NULL UNIQUE,
            expected_version INTEGER NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('reserved','committed','abstained'))
        );
        CREATE TABLE sequential_units(
            unit_id TEXT PRIMARY KEY,
            round_index INTEGER NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('future_gain','old_task_damage')),
            FOREIGN KEY(round_index) REFERENCES sequential_rounds(round_index)
        );
        """
    )
    evaluator_digest = _digest("legacy-evaluator")
    engine_digest = _digest("legacy-engine")
    connection.execute(
        "INSERT INTO versions VALUES(0,NULL,'initial',?,?)",
        (initial, _digest(initial)),
    )
    connection.executemany(
        "INSERT INTO metadata(key,value) VALUES(?,?)",
        [
            ("current_version", "0"),
            ("sequential_evaluator_digest", evaluator_digest),
            ("sequential_engine_config_digest", engine_digest),
        ],
    )
    connection.execute(
        """INSERT INTO sequential_rounds(
               candidate_digest,evaluator_digest,validation_source_id,
               expected_version,status
           ) VALUES(?,?,?,?, 'reserved')""",
        (_digest("legacy-candidate"), evaluator_digest, "Legacy-Source", 0),
    )
    connection.executemany(
        "INSERT INTO sequential_units(unit_id,round_index,role) VALUES(?,1,?)",
        [
            ("Legacy-Future-Unit", "future_gain"),
            ("Legacy-Old-Unit", "old_task_damage"),
        ],
    )
    connection.commit()
    connection.close()

    schema = schema_for_test_key(tmp_path / "legacy-schema-target")
    register_test_schema(schema)
    result = migrate_sqlite_to_postgres(
        source, postgres_test_dsn(), schema=schema
    )
    assert result["versions"] == 1
    assert result["sequential_rounds"] == 1
    assert result["sequential_units"] == 2

    with PostgresKnowledgeStore(postgres_test_dsn(), schema=schema) as target:
        assert target.sequential_rounds[0]["validation_source_id"] == "Legacy-Source"
        assert target.sequential_rounds[0]["status"] == "reserved"
        assert target.sequential_units[0]["unit_id"] == "Legacy-Future-Unit"
        assert target.verify_integrity()
        protocol_version = target._db.execute(
            "SELECT protocol_version FROM sequential_rounds WHERE round_index=1"
        ).fetchone()[0]
        assert protocol_version == 0




def test_migration_reads_committed_sqlite_wal_snapshot_without_mutating_source(tmp_path):
    source = tmp_path / "legacy-wal.sqlite3"
    _make_source(source)
    writer = sqlite3.connect(source)
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
        state = '{"knowledge":{"depth":3}}'
        writer.execute(
            "INSERT INTO versions VALUES(2,1,'wal-commit',?,?)",
            (state, _digest(state)),
        )
        writer.execute(
            "UPDATE metadata SET value='2' WHERE key='current_version'"
        )
        writer.commit()

        main_file_before = hashlib.sha256(source.read_bytes()).hexdigest()
        schema = schema_for_test_key(tmp_path / "wal-migration-target")
        register_test_schema(schema)
        result = migrate_sqlite_to_postgres(
            source, postgres_test_dsn(), schema=schema
        )

        assert result["versions"] == 3
        assert result["current_version"] == 2
        assert hashlib.sha256(source.read_bytes()).hexdigest() == main_file_before
        assert writer.execute(
            "SELECT value FROM metadata WHERE key='current_version'"
        ).fetchone()[0] == "2"

        with PostgresKnowledgeStore(postgres_test_dsn(), schema=schema) as target:
            assert target.current.version == 2
            assert target.current.state == {"knowledge": {"depth": 3}}
            assert [item.version for item in target.history] == [0, 1, 2]
            assert target.verify_integrity()
    finally:
        writer.close()




def test_row_level_migration_mismatch_rolls_back_all_target_rows(tmp_path, monkeypatch):
    import importlib

    source = tmp_path / "row-mismatch.sqlite3"
    _make_source(source)
    schema = schema_for_test_key(tmp_path / "row-mismatch-target")
    register_test_schema(schema)

    migration_module = importlib.import_module("rid.lkr.migrate")
    original_executemany = migration_module._executemany

    def tamper_after_version_copy(connection, query, parameters):
        original_executemany(connection, query, parameters)
        if query.startswith("INSERT INTO versions"):
            # A non-empty change_id remains semantically valid, so only the
            # exact row-for-row import comparison catches this alteration.
            connection.execute(
                "UPDATE versions SET change_id=%s WHERE version=0",
                ("tampered-root",),
            )

    monkeypatch.setattr(
        migration_module, "_executemany", tamper_after_version_copy
    )
    with pytest.raises(RuntimeError, match="row-level mismatch"):
        migrate_sqlite_to_postgres(
            source, postgres_test_dsn(), schema=schema
        )

    # The exact comparison is inside the import transaction. On failure all
    # data writes must roll back, leaving the schema empty and reusable.
    with PostgresKnowledgeStore(
        postgres_test_dsn(), {"after_rollback": True}, schema=schema
    ) as target:
        assert target.current.version == 0
        assert target.current.state == {"after_rollback": True}
        assert len(target.history) == 1
        # The sequence restart was part of the failed import transaction too.
        assert target._db.execute(
            "SELECT nextval(pg_get_serial_sequence('sequential_rounds','round_index'))"
        ).fetchone()[0] == 1
        assert target.sequential_rounds == ()
        assert target.sequential_units == ()
        assert target.verify_integrity()


def test_migration_rejects_nonempty_target_without_overwriting_it(tmp_path):
    source = tmp_path / "legacy-nonempty-target.sqlite3"
    _make_source(source)
    schema = schema_for_test_key(tmp_path / "nonempty-target")
    register_test_schema(schema)
    with PostgresKnowledgeStore(postgres_test_dsn(), {"preserve": True}, schema=schema) as target:
        with pytest.raises(ValueError, match="not empty"):
            migrate_sqlite_to_postgres(source, postgres_test_dsn(), schema=schema)
        assert target.current.state == {"preserve": True}
        assert len(target.history) == 1


def test_migration_rejects_corrupt_source_before_opening_destination(tmp_path):
    source = tmp_path / "corrupt-source.sqlite3"
    _make_source(source, corrupt=True)
    schema = schema_for_test_key(tmp_path / "corrupt-destination")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        migrate_sqlite_to_postgres(source, postgres_test_dsn(), schema=schema)


def test_migration_rejects_canonical_unit_collisions(tmp_path):
    source = tmp_path / "colliding-source.sqlite3"
    _make_source(source, canonical_collision=True)
    schema = schema_for_test_key(tmp_path / "colliding-destination")
    with pytest.raises(RuntimeError, match="colliding canonical"):
        migrate_sqlite_to_postgres(source, postgres_test_dsn(), schema=schema)


def test_migrated_reserved_round_uses_canonical_unit_keys(tmp_path):
    source = tmp_path / "legacy-mixed-case-units.sqlite3"
    _make_source(source)
    connection = sqlite3.connect(source)
    connection.execute(
        "UPDATE sequential_units SET unit_id='Future-Gain-Unit' WHERE unit_id='1'"
    )
    connection.execute(
        "UPDATE sequential_units SET unit_id='Old-Task-Unit' WHERE unit_id='2'"
    )
    connection.commit()
    connection.close()

    schema = schema_for_test_key(tmp_path / "mixed-case-unit-target")
    register_test_schema(schema)
    migrate_sqlite_to_postgres(source, postgres_test_dsn(), schema=schema)

    with PostgresKnowledgeStore(postgres_test_dsn(), schema=schema) as target:
        # Keep original IDs for auditability, but compare replay identity using
        # the canonical key stored alongside each original ID.
        assert {item["unit_id"] for item in target.sequential_units} == {
            "Future-Gain-Unit", "Old-Task-Unit"
        }
        assert target._verify_reserved_units(
            1,
            [
                ("Future-Gain-Unit", "future_gain"),
                ("Old-Task-Unit", "old_task_damage"),
            ],
        ) == {"future_gain": 1, "old_task_damage": 1}


def test_protocol_v1_migration_rejects_missing_sequential_units_table(tmp_path):
    source = tmp_path / "protocol-v1-no-units-table.sqlite3"
    _make_source(source)
    connection = sqlite3.connect(source)
    connection.execute(
        "UPDATE sequential_rounds SET protocol_version=1 WHERE round_index=1"
    )
    connection.commit()
    connection.execute("DROP TABLE sequential_units")
    connection.commit()
    connection.close()

    schema = schema_for_test_key(tmp_path / "protocol-v1-no-units-target")
    register_test_schema(schema)
    with pytest.raises(RuntimeError, match="require the sequential_units table"):
        migrate_sqlite_to_postgres(source, postgres_test_dsn(), schema=schema)


@pytest.mark.parametrize(
    "roles",
    [
        ["future_gain"],
        ["old_task_damage"],
        ["future_gain", "old_task_damage", "unexpected"],
    ],
)
def test_protocol_v1_migration_rejects_incomplete_or_unexpected_sampling_roles(
    tmp_path, roles
):
    source = tmp_path / ("protocol-v1-bad-roles-" + str(len(roles)) + ".sqlite3")
    _make_source(source)
    connection = sqlite3.connect(source)
    _promote_fixture_round_to_protocol_v1(connection)
    connection.execute("DELETE FROM sequential_units")
    if "unexpected" in roles:
        # Simulate a malformed historical database whose CHECK constraint
        # was absent or bypassed; the importer must still validate its rows.
        connection.execute("PRAGMA ignore_check_constraints=ON")
    connection.executemany(
        "INSERT INTO sequential_units(unit_id,round_index,role) VALUES(?,1,?)",
        [(f"unit-{index}", role) for index, role in enumerate(roles)],
    )
    connection.commit()
    connection.close()

    schema = schema_for_test_key(tmp_path / ("protocol-v1-bad-target-" + str(len(roles))))
    register_test_schema(schema)
    with pytest.raises(RuntimeError, match="incomplete or invalid sampling-unit manifest"):
        migrate_sqlite_to_postgres(source, postgres_test_dsn(), schema=schema)


def test_protocol_v1_migration_accepts_multiple_units_per_sampling_role(tmp_path):
    source = tmp_path / "protocol-v1-multiple-units-per-role.sqlite3"
    _make_source(source)
    connection = sqlite3.connect(source)
    _promote_fixture_round_to_protocol_v1(connection)
    connection.executemany(
        "INSERT INTO sequential_units(unit_id,round_index,role) VALUES(?,1,?)",
        [
            ("future-gain-2", 1, "future_gain"),
            ("old-task-damage-2", 1, "old_task_damage"),
        ],
    )
    connection.commit()
    connection.close()

    schema = schema_for_test_key(tmp_path / "protocol-v1-multiple-units-target")
    register_test_schema(schema)
    result = migrate_sqlite_to_postgres(source, postgres_test_dsn(), schema=schema)
    assert result["sequential_units"] == 4

    with PostgresKnowledgeStore(postgres_test_dsn(), schema=schema) as target:
        assert {
            role: sum(unit["role"] == role for unit in target.sequential_units)
            for role in ("future_gain", "old_task_damage")
        } == {"future_gain": 2, "old_task_damage": 2}
        assert target.verify_integrity()


def test_postgres_integrity_rejects_protocol_v1_round_without_sampling_manifest(tmp_path):
    source = tmp_path / "protocol-v1-integrity.sqlite3"
    _make_source(source)
    connection = sqlite3.connect(source)
    _promote_fixture_round_to_protocol_v1(connection)
    # This fixture intentionally contains a complete manifest, then the
    # target is tampered with after migration to exercise destination audit.
    connection.commit()
    connection.close()

    schema = schema_for_test_key(tmp_path / "protocol-v1-integrity-target")
    register_test_schema(schema)
    migrate_sqlite_to_postgres(source, postgres_test_dsn(), schema=schema)
    with PostgresKnowledgeStore(postgres_test_dsn(), schema=schema) as target:
        target._db.execute("DELETE FROM sequential_units WHERE round_index=1")
        with pytest.raises(RuntimeError, match="incomplete protocol-v1 sampling-unit manifest"):
            target.verify_integrity()
