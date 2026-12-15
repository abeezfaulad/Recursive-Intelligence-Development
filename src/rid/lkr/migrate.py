"""One-time, read-only SQLite-to-PostgreSQL LKR migration utility.

SQLite remains referenced here only as a legacy import format. RID does not
ship or expose a SQLite persistence backend.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .postgres_store import (
    PostgresKnowledgeStore,
    _canonical,
    _canonical_sequential_identifier,
    _checksum,
)


def _executemany(connection, query, parameters) -> None:
    with connection.cursor() as cursor:
        cursor.executemany(query, parameters)


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}


def _read_snapshot(source: Path, *, max_state_bytes: int | None) -> dict[str, Any]:
    if not source.is_file():
        raise FileNotFoundError(source)
    uri = source.resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA query_only=ON")
        # Hold one SQLite read snapshot for the entire export. A concurrent
        # writer may continue, but every exported table is from the same
        # committed source state.
        db.execute("BEGIN")
        integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(f"SQLite source integrity check failed: {integrity}")
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise RuntimeError("SQLite source contains foreign-key violations")

        tables = {
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        required = {"versions", "metadata"}
        if not required.issubset(tables):
            raise RuntimeError("SQLite source is missing required LKR tables")

        versions = [
            tuple(row)
            for row in db.execute(
                "SELECT version,parent_version,change_id,state_json,checksum "
                "FROM versions ORDER BY version"
            )
        ]
        metadata = [
            tuple(row)
            for row in db.execute("SELECT key,value FROM metadata ORDER BY key")
        ]
        metadata_map = dict(metadata)
        if len(metadata_map) != len(metadata):
            raise RuntimeError("SQLite source metadata contains duplicate keys")

        known = {row[0] for row in versions}
        if not versions or versions[0][0] != 0 or versions[0][1] is not None:
            raise RuntimeError("SQLite source has no valid initial root version")
        for version, parent, change_id, payload, digest in versions:
            if _checksum(payload) != digest:
                raise RuntimeError(f"SQLite source checksum mismatch for version {version}")
            if max_state_bytes is not None and len(payload.encode("utf-8")) > max_state_bytes:
                raise ValueError(
                    f"version {version} exceeds max_state_bytes; "
                    "raise the limit explicitly to preserve this database"
                )
            try:
                state = json.loads(payload)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"SQLite version {version} contains invalid JSON") from exc
            if not isinstance(state, dict) or _canonical(state) != payload:
                raise RuntimeError(
                    f"SQLite version {version} is not a canonical JSON object"
                )
            if version and (parent not in known or parent >= version):
                raise RuntimeError(f"SQLite version {version} has an invalid parent")
            if not isinstance(change_id, str) or not change_id:
                raise RuntimeError(f"SQLite version {version} has an invalid change_id")

        current = metadata_map.get("current_version")
        if current is None or not current.isdecimal() or int(current) not in known:
            raise RuntimeError("SQLite current_version metadata is missing or invalid")

        # Accept older schemas that predate canonical-key and later alpha columns.
        if "sequential_rounds" in tables:
            round_columns = _columns(db, "sequential_rounds")
            required_round_columns = {
                "round_index", "candidate_digest", "evaluator_digest",
                "validation_source_id", "expected_version", "status",
            }
            if not required_round_columns.issubset(round_columns):
                raise RuntimeError("SQLite sequential_rounds schema is incomplete")
            selected_rounds = []
            for name, default in (
                ("round_index", None),
                ("candidate_digest", None),
                ("evaluator_digest", None),
                ("validation_source_id", None),
                ("expected_version", None),
                ("familywise_alpha", None),
                ("per_claim_alpha", None),
                ("committed_version", None),
                ("protocol_version", 0),
                ("status", None),
            ):
                if name in round_columns:
                    selected_rounds.append(name)
                else:
                    # SQL uses NULL, not Python's "None" token, for
                    # pre-alpha/pre-protocol legacy schemas.
                    sql_default = "NULL" if default is None else str(default)
                    selected_rounds.append(f"{sql_default} AS {name}")
            rounds = [
                tuple(row)
                for row in db.execute(
                    "SELECT " + ",".join(selected_rounds)
                    + " FROM sequential_rounds ORDER BY round_index"
                )
            ]
            # Keep raw identifiers intact and derive the normalized uniqueness key.
            source_keys: dict[str, str] = {}
            normalized_rounds = []
            for row in rounds:
                item = dict(zip(
                    ("round_index","candidate_digest","evaluator_digest",
                     "validation_source_id","expected_version","familywise_alpha",
                     "per_claim_alpha","committed_version","protocol_version","status"),
                    row,
                ))
                raw = item["validation_source_id"]
                key = _canonical_sequential_identifier(raw, "validation source")
                if key in source_keys:
                    raise RuntimeError(
                        "SQLite source contains colliding canonical validation source IDs"
                    )
                source_keys[key] = raw
                if "validation_source_key" in round_columns:
                    stored = db.execute(
                        "SELECT validation_source_key FROM sequential_rounds WHERE round_index=?",
                        (item["round_index"],),
                    ).fetchone()[0]
                    if stored is not None and stored != key:
                        raise RuntimeError("SQLite canonical validation-source key is inconsistent")
                item["validation_source_key"] = key
                normalized_rounds.append(item)
        else:
            normalized_rounds = []

        protocol_v1_rounds = {
            row["round_index"]
            for row in normalized_rounds
            if row["protocol_version"] == 1
        }
        if protocol_v1_rounds and "sequential_units" not in tables:
            raise RuntimeError(
                "SQLite protocol-v1 sequential rounds require the sequential_units table"
            )

        if "sequential_units" in tables:
            unit_columns = _columns(db, "sequential_units")
            if not {"unit_id", "round_index", "role"}.issubset(unit_columns):
                raise RuntimeError("SQLite sequential_units schema is incomplete")
            units = []
            unit_keys: dict[str, str] = {}
            for raw, round_index, role in db.execute(
                "SELECT unit_id,round_index,role FROM sequential_units ORDER BY round_index,unit_id"
            ):
                key = _canonical_sequential_identifier(raw, "sampling-unit identifier")
                if key in unit_keys:
                    raise RuntimeError("SQLite source contains colliding canonical sampling-unit IDs")
                unit_keys[key] = raw
                if "unit_key" in unit_columns:
                    stored = db.execute(
                        "SELECT unit_key FROM sequential_units WHERE unit_id=?", (raw,)
                    ).fetchone()[0]
                    if stored is not None and stored != key:
                        raise RuntimeError("SQLite canonical sampling-unit key is inconsistent")
                units.append((raw, key, round_index, role))
        else:
            units = []

        # Protocol-v1 rounds freeze a two-role sampling manifest. Reject
        # missing, duplicated, or unexpected roles rather than importing an
        # incomplete replay ledger. Protocol-v0 remains compatible with
        # genuinely older schemas and does not require this manifest.
        units_by_round: dict[int, list[str]] = {}
        for _raw, _key, round_index, role in units:
            units_by_round.setdefault(round_index, []).append(role)
        for round_index in protocol_v1_rounds:
            roles = units_by_round.get(round_index, [])
            if not {"future_gain", "old_task_damage"}.issubset(roles) or not set(roles).issubset({"future_gain", "old_task_damage"}):
                raise RuntimeError(
                    f"SQLite protocol-v1 sequential round {round_index} "
                    "has an incomplete or invalid sampling-unit manifest"
                )
        known_rounds = {row["round_index"] for row in normalized_rounds}
        orphaned_units = set(units_by_round) - known_rounds
        if orphaned_units:
            raise RuntimeError(
                "SQLite sequential_units contains records for missing rounds"
            )

        # Apply the same legacy metadata recovery as the original SQLite adapter.
        round_alphas = {
            float(row["familywise_alpha"])
            for row in normalized_rounds if row["familywise_alpha"] is not None
        }
        if len(round_alphas) > 1:
            raise RuntimeError("SQLite sequential ledger contains conflicting familywise alpha values")
        if "sequential_familywise_alpha" not in metadata_map and round_alphas:
            metadata_map["sequential_familywise_alpha"] = repr(next(iter(round_alphas)))
        evaluators = {row["evaluator_digest"] for row in normalized_rounds}
        if len(evaluators) > 1:
            raise RuntimeError("SQLite sequential ledger contains conflicting evaluator identities")
        if "sequential_evaluator_digest" not in metadata_map and evaluators:
            metadata_map["sequential_evaluator_digest"] = next(iter(evaluators))

        return {
            "versions": versions,
            "metadata": sorted(metadata_map.items()),
            "rounds": normalized_rounds,
            "units": units,
            "current_version": int(current),
        }
    finally:
        db.close()


def migrate_sqlite_to_postgres(
    source: str | Path,
    target_conninfo: str,
    *,
    max_state_bytes: int | None = 64 * 1024 * 1024,
    schema: str | None = None,
) -> dict[str, Any]:
    """Migrate one SQLite LKR database into an empty PostgreSQL store.

    The SQLite source is opened read-only and never altered. All PostgreSQL
    data rows are copied in one transaction. Existing/non-empty destinations
    are rejected rather than merged or overwritten. The target is integrity-
    checked before commit and rechecked after commit.
    """
    if max_state_bytes is not None and (
        isinstance(max_state_bytes, bool)
        or not isinstance(max_state_bytes, int)
        or max_state_bytes < 1
    ):
        raise ValueError("max_state_bytes must be a positive integer or None")
    source_path = Path(source)
    snapshot = _read_snapshot(source_path, max_state_bytes=max_state_bytes)

    with PostgresKnowledgeStore(
        target_conninfo,
        max_state_bytes=max_state_bytes,
        schema=schema,
        _allow_empty=True,
    ) as target:
        with target._db.transaction():
            # Reserve the entire empty destination for the import. A concurrent
            # application connection must not read or write half-imported rows.
            target._db.execute(
                "LOCK TABLE versions, metadata, sequential_rounds, sequential_units "
                "IN ACCESS EXCLUSIVE MODE"
            )
            counts = {
                table: target._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("versions", "metadata", "sequential_rounds", "sequential_units")
            }
            if any(counts.values()):
                raise ValueError(
                    "PostgreSQL destination is not empty; migration never merges or overwrites data"
                )

            _executemany(target._db, 
                "INSERT INTO versions(version,parent_version,change_id,state_json,checksum) "
                "VALUES(%s,%s,%s,%s,%s)",
                snapshot["versions"],
            )
            _executemany(target._db, 
                "INSERT INTO metadata(key,value) VALUES(%s,%s)",
                snapshot["metadata"],
            )
            for item in snapshot["rounds"]:
                target._db.execute(
                    """INSERT INTO sequential_rounds
                       (round_index,candidate_digest,evaluator_digest,validation_source_id,
                        validation_source_key,expected_version,familywise_alpha,per_claim_alpha,
                        committed_version,protocol_version,status)
                       OVERRIDING SYSTEM VALUE
                       VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    (
                        item["round_index"], item["candidate_digest"], item["evaluator_digest"],
                        item["validation_source_id"], item["validation_source_key"],
                        item["expected_version"], item["familywise_alpha"], item["per_claim_alpha"],
                        item["committed_version"], item["protocol_version"], item["status"],
                    ),
                )
            _executemany(target._db, 
                "INSERT INTO sequential_units(unit_id,unit_key,round_index,role) "
                "VALUES(%s,%s,%s,%s)",
                snapshot["units"],
            )
            sequence_next = max(
                (item["round_index"] for item in snapshot["rounds"]), default=0
            ) + 1
            # ALTER TABLE ... RESTART is transactional (unlike setval), so a
            # later row-verification failure cannot leave the identity sequence
            # advanced after the imported rows have been rolled back.
            target._db.execute(
                f"ALTER TABLE sequential_rounds ALTER COLUMN round_index RESTART WITH {sequence_next}"
            )
            target.verify_integrity()

            # Exact row comparison catches omissions, accidental coercions, and
            # altered metadata beyond the higher-level semantic integrity checks.
            target_versions = [
                tuple(row) for row in target._db.execute(
                    "SELECT version,parent_version,change_id,state_json,checksum FROM versions ORDER BY version"
                )
            ]
            target_metadata = [
                tuple(row) for row in target._db.execute(
                    "SELECT key,value FROM metadata ORDER BY key"
                )
            ]
            target_rounds = [
                tuple(row) for row in target._db.execute(
                    """SELECT round_index,candidate_digest,evaluator_digest,validation_source_id,
                              validation_source_key,expected_version,familywise_alpha,per_claim_alpha,
                              committed_version,protocol_version,status
                       FROM sequential_rounds ORDER BY round_index"""
                )
            ]
            target_units = [
                tuple(row) for row in target._db.execute(
                    "SELECT unit_id,unit_key,round_index,role FROM sequential_units ORDER BY round_index,unit_id"
                )
            ]
            expected_rounds = [
                tuple(item[name] for name in (
                    "round_index","candidate_digest","evaluator_digest","validation_source_id",
                    "validation_source_key","expected_version","familywise_alpha","per_claim_alpha",
                    "committed_version","protocol_version","status"
                ))
                for item in snapshot["rounds"]
            ]
            expected_rounds.sort(key=lambda row: row[0])
            if (
                target_versions != snapshot["versions"]
                or target_metadata != snapshot["metadata"]
                or target_rounds != expected_rounds
                or target_units != snapshot["units"]
            ):
                raise RuntimeError("PostgreSQL migration verification found a row-level mismatch")

        if not target.verify_integrity():
            raise RuntimeError("PostgreSQL destination integrity verification failed")



        return {
            "source": str(source_path),
            "versions": len(snapshot["versions"]),
            "sequential_rounds": len(snapshot["rounds"]),
            "sequential_units": len(snapshot["units"]),
            "metadata_entries": len(snapshot["metadata"]),
            "current_version": snapshot["current_version"],
            "integrity_verified": True,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite_database", type=Path)
    parser.add_argument(
        "--schema",
        help="optional PostgreSQL schema to isolate the migrated store",
    )
    parser.add_argument(
        "--max-state-mib",
        type=float,
        default=64.0,
        help="maximum per-version state size in MiB; use 0 for no limit",
    )
    args = parser.parse_args()
    target = os.environ.get("RID_POSTGRES_DSN")
    if not target:
        parser.error("set RID_POSTGRES_DSN to the target PostgreSQL connection string")
    if args.max_state_mib < 0:
        parser.error("--max-state-mib must be non-negative")
    limit = None if args.max_state_mib == 0 else int(args.max_state_mib * 1024 * 1024)
    result = migrate_sqlite_to_postgres(
        args.sqlite_database, target, max_state_bytes=limit, schema=args.schema
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
