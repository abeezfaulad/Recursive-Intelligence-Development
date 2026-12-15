"""PostgreSQL persistence adapter for RID's versioned knowledge repository."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Mapping

from rid.core.evaluation import (
    CandidateEvaluation,
    evaluate_candidate,
    validate_candidate_evaluation_decision,
)
from .store import KnowledgeVersion

def _canonical(value):
    if not isinstance(value, dict):
        raise TypeError("persisted state must be a dictionary")
    def check_keys(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise TypeError("all persisted mapping keys must be strings")
                check_keys(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check_keys(child)
    check_keys(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

def _checksum(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def _canonical_sequential_identifier(value, name):
    """Return the protocol identity for a source or sampling-unit identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    canonical = unicodedata.normalize("NFC", value.strip()).casefold()
    if not canonical:
        raise ValueError(f"{name} must remain non-empty after normalization")
    return canonical


class PostgresKnowledgeStore:
    """Versioned LKR state persisted transactionally in PostgreSQL.

    PostgreSQL is the sole supported persistent backend. State is canonical
    JSON with a SHA-256 checksum per immutable version. Writers serialize on
    the current-version metadata row and use explicit expected-version checks.
    Checksums detect accidental corruption; they are not an authenticity
    mechanism. The optional schema argument is useful for isolated deployments
    and test databases. Each store owns one long-lived PostgreSQL session;
    connect directly or use session-mode pooling. Transaction-pooling proxies
    are unsupported because initialization and schema routing rely on
    session-scoped advisory locks and search_path state.

    Args:
        conninfo: PostgreSQL libpq connection string or URI.
        initial_state: Required only when creating an empty knowledge store.
        max_state_bytes: Maximum canonical UTF-8 state size per version.
        schema: Optional existing/new PostgreSQL schema to isolate this store.
    """

    _SCHEMA_LOCK_ID = 5931890871994550852

    def __init__(
        self,
        conninfo: str,
        initial_state: Mapping[str, Any] | None = None,
        *,
        max_state_bytes: int | None = 64 * 1024 * 1024,
        schema: str | None = None,
        _allow_empty: bool = False,
    ):
        if not isinstance(conninfo, str) or not conninfo.strip():
            raise ValueError("conninfo must be a non-empty PostgreSQL connection string")
        if max_state_bytes is not None and (
            isinstance(max_state_bytes, bool)
            or not isinstance(max_state_bytes, int)
            or max_state_bytes < 1
        ):
            raise ValueError("max_state_bytes must be a positive integer or None")
        if initial_state is not None and not isinstance(initial_state, Mapping):
            raise TypeError("initial_state must be a mapping")
        if schema is not None and (
            not isinstance(schema, str)
            or re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema) is None
        ):
            raise ValueError("schema must be a lowercase PostgreSQL identifier")

        try:
            import psycopg
        except ImportError as exc:
            raise ImportError(
                "PostgreSQL storage requires the optional dependency; "
                "install it with: pip install 'ridpy[postgres]'"
            ) from exc

        self._psycopg = psycopg
        self.schema = schema
        self.max_state_bytes = max_state_bytes
        self._db = None
        try:
            # Acquire the session advisory lock before opening the repeatable-
            # read schema transaction. A transaction-scoped lock acquired as
            # the first SELECT would pin its snapshot before waiting, allowing
            # a second initializer to wake with stale catalog visibility.
            self.conninfo = conninfo
            self._db = psycopg.connect(conninfo, autocommit=True)
            self._db.execute("SELECT pg_advisory_lock(%s)", (self._SCHEMA_LOCK_ID,))
            if schema is not None:
                self._db.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
                self._db.execute(f'SET search_path TO "{schema}"')
            with self._db.transaction():
                self._db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                for statement in (
                    """CREATE TABLE IF NOT EXISTS versions(
                        version BIGINT PRIMARY KEY CHECK(version >= 0),
                        parent_version BIGINT NULL REFERENCES versions(version),
                        change_id TEXT NOT NULL,
                        state_json TEXT NOT NULL,
                        checksum TEXT NOT NULL
                    )""",
                    """CREATE TABLE IF NOT EXISTS metadata(
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )""",
                    """CREATE TABLE IF NOT EXISTS sequential_rounds(
                        round_index BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                        candidate_digest TEXT NOT NULL,
                        evaluator_digest TEXT NOT NULL,
                        validation_source_id TEXT NOT NULL UNIQUE,
                        expected_version BIGINT NOT NULL,
                        familywise_alpha DOUBLE PRECISION,
                        per_claim_alpha DOUBLE PRECISION,
                        committed_version BIGINT,
                        protocol_version INTEGER NOT NULL DEFAULT 0
                            CHECK(protocol_version IN (0, 1)),
                        status TEXT NOT NULL
                            CHECK(status IN ('reserved', 'committed', 'abstained'))
                    )""",
                    """CREATE TABLE IF NOT EXISTS sequential_units(
                        unit_id TEXT PRIMARY KEY,
                        round_index BIGINT NOT NULL REFERENCES sequential_rounds(round_index),
                        role TEXT NOT NULL CHECK(role IN ('future_gain', 'old_task_damage'))
                    )""",
                ):
                    self._db.execute(statement)
                self._db.execute(
                    "ALTER TABLE sequential_rounds ADD COLUMN IF NOT EXISTS familywise_alpha DOUBLE PRECISION"
                )
                self._db.execute(
                    "ALTER TABLE sequential_rounds ADD COLUMN IF NOT EXISTS per_claim_alpha DOUBLE PRECISION"
                )
                self._db.execute(
                    "ALTER TABLE sequential_rounds ADD COLUMN IF NOT EXISTS committed_version BIGINT"
                )
                self._db.execute(
                    "ALTER TABLE sequential_rounds ADD COLUMN IF NOT EXISTS protocol_version INTEGER NOT NULL DEFAULT 0"
                )
                self._db.execute(
                    "ALTER TABLE sequential_units ADD COLUMN IF NOT EXISTS unit_key TEXT"
                )
                self._migrate_sequential_alpha_family()
                self._migrate_sequential_evaluator_identity()
                self._migrate_sequential_identifier_keys()

                count = self._db.execute("SELECT COUNT(*) FROM versions").fetchone()[0]
                if count == 0 and initial_state is not None:
                    payload = _canonical(dict(initial_state))
                    self._check_payload_size(payload)
                    self._db.execute(
                        "INSERT INTO versions(version,parent_version,change_id,state_json,checksum) "
                        "VALUES(0,NULL,%s,%s,%s)",
                        ("initial", payload, _checksum(payload)),
                    )
                    self._db.execute(
                        "INSERT INTO metadata(key,value) VALUES('current_version','0') "
                        "ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value"
                    )
                elif count == 0 and not _allow_empty:
                    raise ValueError("initial_state required for a new database")
                elif count > 0 and initial_state is not None:
                    # Reopening an existing database must not silently discard
                    # a caller's proposed initial state.
                    pass

                if count > 0 or initial_state is not None:
                    self.verify_integrity()
            self._db.execute(
                "SELECT pg_advisory_unlock(%s)", (self._SCHEMA_LOCK_ID,)
            )
        except BaseException:
            if self._db is not None:
                try:
                    self._db.close()
                except BaseException:
                    pass
            raise

    def _migrate_sequential_identifier_keys(self):
        """Backfill canonical replay keys inside the schema transaction."""
        migrations = (
            ("sequential_rounds", "validation_source_id", "validation_source_key",
             "idx_sequential_rounds_source_key", "validation source", "round_index"),
            ("sequential_units", "unit_id", "unit_key",
             "idx_sequential_units_unit_key", "sampling unit", "unit_id"),
        )
        for table, raw_column, key_column, index_name, label, primary_key in migrations:
            self._db.execute(
                f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {key_column} TEXT"
            )
            rows = self._db.execute(
                f"SELECT {primary_key},{raw_column},{key_column} FROM {table} ORDER BY {primary_key}"
            ).fetchall()
            seen = {}
            for row_id, raw_value, stored_key in rows:
                try:
                    canonical = _canonical_sequential_identifier(raw_value, label)
                except ValueError as exc:
                    raise RuntimeError(
                        f"legacy {label} identifier is invalid; refusing migration"
                    ) from exc
                if canonical in seen:
                    raise RuntimeError(
                        f"legacy {label} canonical identifier collision: "
                        f"{seen[canonical]!r} and {raw_value!r}"
                    )
                seen[canonical] = raw_value
                if stored_key is not None and stored_key != canonical:
                    raise RuntimeError(
                        f"stored canonical {label} key does not match its historical identifier"
                    )
                self._db.execute(
                    f"UPDATE {table} SET {key_column}=%s WHERE {primary_key}=%s",
                    (canonical, row_id),
                )
            self._db.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS {index_name} ON {table}({key_column})"
            )
        self._verify_sequential_identifier_indexes()

    def _verify_sequential_identifier_indexes(self):
        """Require full, valid, unique single-column btree replay indexes."""
        for table, key_column, index_name in (
            ("sequential_rounds", "validation_source_key", "idx_sequential_rounds_source_key"),
            ("sequential_units", "unit_key", "idx_sequential_units_unit_key"),
        ):
            row = self._db.execute(
                """
                SELECT i.indisunique, i.indisvalid, i.indpred IS NULL,
                       i.indexprs IS NULL, i.indnkeyatts, i.indnatts,
                       pg_get_indexdef(i.indexrelid)
                FROM pg_catalog.pg_class AS idx
                JOIN pg_catalog.pg_index AS i ON i.indexrelid=idx.oid
                JOIN pg_catalog.pg_class AS tbl ON tbl.oid=i.indrelid
                JOIN pg_catalog.pg_namespace AS ns ON ns.oid=idx.relnamespace
                WHERE ns.nspname=current_schema()
                  AND idx.relname=%s AND tbl.relname=%s
                """,
                (index_name, table),
            ).fetchone()
            if row is None:
                raise RuntimeError(f"canonical replay index {index_name} is missing")
            unique, valid, full, no_expression, key_columns, all_columns, definition = row
            expected_suffix = f"using btree ({key_column})"
            if (
                not unique or not valid or not full or not no_expression
                or key_columns != 1 or all_columns != 1
                or not str(definition).lower().endswith(expected_suffix)
            ):
                raise RuntimeError(
                    f"canonical replay index {index_name} must be a full, valid, "
                    "unique, single-column btree index"
                )

    def _verify_sequential_identifier_keys(self):
        """Audit canonical replay keys and reject missing or altered identities."""
        for table, raw_column, key_column, label in (
            (
                "sequential_rounds",
                "validation_source_id",
                "validation_source_key",
                "validation source",
            ),
            ("sequential_units", "unit_id", "unit_key", "sampling unit"),
        ):
            seen = set()
            rows = self._db.execute(
                f"SELECT {raw_column},{key_column} FROM {table}"
            ).fetchall()
            for raw_value, stored_key in rows:
                try:
                    canonical = _canonical_sequential_identifier(raw_value, label)
                except ValueError as exc:
                    raise RuntimeError(
                        f"stored {label} identifier is invalid"
                    ) from exc
                if stored_key != canonical:
                    raise RuntimeError(
                        f"stored canonical {label} key is missing or inconsistent"
                    )
                if canonical in seen:
                    raise RuntimeError(
                        f"duplicate canonical {label} identity in sequential ledger"
                    )
                seen.add(canonical)

    def _migrate_sequential_alpha_family(self):
        """Recover and validate the immutable familywise alpha for older ledgers."""
        stored = self._db.execute(
            "SELECT value FROM metadata WHERE key='sequential_familywise_alpha'"
        ).fetchone()
        values = {
            float(row[0])
            for row in self._db.execute(
                "SELECT DISTINCT familywise_alpha FROM sequential_rounds "
                "WHERE familywise_alpha IS NOT NULL"
            )
        }
        if len(values) > 1:
            raise RuntimeError(
                "sequential ledger contains multiple familywise alpha values"
            )
        if stored is None and values:
            value = next(iter(values))
            self._db.execute(
                "INSERT INTO metadata(key,value) VALUES('sequential_familywise_alpha',%s)",
                (repr(value),),
            )
            stored = (repr(value),)
        if stored is not None:
            try:
                alpha = float(stored[0])
            except (TypeError, ValueError) as exc:
                raise RuntimeError("stored sequential familywise alpha is invalid") from exc
            if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
                raise RuntimeError("stored sequential familywise alpha is invalid")
            if values and values != {alpha}:
                raise RuntimeError(
                    "sequential rounds disagree with the immutable familywise alpha"
                )

    def _migrate_sequential_evaluator_identity(self):
        """Recover a single evaluator identity from pre-freeze sequential ledgers."""
        stored = self._db.execute(
            "SELECT value FROM metadata WHERE key='sequential_evaluator_digest'"
        ).fetchone()
        values = {
            row[0]
            for row in self._db.execute(
                "SELECT DISTINCT evaluator_digest FROM sequential_rounds"
            )
        }
        if len(values) > 1:
            raise RuntimeError(
                "sequential ledger contains multiple evaluator identities"
            )
        if stored is None and values:
            value = next(iter(values))
            self._validate_digest(value, "stored evaluator_digest")
            self._db.execute(
                "INSERT INTO metadata(key,value) VALUES('sequential_evaluator_digest',%s)",
                (value,),
            )
            stored = (value,)
        if stored is not None:
            self._validate_digest(stored[0], "stored evaluator_digest")
            if values and values != {stored[0]}:
                raise RuntimeError(
                    "sequential rounds disagree with the immutable evaluator identity"
                )

    def _check_payload_size(self,payload):
        if self.max_state_bytes is not None and len(payload.encode("utf-8")) > self.max_state_bytes:
            raise ValueError("serialized state exceeds max_state_bytes")

    def _insert_initial(self,state):
        payload=_canonical(dict(state))
        self._check_payload_size(payload)
        self._db.execute("BEGIN")
        try:
            self._db.execute("INSERT INTO versions VALUES(0,NULL,%s,%s,%s)",("initial",payload,_checksum(payload)))
            self._db.execute("INSERT INTO metadata(key,value) VALUES('current_version','0') ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value")
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK"); raise

    @property
    def current(self):
        row=self._db.execute("SELECT value FROM metadata WHERE key='current_version'").fetchone()
        if row is None: raise RuntimeError("current version metadata is missing")
        version=int(row[0])
        item=self._db.execute("SELECT parent_version,change_id,state_json,checksum FROM versions WHERE version=%s",(version,)).fetchone()
        if item is None: raise RuntimeError("current version metadata points to a missing version")
        parent,change_id,payload,digest=item
        if _checksum(payload)!=digest: raise RuntimeError(f"checksum mismatch for version {version}")
        self._check_payload_size(payload)
        return KnowledgeVersion(version,json.loads(payload),parent,change_id)

    @property
    def history(self):
        items=[]
        for version,parent,change_id,payload,digest in self._db.execute("SELECT version,parent_version,change_id,state_json,checksum FROM versions ORDER BY version"):
            if _checksum(payload)!=digest: raise RuntimeError(f"checksum mismatch for version {version}")
            self._check_payload_size(payload)
            items.append(KnowledgeVersion(version,json.loads(payload),parent,change_id))
        return tuple(items)

    def apply_transaction(
        self,
        evaluation: CandidateEvaluation,
        patch_factory,
        *,
        expected_version: int | None = None,
        retention_weight: float = 1.0,
        retention_budget: float = float("inf"),
    ):
        """Build and persist a derived patch inside one PostgreSQL transaction."""
        validate_candidate_evaluation_decision(
            evaluation,
            retention_weight=retention_weight,
            retention_budget=retention_budget,
        )
        if not evaluation.accepted:
            raise ValueError("cannot apply a candidate that failed evaluation gates")
        if not callable(patch_factory):
            raise TypeError("patch_factory must be callable")
        if expected_version is not None and (
            isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 0
        ):
            raise ValueError("expected_version must be a non-negative integer or None")
        self._db.execute("BEGIN")
        try:
            row = self._db.execute(
                "SELECT value FROM metadata WHERE key='current_version' FOR UPDATE"
            ).fetchone()
            if row is None:
                raise RuntimeError("current version metadata is missing")
            current = int(row[0])
            if expected_version is not None and current != expected_version:
                from .store import ConcurrentKnowledgeUpdate
                raise ConcurrentKnowledgeUpdate(
                    f"knowledge changed during evaluation: expected version "
                    f"{expected_version}, current version {current}"
                )

            candidate_id = evaluation.candidate.candidate_id
            duplicate = self._db.execute(
                "SELECT 1 FROM versions WHERE change_id=%s AND version<>0 LIMIT 1",
                (candidate_id,),
            ).fetchone()
            if duplicate is not None:
                raise ValueError(f"candidate {candidate_id!r} has already been committed")

            state_row = self._db.execute(
                "SELECT state_json,checksum FROM versions WHERE version=%s",
                (current,),
            ).fetchone()
            if state_row is None:
                raise RuntimeError("current version is missing")
            state_payload, state_digest = state_row
            if _checksum(state_payload) != state_digest:
                raise RuntimeError(f"checksum mismatch for current version {current}")
            state = json.loads(state_payload)
            if not isinstance(state, dict):
                raise RuntimeError(f"state for current version {current} is not a JSON object")

            next_version = self._db.execute(
                "SELECT COALESCE(MAX(version),-1)+1 FROM versions"
            ).fetchone()[0]
            patch = patch_factory(dict(state), next_version)
            if not isinstance(patch, Mapping):
                raise TypeError("patch_factory must return a mapping")
            if any(not isinstance(key, str) for key in patch):
                raise ValueError("commit patch keys must be strings")
            state.update(dict(patch))
            payload = _canonical(state)
            self._check_payload_size(payload)
            self._db.execute(
                "INSERT INTO versions VALUES(%s,%s,%s,%s,%s)",
                (next_version, current, candidate_id, payload, _checksum(payload)),
            )
            self._db.execute(
                "UPDATE metadata SET value=%s WHERE key='current_version'",
                (str(next_version),),
            )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        return KnowledgeVersion(next_version, json.loads(payload), current, candidate_id)

    def apply(
        self,
        evaluation: CandidateEvaluation,
        patch: Mapping[str, Any],
        *,
        expected_version: int | None = None,
        retention_weight: float = 1.0,
        retention_budget: float = float("inf"),
    ):
        """Apply a fixed patch atomically, optionally enforcing an expected version."""
        if not isinstance(patch, Mapping):
            raise TypeError("patch must be a mapping")
        return self.apply_transaction(
            evaluation,
            lambda _state, _next_version: patch,
            expected_version=expected_version,
            retention_weight=retention_weight,
            retention_budget=retention_budget,
        )

    @staticmethod
    def _candidate_digest(candidate):
        payload = json.dumps(
            {
                "candidate_id": candidate.candidate_id,
                "description": candidate.description,
                "cost": candidate.cost,
                "payload": candidate.payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _sequential_decision_config_payload(configuration):
        """Return the canonical, validated representation of the frozen gate."""
        if not isinstance(configuration, Mapping):
            raise TypeError("decision_config must be a mapping")
        required = {
            "confidence_method",
            "confidence_z",
            "retention_weight",
            "retention_budget",
            "future_gain_bounds",
            "old_task_damage_bounds",
        }
        if set(configuration) != required:
            raise ValueError("decision_config must contain exactly the frozen gate parameters")
        if configuration["confidence_method"] != "hoeffding":
            raise ValueError("sequential decision configuration requires Hoeffding confidence")

        def number(value, name, *, allow_infinite=False):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number")
            value = float(value)
            if math.isnan(value) or (not allow_infinite and not math.isfinite(value)):
                raise ValueError(f"{name} must be finite")
            if (allow_infinite or name in {"confidence_z", "retention_weight"}) and value < 0:
                raise ValueError(f"{name} must be non-negative")
            return repr(value)

        def bounds(value, name):
            if not isinstance(value, (tuple, list)) or len(value) != 2:
                raise ValueError(f"{name} must contain exactly two finite bounds")
            lower = number(value[0], f"{name}[0]")
            upper = number(value[1], f"{name}[1]")
            # A zero-width interval is valid for bounded inference: its
            # Hoeffding range width is exactly zero.
            if float(lower) > float(upper):
                raise ValueError(f"{name} lower bound must not exceed its upper bound")
            return [lower, upper]

        return {
            "confidence_method": "hoeffding",
            "confidence_z": number(configuration["confidence_z"], "confidence_z"),
            "retention_weight": number(configuration["retention_weight"], "retention_weight"),
            "retention_budget": number(
                configuration["retention_budget"], "retention_budget", allow_infinite=True
            ),
            "future_gain_bounds": bounds(
                configuration["future_gain_bounds"], "future_gain_bounds"
            ),
            "old_task_damage_bounds": bounds(
                configuration["old_task_damage_bounds"], "old_task_damage_bounds"
            ),
        }

    @classmethod
    def _sequential_decision_config_fingerprint(cls, configuration):
        payload = cls._sequential_decision_config_payload(configuration)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return _checksum(encoded), encoded

    @classmethod
    def _sequential_decision_config_digest(cls, configuration):
        """Fingerprint the exact parameters used by the commit-boundary gate."""
        return cls._sequential_decision_config_fingerprint(configuration)[0]

    @classmethod
    def _validate_sequential_decision_config_record(cls, round_index, digest, payload):
        """Check the stored bytes, unique JSON keys, and canonical gate config."""
        def reject_duplicate_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate JSON object key: {key!r}")
                result[key] = value
            return result

        try:
            parsed = json.loads(payload, object_pairs_hook=reject_duplicate_keys)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"sequential round {round_index} decision configuration payload is malformed"
            ) from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(
                f"sequential round {round_index} decision configuration payload is malformed"
            )
        expected = {
            "confidence_method",
            "confidence_z",
            "retention_weight",
            "retention_budget",
            "future_gain_bounds",
            "old_task_damage_bounds",
        }
        if set(parsed) != expected or parsed.get("confidence_method") != "hoeffding":
            raise RuntimeError(
                f"sequential round {round_index} decision configuration payload is malformed"
            )
        try:
            cls._validate_digest(digest, "stored decision_config_digest")
            normalized = cls._sequential_decision_config_payload({
                "confidence_method": parsed["confidence_method"],
                "confidence_z": float(parsed["confidence_z"]),
                "retention_weight": float(parsed["retention_weight"]),
                "retention_budget": float(parsed["retention_budget"]),
                "future_gain_bounds": tuple(float(v) for v in parsed["future_gain_bounds"]),
                "old_task_damage_bounds": tuple(float(v) for v in parsed["old_task_damage_bounds"]),
            })
            canonical = json.dumps(
                normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(
                f"sequential round {round_index} decision configuration payload is invalid"
            ) from exc
        if normalized != parsed or canonical != payload:
            raise RuntimeError(
                f"sequential round {round_index} decision configuration payload is not canonical"
            )
        if _checksum(canonical) != digest:
            raise RuntimeError(
                f"sequential round {round_index} decision configuration digest mismatch"
            )

    @staticmethod
    def _validate_digest(value, name):
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(
                f"{name} must be exactly 64 lowercase hexadecimal SHA-256 characters"
            )
        return value

    @staticmethod
    def _validate_source_id(value):
        # Canonical identity prevents Unicode/case variants evading replay checks.
        return _canonical_sequential_identifier(value, "validation_source_id")

    @staticmethod
    def _validated_unit_rows(round_index, sample_units):
        rows = []
        seen = set()
        for item in sample_units:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("sample_units must contain (unit_id, role) pairs")
            unit_id, role = item
            # Canonicalize persisted IDs before uniqueness and replay checks.
            unit_id = _canonical_sequential_identifier(
                unit_id, "sampling-unit identifier"
            )
            if role not in {"future_gain", "old_task_damage"}:
                raise ValueError("sampling-unit role must be future_gain or old_task_damage")
            if unit_id in seen:
                raise ValueError("sampling-unit identifiers must be unique within a round")
            seen.add(unit_id)
            rows.append((unit_id, round_index, role))
        if not rows or {row[2] for row in rows} != {"future_gain", "old_task_damage"}:
            raise ValueError(
                "validation manifest must reserve at least one unit for each claim"
            )
        return rows

    def reserve_sequential_round(
        self, *, candidate_digest, evaluator_digest, engine_config_digest,
        validation_source_id, expected_version, sample_units, decision_config,
    ):
        """Durably reserve a candidate/source and exact gate configuration.

        decision_config is mandatory for protocol-v1 reservations. The
        canonical configuration and its digest are persisted atomically with
        the reservation. Existing protocol-v0 rows remain readable as legacy
        history, but new reservations never use that protocol.

        A reserved round is never recycled. If the process crashes before
        finalization, the source remains consumed and the next reservation
        receives a larger round index.
        """
        candidate_digest = self._validate_digest(candidate_digest, "candidate_digest")
        evaluator_digest = self._validate_digest(evaluator_digest, "evaluator_digest")
        engine_config_digest = self._validate_digest(engine_config_digest, "engine_config_digest")
        decision_config_digest, decision_config_payload = (
            self._sequential_decision_config_fingerprint(decision_config)
        )
        validation_source_id = self._validate_source_id(validation_source_id)
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 0:
            raise ValueError("expected_version must be a non-negative integer")
        self._db.execute("BEGIN")
        try:
            current_row = self._db.execute(
                "SELECT value FROM metadata WHERE key='current_version' FOR UPDATE"
            ).fetchone()
            if current_row is None or int(current_row[0]) != expected_version:
                from .store import ConcurrentKnowledgeUpdate
                raise ConcurrentKnowledgeUpdate("knowledge version changed before sequential validation")
            frozen_evaluator = self._db.execute(
                "SELECT value FROM metadata WHERE key='sequential_evaluator_digest'"
            ).fetchone()
            if frozen_evaluator is None:
                self._db.execute(
                    "INSERT INTO metadata(key,value) VALUES('sequential_evaluator_digest',%s)",
                    (evaluator_digest,),
                )
            elif frozen_evaluator[0] != evaluator_digest:
                raise ValueError(
                    "evaluator_digest differs from the immutable sequential evaluator identity"
                )
            frozen_config = self._db.execute(
                "SELECT value FROM metadata WHERE key='sequential_engine_config_digest'"
            ).fetchone()
            if frozen_config is None:
                self._db.execute(
                    "INSERT INTO metadata(key,value) VALUES('sequential_engine_config_digest',%s)",
                    (engine_config_digest,),
                )
            elif frozen_config[0] != engine_config_digest:
                raise ValueError(
                    "engine_config_digest differs from the immutable sequential configuration"
                )
            used_source = self._db.execute(
                "SELECT 1 FROM sequential_rounds WHERE validation_source_key=%s",
                (validation_source_id,),
            ).fetchone()
            if used_source is not None:
                raise ValueError("validation_source_id has already been consumed")
            cursor = self._db.execute(
                """INSERT INTO sequential_rounds
                   (candidate_digest,evaluator_digest,validation_source_id,
                    validation_source_key,expected_version,protocol_version,status)
                   VALUES(%s,%s,%s,%s,%s,1,'reserved') RETURNING round_index""",
                (
                    candidate_digest,
                    evaluator_digest,
                    validation_source_id,
                    validation_source_id,
                    expected_version,
                ),
            )
            round_index = int(cursor.fetchone()[0])
            for key, value in (
                (f"sequential_decision_config:{round_index}", decision_config_digest),
                (f"sequential_decision_config_payload:{round_index}", decision_config_payload),
            ):
                self._db.execute(
                    "INSERT INTO metadata(key,value) VALUES(%s,%s)", (key, value)
                )
            # The complete validation-unit manifest is consumed in the same
            # durable transaction as the source and round reservation. A crash
            # after this point cannot make these units available to another round.
            self._insert_sequential_units(round_index, sample_units)
            self._db.execute("COMMIT")
            return {
                "round_index": round_index,
                "candidate_digest": candidate_digest,
                "evaluator_digest": evaluator_digest,
                "engine_config_digest": engine_config_digest,
                "validation_source_id": validation_source_id,
                "expected_version": expected_version,
                "status": "reserved",
            }
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def record_sequential_alpha(self, round_index, *, familywise_alpha):
        """Persist the round's alpha allocation before validation is opened."""
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
            raise ValueError("round_index must be a positive integer")
        if isinstance(familywise_alpha, bool):
            raise ValueError("familywise_alpha must be between zero and one")
        try:
            alpha = float(familywise_alpha)
        except (TypeError, ValueError) as exc:
            raise ValueError("familywise_alpha must be between zero and one") from exc
        if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
            raise ValueError("familywise_alpha must be between zero and one")
        round_alpha = 6.0 * alpha / (math.pi ** 2 * round_index ** 2)
        per_claim_alpha = round_alpha / 2.0
        self._db.execute("BEGIN")
        try:
            # Familywise alpha is immutable across every round in this store.
            # Lock the same version-head row used by reservations/commits so
            # allocations for distinct rounds cannot race to insert the first
            # familywise-alpha metadata record.
            current_row = self._db.execute(
                "SELECT value FROM metadata WHERE key='current_version' FOR UPDATE"
            ).fetchone()
            if current_row is None:
                raise RuntimeError("current version metadata is missing")
            family_row = self._db.execute(
                "SELECT value FROM metadata WHERE key='sequential_familywise_alpha'"
            ).fetchone()
            if family_row is None:
                legacy_values = {
                    float(row[0])
                    for row in self._db.execute(
                        "SELECT DISTINCT familywise_alpha FROM sequential_rounds "
                        "WHERE familywise_alpha IS NOT NULL"
                    )
                }
                if legacy_values and legacy_values != {alpha}:
                    raise ValueError(
                        "familywise_alpha differs from the immutable sequential family alpha"
                    )
                self._db.execute(
                    "INSERT INTO metadata(key,value) VALUES('sequential_familywise_alpha',%s)",
                    (repr(alpha),),
                )
            elif float(family_row[0]) != alpha:
                raise ValueError(
                    "familywise_alpha differs from the immutable sequential family alpha"
                )
            cursor = self._db.execute(
                """UPDATE sequential_rounds
                   SET familywise_alpha=%s, per_claim_alpha=%s
                   WHERE round_index=%s AND status='reserved'
                     AND familywise_alpha IS NULL AND per_claim_alpha IS NULL""",
                (alpha, per_claim_alpha, round_index),
            )
            if cursor.rowcount != 1:
                raise ValueError("round is missing, finalized, or already has an alpha allocation")
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        return {
            "round_index": round_index,
            "familywise_alpha": alpha,
            "round_alpha": round_alpha,
            "per_claim_alpha": per_claim_alpha,
        }

    def _insert_sequential_units(self, round_index, sample_units):
        rows = self._validated_unit_rows(round_index, sample_units)
        for unit_id, _round_index, _role in rows:
            used = self._db.execute(
                "SELECT 1 FROM sequential_units WHERE unit_key=%s",
                (unit_id,),
            ).fetchone()
            if used is not None:
                raise ValueError(f"sampling unit {unit_id!r} has already been consumed")
        if rows:
            with self._db.cursor() as cursor:
                cursor.executemany(
                    """INSERT INTO sequential_units(unit_id,unit_key,round_index,role)
                       VALUES(%s,%s,%s,%s)""",
                    [(unit_id, unit_id, round_index, role)
                     for unit_id, round_index, role in rows],
                )

    def _verify_reserved_units(self, round_index, sample_units):
        expected = {
            (unit_id, role)
            for unit_id, _round, role in self._validated_unit_rows(round_index, sample_units)
        }
        actual = {
            (row[0], row[1])
            for row in self._db.execute(
                "SELECT unit_key,role FROM sequential_units WHERE round_index=%s",
                (round_index,),
            )
        }
        if expected != actual:
            raise ValueError(
                "validation sampling-unit IDs do not match the pre-reserved manifest"
            )
        return {
            row[0]: row[1]
            for row in self._db.execute(
                "SELECT role,COUNT(*) FROM sequential_units "
                "WHERE round_index=%s GROUP BY role",
                (round_index,),
            )
        }

    def abstain_sequential_round(self, round_index, *, sample_units=()):
        """Consume a reserved round and its source even when no commit occurs."""
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
            raise ValueError("round_index must be a positive integer")
        self._db.execute("BEGIN")
        try:
            row = self._db.execute(
                "SELECT status FROM sequential_rounds WHERE round_index=%s FOR UPDATE",
                (round_index,),
            ).fetchone()
            if row is None or row[0] != "reserved":
                raise ValueError("sequential round is missing or already finalized")
            if sample_units:
                self._verify_reserved_units(round_index, sample_units)
            self._db.execute(
                "UPDATE sequential_rounds SET status='abstained' WHERE round_index=%s",
                (round_index,),
            )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def apply_sequential_transaction(
        self, round_index, evaluation, patch_factory, *,
        candidate_digest, evaluator_digest, engine_config_digest, sample_units=(),
        future_gains, old_task_damages, retention_weight,
        retention_budget, confidence_z, future_gain_bounds,
        old_task_damage_bounds,
    ):
        """Atomically consume validation units, commit state, and finalize a round."""
        from rid.core.evaluation import CandidateEvaluation
        from .store import ConcurrentKnowledgeUpdate
        if not isinstance(evaluation, CandidateEvaluation):
            raise TypeError("evaluation must be a CandidateEvaluation")
        validate_candidate_evaluation_decision(
            evaluation,
            retention_weight=retention_weight,
            retention_budget=retention_budget,
        )
        if not evaluation.accepted:
            raise ValueError("cannot apply a candidate that failed evaluation gates")
        if not callable(patch_factory):
            raise TypeError("patch_factory must be callable")
        candidate_digest = self._validate_digest(candidate_digest, "candidate_digest")
        evaluator_digest = self._validate_digest(evaluator_digest, "evaluator_digest")
        engine_config_digest = self._validate_digest(engine_config_digest, "engine_config_digest")
        decision_config_digest = self._sequential_decision_config_digest({
            "confidence_method": "hoeffding",
            "confidence_z": confidence_z,
            "retention_weight": retention_weight,
            "retention_budget": retention_budget,
            "future_gain_bounds": future_gain_bounds,
            "old_task_damage_bounds": old_task_damage_bounds,
        })
        if self._candidate_digest(evaluation.candidate) != candidate_digest:
            raise ValueError("evaluation candidate does not match the frozen candidate digest")
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
            raise ValueError("round_index must be a positive integer")
        self._db.execute("BEGIN")
        try:
            # Use one lock order throughout all multi-row writers:
            # current-version metadata first, then a sequential-round row.
            # Alpha allocation follows the same order.
            current_row = self._db.execute(
                "SELECT value FROM metadata WHERE key='current_version' FOR UPDATE"
            ).fetchone()
            if current_row is None:
                raise RuntimeError("current version metadata is missing")
            round_row = self._db.execute(
                """SELECT candidate_digest,expected_version,status,per_claim_alpha,evaluator_digest
                   FROM sequential_rounds WHERE round_index=%s FOR UPDATE""",
                (round_index,),
            ).fetchone()
            if round_row is None or round_row[2] != "reserved":
                raise ValueError("sequential round is missing or already finalized")
            if round_row[0] != candidate_digest:
                raise ValueError("candidate digest does not match the frozen sequential round")
            if round_row[4] != evaluator_digest:
                raise ValueError("evaluator digest does not match the frozen sequential round")
            frozen_config = self._db.execute(
                "SELECT value FROM metadata WHERE key='sequential_engine_config_digest'"
            ).fetchone()
            if frozen_config is None or frozen_config[0] != engine_config_digest:
                raise ValueError(
                    "engine configuration digest does not match the frozen sequential family"
                )
            decision_config_record = self._db.execute(
                """SELECT digest.value,payload.value
                   FROM metadata AS digest
                   JOIN metadata AS payload ON payload.key=%s
                   WHERE digest.key=%s""",
                (
                    f"sequential_decision_config_payload:{round_index}",
                    f"sequential_decision_config:{round_index}",
                ),
            ).fetchone()
            if decision_config_record is None:
                raise RuntimeError(
                    f"sequential round {round_index} is missing decision configuration metadata"
                )
            stored_decision_digest, stored_decision_payload = decision_config_record
            # Validate the durable record inside this same write transaction.
            # Rechecking only the digest key would allow a corrupted payload to
            # survive a successful commit and fail only on a later reopen.
            self._validate_sequential_decision_config_record(
                round_index, stored_decision_digest, stored_decision_payload
            )
            if stored_decision_digest != decision_config_digest:
                raise ValueError(
                    "decision configuration does not match the parameters frozen at reservation"
                )
            if round_row[3] is None:
                raise ValueError("sequential round has no pre-validation alpha allocation")
            if evaluation.confidence_method != "hoeffding" or not math.isclose(
                evaluation.confidence_alpha, float(round_row[3]), rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError("evaluation confidence level does not match the reserved alpha allocation")
            reserved_counts = self._verify_reserved_units(round_index, sample_units)
            if (
                len(future_gains) != reserved_counts.get("future_gain", 0)
                or len(old_task_damages) != reserved_counts.get("old_task_damage", 0)
            ):
                raise ValueError(
                    "validation observation counts do not match the reserved unit manifest"
                )
            # Never trust the caller-constructible CandidateEvaluation as the
            # commit authorization. Recompute every gate from the supplied raw
            # observations and the alpha/configuration frozen for this round.
            recomputed = evaluate_candidate(
                evaluation.candidate,
                future_gains,
                old_task_damages,
                retention_weight=retention_weight,
                retention_budget=retention_budget,
                confidence_z=confidence_z,
                confidence_method="hoeffding",
                confidence_alpha=float(round_row[3]),
                future_gain_bounds=future_gain_bounds,
                old_task_damage_bounds=old_task_damage_bounds,
            )
            if not recomputed.accepted:
                raise ValueError(
                    "recomputed validation evidence fails the sequential commit gates"
                )
            if evaluation != recomputed:
                raise ValueError(
                    "CandidateEvaluation does not match recomputed validation evidence"
                )
            expected_version = int(round_row[1])
            if int(current_row[0]) != expected_version:
                raise ConcurrentKnowledgeUpdate("knowledge changed during sequential validation")
            candidate_id = evaluation.candidate.candidate_id
            duplicate = self._db.execute(
                "SELECT 1 FROM versions WHERE change_id=%s AND version<>0 LIMIT 1",
                (candidate_id,),
            ).fetchone()
            if duplicate is not None:
                raise ValueError(f"candidate {candidate_id!r} has already been committed")
            state_row = self._db.execute(
                "SELECT state_json,checksum FROM versions WHERE version=%s",
                (expected_version,),
            ).fetchone()
            if state_row is None:
                raise RuntimeError("current version is missing")
            state_payload, state_digest = state_row
            if _checksum(state_payload) != state_digest:
                raise RuntimeError(f"checksum mismatch for current version {expected_version}")
            state = json.loads(state_payload)
            if not isinstance(state, dict):
                raise RuntimeError("current state is not a JSON object")
            next_version = self._db.execute(
                "SELECT COALESCE(MAX(version),-1)+1 FROM versions"
            ).fetchone()[0]
            patch = patch_factory(dict(state), next_version)
            if not isinstance(patch, Mapping):
                raise TypeError("patch_factory must return a mapping")
            if any(not isinstance(key, str) for key in patch):
                raise ValueError("commit patch keys must be strings")
            state.update(dict(patch))
            payload = _canonical(state)
            self._check_payload_size(payload)
            self._db.execute(
                "INSERT INTO versions VALUES(%s,%s,%s,%s,%s)",
                (next_version, expected_version, candidate_id, payload, _checksum(payload)),
            )
            self._db.execute(
                "UPDATE metadata SET value=%s WHERE key='current_version'",
                (str(next_version),),
            )
            self._db.execute(
                """UPDATE sequential_rounds
                   SET status='committed',committed_version=%s WHERE round_index=%s""",
                (next_version, round_index),
            )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        return KnowledgeVersion(next_version, json.loads(payload), expected_version, candidate_id)

    @property
    def sequential_rounds(self):
        rows = self._db.execute(
            """SELECT round_index,candidate_digest,evaluator_digest,
                      validation_source_id,expected_version,familywise_alpha,
                      per_claim_alpha,status,committed_version
               FROM sequential_rounds ORDER BY round_index"""
        ).fetchall()
        return tuple({
            "round_index": row[0],
            "candidate_digest": row[1],
            "evaluator_digest": row[2],
            "validation_source_id": row[3],
            "expected_version": row[4],
            "familywise_alpha": row[5],
            "per_claim_alpha": row[6],
            "status": row[7],
            "committed_version": row[8],
        } for row in rows)

    @property
    def sequential_units(self):
        rows = self._db.execute(
            "SELECT unit_id,round_index,role FROM sequential_units ORDER BY round_index,unit_id"
        ).fetchall()
        return tuple({"unit_id": row[0], "round_index": row[1], "role": row[2]} for row in rows)

    def rollback(self,version:int):
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError("version must be a non-negative integer")
        self._db.execute("BEGIN")
        try:
            self._db.execute("SELECT value FROM metadata WHERE key='current_version' FOR UPDATE")
            row=self._db.execute("SELECT state_json,checksum FROM versions WHERE version=%s",(version,)).fetchone()
            if row is None: raise ValueError("unknown knowledge version")
            payload,digest=row
            if _checksum(payload)!=digest: raise RuntimeError(f"checksum mismatch for version {version}")
            self._check_payload_size(payload)
            state=json.loads(payload)
            if not isinstance(state,dict): raise RuntimeError(f"state for version {version} is not a JSON object")
            self._db.execute("UPDATE metadata SET value=%s WHERE key='current_version'",(str(version),))
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        return self.current

    def verify_integrity(self) -> bool:
        """Verify one transactionally consistent database snapshot.

        When called outside an existing transaction, use a read-only
        REPEATABLE READ transaction so concurrent commits cannot make this
        multi-query audit observe a mixed database state.
        """
        if (
            self._db.info.transaction_status
            == self._psycopg.pq.TransactionStatus.IDLE
        ):
            with self._db.transaction():
                self._db.execute(
                    "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
                )
                return self._verify_integrity_snapshot()
        return self._verify_integrity_snapshot()

    def _verify_integrity_snapshot(self) -> bool:
        self._verify_sequential_identifier_indexes()
        self._verify_sequential_identifier_keys()
        rows=self._db.execute("SELECT version,parent_version,change_id,state_json,checksum FROM versions ORDER BY version").fetchall()
        known={row[0] for row in rows}
        if not rows or rows[0][0]!=0 or rows[0][1] is not None:
            raise RuntimeError("version history has no valid initial root")
        for version,parent,change_id,payload,digest in rows:
            if _checksum(payload)!=digest: raise RuntimeError(f"checksum mismatch for version {version}")
            self._check_payload_size(payload)
            state=json.loads(payload)
            if not isinstance(state,dict): raise RuntimeError(f"state for version {version} is not a JSON object")
            if version and (parent not in known or parent>=version):
                raise RuntimeError(f"invalid parent version for version {version}")
            if not isinstance(change_id,str) or not change_id:
                raise RuntimeError(f"invalid change id for version {version}")
        current=self._db.execute("SELECT value FROM metadata WHERE key='current_version'").fetchone()
        if current is None or int(current[0]) not in known:
            raise RuntimeError("current version metadata points to a missing version")
        fixed_alpha_row = self._db.execute(
            "SELECT value FROM metadata WHERE key='sequential_familywise_alpha'"
        ).fetchone()
        fixed_alpha = None if fixed_alpha_row is None else float(fixed_alpha_row[0])
        if fixed_alpha is not None and (
            not math.isfinite(fixed_alpha) or not 0.0 < fixed_alpha < 1.0
        ):
            raise RuntimeError("stored sequential familywise alpha is invalid")
        if fixed_alpha is None and self._db.execute(
            "SELECT 1 FROM sequential_rounds WHERE familywise_alpha IS NOT NULL LIMIT 1"
        ).fetchone() is not None:
            raise RuntimeError("sequential rounds have alpha allocations but no family alpha")
        frozen_config_row = self._db.execute(
            "SELECT value FROM metadata WHERE key='sequential_engine_config_digest'"
        ).fetchone()
        frozen_config = None if frozen_config_row is None else frozen_config_row[0]
        has_rounds = self._db.execute(
            "SELECT 1 FROM sequential_rounds LIMIT 1"
        ).fetchone() is not None
        if frozen_config is not None:
            self._validate_digest(frozen_config, "stored engine_config_digest")
        elif has_rounds:
            raise RuntimeError(
                "sequential ledger has no frozen engine configuration identity"
            )
        frozen_evaluator_row = self._db.execute(
            "SELECT value FROM metadata WHERE key='sequential_evaluator_digest'"
        ).fetchone()
        frozen_evaluator = None if frozen_evaluator_row is None else frozen_evaluator_row[0]
        if frozen_evaluator is not None:
            self._validate_digest(frozen_evaluator, "stored evaluator_digest")
            mismatch = self._db.execute(
                "SELECT 1 FROM sequential_rounds WHERE evaluator_digest<>%s LIMIT 1",
                (frozen_evaluator,),
            ).fetchone()
            if mismatch is not None:
                raise RuntimeError(
                    "sequential rounds disagree with the immutable evaluator identity"
                )
        elif self._db.execute(
            "SELECT 1 FROM sequential_rounds LIMIT 1"
        ).fetchone() is not None:
            raise RuntimeError("sequential rounds have no immutable evaluator identity")
        # Protocol-v1 rounds require at least one record for each frozen
        # sampling role. Multiple independent units per role are valid. This
        # check protects new and migrated ledgers against incomplete manifests.
        for round_index, protocol_version in self._db.execute(
            "SELECT round_index,protocol_version FROM sequential_rounds"
        ):
            if protocol_version == 1:
                roles = [
                    row[0]
                    for row in self._db.execute(
                        "SELECT role FROM sequential_units WHERE round_index=%s",
                        (round_index,),
                    )
                ]
                if not {"future_gain", "old_task_damage"}.issubset(roles) or not set(roles).issubset({"future_gain", "old_task_damage"}):
                    raise RuntimeError(
                        f"sequential round {round_index} has an incomplete "
                        "protocol-v1 sampling-unit manifest"
                    )

        decision_metadata_keys = set()
        for round_index, expected_version, family_alpha, claim_alpha, status, committed_version, protocol_version in self._db.execute(
            """SELECT round_index,expected_version,familywise_alpha,per_claim_alpha,
                      status,committed_version,protocol_version
               FROM sequential_rounds ORDER BY round_index"""
        ):
            digest_key = f"sequential_decision_config:{round_index}"
            payload_key = f"sequential_decision_config_payload:{round_index}"
            digest_row = self._db.execute(
                "SELECT value FROM metadata WHERE key=%s", (digest_key,)
            ).fetchone()
            payload_row = self._db.execute(
                "SELECT value FROM metadata WHERE key=%s", (payload_key,)
            ).fetchone()
            if protocol_version == 0:
                if digest_row is not None or payload_row is not None:
                    raise RuntimeError(
                        f"legacy sequential round {round_index} has unexpected decision metadata"
                    )
            elif protocol_version == 1:
                if digest_row is None or payload_row is None:
                    raise RuntimeError(
                        f"sequential round {round_index} is missing decision configuration metadata"
                    )
                self._validate_sequential_decision_config_record(
                    round_index, digest_row[0], payload_row[0]
                )
                decision_metadata_keys.update((digest_key, payload_key))
            else:
                raise RuntimeError(
                    f"sequential round {round_index} has unsupported protocol version {protocol_version}"
                )
            if status not in {"reserved", "committed", "abstained"}:
                raise RuntimeError(f"invalid sequential status for round {round_index}")
            if (family_alpha is None) != (claim_alpha is None):
                raise RuntimeError(f"incomplete alpha allocation for round {round_index}")
            if family_alpha is not None:
                if fixed_alpha is None or float(family_alpha) != fixed_alpha:
                    raise RuntimeError(
                        f"sequential round {round_index} violates the immutable familywise alpha"
                    )
                if not math.isfinite(float(family_alpha)) or not 0.0 < float(family_alpha) < 1.0:
                    raise RuntimeError(f"invalid familywise alpha for round {round_index}")
                expected_claim_alpha = 3.0 * float(family_alpha) / (math.pi ** 2 * round_index ** 2)
                if not math.isclose(float(claim_alpha), expected_claim_alpha, rel_tol=1e-12, abs_tol=0.0):
                    raise RuntimeError(f"invalid alpha allocation for round {round_index}")
            if status == "committed":
                if family_alpha is None or committed_version not in known:
                    raise RuntimeError(f"committed sequential round {round_index} has no valid commit")
                version_row = self._db.execute(
                    "SELECT parent_version FROM versions WHERE version=%s", (committed_version,)
                ).fetchone()
                if version_row is None or version_row[0] != expected_version:
                    raise RuntimeError(f"sequential round {round_index} commit/version mismatch")
            elif committed_version is not None:
                raise RuntimeError(f"non-committed sequential round {round_index} has a commit version")
        actual_decision_keys = {
            row[0] for row in self._db.execute(
                "SELECT key FROM metadata WHERE key LIKE 'sequential_decision_config:%' "
                "OR key LIKE 'sequential_decision_config_payload:%'"
            )
        }
        if actual_decision_keys != decision_metadata_keys:
            raise RuntimeError("sequential decision configuration metadata has orphaned or malformed records")
        return True


    def backup(self, destination: str | Path):
        """Create a PostgreSQL custom-format backup with pg_dump.

        The dump is written to a private temporary file in the destination
        directory and atomically moved into place only after pg_dump succeeds.
        An existing backup is never removed on a failed dump. Credentials are
        excluded from command-line arguments.
        """
        import tempfile
        from psycopg.conninfo import conninfo_to_dict, make_conninfo

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        parameters = conninfo_to_dict(self.conninfo)
        password = parameters.pop("password", None)
        sslpassword = parameters.pop("sslpassword", None)
        if sslpassword:
            raise ValueError(
                "pg_dump backup does not accept inline sslpassword values; "
                "configure the encrypted client-key passphrase in a PostgreSQL service file"
            )
        env = os.environ.copy()
        if password is not None:
            env["PGPASSWORD"] = password
        safe_conninfo = make_conninfo(**parameters)

        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".pgdump.tmp",
            dir=destination.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        command = [
            "pg_dump", "--format=custom", "--no-owner", "--no-privileges",
            "--file", str(temporary), "--dbname", safe_conninfo,
        ]
        if self.schema is not None:
            command.extend(["--schema", self.schema])
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, check=False, env=env,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    "pg_dump failed; verify PostgreSQL client tools, privileges, and connection"
                )
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError("pg_dump reported success but produced an empty backup")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


__all__ = ["PostgresKnowledgeStore"]
