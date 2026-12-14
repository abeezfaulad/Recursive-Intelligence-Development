"""Crash-conscious SQLite persistence adapter for LKR."""
from __future__ import annotations
import hashlib, json, math, sqlite3, unicodedata
from fractions import Fraction
from numbers import Real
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
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)

def _checksum(payload:str)->str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_sequential_identifier(value, name):
    """Return the protocol identity for a source or sampling-unit identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    canonical = unicodedata.normalize("NFC", value.strip()).casefold()
    if not canonical:
        raise ValueError(f"{name} must remain non-empty after normalization")
    return canonical


_UNSET = object()


def _paired_loss_damage_upper_bounds(
    candidate_losses, predecessor_losses, pair_unit_ids, expected_unit_ids
):
    """Reconstruct outward-rounded candidate-minus-predecessor damages."""
    def vector(values, name):
        if isinstance(values, (str, bytes, bytearray, Mapping)):
            raise ValueError(f"{name} must be an explicit numeric sequence")
        try:
            items = tuple(values)
        except TypeError as exc:
            raise ValueError(f"{name} must be an explicit numeric sequence") from exc
        result = []
        for item in items:
            if isinstance(item, bool) or not isinstance(item, Real):
                raise ValueError(f"{name} must contain finite numeric values")
            try:
                number = float(item)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must contain finite numeric values") from exc
            if not math.isfinite(number):
                raise ValueError(f"{name} must contain finite numeric values")
            result.append(number)
        return tuple(result)

    candidate = vector(candidate_losses, "retention_candidate_losses")
    predecessor = vector(predecessor_losses, "retention_predecessor_losses")
    if len(candidate) != len(expected_unit_ids) or len(predecessor) != len(expected_unit_ids):
        raise ValueError("paired retention loss vectors must match reserved old-task units")
    if isinstance(pair_unit_ids, (str, bytes, bytearray, Mapping)):
        raise ValueError("retention_pair_unit_ids must be an explicit ID sequence")
    try:
        pair_ids = tuple(
            _canonical_sequential_identifier(value, "retention pair unit ID")
            for value in pair_unit_ids
        )
    except TypeError as exc:
        raise ValueError("retention_pair_unit_ids must be an explicit ID sequence") from exc
    if len(pair_ids) != len(set(pair_ids)) or set(pair_ids) != set(expected_unit_ids):
        raise ValueError("retention pair IDs must exactly match the reserved old-task unit set")

    upper_bounds = []
    for candidate_value, predecessor_value in zip(candidate, predecessor, strict=True):
        exact_difference = (
            Fraction.from_float(candidate_value)
            - Fraction.from_float(predecessor_value)
        )
        try:
            nearest = float(exact_difference)
        except OverflowError as exc:
            raise ValueError("paired retention difference is outside finite float range") from exc
        if not math.isfinite(nearest):
            raise ValueError("paired retention difference is outside finite float range")
        upper = nearest
        if Fraction.from_float(upper) < exact_difference:
            upper = math.nextafter(upper, math.inf)
        if not math.isfinite(upper):
            raise ValueError("outward-rounded retention difference is outside finite float range")
        upper_bounds.append(upper)
    return tuple(upper_bounds)


class SQLiteKnowledgeStore:
    """Versioned JSON state in SQLite WAL mode with FULL synchronous commits.

    State must be JSON serializable. By default, serialized state is limited
    to 64 MiB per version; pass max_state_bytes=None to disable that guard.
    This is a local persistence adapter, not a distributed transaction
    system. Checksums detect accidental corruption, not malicious rewriting.
    """
    def __init__(
        self,
        path:str|Path,
        initial_state:Mapping[str,Any]|None=None,
        *,
        max_state_bytes:int|None=64*1024*1024,
    ):
        if max_state_bytes is not None and (
            isinstance(max_state_bytes, bool)
            or not isinstance(max_state_bytes, int)
            or max_state_bytes < 1
        ):
            raise ValueError("max_state_bytes must be a positive integer or None")
        if initial_state is not None and not isinstance(initial_state, Mapping):
            raise TypeError("initial_state must be a mapping")
        self.max_state_bytes=max_state_bytes
        self.path=str(path)
        Path(self.path).parent.mkdir(parents=True,exist_ok=True)
        self._db=sqlite3.connect(self.path,timeout=30,isolation_level=None)
        # All constructor initialization after connect is guarded so even
        # failures before BEGIN IMMEDIATE release the newly opened handle.
        try:
            # Connection-local settings are safe before the transaction. The
            # persistent journal-mode change is deferred until migration commits.
            self._db.execute("PRAGMA foreign_keys=ON")
            # All schema and metadata upgrades run in one transaction. In
            # autocommit mode, executescript() is avoided because it may commit.
            self._db.execute("BEGIN IMMEDIATE")
            schema_statements = (
                """CREATE TABLE IF NOT EXISTS versions(
                    version INTEGER PRIMARY KEY,
                    parent_version INTEGER,
                    change_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    FOREIGN KEY(parent_version) REFERENCES versions(version)
                )""",
                "CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)",
                """CREATE TABLE IF NOT EXISTS sequential_rounds(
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
                )""",
                """CREATE TABLE IF NOT EXISTS sequential_units(
                    unit_id TEXT PRIMARY KEY,
                    round_index INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('future_gain','old_task_damage')),
                    FOREIGN KEY(round_index) REFERENCES sequential_rounds(round_index)
                )""",
            )
            for statement in schema_statements:
                self._db.execute(statement)

            round_columns = {
                row[1] for row in self._db.execute("PRAGMA table_info(sequential_rounds)")
            }
            if "familywise_alpha" not in round_columns:
                self._db.execute(
                    "ALTER TABLE sequential_rounds ADD COLUMN familywise_alpha REAL"
                )
            if "per_claim_alpha" not in round_columns:
                self._db.execute(
                    "ALTER TABLE sequential_rounds ADD COLUMN per_claim_alpha REAL"
                )
            if "committed_version" not in round_columns:
                self._db.execute(
                    "ALTER TABLE sequential_rounds ADD COLUMN committed_version INTEGER"
                )
            if "protocol_version" not in round_columns:
                # Existing rows predate decision-configuration binding and remain
                # explicitly tagged as legacy protocol 0.
                self._db.execute(
                    "ALTER TABLE sequential_rounds ADD COLUMN "
                    "protocol_version INTEGER NOT NULL DEFAULT 0"
                )

            # These metadata migrations can write rows.  They deliberately
            # execute inside the same transaction as the schema changes and
            # canonical identifier backfill below.
            self._migrate_sequential_alpha_family()
            self._migrate_sequential_evaluator_identity()
            self._migrate_sequential_identifier_keys()

            if self._db.execute("SELECT COUNT(*) FROM versions").fetchone()[0] == 0:
                if initial_state is None:
                    raise ValueError("initial_state required for a new database")
                payload = _canonical(dict(initial_state))
                self._check_payload_size(payload)
                self._db.execute(
                    "INSERT INTO versions VALUES(0,NULL,?,?,?)",
                    ("initial", payload, _checksum(payload)),
                )
                self._db.execute(
                    "INSERT OR REPLACE INTO metadata VALUES('current_version','0')"
                )
            # Audit the fully upgraded database (including a newly
            # initialized root version) before making any part durable.
            self.verify_integrity()

            self._db.execute("COMMIT")
        except BaseException:
            # A rollback failure must not prevent handle cleanup. Closing an
            # active SQLite connection also causes SQLite to roll back any
            # still-open transaction.
            try:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
            except BaseException:
                pass
            try:
                self._db.close()
            except BaseException:
                pass
            raise

        # Journal mode is persistent database state, not part of the schema
        # migration. Change it only after the atomic upgrade has committed.
        # If post-commit connection setup fails, the migration remains committed,
        # but the incomplete constructor must still release its SQLite handle.
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
        except BaseException:
            try:
                self._db.close()
            except BaseException:
                pass
            raise

    def _migrate_sequential_identifier_keys(self):
        """Backfill canonical replay keys inside the constructor transaction.

        This method intentionally owns no transaction boundary: all schema,
        data, and metadata migrations must commit or roll back together.
        Historical raw identifiers remain unchanged for auditability.
        """
        if not self._db.in_transaction:
            raise RuntimeError(
                "sequential identifier migration requires the outer migration transaction"
            )
        migrations = (
            (
                "sequential_rounds",
                "validation_source_id",
                "validation_source_key",
                "idx_sequential_rounds_source_key",
                "validation source",
            ),
            (
                "sequential_units",
                "unit_id",
                "unit_key",
                "idx_sequential_units_unit_key",
                "sampling unit",
            ),
        )
        for table, raw_column, key_column, index_name, label in migrations:
            columns = {
                row[1] for row in self._db.execute(f"PRAGMA table_info({table})")
            }
            if key_column not in columns:
                self._db.execute(
                    f"ALTER TABLE {table} ADD COLUMN {key_column} TEXT"
                )

            seen = {}
            updates = []
            rows = self._db.execute(
                f"SELECT rowid,{raw_column},{key_column} FROM {table} ORDER BY rowid"
            ).fetchall()
            for rowid, raw_value, stored_key in rows:
                try:
                    canonical = _canonical_sequential_identifier(raw_value, label)
                except ValueError as exc:
                    raise RuntimeError(
                        f"legacy {label} identifier is invalid; refusing migration"
                    ) from exc
                previous = seen.get(canonical)
                if previous is not None:
                    raise RuntimeError(
                        f"legacy {label} canonical identifier collision: "
                        f"{previous!r} and {raw_value!r}"
                    )
                seen[canonical] = raw_value
                if stored_key is not None and stored_key != canonical:
                    raise RuntimeError(
                        f"stored canonical {label} key does not match its historical identifier"
                    )
                updates.append((canonical, rowid))

            self._db.executemany(
                f"UPDATE {table} SET {key_column}=? WHERE rowid=?",
                updates,
            )
            self._db.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS {index_name} "
                f"ON {table}({key_column})"
            )
        self._verify_sequential_identifier_indexes()

    def _verify_sequential_identifier_indexes(self):
        """Require the canonical replay indexes to have their exact SQLite definition."""
        for table, key_column, index_name in (
            (
                "sequential_rounds",
                "validation_source_key",
                "idx_sequential_rounds_source_key",
            ),
            (
                "sequential_units",
                "unit_key",
                "idx_sequential_units_unit_key",
            ),
        ):
            quoted_table = '"' + table.replace('"', '""') + '"'
            listed = self._db.execute(
                f"PRAGMA index_list({quoted_table})"
            ).fetchall()
            matches = [row for row in listed if row[1] == index_name]
            if len(matches) != 1:
                raise RuntimeError(
                    f"canonical replay index {index_name} is missing or ambiguous"
                )
            index = matches[0]
            # index_list: seq, name, unique, origin, partial
            if index[2] != 1 or index[3] != "c" or index[4] != 0:
                raise RuntimeError(
                    f"canonical replay index {index_name} must be a full, "
                    "unique, explicitly-created index"
                )

            schema_row = self._db.execute(
                "SELECT type,tbl_name,sql FROM sqlite_master WHERE name=?",
                (index_name,),
            ).fetchone()
            if (
                schema_row is None
                or schema_row[0] != "index"
                or schema_row[1] != table
                or not isinstance(schema_row[2], str)
            ):
                raise RuntimeError(
                    f"canonical replay index {index_name} has invalid schema ownership"
                )

            quoted_index = '"' + index_name.replace('"', '""') + '"'
            xinfo = self._db.execute(
                f"PRAGMA index_xinfo({quoted_index})"
            ).fetchall()
            key_parts = [row for row in xinfo if row[5] == 1]
            if len(key_parts) != 1:
                raise RuntimeError(
                    f"canonical replay index {index_name} must index exactly one column"
                )
            part = key_parts[0]
            # index_xinfo: seqno, cid, name, desc, coll, key
            if (
                part[1] < 0
                or part[2] != key_column
                or part[3] != 0
                or part[4].upper() != "BINARY"
            ):
                raise RuntimeError(
                    f"canonical replay index {index_name} has an unexpected "
                    "column, expression, sort order, or collation"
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
                "INSERT INTO metadata(key,value) VALUES('sequential_familywise_alpha',?)",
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
                "INSERT INTO metadata(key,value) VALUES('sequential_evaluator_digest',?)",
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
        self._db.execute("BEGIN IMMEDIATE")
        try:
            self._db.execute("INSERT INTO versions VALUES(0,NULL,?,?,?)",("initial",payload,_checksum(payload)))
            self._db.execute("INSERT OR REPLACE INTO metadata VALUES('current_version','0')")
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK"); raise

    @property
    def current(self):
        row=self._db.execute("SELECT value FROM metadata WHERE key='current_version'").fetchone()
        if row is None: raise RuntimeError("current version metadata is missing")
        version=int(row[0])
        item=self._db.execute("SELECT parent_version,change_id,state_json,checksum FROM versions WHERE version=?",(version,)).fetchone()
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
        """Build and persist a derived patch inside one SQLite transaction."""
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
        self._db.execute("BEGIN IMMEDIATE")
        try:
            row = self._db.execute(
                "SELECT value FROM metadata WHERE key='current_version'"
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
                "SELECT 1 FROM versions WHERE change_id=? AND version<>0 LIMIT 1",
                (candidate_id,),
            ).fetchone()
            if duplicate is not None:
                raise ValueError(f"candidate {candidate_id!r} has already been committed")

            state_row = self._db.execute(
                "SELECT state_json,checksum FROM versions WHERE version=?",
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
                "INSERT INTO versions VALUES(?,?,?,?,?)",
                (next_version, current, candidate_id, payload, _checksum(payload)),
            )
            self._db.execute(
                "UPDATE metadata SET value=? WHERE key='current_version'",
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
        cumulative_keys = {
            "cumulative_retention_budget",
            "retention_estimand_digest",
            "retention_reference_id",
        }
        if set(configuration) not in (required, required | cumulative_keys):
            raise ValueError("decision_config must contain exactly the frozen gate parameters")
        if configuration["confidence_method"] != "hoeffding":
            raise ValueError("sequential decision configuration requires Hoeffding confidence")

        def number(value, name, *, allow_infinite=False):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number")
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be representable as a finite real number") from exc
            if math.isnan(value) or (not allow_infinite and not math.isfinite(value)):
                raise ValueError(f"{name} must be finite")
            if (allow_infinite or name in {"confidence_z", "retention_weight", "cumulative_retention_budget"}) and value < 0:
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

        payload = {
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
        if cumulative_keys.issubset(configuration):
            cumulative_budget = configuration["cumulative_retention_budget"]
            estimand_digest = configuration["retention_estimand_digest"]
            reference_id = configuration["retention_reference_id"]
            if cumulative_budget is None:
                if estimand_digest is not None or reference_id is not None:
                    raise ValueError(
                        "retention estimand and reference require a cumulative retention budget"
                    )
                payload.update({
                    "cumulative_retention_budget": None,
                    "retention_estimand_digest": None,
                    "retention_reference_id": None,
                })
            else:
                payload["cumulative_retention_budget"] = number(
                    cumulative_budget, "cumulative_retention_budget"
                )
                if (
                    not isinstance(estimand_digest, str)
                    or len(estimand_digest) != 64
                    or any(character not in "0123456789abcdef" for character in estimand_digest)
                ):
                    raise ValueError("retention_estimand_digest must be a lowercase SHA-256 digest")
                if not isinstance(reference_id, str) or not reference_id.strip():
                    raise ValueError("retention_reference_id must be a non-empty string")
                payload["retention_estimand_digest"] = estimand_digest
                payload["retention_reference_id"] = reference_id
        return payload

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
        cumulative_expected = expected | {
            "cumulative_retention_budget",
            "retention_estimand_digest",
            "retention_reference_id",
        }
        if set(parsed) not in (expected, cumulative_expected) or parsed.get("confidence_method") != "hoeffding":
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
                **({
                    "cumulative_retention_budget": (
                        None if parsed["cumulative_retention_budget"] is None
                        else float(parsed["cumulative_retention_budget"])
                    ),
                    "retention_estimand_digest": parsed["retention_estimand_digest"],
                    "retention_reference_id": parsed["retention_reference_id"],
                } if set(parsed) == cumulative_expected else {}),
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

        decision_config is mandatory for protocol-v2 reservations. The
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
        self._db.execute("BEGIN IMMEDIATE")
        try:
            current_row = self._db.execute(
                "SELECT value FROM metadata WHERE key='current_version'"
            ).fetchone()
            if current_row is None or int(current_row[0]) != expected_version:
                from .store import ConcurrentKnowledgeUpdate
                raise ConcurrentKnowledgeUpdate("knowledge version changed before sequential validation")
            frozen_evaluator = self._db.execute(
                "SELECT value FROM metadata WHERE key='sequential_evaluator_digest'"
            ).fetchone()
            if frozen_evaluator is None:
                self._db.execute(
                    "INSERT INTO metadata(key,value) VALUES('sequential_evaluator_digest',?)",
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
                    "INSERT INTO metadata(key,value) VALUES('sequential_engine_config_digest',?)",
                    (engine_config_digest,),
                )
            elif frozen_config[0] != engine_config_digest:
                raise ValueError(
                    "engine_config_digest differs from the immutable sequential configuration"
                )
            used_source = self._db.execute(
                "SELECT 1 FROM sequential_rounds WHERE validation_source_key=?",
                (validation_source_id,),
            ).fetchone()
            if used_source is not None:
                raise ValueError("validation_source_id has already been consumed")
            existing_protocols = {
                int(row[0])
                for row in self._db.execute(
                    "SELECT DISTINCT protocol_version FROM sequential_rounds"
                )
            }
            if existing_protocols and existing_protocols != {2}:
                raise ValueError(
                    "cannot mix legacy sequential alpha-spending protocols with protocol 2; "
                    "start a new SQLite validation ledger"
                )
            cursor = self._db.execute(
                """INSERT INTO sequential_rounds
                   (candidate_digest,evaluator_digest,validation_source_id,
                    validation_source_key,expected_version,protocol_version,status)
                   VALUES(?,?,?,?,?,2,'reserved')""",
                (
                    candidate_digest,
                    evaluator_digest,
                    validation_source_id,
                    validation_source_id,
                    expected_version,
                ),
            )
            round_index = int(cursor.lastrowid)
            self._db.executemany(
                "INSERT INTO metadata(key,value) VALUES(?,?)",
                (
                    (f"sequential_decision_config:{round_index}", decision_config_digest),
                    (f"sequential_decision_config_payload:{round_index}", decision_config_payload),
                ),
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
        round_fraction = Fraction.from_float(alpha) / (round_index * (round_index + 1))
        claim_fraction = round_fraction / 2
        round_alpha = float(round_fraction)
        per_claim_alpha = float(claim_fraction)
        if Fraction.from_float(per_claim_alpha) > claim_fraction:
            per_claim_alpha = math.nextafter(per_claim_alpha, 0.0)
        if (
            not math.isfinite(round_alpha)
            or not math.isfinite(per_claim_alpha)
            or round_alpha <= 0.0
            or per_claim_alpha <= 0.0
        ):
            raise ValueError("sequential alpha allocation underflowed; refusing an uncertifiable round")
        self._db.execute("BEGIN IMMEDIATE")
        try:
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
                    "INSERT INTO metadata(key,value) VALUES('sequential_familywise_alpha',?)",
                    (repr(alpha),),
                )
            elif float(family_row[0]) != alpha:
                raise ValueError(
                    "familywise_alpha differs from the immutable sequential family alpha"
                )
            cursor = self._db.execute(
                """UPDATE sequential_rounds
                   SET familywise_alpha=?, per_claim_alpha=?
                   WHERE round_index=? AND status='reserved'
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
                "SELECT 1 FROM sequential_units WHERE unit_key=?",
                (unit_id,),
            ).fetchone()
            if used is not None:
                raise ValueError(f"sampling unit {unit_id!r} has already been consumed")
        if rows:
            self._db.executemany(
                """INSERT INTO sequential_units(unit_id,unit_key,round_index,role)
                   VALUES(?,?,?,?)""",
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
                "SELECT unit_id,role FROM sequential_units WHERE round_index=?",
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
                "WHERE round_index=? GROUP BY role",
                (round_index,),
            )
        }

    def abstain_sequential_round(self, round_index, *, sample_units=()):
        """Consume a reserved round and its source even when no commit occurs."""
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
            raise ValueError("round_index must be a positive integer")
        self._db.execute("BEGIN IMMEDIATE")
        try:
            row = self._db.execute(
                "SELECT status FROM sequential_rounds WHERE round_index=?",
                (round_index,),
            ).fetchone()
            if row is None or row[0] != "reserved":
                raise ValueError("sequential round is missing or already finalized")
            if sample_units:
                self._verify_reserved_units(round_index, sample_units)
            self._db.execute(
                "UPDATE sequential_rounds SET status='abstained' WHERE round_index=?",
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
        cumulative_retention_budget=_UNSET,
        retention_estimand_digest=_UNSET,
        retention_reference_id=_UNSET,
        retention_candidate_losses=None,
        retention_predecessor_losses=None,
        retention_pair_unit_ids=None,
        retention_predecessor_version=None,
    ):
        """Atomically consume validation units, commit state, and finalize a round.

        This is a persistence and decision-recomputation boundary, not a trusted
        statistical evaluator. It verifies reserved unit identities and
        recomputes the configured gate from the observations supplied by the
        caller. When a cumulative-retention policy is frozen in the round
        configuration, it also reconstructs candidate-minus-predecessor
        differences from the raw paired arrays, checks their IDs against the
        reserved old-task unit set, and verifies the appended ledger against
        the committed state and sample manifest. It still cannot prove that
        those arrays were actually measured on the declared units or that the
        evaluator/source was honest. Direct callers must not treat this API as
        independent provenance or evaluator verification; an externally
        controlled evaluation/data-pipeline boundary remains necessary.
        """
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
        decision_configuration = {
            "confidence_method": "hoeffding",
            "confidence_z": confidence_z,
            "retention_weight": retention_weight,
            "retention_budget": retention_budget,
            "future_gain_bounds": future_gain_bounds,
            "old_task_damage_bounds": old_task_damage_bounds,
        }
        if cumulative_retention_budget is not _UNSET:
            decision_configuration.update({
                "cumulative_retention_budget": cumulative_retention_budget,
                "retention_estimand_digest": retention_estimand_digest,
                "retention_reference_id": retention_reference_id,
            })
        decision_config_digest = self._sequential_decision_config_digest(
            decision_configuration
        )
        if self._candidate_digest(evaluation.candidate) != candidate_digest:
            raise ValueError("evaluation candidate does not match the frozen candidate digest")
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
            raise ValueError("round_index must be a positive integer")
        self._db.execute("BEGIN IMMEDIATE")
        try:
            round_row = self._db.execute(
                """SELECT candidate_digest,expected_version,status,per_claim_alpha,evaluator_digest,
                          familywise_alpha
                   FROM sequential_rounds WHERE round_index=?""",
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
                   JOIN metadata AS payload ON payload.key=?
                   WHERE digest.key=?""",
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
            if round_row[3] is None or round_row[5] is None:
                raise ValueError("sequential round has no pre-validation alpha allocation")
            if (
                evaluation.confidence_method != "hoeffding"
                or evaluation.confidence_alpha != float(round_row[3])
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

            stored_decision_config = json.loads(stored_decision_payload)
            has_cumulative_config = "cumulative_retention_budget" in stored_decision_config
            stored_cumulative_budget = (
                None if not has_cumulative_config
                or stored_decision_config.get("cumulative_retention_budget") is None
                else float(stored_decision_config["cumulative_retention_budget"])
            )
            if stored_cumulative_budget is not None:
                if (
                    cumulative_retention_budget is _UNSET
                    or retention_estimand_digest is _UNSET
                    or retention_reference_id is _UNSET
                ):
                    raise ValueError("cumulative retention identity must be supplied to the transaction")
                if (
                    cumulative_retention_budget != stored_cumulative_budget
                    or retention_estimand_digest != stored_decision_config["retention_estimand_digest"]
                    or retention_reference_id != stored_decision_config["retention_reference_id"]
                ):
                    raise ValueError("cumulative retention identity differs from the frozen round configuration")
                expected_version = int(round_row[1])
                if type(retention_predecessor_version) is not int or retention_predecessor_version != expected_version:
                    raise ValueError("retention predecessor version does not match the reserved state version")
                reserved_rows = self._validated_unit_rows(round_index, sample_units)
                expected_old_ids = tuple(
                    row[0] for row in reserved_rows if row[2] == "old_task_damage"
                )
                if not expected_old_ids:
                    raise ValueError("cumulative retention requires reserved old-task sampling units")
                reconstructed_damages = _paired_loss_damage_upper_bounds(
                    retention_candidate_losses,
                    retention_predecessor_losses,
                    retention_pair_unit_ids,
                    expected_old_ids,
                )
                try:
                    supplied_damages = tuple(float(value) for value in old_task_damages)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("old-task damages must be finite numeric values") from exc
                if supplied_damages != reconstructed_damages:
                    raise ValueError(
                        "old-task damage vector does not match the storage-reconstructed paired losses"
                    )
            elif any(value is not None for value in (
                retention_candidate_losses,
                retention_predecessor_losses,
                retention_pair_unit_ids,
                retention_predecessor_version,
            )):
                raise ValueError("paired retention evidence supplied without a frozen cumulative retention policy")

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
                sequential_round_index=round_index,
                familywise_alpha=float(round_row[5]),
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
            current_row = self._db.execute(
                "SELECT value FROM metadata WHERE key='current_version'"
            ).fetchone()
            if current_row is None or int(current_row[0]) != expected_version:
                raise ConcurrentKnowledgeUpdate("knowledge changed during sequential validation")
            candidate_id = evaluation.candidate.candidate_id
            duplicate = self._db.execute(
                "SELECT 1 FROM versions WHERE change_id=? AND version<>0 LIMIT 1",
                (candidate_id,),
            ).fetchone()
            if duplicate is not None:
                raise ValueError(f"candidate {candidate_id!r} has already been committed")
            state_row = self._db.execute(
                "SELECT state_json,checksum FROM versions WHERE version=?",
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
            if stored_cumulative_budget is not None:
                from rid.core.retention import (
                    LEDGER_KEY,
                    retention_state_digest,
                    validate_retention_ledger,
                )
                next_state = dict(state)
                next_state.update(dict(patch))
                ledger = next_state.get(LEDGER_KEY)
                validated_ledger = validate_retention_ledger(
                    ledger,
                    reference_id=stored_decision_config["retention_reference_id"],
                    budget=stored_cumulative_budget,
                    estimand_digest=stored_decision_config["retention_estimand_digest"],
                )
                if ledger != validated_ledger or not validated_ledger["entries"]:
                    raise ValueError("cumulative retention patch must contain a canonical appended ledger")
                latest_entry = validated_ledger["entries"][-1]
                manifest_payload = json.dumps(
                    list(sample_units), separators=(",", ":"), ensure_ascii=False
                )
                expected_manifest_digest = _checksum(manifest_payload)
                if (
                    latest_entry["candidate_id"] != candidate_id
                    or latest_entry["damage_upper_bound"] != recomputed.old_task_damage_ucb
                    or latest_entry["predecessor_version"] != expected_version
                    or latest_entry["committed_version"] != next_version
                    or latest_entry["sample_manifest_digest"] != expected_manifest_digest
                    or latest_entry["predecessor_state_digest"] != retention_state_digest(state)
                    or latest_entry["committed_state_digest"] != retention_state_digest(next_state)
                ):
                    raise ValueError(
                        "cumulative retention ledger entry does not bind this candidate, state, and paired sample manifest"
                    )
            state.update(dict(patch))
            payload = _canonical(state)
            self._check_payload_size(payload)
            self._db.execute(
                "INSERT INTO versions VALUES(?,?,?,?,?)",
                (next_version, expected_version, candidate_id, payload, _checksum(payload)),
            )
            self._db.execute(
                "UPDATE metadata SET value=? WHERE key='current_version'",
                (str(next_version),),
            )
            self._db.execute(
                """UPDATE sequential_rounds
                   SET status='committed',committed_version=? WHERE round_index=?""",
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
        self._db.execute("BEGIN IMMEDIATE")
        try:
            row=self._db.execute("SELECT state_json,checksum FROM versions WHERE version=?",(version,)).fetchone()
            if row is None: raise ValueError("unknown knowledge version")
            payload,digest=row
            if _checksum(payload)!=digest: raise RuntimeError(f"checksum mismatch for version {version}")
            self._check_payload_size(payload)
            state=json.loads(payload)
            if not isinstance(state,dict): raise RuntimeError(f"state for version {version} is not a JSON object")
            self._db.execute("UPDATE metadata SET value=? WHERE key='current_version'",(str(version),))
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        return self.current

    def verify_integrity(self)->bool:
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
                "SELECT 1 FROM sequential_rounds WHERE evaluator_digest<>? LIMIT 1",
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
        decision_metadata_keys = set()
        for round_index, expected_version, family_alpha, claim_alpha, status, committed_version, protocol_version in self._db.execute(
            """SELECT round_index,expected_version,familywise_alpha,per_claim_alpha,
                      status,committed_version,protocol_version
               FROM sequential_rounds ORDER BY round_index"""
        ):
            digest_key = f"sequential_decision_config:{round_index}"
            payload_key = f"sequential_decision_config_payload:{round_index}"
            digest_row = self._db.execute(
                "SELECT value FROM metadata WHERE key=?", (digest_key,)
            ).fetchone()
            payload_row = self._db.execute(
                "SELECT value FROM metadata WHERE key=?", (payload_key,)
            ).fetchone()
            if protocol_version == 0:
                if digest_row is not None or payload_row is not None:
                    raise RuntimeError(
                        f"legacy sequential round {round_index} has unexpected decision metadata"
                    )
            elif protocol_version in {1, 2}:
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
                if protocol_version in {0, 1}:
                    # Preserve validation of historical protocol rows.
                    expected_claim_alpha = 3.0 * float(family_alpha) / (math.pi ** 2 * round_index ** 2)
                    valid_alpha = math.isclose(
                        float(claim_alpha), expected_claim_alpha, rel_tol=1e-12, abs_tol=0.0
                    )
                else:
                    exact_claim_alpha = (
                        Fraction.from_float(float(family_alpha))
                        / (2 * round_index * (round_index + 1))
                    )
                    expected_claim_alpha = float(exact_claim_alpha)
                    if Fraction.from_float(expected_claim_alpha) > exact_claim_alpha:
                        expected_claim_alpha = math.nextafter(expected_claim_alpha, 0.0)
                    valid_alpha = float(claim_alpha) == expected_claim_alpha
                if not valid_alpha:
                    raise RuntimeError(f"invalid alpha allocation for round {round_index}")
            if status == "committed":
                if family_alpha is None or committed_version not in known:
                    raise RuntimeError(f"committed sequential round {round_index} has no valid commit")
                version_row = self._db.execute(
                    "SELECT parent_version FROM versions WHERE version=?", (committed_version,)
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

    def backup(self,destination:str|Path):
        destination=Path(destination)
        if destination.resolve()==Path(self.path).resolve():
            raise ValueError("backup destination must differ from the live database")
        destination.parent.mkdir(parents=True,exist_ok=True)
        target=sqlite3.connect(str(destination))
        try: self._db.backup(target)
        finally: target.close()

    def close(self): self._db.close()
    def __enter__(self): return self
    def __exit__(self,*_): self.close()

__all__=["SQLiteKnowledgeStore"]