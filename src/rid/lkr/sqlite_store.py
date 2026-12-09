"""Crash-conscious SQLite persistence adapter for LKR."""
from __future__ import annotations
import hashlib, json, sqlite3
from pathlib import Path
from typing import Any, Mapping
from rid.core.evaluation import CandidateEvaluation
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
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript("""
        CREATE TABLE IF NOT EXISTS versions(
          version INTEGER PRIMARY KEY,
          parent_version INTEGER,
          change_id TEXT NOT NULL,
          state_json TEXT NOT NULL,
          checksum TEXT NOT NULL,
          FOREIGN KEY(parent_version) REFERENCES versions(version)
        );
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        """)
        if self._db.execute("SELECT COUNT(*) FROM versions").fetchone()[0]==0:
            if initial_state is None: raise ValueError("initial_state required for a new database")
            self._insert_initial(initial_state)
        else:
            self.verify_integrity()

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
        except Exception:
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
    ):
        """Build and persist a derived patch inside one SQLite transaction.

        The patch factory receives a defensive state snapshot and must be
        side-effect-free; external effects cannot be rolled back.
        """
        if not isinstance(evaluation, CandidateEvaluation):
            raise TypeError("evaluation must be a CandidateEvaluation")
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
        except Exception:
            self._db.execute("ROLLBACK")
            raise
        return KnowledgeVersion(next_version, json.loads(payload), current, candidate_id)

    def apply(
        self,
        evaluation: CandidateEvaluation,
        patch: Mapping[str, Any],
        *,
        expected_version: int | None = None,
    ):
        """Apply a fixed patch atomically, optionally enforcing an expected version."""
        if not isinstance(patch, Mapping):
            raise TypeError("patch must be a mapping")
        return self.apply_transaction(
            evaluation,
            lambda _state, _next_version: patch,
            expected_version=expected_version,
        )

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
        except Exception:
            self._db.execute("ROLLBACK")
            raise
        return self.current

    def verify_integrity(self)->bool:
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
