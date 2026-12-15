"""PostgreSQL test-store isolation helpers."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from threading import Lock

import pytest

from rid.lkr.postgres_store import PostgresKnowledgeStore as _PostgresKnowledgeStore

_SCHEMA_LOCK = Lock()
_TEST_SCHEMAS: set[str] = set()


def postgres_test_dsn() -> str:
    dsn = os.environ.get("RID_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("RID_TEST_POSTGRES_DSN is not configured; PostgreSQL integration test skipped")
    return dsn


def schema_for_test_key(key) -> str:
    digest = hashlib.sha256(str(Path(key).resolve()).encode("utf-8")).hexdigest()[:28]
    return "rid_test_" + digest


def register_test_schema(schema: str) -> None:
    with _SCHEMA_LOCK:
        _TEST_SCHEMAS.add(schema)


def take_test_schemas() -> tuple[str, ...]:
    with _SCHEMA_LOCK:
        result = tuple(_TEST_SCHEMAS)
        _TEST_SCHEMAS.clear()
        return result


class PostgresTestStore(_PostgresKnowledgeStore):
    """Map a pytest temporary path to an isolated PostgreSQL schema."""

    def __init__(self, database_key, initial_state=None, **kwargs):
        dsn = postgres_test_dsn()
        schema = kwargs.pop("schema", None) or schema_for_test_key(database_key)
        register_test_schema(schema)
        super().__init__(dsn, initial_state, schema=schema, **kwargs)
