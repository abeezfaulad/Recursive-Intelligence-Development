"""Shared cleanup for isolated PostgreSQL integration-test schemas."""
from __future__ import annotations

import os

import pytest

from tests.pg_helpers import take_test_schemas


@pytest.fixture(autouse=True)
def _drop_postgres_test_schemas():
    yield
    schemas = take_test_schemas()
    dsn = os.environ.get("RID_TEST_POSTGRES_DSN")
    if not schemas or not dsn:
        return
    import psycopg
    from psycopg import sql

    with psycopg.connect(dsn, autocommit=True) as connection:
        for schema in schemas:
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
            )
