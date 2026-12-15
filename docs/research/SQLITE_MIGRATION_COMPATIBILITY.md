> **Historical implementation note:** This document records the retired SQLite runtime adapter's internal schema migration behavior. SQLite is no longer a supported RID runtime backend. For current data transfer, use the read-only SQLite importer documented in [PostgreSQL LKR storage](../architecture/LKR_POSTGRESQL_STORAGE.md). Do not use the historical SQLite store or migration tests as current runtime instructions.

# SQLite sequential-ledger migration compatibility

## Scope and guarantee boundary

The SQLite store does not currently use a dedicated application schema-version
registry. `PRAGMA user_version` is not used as a migration-version contract.
The constructor therefore detects the historical layout from table and column
metadata and performs additive migrations.

This document records the legacy shapes exercised by the repository's
migration fixtures. It does **not** claim compatibility with every database
layout that may have existed in every unreleased development commit. An
unrecognized or internally inconsistent layout must fail closed; do not
silently infer or rewrite historical evidence.

## Verified legacy-shape matrix

| Shape exercised by tests | `sequential_rounds` | `sequential_units` | Expected migration |
| --- | --- | --- | --- |
| Legacy without alpha allocation columns | Base round columns and status; no `familywise_alpha`, `per_claim_alpha`, or `committed_version`; no `protocol_version` or canonical key | Raw `unit_id`, `round_index`, and `role`; no canonical key | Add missing alpha/commit/protocol/key columns, recover evaluator and alpha metadata, backfill canonical keys, create and validate unique indexes |
| Legacy with alpha allocation columns | Base round columns plus `familywise_alpha`, `per_claim_alpha`, and `committed_version`; no `protocol_version` or canonical key | Raw `unit_id`, `round_index`, and `role`; no canonical key | Preserve existing alpha allocations, add protocol/key columns, recover missing metadata, backfill canonical keys, create and validate unique indexes |
| Current migrated layout | Includes protocol version and canonical source key | Includes canonical unit key | Validate both unique-index definitions and all stored canonical values; migration is idempotent |

The tests also cover a partially migrated key layout with key columns already
present and malformed same-named indexes. Such indexes are rejected rather
than trusted merely because their names match.

## Migration transaction

The constructor performs the migration in this order:

```text
open SQLite connection
  |
  +-- enable connection-local foreign-key enforcement
  |
  +-- BEGIN IMMEDIATE
        |
        +-- create missing base tables
        +-- add missing legacy columns
        +-- migrate alpha-family metadata
        +-- migrate evaluator identity metadata
        +-- add/backfill canonical source and unit keys
        +-- create canonical unique indexes
        +-- inspect actual index definitions
        +-- initialize root version if this is a new database
        +-- verify complete store integrity
        |
        +-- COMMIT
  |
  +-- set persistent journal mode to WAL
  +-- set connection synchronous mode to FULL
  |
  +-- return initialized store
```

Any exception before commit attempts rollback and closes the constructor's
connection. If explicit rollback itself fails, closing the still-open SQLite
connection is the final rollback boundary. Failures after commit (for example,
a WAL or synchronous-mode setup failure) close the connection but do not claim
to undo an already committed migration.

## Canonical index contract

The store requires these exact indexes:

- `idx_sequential_rounds_source_key`: full, non-partial, unique index on
  `sequential_rounds(validation_source_key)`.
- `idx_sequential_units_unit_key`: full, non-partial, unique index on
  `sequential_units(unit_key)`.

Integrity verification checks table ownership, uniqueness, explicit-index
origin, partial-index status, indexed column, sort order, and BINARY collation
using SQLite schema introspection. A same-named but incompatible index is a
migration error.

## Reproduction

Run the migration and adversarial tests with:

```bash
pytest -q tests/test_sqlite_migration_atomicity.py
pytest -q tests/test_sequential_commit_protocol.py
pytest -q
```

The migration tests compare schema objects, table definitions, all table rows,
persistent database settings, foreign-key checks, and SQLite integrity checks
before and after injected failures. They also cover retry, idempotency,
process termination during an open migration transaction, writer-lock
contention, concurrent initialization, and cross-process replay reservation
races.

A successful test run is evidence for the shapes and scenarios above only.
It is not a compatibility guarantee for undocumented historical schemas.
