# PostgreSQL LKR persistence architecture

**Status:** implementation candidate on `research/rid-postgresql-storage-replacement`; not merged or released.

## Backend policy

RID retains two LKR implementations:

- `VersionedKnowledgeStore` is the dependency-free in-memory implementation.
- `PostgresKnowledgeStore` is the sole persistent runtime implementation.

SQLite is not a supported runtime backend. It is accepted only as a legacy import format by `rid-migrate-sqlite-to-postgres`. The PostgreSQL driver is optional:

```bash
python -m pip install "ridpy[postgres]"
```

## State and history model

The adapter stores canonical JSON state as immutable version rows. Each version contains its monotonically allocated version number, parent version, candidate/change identifier, exact canonical JSON bytes, and SHA-256 checksum. The `metadata.current_version` value selects the active version; rollback changes that pointer and never deletes or rewrites historical versions.

Nested mappings must have string keys. State must serialize as finite JSON, and the default canonical UTF-8 size limit is 64 MiB per version. Checksums detect accidental corruption; they do not authenticate the database against a malicious database administrator or attacker who can rewrite both payload and digest.

## Transaction and concurrency contract

All adapter writers that create versions or reserve sequential rounds lock the singleton `current_version` metadata row with PostgreSQL `SELECT ... FOR UPDATE`. This serializes commits against the same knowledge head. The expected-version guard is checked after acquiring that lock. Sequential round finalization additionally locks the round row, checks the frozen evidence and evaluation configuration, recomputes acceptance from raw observations, writes the new immutable version, updates the pointer, and finalizes the round in the same database transaction.

The adapter uses ordinary PostgreSQL transactions. It does not silently set cluster-wide durability settings. Operators must configure PostgreSQL `fsync`, `synchronous_commit`, backups, WAL archiving, replication, and failover according to their recovery-point and recovery-time objectives. A successful database commit is not by itself a guarantee against every infrastructure-level failover scenario.

Direct out-of-band SQL writes that bypass the adapter's locking and validation contract are unsupported. Each store owns one long-lived PostgreSQL session. Use a direct PostgreSQL connection or session-mode pooling; transaction-pooling proxies are unsupported because initialization and schema-scoped connections depend on session advisory locks and session `search_path` state. Multiple application processes may share one PostgreSQL database when using the adapter and a single authoritative writer primary.

## Sequential-validation ledger

The persistent adapter preserves the sequential protocol's source IDs, canonical source keys, sampling-unit IDs and keys, round indices, candidate/evaluator/configuration digests, alpha allocations, statuses, and committed-version pointers. Canonical replay identity is Unicode NFC normalization, surrounding-whitespace trimming, and case-folding. Unique indexes enforce replay prevention at the database level. Protocol-v0 history remains explicitly protocol-v0; the adapter does not invent missing decision-configuration evidence.

## SQLite import

The migration command:

1. opens the SQLite source using a read-only URI and holds a consistent read transaction;
2. checks SQLite integrity, foreign-key consistency, canonical version JSON, version checksums, and the current-version pointer;
3. validates sequential replay identities and rejects canonical collisions;
4. requires an empty PostgreSQL destination and imports all records in one PostgreSQL transaction;
5. verifies the resulting version history, checksums, sequential ledger, metadata, and exact row-level contents.

```bash
export RID_POSTGRES_DSN='postgresql://user:password@host:5432/rid'
rid-migrate-sqlite-to-postgres ./rid-knowledge.sqlite3
```

The importer never modifies the SQLite source and never merges into a non-empty destination. Keep the original database and an independent backup until the PostgreSQL result has been inspected and accepted. The migration does not convert historical protocol-v0 evidence into protocol-v1.

## Backup

`PostgresKnowledgeStore.backup(path)` uses the PostgreSQL `pg_dump` client in custom format. The PostgreSQL client tools must be installed and the connected role must have the required read privileges. The database password is removed from the child command line and supplied through `PGPASSWORD`; PostgreSQL warns that environment variables may be visible to other local users, so prefer a protected password file or service file for production. Inline `sslpassword` values are rejected because libpq has no environment-variable equivalent for encrypted client-key passphrases; put that value in a protected PostgreSQL service file instead. Restore with `pg_restore` into a separately provisioned database/schema and run `verify_integrity()` after restoration.

## Verification boundary

The PostgreSQL workflow runs integration tests against a real PostgreSQL 16 service. It covers persistence/reopen, rollback without history deletion, stale concurrent writers, mid-transaction failures, checksum corruption, state-size limits, sequential-validation behavior, pipeline integration, and SQLite migration. A skipped test due to a missing `RID_TEST_POSTGRES_DSN` is not passing integration evidence; CI is configured to provide the service explicitly.
