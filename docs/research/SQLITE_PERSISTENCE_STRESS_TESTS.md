> **Historical test record:** The SQLite persistence tests below describe a retired backend and do not establish current PostgreSQL guarantees. The current integration-test contract is in [PostgreSQL LKR storage](../architecture/LKR_POSTGRESQL_STORAGE.md) and the `RID PostgreSQL LKR Integration` workflow. These results are retained only as historical engineering evidence.

# RID SQLite persistence stress-test record

**Status:** test coverage added; not a production-readiness certification.

The SQLite adapter uses WAL mode, FULL synchronous commits, BEGIN IMMEDIATE for version writes, SHA-256 checksums, strict JSON state validation, and a default 64 MiB serialized-state limit per version. The size limit can be configured or explicitly disabled. Backups cannot target the live database path. This document distinguishes what the tests exercise from what remains unproven.

## Automated tests added

1. **Concurrent writer serialization:** six independent SQLite connections are opened against one database and synchronized before applying updates. The test checks that SQLite serializes the write transactions, version numbers remain unique and contiguous, each version has a valid parent, the final state contains all updates, and integrity verification passes.
2. **Injected transactional failure:** a SQLite trigger aborts the version insert after the write transaction begins. The test checks that the transaction rolls back without leaving a partial version or changing the current-version pointer, then verifies a later valid commit succeeds.
3. **Abrupt process exit before commit:** a child process begins a write transaction, inserts a version and changes the current pointer, then exits via os._exit before COMMIT. Reopening the store must recover the prior committed version, with SQLite integrity and application checksums intact.
4. **Abrupt process exit after commit:** a child process calls the real store apply method, then exits via os._exit without closing the connection. Reopening must retain the committed version and pass integrity checks.
5. Existing tests cover reopen/persistence, version history, rollback, rejection of failed evaluations, backup, and engine integration. Additional regression tests reject oversized initial/updated states, nested non-string mapping keys, and backup attempts targeting the live database.

These tests exercise process termination and SQLite recovery on the CI filesystem. They do not simulate operating-system crash, power loss, filesystem corruption, storage-controller behavior, network filesystems, or simultaneous processes on separate hosts.

## Required before production use

- Test backup restoration after an interrupted write and verify both SQLite integrity and application-level checksums.
- Exercise multiple processes, lock contention, busy-timeout behavior, and read/write contention.
- Test disk-full and I/O-error behavior where a safe test filesystem is available.
- Define migration/versioning policy for schema changes.
- Define backup frequency, retention, restore drills, and operational monitoring.
- Review filesystem and platform assumptions; do not put a local SQLite WAL database on an unsupported network filesystem.
- Obtain external security and reliability review.

SQLite WAL with synchronous FULL improves durability behavior under documented assumptions, but no software test here can guarantee survival of every hardware or power failure. RID's store remains a local research persistence adapter, not a distributed database or production data platform.
