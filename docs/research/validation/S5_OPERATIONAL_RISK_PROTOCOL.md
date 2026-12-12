# S5 — Operational reliability, admission risk, and useful coverage

> **ARCHIVED — 2026-12-13:** This is a historical S1–S6 research record, not an active experiment plan or release gate. The milestone was not proven and remains **NOT PASSED**. Preserve this document and its evidence for provenance; do not treat protocol text, code, tests, synthetic results, or CI as confirmatory proof. See [the S1–S6 archive disposition](../archive/S1_S6_ARCHIVE.md).


**Status:** persistence/integrity tests exist; safety and calibrated-admission claims are NOT established.

## Hypotheses

H1: The update pipeline recovers to a valid prior state after injected operational faults without partial/corrupt commits.  
H2: Its admission score is calibrated sufficiently to bound harmful-admission risk while retaining useful nonzero coverage on independent outcomes.

## Fault-injection matrix

Exercise the actual candidate evaluation → validation → commit path under:
- process termination before, during, and after durable write;
- disk-full, permission, I/O, and checksum failures;
- concurrent writers and stale parent-version submissions;
- rollback to prior versions and rollback after restart;
- duplicate request/action IDs and retried requests (idempotency);
- reordered, delayed, expired, or replayed actions;
- malformed/non-finite payloads and corrupted snapshots;
- crash/restart at every transaction boundary.

For each case assert atomicity, version monotonicity, hash integrity, no duplicate effect, correct stale-action rejection, deterministic recovery, and preserved audit trail. Define expected state machine and invariants before tests. Run on supported storage/platform configurations and disclose scope.

## Statistical evaluation

Define harmful admission as an accepted update whose prespecified old-task harm exceeds the domain harm limit or whose required future utility criterion fails. Report:
- false-admission risk among admitted updates and among all proposals;
- useful coverage = proportion of eligible proposals admitted and meeting the utility criterion;
- abstention rate and reasons;
- calibration curve, Brier/log score where applicable, reliability bins with counts;
- one-sided confidence bounds for harmful-admission risk and lower bound for useful coverage;
- repeated/adaptive decision correction or time-uniform procedure.

Evaluate on independent proposal episodes and clusters; tune thresholds on discovery data only. A low false-admission estimate caused by zero admissions is not success: useful coverage must clear its minimum.

## Acceptance criteria

Freeze maximum harmful-admission risk α, minimum useful coverage c_min, calibration tolerance, confidence level, fault matrix, and supported deployment envelope before test. Require the upper one-sided bound on harmful-admission risk ≤ α AND lower one-sided bound on useful coverage ≥ c_min. Every injected fault must satisfy its specified recovery invariant. Report unsupported fault classes as untested.

## Scope boundary

SQLite multi-process integrity tests support only the tested local storage configuration. Persistence, rollback, and crash recovery are operational reliability evidence, not safety certification, security certification, or proof of calibrated risk. S5 is NOT PASSED pending fresh statistical evaluation and full-path fault testing.
