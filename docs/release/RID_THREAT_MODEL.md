# RIDPy threat model and trust-boundary register

**Status:** Initial threat-model inventory; not a completed security audit  
**Gate:** RAF-5  
**Scope:** RIDPy software contracts and local validation/persistence boundaries; deployment-specific systems require separate threat models.

## 1. Security objective

Prevent unsupported, malformed, replayed, unauthorized, or contradictory evidence and operations from causing an accepted update or a misleading assurance claim. Preserve enough tamper-evident evidence to reconstruct the decision under the declared threat model.

This document does not claim RIDPy is unhackable, secure against every local administrator, or independently validated in a deployed environment.

## 2. Assets

| Asset | Security property |
|---|---|
| Protected knowledge/task state | Integrity, version consistency, retention constraints, recoverability |
| Candidate/evaluator identity | Binding to the exact evaluated implementation/configuration |
| Validation reservations and sampling identities | Uniqueness, replay resistance, correct task association |
| Raw validation observations | Integrity, correct association, provenance where claimed |
| Decision configuration and statistical budgets | Immutability after reservation; correct allocation |
| Audit/decision records | Completeness, integrity, traceability |
| Release source and artifacts | Exact identity, provenance, authorization |
| Signing/authentication keys where deployed | Confidentiality where relevant, integrity, rotation and revocation |

## 3. Trust boundaries and known assumptions

| Boundary | Current/possible trust assumption | Required control/evidence | Residual limitation |
|---|---|---|---|
| Caller to validation API | Caller supplies IDs, ranges, observations, and protocol assertions | Strict schema/range validation, frozen reservation, raw-observation recomputation, replay rejection | Valid-looking caller input is not proof of genuine source data or IID sampling |
| Validation callback to engine | Callback behavior is application-supplied | Exact reservation/task matching, callback contract tests, immutable config binding | A client interface does not authenticate the callback's data source |
| Engine to SQLite store | Local transactional persistence | Atomic transaction, version checks, unique identities, integrity checks, crash/concurrency tests | SQLite checksums detect accidental corruption, not malicious rewriting by an attacker who can alter DB and checksums |
| Process to local filesystem/DB | Local OS permissions and host integrity | File permissions, backup/restore procedure, corruption fail-closed behavior | A privileged local attacker may replace or rewrite local state unless an external trust anchor is used |
| RIDPy client to external custodian (if deployed) | Custodian identity and key trust | Authenticated receipts, pinned/verifiable key identity, rotation/revocation, replay rejection, independent service review | A mock/client contract is not a deployed independent custodian |
| Build workflow to release artifact | CI identity and workflow integrity | Exact SHA binding, artifact digest, SBOM, provenance attestation, protected environment | A passing source workflow does not by itself prove the published artifact is identical |
| Release authority to package registry | Human/admin authorization | Protected publishing environment, trusted publisher, protected tags, exact artifact approval | Owner/admin settings must be verified live; documentation cannot establish their state |

## 4. Adversary capabilities to consider

The release threat model must explicitly state whether it considers:

- Malformed, oversized, duplicate, stale, or adversarial API payloads.
- A buggy or malicious caller fabricating observations, identifiers, ranges, or independence assertions.
- Replay or substitution of validation reservations and evidence.
- Concurrent callers racing reservations or commits.
- Process termination, disk-full, I/O failure, partial writes, and database corruption.
- A local attacker with ordinary user permissions versus a privileged host/database administrator.
- Compromised dependencies, build workflow, artifact store, or publishing credentials.
- Unauthorized release or publication of an artifact not reviewed/tested.
- Denial of service through resource exhaustion.

The supported adversary model must be frozen for a release; claims outside it are unsupported.

## 5. Evidence semantics — do not conflate these properties

1. **Input validation** shows that a payload conforms to a schema and configured ranges.
2. **Statistical recomputation** shows that supplied observations satisfy a configured mathematical decision rule.
3. **Observation integrity** shows that observations were not silently changed between reservation and commit.
4. **Source authenticity** attributes observations to a claimed source/provider.
5. **Sampling independence and holdout freshness** justify statistical assumptions and evaluation separation.
6. **Audit integrity** makes later alteration detectable under the declared threat model.

No one of these implies the others. Hashing caller-supplied data does not prove it is truthful. Unique IDs do not prove independent sampling. Recomputing caller-supplied raw observations does not authenticate their origin.

## 6. Required security tests and review

Link each test to a requirement ID in `RAF_EXECUTABLE_ACCEPTANCE_MATRIX.md`. At minimum include:

- Invalid schema, type, range, size, and duplicate payload tests.
- Reservation/task/candidate/configuration substitution tests.
- Replay and stale-version tests.
- Unauthorized operation and role/permission tests where authorization is provided.
- Concurrent reservation/commit tests.
- Process-crash, disk/I/O failure, and database corruption tests.
- Audit-record tampering tests under the declared attacker model.
- External receipt signature, unknown key, revoked key, rotation, and replay tests if independent custody is claimed.
- Resource exhaustion and fail-closed tests.
- Release artifact/source/workflow identity mismatch tests.

Require an independent human security reviewer to inspect the threat model, code paths, test evidence, deployment assumptions, and residual risks. Record expertise, conflicts, artifacts inspected, findings, and date.

## 7. Initial known limitations

- SQLite checksums are corruption checks, not cryptographic authentication against a malicious database writer.
- Caller-declared source IDs, sampling-unit IDs, IID assumptions, and observation ranges remain assertions unless an independent trust boundary verifies them.
- A query-custodian client contract or mock does not prove that an independent custodian service exists.
- Partial CPU/wall-clock/callback accounting is not complete GPU, memory, child-process, or energy accounting.
- Sequential SQLite per-task retention remains fail-closed pending issue #176.
- No security review or RAF-5 pass is established by this register.

## 8. Status

Initial threat model only. Every deployment and advertised security claim requires a scoped review and test evidence. No "unhackable" or universal security claim is permitted.
