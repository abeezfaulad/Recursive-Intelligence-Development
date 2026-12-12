# RAF executable acceptance matrix

**Status:** Test plan; not evidence that tests exist or have passed  
**Rule:** Every row must be linked to an actual test, exact candidate SHA, command, environment, raw result, and reviewer before it can support a gate.

## RAF-1 — Mathematical and contract integrity

| Requirement ID | Required executable evidence | Status |
|---|---|---|
| RAF1-CLAIM-COVERAGE | Enumerate public mathematical/behavioral claims and ensure every claim has a register entry | NOT IMPLEMENTED / NOT RUN |
| RAF1-ASSUMPTION-BOUNDARY | Reject or clearly classify inputs outside each certificate's supported assumptions | NOT VERIFIED |
| RAF1-COUNTEREXAMPLE | Regression tests for known counterexamples and boundary cases within advertised domains | NOT VERIFIED |
| RAF1-NUMERICS | Conservative rounding/error-bound tests for numerical certificates | NOT VERIFIED |
| RAF1-INDEPENDENT-REVIEW | Human mathematical review record tied to proof, implementation, and candidate SHA | NOT RECORDED |

## RAF-2 — Algorithmic and implementation correctness

| Requirement ID | Required executable evidence | Status |
|---|---|---|
| RAF2-PYTHON-MATRIX | Clean install and required tests on every declared Python version (metadata currently declares >=3.10; classifiers list 3.10–3.13) | REQUIRES EXACT-CANDIDATE RUN |
| RAF2-PLATFORM-MATRIX | Install/contract suite for each explicitly declared OS/architecture | MATRIX NOT YET FROZEN |
| RAF2-OPTIONAL-DEPS | Required/optional dependency combinations and advertised feature tests | REQUIRES MATRIX |
| RAF2-PUBLIC-API | API contract and compatibility tests | NOT MAPPED |
| RAF2-MIGRATIONS | Historical schema/read compatibility tests | NOT MAPPED |
| RAF2-CLEAN-INSTALL | Build wheel/sdist, install exact artifact in clean environment, import and smoke test | REQUIRES EXACT-CANDIDATE RUN |

## RAF-3 — Knowledge preservation, transactions, and recovery

Issue #176 remains the source of truth for sequential SQLite per-task retention. Required cases include:

| Requirement ID | Required test behavior | Status |
|---|---|---|
| RAF3-TASK-RESERVATION | Durable unique sampling-unit IDs per protected task | BLOCKED BY #176 |
| RAF3-FROZEN-CONFIG | Task IDs, order, bounds, budgets, evaluator/config digests frozen and bound | BLOCKED BY #176 |
| RAF3-ALPHA-ALLOCATION | Correct allocation across aggregate and each task while preserving future-gain allocation | BLOCKED BY #176 |
| RAF3-EXACT-TASK-SET | Missing, extra, duplicate, substituted task IDs rejected | BLOCKED BY #176 |
| RAF3-RAW-RECOMPUTE | Aggregate and per-task bounds recomputed inside commit transaction | BLOCKED BY #176 |
| RAF3-V1-READ | Existing protocol-v1 sequential records remain readable | BLOCKED BY #176 |
| RAF3-CRASH-RESTART | Process interruption at reservation/validation/commit boundaries recovers atomically | NOT VERIFIED |
| RAF3-REPLAY | Replayed reservation/source/unit identities rejected | NOT VERIFIED |
| RAF3-CONCURRENCY | Concurrent reservation and commit races preserve serialization/invariants | NOT VERIFIED |
| RAF3-STALE-VERSION | Stale expected version rejected | NOT VERIFIED |
| RAF3-TAMPER | Altered budgets, ranges, observations, payloads, and task identity rejected | NOT VERIFIED |
| RAF3-INTEGRITY | Database integrity check, corruption fail-closed, backup/restore consistency | NOT VERIFIED |

Do not create placeholder tests that pass without exercising the real code path. Add tests alongside the implementation and verify each one fails before the fix where practical.

## RAF-4 — Adaptation utility and regression

| Requirement ID | Required executable evidence | Status |
|---|---|---|
| RAF4-FUNCTIONAL | Feature-level documented input/output/state-transition contract tests | NOT MAPPED |
| RAF4-BASELINE | Prespecified baseline comparison for every advertised performance advantage | NOT MAPPED |
| RAF4-REPORTING | Preserve raw observations, failures, abstentions, effect sizes, uncertainty, resource costs | NOT VERIFIED |
| RAF4-EVIDENCE-LABEL | Distinguish FUNCTIONAL, ENGINEERING, SYNTHETIC, SCIENTIFIC evidence in reports | NOT IMPLEMENTED |

## RAF-5 — Safety, governance, and abuse resistance

| Requirement ID | Required executable evidence | Status |
|---|---|---|
| RAF5-THREAT-MODEL | Versioned threat model and trust-boundary tests | NOT MAPPED |
| RAF5-OBSERVATION | Raw observation validation and tamper detection | NOT VERIFIED |
| RAF5-AUTHENTICITY | Authenticated source receipt verification where independent-source claims are made | NO DEPLOYED CUSTODIAN VERIFIED |
| RAF5-REPLAY | Receipt/reservation replay rejected | NOT VERIFIED |
| RAF5-KEY-LIFECYCLE | Key identity, rotation, revocation and invalid-key rejection for authenticated mode | NOT VERIFIED |
| RAF5-COVERAGE | Prespecified feature-specific coverage floor and uncertainty test | THRESHOLDS NOT SET |
| RAF5-HARMFUL-ADMISSION | Prespecified harmful-admission ceiling and evaluation procedure | THRESHOLDS NOT SET |
| RAF5-ABSTAIN-ALL | Universal abstention fails useful-operation criterion | NOT IMPLEMENTED |
| RAF5-RESOURCE | Enforce resource limits; document unmeasured GPU/memory/child-process/energy dimensions | PARTIAL ACCOUNTING |
| RAF5-AUDIT | Tamper-evident audit record and unauthorized modification tests | NOT VERIFIED |
| RAF5-SECURITY-REVIEW | Independent human security review record | NOT RECORDED |

## RAF-6 — Reproducibility and release operations

| Requirement ID | Required executable evidence | Status |
|---|---|---|
| RAF6-EXACT-SHA | All required workflow runs refer to exact candidate SHA | REQUIRES CANDIDATE |
| RAF6-ARTIFACT-BINDING | Tested and distributed wheel/sdist digests match manifest | NOT VERIFIED |
| RAF6-SBOM | SBOM and provenance attestation resolve to immutable digests | NOT VERIFIED |
| RAF6-CLEAN-INSTALL | Install exact wheel on every declared supported environment | NOT VERIFIED |
| RAF6-PROTECTIONS | Live branch/tag/publishing protection configuration inspected | OWNER/ADMIN VERIFICATION REQUIRED |
| RAF6-REVIEW | Independent human release evidence review | NOT RECORDED |
| RAF6-AUTHORIZATION | Explicit human publication authorization for exact SHA and digests | NOT AUTHORIZED |

## Acceptance discipline

- These statuses describe the plan's present evidence gaps, not a computed RAF gate outcome.
- Do not convert a test plan row to PASS until an actual test exists, runs on the exact candidate, and its raw result is retained.
- Do not infer gate passage from workflow success alone.
- A test that does not exercise the advertised backend, trust boundary, or artifact is not evidence for that requirement.
