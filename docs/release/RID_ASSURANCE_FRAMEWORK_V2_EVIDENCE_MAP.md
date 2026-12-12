# RIDPy V2 — RAF Evidence Mapping and Migration Register

**Status:** Initial mapping; pending verification  
**Date:** 2026-12-12  
**Framework:** [RID Assurance Framework (RAF)](RID_ASSURANCE_FRAMEWORK_V2.md)

## 1. Why this register exists

This register prevents the new software qualification framework from overwriting the scientific record. It maps existing evidence to the new gate structure while preserving the original meaning and limitations of that evidence.

A reference in this table means "candidate evidence to inspect", not "gate passed".

## 2. Gate-by-gate initial mapping

| RAF gate | Existing evidence to inspect | Initial status | Known limitation / next proof required |
|---|---|---|---|
| RAF-1 Mathematical and contract integrity | Formal proof-obligation register; FLIS bounds and certificates; stability and retention derivations; public API contracts | PENDING | Review every public guarantee against its assumptions and implementation. General FLIS F-13 remains open; narrow certificates must not be generalized. |
| RAF-2 Algorithmic correctness | Python test suite; Rust/TypeScript FLIS conformance tests; package build and compatibility workflows; adversarial/numerical tests | PENDING | Re-run all required tests on one exact candidate SHA. Verify clean installation and supported runtime matrix; CI success on another SHA is not candidate evidence. |
| RAF-3 Knowledge preservation | One-shot task-wise retention implementation; sequential SQLite ledger; issue #176; transaction and rollback tests | PENDING | Sequential SQLite per-task retention is explicitly unsupported/fail-closed until issue #176 acceptance criteria are implemented and tested. Verify every backend separately. |
| RAF-4 Adaptation utility | Synthetic benchmarks; baseline comparisons; structural transfer experiments; runtime/resource measurements | PENDING | Synthetic results are engineering/research evidence only within their workload. No scientific superiority claim. Report neutral, negative, and low-coverage results. |
| RAF-5 Safety and governance | Fail-closed validation paths; alpha-spending ledger; query-custodian client contract; resource budgets; audit records | PENDING | Client contracts do not prove an independent custodian exists. Sampling identifiers do not prove independence or source authenticity. Test actual deployment trust boundaries. |
| RAF-6 Reproducibility and release operations | CI workflows; build artifacts; SBOM/supply-chain workflow; release readiness records; PyPI publishing configuration | PENDING | Verify exact artifact/commit, protected publishing environment, trusted publisher, tag/branch protections, and release authorization. Historical workflow passes do not qualify a new candidate. |

## 3. Evidence that must retain its original scientific meaning

- **S1:** Remains NOT PASSED unless its original scientific protocol is genuinely completed and reviewed. Retired or consumed datasets must not be recycled as fresh confirmatory evidence. Synthetic adapter tests do not establish real-world learner integration or future-task superiority.
- **S2:** Retention evidence remains mixed/negative where previously reported. A software retention invariant can be tested under RAF-3, but it does not retroactively make the S2 scientific result positive.
- **S3:** Synthetic-only evidence remains synthetic-only. It may support a narrowly scoped engineering test, not generalization.
- **S4–S6:** Exploratory/protocol evidence remains exploratory/protocol evidence until their original scientific requirements are met.
- **FLIS:** A valid narrow certificate remains narrow. It does not prove arbitrary neural-network, multiclass, ReLU, or general third-derivative guarantees.

## 4. Known release and operational blockers to carry forward

1. Issue #176: durable per-task retention in sequential SQLite validation is not implemented; the affected mode must remain fail-closed.
2. General FLIS F-13 remains open; do not advertise a universal third-derivative certificate.
3. External query-custodian service and pinned-key deployment are not established by the client-side contract alone.
4. Exact release SHA secret, protected `pypi` environment, Trusted Publisher configuration, and administrator branch/tag protections require owner verification as recorded in the release-readiness documentation.
5. Independent human review is not replaced by CI or AI review.
6. No stable `ridpy==2.0.0` publication, tag, or release is authorized by this mapping.

This list is a carry-forward checklist, not an exhaustive audit. Recheck current repository state before making a release decision.

## 5. Migration rules

- Do not delete, rename, or rewrite the original S1–S6 research records as part of this migration.
- Do not modify their result labels to make RAF appear to pass.
- Do not merge unrelated research or implementation branches as a side effect of introducing RAF.
- Map each evidence item to an immutable commit, artifact digest, command, environment, and date before assigning a gate outcome.
- A missing evidence item is PENDING, not PASS.
- A contradicted guarantee is FAIL until the claim is narrowed or corrected and retested.
- If a feature is excluded from the V2 supported scope, document that exclusion in public API/release documentation and verify it is not accidentally enabled.

## 6. Initial decision

**No RAF gate is passed by this register.** This is a migration baseline. A separate evidence review must determine gate outcomes against an exact release candidate. The framework is designed to make a defensible software release possible without pretending that unresolved scientific claims have been proven.
