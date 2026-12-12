# RIDPy V2 — RAF Evidence Mapping and Migration Register

**Status:** Initial mapping; all gate statuses PENDING  
**Date:** 2026-12-12  
**Framework:** [RID Assurance Framework](RID_ASSURANCE_FRAMEWORK_V2.md)  
**Crosswalk:** [S1–S6 to RAF evidence crosswalk](RID_S1_S6_TO_RAF_CROSSWALK.md)

## 1. Purpose and interpretation

RAF is a separate RIDPy software qualification programme. S1–S6 remain the sequential RID Architecture scientific acceptance programme. This register maps candidate evidence; a reference is not a pass.

No RAF gate is passed by this register. No scientific status is changed by this register. Every item must be rechecked against an exact candidate SHA and immutable evidence artifact before it can support a gate decision.

## 2. Gate status baseline

| Gate | Initial status | Candidate evidence | Required next verification |
|---|---|---|---|
| RAF-1 Mathematical and contract integrity | PENDING | FLIS identities/bounds, stability and retention derivations, API contracts, proof-obligation records | Complete claim register; verify proof assumptions against runtime/API; independent mathematical review; numerical error analysis |
| RAF-2 Algorithmic and implementation correctness | PENDING | Python tests; Rust/TypeScript finite-set FLIS conformance; package build; compatibility workflows | Freeze exact supported matrix; run clean install and all required tests on exact candidate; verify public API/schema compatibility |
| RAF-3 Knowledge preservation and recovery | PENDING | One-shot per-task retention; sequential SQLite ledger; issue #176; transaction/recovery tests | Complete backend-specific matrix; #176 remains fail-closed until its acceptance criteria and tests pass |
| RAF-4 Adaptation utility and regression | PENDING | Functional tests, synthetic benchmarks, baselines, resource measurements | Label each artifact FUNCTIONAL/ENGINEERING/SYNTHETIC/SCIENTIFIC; prespecify baselines for advertised advantages; preserve negative outcomes |
| RAF-5 Safety and governance | PENDING | Fail-closed paths, alpha-spending ledger, query-custodian client contract, partial resource budgets, audit records | Threat model; distinguish recomputation from authenticity/independence; verify deployed custodian only if claimed; prespecify coverage/risk criteria where applicable |
| RAF-6 Reproducibility and release operations | PENDING | CI workflows, package artifacts, SBOM/supply-chain workflow, release-readiness records | Exact release manifest; artifact provenance; independent human review; verify owner/admin publication protections and authorization |

## 3. Scientific status preservation

The following are the repository's existing research dispositions as represented in the scientific evidence records. This migration does not alter them:

- **S1:** NOT PASSED. Synthetic adapter tests and software contracts do not establish real-world future-task superiority. Previously consumed/exposed holdout identities remain permanently ineligible for fresh confirmatory use.
- **S2:** NOT PASSED; prior retention evidence remains mixed/negative where recorded. Software transaction correctness is not a positive scientific retention result.
- **S3:** NOT PASSED; synthetic-only attribution evidence remains synthetic-only and does not establish generalization.
- **S4:** NOT PASSED; exploratory efficiency evidence does not establish the scientific efficiency claim.
- **S5:** NOT PASSED; storage/fail-closed tests do not establish calibrated harmful-admission risk with useful coverage.
- **S6:** NOT PASSED; protocol/exploratory work does not establish independent cross-domain replication.
- **FLIS:** narrow certificates remain limited to their proved assumptions and domains. General F-13 remains open.

The authoritative scientific protocols and tracker remain the source of truth for exact milestone status and sequencing.

## 4. Evidence classification

Every artifact mapped into RAF must receive exactly one primary classification:

| Classification | Meaning | Permitted use |
|---|---|---|
| SOFTWARE-ONLY | Tests implementation, contracts, packaging, transactions, or operational behavior | May support specified RAF requirements; cannot support scientific outcomes |
| SCIENTIFIC-ONLY | Experiment under an S1–S6 scientific protocol | May support only the corresponding scientific milestone; not a substitute for software contract tests |
| SHARED-INFRASTRUCTURE | A reusable primitive such as a deterministic executor, ledger, or run-manifest tool | May support a narrowly named software invariant; scientific use still requires its own protocol and validation |
| PROHIBITED-REUSE | Retired, consumed, unlicensed, exposed, contaminated, or otherwise disqualified evidence/data | Must not be used to qualify either programme or manufacture a new result |

Each record must also identify source commit, artifact digest, command/procedure, environment, date, reviewer, and any access/provenance restrictions. Classification does not imply validity or passage.

## 5. Known blockers and limits

1. **Issue #176:** sequential SQLite durable per-task retention is not implemented; the affected configuration must remain fail-closed. Required acceptance criteria are recorded in the issue.
2. **FLIS F-13:** general third-derivative guarantee remains open. Do not generalize narrow affine-logit/binary-logistic or other restricted certificates.
3. **Evidence provenance:** statistical recomputation from caller-supplied raw observations does not authenticate their source, prove sampling independence, or establish holdout freshness.
4. **Custodian:** a client contract/mock is not an independent custodian deployment. Do not claim independent custody without a deployed provider, authenticated receipts, verifiable keys, and an audited trust boundary.
5. **Coverage:** where a feature claims selective/guarded operation, no universal-abstention result can qualify as useful operation. Feature-specific coverage and harmful-admission thresholds must be fixed before evaluation.
6. **Human review:** CI and AI reviews are not independent human approval.
7. **Release controls:** administrator branch/tag protections, protected publishing environment, Trusted Publisher, exact release-SHA binding, and owner authorization must be verified from current live configuration before publication. Historical status notes are not proof of current configuration.
8. **Publication:** this register does not authorize a stable tag, GitHub Release, PyPI publication, or package version change.

## 6. Evidence and exclusion rules

- Preserve original S1–S6 files, protocols, datasets, and outcome records; do not rename or rewrite them as RAF outcomes.
- Do not use scientific findings to pass a software gate or software tests to pass a scientific milestone.
- Do not reuse retired, consumed, unlicensed, exposed, or disqualified data.
- Map evidence to immutable commits and artifact digests.
- Missing or unaudited evidence is PENDING; contradictory evidence is FAIL until corrected and retested.
- An excluded feature is not considered passed. Prove it is technically unavailable in the supported release and disclose the limitation.
- Recheck live repository state; historical readiness documents may contain superseded snapshots.

## 7. Initial decision

**All RAF-1 through RAF-6 remain PENDING.** This is a migration baseline only. The framework and evidence map must receive independent review before adoption. No release or merge is authorized by these documents.
