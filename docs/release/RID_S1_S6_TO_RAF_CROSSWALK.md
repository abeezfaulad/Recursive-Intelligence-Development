# RID scientific S1–S6 and RIDPy RAF — authority and evidence crosswalk

**Status:** Proposed migration control; no milestone or RAF gate passed by this document  
**Purpose:** Prevent the RIDPy software assurance programme from being confused with RID Architecture scientific validation.

## 1. Two independent acceptance programmes

| Programme | Owner of the question | Acceptance framework | What passing means |
|---|---|---|---|
| RID Architecture scientific research | Do the research hypotheses hold under valid, independent, reproducible experiments? | Sequential S1–S6 protocols | Only the corresponding scientific claim is supported |
| RIDPy software engineering | Does the software satisfy its declared mathematical, behavioral, persistence, safety, compatibility, and release contracts? | RAF-1 through RAF-6 | Only the declared software scope is qualified |

Passing RAF does not pass S1–S6. Passing an S1–S6 experiment does not prove package correctness, persistence integrity, compatibility, or release provenance.

## 2. Scientific milestone preservation

| Scientific milestone | Original purpose | Status retained by this migration | Software evidence that may be shared | Evidence that must not be substituted |
|---|---|---|---|---|
| S1 | Future-task few-shot adaptation | NOT PASSED | Adapter/API contracts, synthetic integration smoke tests, executor invariants | Synthetic tests or package tests cannot establish positive unseen-task transfer |
| S2 | Knowledge retention | NOT PASSED; mixed/negative evidence remains as recorded | Per-task storage, transaction, rollback, and retention-invariant tests | A software retention transaction cannot turn prior scientific retention results positive |
| S3 | Relational structure and FLIS attribution | NOT PASSED; synthetic-only evidence remains synthetic | Exact finite-set kernel identities and implementation conformance tests | Synthetic attribution or narrow FLIS certificates cannot establish general scientific attribution |
| S4 | Sample/resource efficiency | NOT PASSED; exploratory evidence remains exploratory | Runtime/resource instrumentation and reproducible benchmark harness tests | Engineering timings do not establish scientific sample/compute efficiency |
| S5 | Uncertainty, harmful-update control, useful coverage | NOT PASSED | Fail-closed controls, ledger integrity, audit logging, fault-injection tests | Storage tests or universal abstention do not establish calibrated harmful-admission risk with useful coverage |
| S6 | Cross-domain generalization and independent replication | NOT PASSED; protocol/exploratory evidence remains as recorded | Cross-platform/package reproducibility tooling | Software compatibility does not establish cross-domain generalization or independent replication |

The exact scientific protocols, dependencies, data restrictions, and milestone labels remain governed by the existing S1–S6 research documents. This crosswalk does not alter them.

## 3. Evidence classification rules

Every item mapped between programmes must be labelled:

- **SOFTWARE-ONLY:** supports a specified RAF engineering requirement only.
- **SCIENTIFIC-ONLY:** supports a specified S1–S6 research claim only.
- **SHARED-INFRASTRUCTURE:** a primitive can be inspected by both programmes, but each programme must independently validate the property it relies on.
- **PROHIBITED-REUSE:** evidence or data retired, consumed, unlicensed, exposed, contaminated, or otherwise disqualified; no reuse to manufacture a pass.

Classification must be recorded with immutable source SHA, artifact digest, exact procedure, environment, date, provenance, and reviewer. A classification is not a validity finding or a pass.

## 4. Non-transferable conclusions

The following inferences are prohibited:

1. RAF-1 mathematical claim review does not establish S1 transfer benefit.
2. RAF-3 database correctness does not establish S2 scientific retention benefit.
3. RAF-2 finite-set FLIS kernel tests do not establish S3 real-data attribution.
4. RAF-4 runtime measurements do not establish S4 scientific efficiency.
5. RAF-5 fail-closed or audit tests do not establish S5 calibrated risk and useful coverage.
6. RAF-6 reproducible packaging does not establish S6 cross-domain replication.
7. A scientific result does not waive a software defect, security issue, or release-control failure.

## 5. Prohibited reuse and status integrity

Retired, consumed, unlicensed, previously exposed, contaminated, or otherwise disqualified data and holdouts remain prohibited for fresh confirmatory use. A new dataset name, transformed copy, or new software test does not restore independence.

No S1–S6 status may be edited as part of RAF adoption. Any future scientific status change must follow the original scientific protocol and independent review. Any RAF status change must be tied to an exact RIDPy candidate and its own evidence bundle.

## 6. Authority statement

RAF adds a software assurance programme; it does not replace, supersede, reorder, or modify S1–S6. The two programmes have separate acceptance authorities, evidence records, reviewers, and release/claim consequences.
