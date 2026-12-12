# Archive: RID S1–S6 scientific validation programme

**Archived:** 2026-12-13  
**Disposition:** CLOSED AS UNPROVEN; NOT PASSED  
**Applies to:** the historical S1–S6 research programme and its milestone-specific protocols  
**Software release effect:** S1–S6 are not prerequisites for the RIDPy 2.0.0 experimental software release. They remain prerequisites for any future claim that RID has demonstrated the corresponding scientific benefits.

## Decision

The repository does not contain adequate evidence to prove S1–S6. The programme is therefore archived rather than kept as an indefinitely active release gate.

This is an archival disposition, **not a scientific pass, a negative proof that RID can never work, or a claim that the six hypotheses are false**. The correct conclusion is that the required confirmatory evidence was not obtained. No S1–S6 result may be described as validated, completed, independently replicated, or proven.

The archive preserves the historical record—including negative, mixed, inconclusive, synthetic-only, protocol-only, and unexecuted work. It does not delete research files, experiment artifacts, code, tests, or Git history.

## Final milestone dispositions

| Milestone | Historical evidence available | Final disposition |
|---|---|---|
| S1 — future-task few-shot adaptation | Earlier holdout was consumed; later source work and development results did not produce a fresh, lawful, preregistered, adequately powered confirmatory test. Historical pilot results were inconclusive and do not establish benefit. | **NOT PROVEN — archived.** No transfer-benefit claim. |
| S2 — knowledge retention | Exploratory evidence was mixed/negative. No confirmatory sequential-task stream established improved retention while preserving future utility. Sequential per-task retention is also explicitly excluded from RIDPy V2. | **NOT PROVEN — archived.** No general retention-benefit claim. |
| S3 — relational structure and FLIS attribution | Synthetic mechanism-isolation work showed behavior on a constructed generator. No real-data factorial intervention established that FLIS-guided interventions caused attributable benefit. | **NOT PROVEN — archived.** Synthetic mechanism results remain narrowly described. |
| S4 — sample and resource efficiency | Synthetic pilots were exploratory; timing was inconclusive and reported memory allocation increased. No preregistered, practically meaningful matched-budget advantage was established. | **NOT PROVEN — archived.** No efficiency-superiority claim. |
| S5 — uncertainty and harmful-update control | Persistence, transaction, and fault-injection tests establish software behavior, not calibrated harmful-admission risk. Useful coverage and calibrated risk were not demonstrated. | **NOT PROVEN — archived.** No general safety/calibration claim. |
| S6 — cross-domain generalization and independent replication | Protocol and source planning exist, but no independent multi-domain confirmatory evaluation or external end-to-end replication was completed. | **NOT PROVEN — archived.** No generalization or replication claim. |

## Evidence interpretation

The following distinctions remain mandatory:

- Passing unit tests, integration tests, CI, package builds, and persistence stress tests are software evidence only.
- Synthetic experiments support claims only about their specified generators and settings.
- Mathematical results remain conditional on their stated assumptions and scope; they do not establish empirical utility.
- Protocols, preregistration templates, data-source assessments, and readiness audits are plans or feasibility records, not experiment outcomes.
- A historical negative or inconclusive result must not be omitted or re-labelled as a pass.

The S1 holdout exposure remains a permanent exclusion. Retired or rights-unapproved datasets (including GOOD-PCBA and OGB MolHIV under the repository's current policy) must not be revived to manufacture a result.

## Archive boundaries

The following records remain in place as historical material:

- `S1_VALIDATION_READINESS_2026-12-11.md`
- `SCIENTIFIC_VALIDATION_BRIDGE.md`
- `validation/S2_S6_EVIDENCE_TRACKER.md`
- `validation/S2_RETENTION_V2_PROTOCOL.md`
- `validation/S3_REAL_DATA_FLIS_INTERVENTION_PROTOCOL.md`
- `validation/S4_EFFICIENCY_PROTOCOL.md`
- `validation/S5_OPERATIONAL_RISK_PROTOCOL.md`
- `validation/S6_CROSS_DOMAIN_PROTOCOL.md`
- `../../release/RID_V2_RELEASE_READINESS.md` (historical audit snapshots; consult this archive for the current scientific disposition)

These documents are not active experiment authorizations. Existing code and tests are retained where they serve the software API, regression coverage, mathematical utilities, or reproducibility.

## Reopening policy

Reopening any of these scientific questions requires a separately approved research project with:

1. A new, lawful, provenance-audited data source and genuinely untouched task population.
2. A newly specified estimand, practical effect margin, sampling unit, power analysis, and multiplicity plan.
3. A preregistered protocol and frozen code/configuration/split/analysis hashes before confirmatory outcomes are accessed.
4. Explicit separation of development, validation, and confirmatory data.
5. Independent review of the protocol and an independent end-to-end reproduction.
6. Publication of all outcomes, including negative results, failures, exclusions, abstentions, and uncertainty.

Reopening one hypothesis does not automatically reopen or pass the other milestones. Any new programme must use a new versioned research plan rather than silently resuming this archived sequence.

## RIDPy V2 release boundary

RIDPy 2.0.0 may be considered separately as an **experimental software release** after its actual software, packaging, security, provenance, and publication checks pass. It must not be called a validated research release and must not claim RID-specific superiority, general transfer benefit, general retention benefit, calibrated safety, cross-domain generalization, or independent replication on the basis of S1–S6.

The software release audit must test the shipped implementation and documented limitations. It must not require completing this archived scientific programme.
