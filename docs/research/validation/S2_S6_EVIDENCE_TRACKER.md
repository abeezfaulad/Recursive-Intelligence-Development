# RID S2–S6 scientific evidence tracker

> **ARCHIVED — 2026-12-13:** This is a historical S1–S6 research record, not an active experiment plan or release gate. The milestone was not proven and remains **NOT PASSED**. Preserve this document and its evidence for provenance; do not treat protocol text, code, tests, synthetic results, or CI as confirmatory proof. See [the S1–S6 archive disposition](../archive/S1_S6_ARCHIVE.md).


**Snapshot:** 2026-12-09  
**Branch:** research/s2-s6-scientific-validation-2026-12-09  
**Interpretation:** protocol/design progress is not milestone completion. No new scientific experiment was executed in this workstream.

| Milestone | Historical/evidence status | Current deliverable | Acceptance state | Principal blocker |
|---|---|---|---|---|
| S2 retention | v1 NOT PASSED; mixed/negative exploratory evidence | Separately versioned v2 hypothesis, metrics, controls, protocol | NOT PASSED; v2 not preregistered or run | S1 sequencing gate; fresh task stream/panel; frozen margins and review |
| S3 FLIS attribution | Synthetic attribution only; no real-data interventions | Real-data factorial intervention design, controls, freeze manifest requirements | NOT PASSED; design only | Fresh legal data, valid intervention catalogue, frozen split/schema, execution |
| S4 efficiency | Synthetic pilot exploratory; timing inconclusive; allocation +90.6 KB | Separate sample/fixed-quality/fixed-compute/resource protocol | NOT PASSED | S3 gate; matched hardware and instrumented runs |
| S5 operational risk | Persistence tests only; adaptive policies may abstain; risk-adjusted-single breached budgets in some shifts | Fault-injection matrix and calibrated-risk/coverage protocol | NOT PASSED | Full-path tests; independent calibration outcomes; frozen α and coverage floor |
| S6 cross-domain | Source planning only; no independent multi-domain replication | Four-family source audit, leakage controls, harm-limit and replication design | NOT PASSED | Independent licensed sources, family-specific limits, external reproduction |

## Dataset retirement disposition — 2026-12-09

GOOD-PCBA is retired from RID's active research and release-validation pipeline. No further GOOD-PCBA experiments, model training/tuning, redistribution, packaging, or publication are authorized by the project. Retained local copies and derived data are to be quarantined and handled for deletion under the data-retention process. Historical preflight and CPU-smoke runs are engineering diagnostics only; they are not S1 evidence, S3 attribution evidence, or model-performance results. The GOOD-PCBA source audit remains a historical record and is not a clearance determination. A replacement benchmark with independently verifiable rights is required before any molecular-graph S1/S3 work resumes. Separately, the automatic OGB MolHIV one-epoch real-data smoke is being changed to pull-request tests only, with data smoke available solely by explicit manual dispatch after validation (PR #134). That smoke is non-confirmatory and must not be treated as S1 evidence. OGB MolHIV is not yet an approved GOOD-PCBA replacement: official OGB documentation says it is adopted from MoleculeNet but does not establish upstream dataset-specific rights; the OGB repository's MIT notice identifies the repository/software licence, not by itself the underlying source data terms. Keep the OGB smoke manual-only until a separate source-rights audit and preregistered protocol are complete.

## Engineering remediation snapshot — 2026-12-09

Historical engineering-remediation snapshot from 2026-12-09. This table records the status at the time it was written and is not the current PR state. The applicable code changes from PRs #127–#130 and #132–#134 were consolidated into PR #125, which is now merged into `main`. Software integration does not change S1–S6 scientific acceptance states.

| Finding | Remediation | Status at snapshot | Evidence boundary |
|---|---|---|---|
| F-16 release tag mutation/stale evidence | [PR #128](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/128) | Draft; updated head removes automatic tag-triggered publication and is validation-only; 7/7 exact-head workflows passed | No release, tag creation/movement, or PyPI publication performed. Repository/environment protections remain unverified. |
| F-03 atomic retention commit; F-04 duplicate commits | [PR #129](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/129) | Draft; latest updates add defensive commit snapshots and strict version argument validation; exact-head CI queued/in progress | Full matrix not yet complete. Proposal lifecycle and Bonferroni denominator correction remain separate work. |
| F-01 face-local FLIS audit; F-06/F-07 Python coalition/numeric defects; F-09 Shapley/cap; F-11 scaling verification | [PR #130](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/130) | Draft; added gradient/Hessian estimation-error propagation and outward interval/bound widening. First exact-head CI exposed one overly strict equality assertion (0.002000000000000001 vs 0.002); corrected with approximate comparison and a new CI run is pending. | F-13 remains open: third-derivative bounds are caller-supplied and their truth over the full domain is not established; floating-point widening is not a machine-checked interval proof. |

Cross-language PR #127 now also rejects non-finite Shapley accumulation in Rust and TypeScript and aligns the Python adapter's error categories with the v2 specification; exact-head CI is pending. PR #133 proposes removing the retired GOOD-PCBA workflows and package CLI entry points; it is a draft and not merged.

Still open from the engineering audit: F-02 acceptance-object authenticity; F-05 evidence-to-commit provenance and append-only review; F-08 Unicode canonical-order parity; F-10 Rust/shared-fixture conformance; F-12 streaming/variance-controlled Hessian estimation; remaining F-13 outward-rounded certificate arithmetic and derivative-estimation error; remaining F-14 exception consistency in other APIs; F-15 memory/SQLite type and behavior parity (the engine history scan was removed in PR #129); and G-06 repeated-call statistical error control. These must not be marked complete by association with the PRs above.

## Evidence taxonomy

- **Observed software behavior:** tests of implementation under stated configurations.
- **Synthetic evidence:** generated by a simulator; supports mechanism diagnostics only.
- **Exploratory real-data evidence:** real source data but not frozen/confirmatory; no general claim.
- **Confirmatory real-data evidence:** protocol and holdout frozen before outcomes, with independent sampling/inference.
- **Independent replication:** a separate team reproduces from frozen artifacts and a fresh or legitimately held-out source.

Do not promote evidence between categories without satisfying the next category's requirements. The 500-seed synthetic-v2 benchmark is exploratory synthetic evidence, not real-world validation. Simulator-derived privileged targets for neural interaction scoring do not validate observable-only supervision.

## Global controls

- Preserve all raw runs, negative results, failures, abstentions, and consumed-holdout records.
- Never reuse consumed holdouts or previously accessed confirmatory identities.
- Freeze protocol, data/schema hashes, splits, code revision, metrics, margins, power rationale, and analysis before outcome access.
- Treat seeds as algorithmic repeats, not independent data units.
- Report effect sizes, uncertainty, coverage, harm, and all arms; zero admissions is not evidence of useful safe operation.
- Keep synthetic, exploratory real-data, confirmatory, and independent replication results in separate tables.
- S2–S6 do not pass by virtue of protocol documents or software tests.


### Historical automatic OGB MolHIV CI smokes — retention record

Before the manual-only gate was applied, earlier PR heads automatically executed the one-epoch OGB MolHIV data-path smoke. These were non-confirmatory CI diagnostics, not S1/S3 evidence, and are not approved for performance claims. The source-rights review is incomplete; no further OGB data access is authorized until the rights gate is deliberately satisfied.

Known output artifacts (small workflow output bundles; contents have not been inspected or reused):

| Workflow run | Artifact ID | Scheduled expiry |
|---:|---:|---|
| 48275328646 | 16269102753 | 2027-03-09T09:52:56Z |
| 48322755087 | 16294747829 | 2027-03-09T14:21:01Z |
| 48320782766 | 16292888248 | 2027-03-09T14:11:10Z |
| 48324792401 | 16296151706 | 2027-03-09T14:31:03Z |
| 48322489858 | 16296350007 | 2027-03-09T14:19:44Z |
| 48321687058 | 16293509300 | 2027-03-09T14:15:43Z |
| 48324073724 | 16294966477 | 2027-03-09T14:27:33Z |
| 48324016645 | 16295896004 | 2027-03-09T14:27:15Z |
| 48324217507 | 16296241191 | 2027-03-09T14:28:17Z |
| 48323071730 | 16294840991 | 2027-03-09T14:22:37Z |

The GitHub connection can inspect artifact metadata but does not expose artifact deletion. These artifacts have not been deleted. Repository owner must delete them manually in Actions → run → Artifacts, or allow expiry, according to retention policy. The OGB data-smoke workflow has been removed from the current `main` V2 candidate by merged PR #125. Older PR branches may still contain historical disabled workflow definitions; do not merge or re-enable those paths. Any future dataset use requires a new project decision, source-rights review, and preregistered protocol.

## Post-integration update — 2026-12-10

- Consolidated engineering PR #125 merged into `main` at `9ba8a489d8e4bf3438a52ca1232ce22db2d435997a2e0bc6eef5c7a63c4a878d`.
- The integrated LKR transaction path, FLIS v2 finite-set language bindings, package/release controls, and GOOD-PCBA/OGB source-tree removals are now on `main`.
- S1–S6 remain NOT PASSED. These S2–S6 files define proposed protocols and acceptance gates only; no experiment or milestone is thereby completed.
- The OGB MolHIV workflow file was removed from this PR branch as well, so merging the research protocols cannot reintroduce an OGB workflow/data-smoke path.
