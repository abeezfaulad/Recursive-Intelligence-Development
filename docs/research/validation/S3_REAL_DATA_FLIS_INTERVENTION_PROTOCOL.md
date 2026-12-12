# S3 — Real-data FLIS intervention protocol

> **ARCHIVED — 2026-12-13:** This is a historical S1–S6 research record, not an active experiment plan or release gate. The milestone was not proven and remains **NOT PASSED**. Preserve this document and its evidence for provenance; do not treat protocol text, code, tests, synthetic results, or CI as confirmatory proof. See [the S1–S6 archive disposition](../archive/S1_S6_ARCHIVE.md).


**Status:** design only; no real-data intervention result is claimed. Synthetic attribution remains synthetic evidence.

## Hypothesis

A prespecified FLIS-guided structural-interaction selection policy improves a task-relevant outcome over matched non-FLIS selection when the underlying relational structure is causally relevant, and its measured interaction attribution is distinguishable from shuffled and negative controls.

## Dataset and unit

Candidate first domain: molecular graphs using a replacement source with independently verified, legally usable terms and a training/discovery/validation split grouped by scaffold/source entity. GOOD-PCBA is retired from RID's active pipeline and must not be downloaded, executed, trained on, or used for new results. Its historical preflight/smoke outputs are engineering diagnostics only. A fresh dataset release/source or independently held-out source is required before molecular-graph S3 work resumes.

Before outcomes, freeze:
- source URL/version/access date, licence/provenance review, archive SHA-256 and extracted-file hashes;
- schema, canonicalization, node/edge feature definitions, missing-label policy, inclusion/exclusion rules;
- entity/scaffold grouping algorithm and hash, train/discovery/validation/test split manifests and hashes;
- model architecture, initialization, adaptation steps, compute budget, seeds, intervention catalogue, FLIS order/approximation settings;
- primary estimand, metrics, multiplicity, confidence procedure, and all exclusions.

## Interventions and controls

Factorial arms separate (A) relation information present/removed or rewired, and (B) FLIS-guided selection enabled/disabled. Controls:
1. no structural change;
2. degree/type-preserving relation shuffle;
3. random valid intervention matched on edit count and compute;
4. greedy non-FLIS score;
5. FLIS-guided intervention;
6. negative-control intervention that should not affect the target mechanism.

Molecular edits must pass chemistry/valence/feature-schema validity checks. If a valid chemistry-preserving intervention cannot be defined, use a clearly labelled non-chemical internal relational representation and do not claim molecular causal attribution. Apply interventions to cloned graphs; preserve labels and non-intervened features. Record ordered edit payloads, before/after graph hashes, and operation counts.

## Outcomes

Primary: paired held-out query outcome contrast for FLIS-guided vs best matched control, aggregated at the prespecified independent source/scaffold cluster. Secondary: FLIS attribution calibration/error against exact finite-set computation on feasible subsets; intervention validity rate; effect heterogeneity; compute; retention damage; abstention/coverage.

For the factorial mechanism claim, estimate the preregistered interaction contrast (relation manipulation × FLIS policy). Report uncertainty and all negative controls. Do not infer causality from attribution scores alone.

## Acceptance criteria

- Data/schema/split hashes and protocol hash frozen before outcome access.
- No source/entity overlap across partitions; no preprocessing fitted on validation/test.
- Primary paired contrast clears the preregistered practical superiority margin with the prespecified one-sided interval.
- Negative controls behave within preregistered equivalence bounds; chemistry/schema validity is 100% for included interventions.
- Exact-vs-approximate FLIS error is within its mathematically justified bound on all audited cases.
- Independent replication on a fresh source is required before a general real-data attribution claim.

## Evidence separation and blockers

Synthetic attribution and Hessian-interval recovery are mechanism checks only. The existing intervention executor is a generic editing bridge, not a trained real-data intervention experiment. The GOOD-PCBA adapter is historical/retired and is not an eligible data path. The paired episode callbacks still rely on caller-owned task populations, valid edits, and leakage-free callbacks. No real-data S3 pass is supported. Blocked on fresh legal data provenance, a chemically/semantically valid intervention catalogue, preregistration, and independent review.
