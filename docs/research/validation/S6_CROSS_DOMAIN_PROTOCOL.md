# S6 — Independent cross-domain validation

> **ARCHIVED — 2026-12-13:** This is a historical S1–S6 research record, not an active experiment plan or release gate. The milestone was not proven and remains **NOT PASSED**. Preserve this document and its evidence for provenance; do not treat protocol text, code, tests, synthetic results, or CI as confirmatory proof. See [the S1–S6 archive disposition](../archive/S1_S6_ARCHIVE.md).


**Status:** source-audit and protocol design; no independent multi-domain replication complete.

## Hypothesis

A frozen RID mechanism and decision policy generalize across independently sourced task families without exceeding family-specific harm limits, and an independent team can reproduce the principal result from the archived protocol and artifacts.

## Source-family audit

Build a source registry with at least one independently sourced candidate in each family:
- molecular graphs;
- non-molecular graphs (e.g., citation, knowledge, or infrastructure networks);
- tabular prediction;
- sequence/time-series prediction.

For every source record publisher, canonical citation, version/date, licence, terms, provenance, collection process, entity identity, label origin, known duplicates/derivatives, preprocessing, and cryptographic hashes. Do not count mirrors or repackagings of the same underlying observations as independent sources. Obtain licensing review before redistribution; default to source links and scripts, not redistribution of restricted archives.

## Source-level leakage controls

Deduplicate exact and near-duplicate entities across all splits and datasets; group by source entity, author/subject/institution/time-series subject as appropriate; prevent temporal look-ahead; fit vocabularies, scalers, imputers, feature selection, and embeddings on training data only; freeze split manifests and hashes; trace derived datasets to their parent sources; audit benchmark contamination and public pretraining exposure where feasible. Report unresolved provenance as a blocker, not as clean.

## Family-specific harm limits

For each family, define harm in domain-native units before outcomes (e.g., molecular assay degradation, network node/edge task degradation, tabular subgroup/overall loss, temporal forecast error and constraint violations). Set maximum acceptable harm and future-utility non-inferiority margins with domain-owner justification. Do not transfer a single numeric harm threshold across incompatible metrics. Report worst-group and tail harm in addition to averages.

## Cross-domain design and acceptance

Freeze one shared RID mechanism/policy and common decision semantics; permit only prespecified family-specific input adapters. Evaluate no-change, random, greedy, RID, and suitable family-specific baselines. Use independent source-level clusters and fresh held-out sources; report per-family effects, heterogeneity, failures, abstention/coverage, and multiplicity-adjusted intervals.

Minimum design target: at least three independent sources spanning at least two materially distinct families/domains, with all four families audited and explicit reasons for any family not executed. Acceptance requires every executed family to meet its own harm ceiling and utility non-inferiority gate; pooled benefit cannot conceal a family-level harm breach. An independent team must reproduce at least one end-to-end family from frozen artifacts without access to hidden test labels.

## Current gaps

GOOD-PCBA/PCBA is retired from RID's active research path and is not a candidate source for S6. A replacement molecular source must have independently verified rights and provenance before use. No independent source audit or cross-domain replication is complete. S6 remains NOT PASSED.
