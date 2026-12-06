# Changelog

All notable changes to RELAVECT are documented here. RELAVECT is experimental research software; version numbers describe software milestones, not scientific validation.

## Unreleased

### Added
- Adopt `relavect` as the PyPI distribution and canonical import namespace; retain `rid` imports and `rid-*` commands for compatibility.
- Unified public API facade and package-root exports.
- Evidence-linked five-module research pipeline with explicit researcher review, independent validation gate, and guarded knowledge commits.
- SQLite-backed end-to-end pipeline persistence test.

### Validation
- Integrated pipeline revision CI: 76 tests passed, 1 skipped; package wheel/source builds and isolated wheel installation passed; optional GCN/GAT and OGB MolHIV smoke workflows passed.
- The subsequent SQLite integration test is being validated in CI before merge.

## 0.3.0a1 — 2026-12-06

### Added
- Optional two-layer GCN/GAT graph-classification laboratory using PyTorch Geometric.
- Synthetic few-shot experiment runner with separated discovery, validation, retention, and final-query sets.
- OGB ogbg-molhiv scaffold-split experiment adapter with categorical atom/bond embeddings, ROC-AUC reporting, and untouched official test evaluation after the RELAVECT decision.
- Stratified internal train-split partitioning tests.
- Python console commands: `rid-benchmark`, `rid-gnn-lab`, and `rid-ogb-molhiv`.
- Build, package verification, tag-triggered GitHub release, and optional PyPI Trusted Publishing workflow.

### Notes and limitations
- The OGB adapter is code, not a completed real-data result until its manual workflow is run and artifacts reviewed.
- The internal discovery/validation/retention partitions are stratified random subsets of the official training split, not mutually scaffold-disjoint. The official validation and test splits remain separate.
- Edge thinning is a narrow training-time structural regularizer, not a complete implementation of RELAVECT's five-module architecture.
- No claim of superiority over GCN, GAT, PyTorch Geometric, or other AI systems is made.
- The package is pre-alpha and APIs may change.
