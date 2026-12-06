# Changelog

All notable changes to RID are documented here. RID is experimental research software; version numbers describe software milestones, not scientific validation.

## Unreleased

### Changed
- Restore RID as the framework name and `rid` as the canonical Python import namespace.
- Use `ridpy` as the PyPI distribution name; retain the previously published `relavect` project as a separate historical distribution.
- Prepare release automation and documentation for the RID repository identity.

## 0.3.0a1 — 2026-12-06 (historical RELAVECT distribution)

This release was published under the separate PyPI project name `relavect`. Its source history and artifacts remain unchanged.

### Added
- Optional two-layer GCN/GAT graph-classification laboratory using PyTorch Geometric.
- Synthetic few-shot experiment runner with separated discovery, validation, retention, and final-query sets.
- OGB ogbg-molhiv scaffold-split experiment adapter with categorical atom/bond embeddings, ROC-AUC reporting, and untouched official test evaluation after the decision.
- Stratified internal train-split partitioning tests.
- Python console commands for the research benchmarks.
- Build, package verification, tag-triggered GitHub release, and optional PyPI Trusted Publishing workflow.

### Notes and limitations
- The OGB adapter is code, not a completed real-data result until its manual workflow is run and artifacts reviewed.
- The internal discovery/validation/retention partitions are stratified random subsets of the official training split, not mutually scaffold-disjoint. The official validation and test splits remain separate.
- Edge thinning is a narrow training-time structural regularizer, not a complete implementation of RID's five-module architecture.
- No claim of superiority over GCN, GAT, PyTorch Geometric, or other AI systems is made.
- The package is pre-alpha and APIs may change.
