# Changelog

All notable changes to RID are documented here. RID is experimental research software; version numbers describe software milestones, not scientific validation.

## Unreleased

### Added
- Add a pinned GOOD-PCBA metadata preflight, masked multi-label GNN adapter, split-preserving loader, and manual CPU smoke workflow; model smoke execution remains pending.
- Add a write-once preregistration manifest helper binding completed protocol bytes to a full Git revision.
- Add a finite-query MSE stability inequality and numerical checker for the ridge-readout setting.
- Harden SQLite persistence against corrupted current/rollback state and non-finite JSON values.
- Strengthen SDPE hypothesis review isolation and preserve observed/simulated CKEE provenance.
- Add an independent mathematical review packet; external review remains pending.
- Add a clean public PyPI installation workflow and release version-alignment checks.
- Add a second-order gradient/Hessian approximation for finite-set FLIS interactions, with deterministic truncation-error bounds conditional on a caller-supplied uniform third-derivative bound.

## 0.3.1a1 — 2026-12-06 (RID pre-release)

### Changed
- Restore RID as the framework name and `rid` as the canonical Python import namespace.
- Use `ridpy` as the PyPI distribution name; retain the previously published `relavect` project as a separate historical distribution.
- Align package metadata, public imports, CLI entry points, and repository links with the RID identity.
- Add tag-triggered release automation for verified source and wheel distributions, GitHub Releases, and PyPI Trusted Publishing.

### Verification
- Main-branch RID tests and benchmark workflow passed.
- Package build, Twine metadata validation, and isolated wheel installation passed.
- Optional GCN/GAT and OGB MolHIV workflows passed; the OGB run was a one-seed/one-epoch pipeline smoke test only.
- No claim of scientific superiority or confirmatory real-data performance is made.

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
