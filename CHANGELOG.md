# Changelog

All notable changes to RID are documented here. RID is experimental research software; version numbers describe software milestones, not scientific validation.

## 0.3.0a1 — 2026-12-06

### Added
- Optional two-layer GCN/GAT graph-classification laboratory using PyTorch Geometric.
- Synthetic few-shot experiment runner with separated discovery, validation, retention, and final-query sets.
- OGB ogbg-molhiv scaffold-split experiment adapter with categorical atom/bond embeddings, ROC-AUC reporting, and untouched official test evaluation after the RID decision.
- Stratified internal train-split partitioning tests.
- Python console commands: `rid-benchmark`, `rid-gnn-lab`, and `rid-ogb-molhiv`.
- Build, package verification, tag-triggered GitHub release, and optional PyPI Trusted Publishing workflow.

### Notes and limitations
- The OGB adapter is code, not a completed real-data result until its manual workflow is run and artifacts reviewed.
- The internal discovery/validation/retention partitions are stratified random subsets of the official training split, not mutually scaffold-disjoint. The official validation and test splits remain separate.
- Edge thinning is a narrow training-time structural regularizer, not a complete implementation of RID's five-module architecture.
- No claim of superiority over GCN, GAT, PyTorch Geometric, or other AI systems is made.
- The package is pre-alpha and APIs may change.
