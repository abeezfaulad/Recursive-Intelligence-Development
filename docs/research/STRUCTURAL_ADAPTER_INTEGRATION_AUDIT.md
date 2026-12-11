# Structural adapter integration audit

**Status:** updated source-level audit of the RIDPy research path. A deterministic graph-conditioned ridge adapter is implemented and exercised through the matched episode runner on synthetic fixtures. A production PyG/GNN adapter, external query-custodian deployment, compute enforcement, and confirmatory study remain unestablished.

## Executive finding

The repository now contains a concrete, tested path from a candidate structural edit to a fresh learner fit:

1. `StructuralGraph` and `apply_intervention` apply immutable relationship edits and produce canonical graph hashes.
2. `StructuralRidgeAdapter` materializes each candidate from the same immutable base graph, encodes the edited structure into fixed-width learner inputs, fits a fresh ridge regressor on support examples only, and returns graph/input/model hashes.
3. `tests/test_structural_ridge_adapter.py` verifies that edits change model inputs and adapted model state, that the base graph is not mutated, and that the real adapter is called through `run_matched_structural_episode` with separate discovery and validation tasks.
4. The new `query_custodian.py` contract lets the selection process send a frozen selection artifact to an external custodian and receive only a verified scalar query-loss receipt.

This is meaningful synthetic engineering integration. It is not a production GNN, not a deployed independent custodian, and not scientific evidence of future-task benefit.

## Verified implementation boundary

### Graph editing and learner adaptation

- `src/rid/benchmarks/structural_intervention.py` defines immutable graph relationships, deterministic add/remove/update operations, canonical hashes, and inverse operations.
- `src/rid/benchmarks/structural_ridge_adapter.py` applies candidate payloads to the same base graph, derives fixed-width graph features, combines them with sample features, and fits a new `RidgeFewShotRegressor` for each measurement.
- `AdaptationTrace` records base/edited graph hashes, support IDs, support/edited input hashes, initial/adapted model hashes, fit calls, and optional evaluation loss.
- `tests/test_structural_ridge_adapter.py` covers candidate materialization, changed model inputs/state, base-graph immutability, disjoint support/evaluation IDs, and actual runner integration.

The adapter is a deliberately small deterministic ridge-regression fixture. It does not establish optimizer-based GNN adaptation, PyTorch Geometric materialization, molecular validity, or generalization on real task populations.

### Query-custodian boundary

- `src/rid/benchmarks/query_custodian.py` requires the episode query field to be an opaque `QueryCustodyReference`, not a labelled batch.
- The matched runner now exposes a pre-query hook after every selected policy's validation has completed and before the first query call.
- The custodied runner hashes the complete method-to-candidate selection, protocol hash, partition manifest, query manifest, random seed, candidate payloads, and validation summaries.
- The custodian receives only the opaque reference and a `FrozenQuerySelection`; the selection process receives only a scalar `QueryCustodianReceipt`.
- A receipt verifier is mandatory. Production use requires that verifier to validate a signature against a public key pinned outside the selection process.

The repository contains only the client contract and synthetic fake-custodian tests. It does not deploy the separate service, establish access-control policy, provision public keys, or prove that the external custodian never disclosed labels. The in-process test fake is not a security certification.

### Confirmatory identity audit

`episode_integrity.py` checks caller-supplied graph and cluster identities for cross-role overlap. It does not authenticate source identities or prove statistical independence. A custodian reference binds a query manifest hash but does not replace an independent source/split audit.

### Remaining structural boundaries

- Dataset-specific PyG runtime adapter is retired; the historical GOOD-PCBA/PyG adapters remain absent from the runtime package.
- The older `RIDStructure` and benchmark `StructuralGraph` types remain distinct; no implicit conversion is allowed.
- `RIDFramework` remains a candidate evaluation/state-management component; the ridge adapter is a separate benchmark learner path.
- The matched runner now enforces candidate-count, measurement-call, query-call, wall-clock, and in-process CPU budgets and returns a hash-linked usage record and a partial usage snapshot on budget failure. It still does not cover candidate generation before the runner, GPU kernels/memory, child processes, peak RSS, energy, optimizer-step limits, or immutable run-manifest enforcement.

## Required next steps

1. Keep the ridge adapter as the synthetic reference integration and add any missing rollback/state-isolation tests.
2. Implement and deploy an independently administered query-custodian service with authenticated requests, pinned signing keys, immutable access logs, and scalar-only receipts.
3. Add an external-custodian integration test in a non-confirmatory environment; do not use query labels in the selection process.
4. Add a study execution wrapper that verifies a frozen preregistration/run manifest and exact code/environment/split hashes.
5. Extend the current CPU/wall/callback meter with platform-specific GPU/memory/child-process telemetry and bind the final usage record into the immutable run manifest.
6. Independently review the learner adapter, custodian protocol, data provenance, and statistical design before any confirmatory access.

## Disposition

- Immutable graph edit primitive: implemented.
- Deterministic graph-conditioned ridge learner adapter: implemented.
- Synthetic end-to-end adapter/episode integration: tested.
- Production PyG/GNN learner adapter: not established.
- Custodian client contract and frozen selection hash: implemented.
- External custodian service and cryptographic deployment: not established.
- Query-label separation in a real confirmatory environment: not established.
- Matched candidate/measurement/query count, wall-clock, and process-CPU budget enforcement: implemented; GPU/memory/candidate-generation coverage and frozen run-manifest enforcement: incomplete.
- Real-data future-task transfer: not demonstrated.
- S1–S6: remain **NOT PASSED**.

This audit records software progress only. It does not authorize a dataset download, preregistration freeze, or confirmatory experiment.
