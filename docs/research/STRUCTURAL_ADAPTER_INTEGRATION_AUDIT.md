# Structural adapter integration audit

**Status:** source-level audit of `main`; integration gap confirmed. This document is not a scientific result, a completed model adapter, or permission to access confirmatory labels.

## Executive finding

RIDPy has useful structural primitives, but the repository does not yet establish one verified end-to-end path from an episode candidate to a real learner update on the corresponding edited graph.

The following pieces exist and have distinct responsibilities:

1. `rid.benchmarks.structural_intervention` defines `StructuralGraph`, ordered add/remove/update operations, atomic immutable application, canonical before/after hashes, inverse operations, candidate-payload decoding, and a commit-transform factory.
2. `rid.benchmarks.structural_episode` orchestrates discovery, validation, and delayed query evaluation across no-change, random, greedy, and RID policies.
3. `rid.structural_bridge.StructuralLearningBridge` evaluates edits against the older `rid.structure.RIDStructure` representation and can commit an accepted edit to versioned RID state.
4. The current runtime does **not** ship the historical GOOD-PCBA/PyG dataset adapters. `tests/test_release_workflow_safety.py` explicitly asserts that `goodpcba_gnn.py`, `goodpcba_episode.py`, and related retired modules are absent and cannot be imported. The executor documentation's statement that a separate PyG adapter 'now maps' molecular `Data` objects is stale; it is corrected in this branch. No generic PyG materializer is currently demonstrated by the runtime source.

These components are not yet a demonstrated, single, tested pipeline.

## Source evidence

### 1. Episode callbacks remain the learner boundary

In `src/rid/benchmarks/structural_episode.py`:

- `MeasureCandidate` has the signature `(Candidate, support, future_partition, retention) -> measurements`.
- `QueryEvaluator` has the signature `(Candidate, support, query) -> scalar loss`.
- The runner's docstring explicitly requires the caller to clone the same initial learner, apply the candidate's actual structural operation, adapt on the same support examples, and return paired outcomes.
- The runner explicitly says it enforces callback data flow, not callback correctness or partition independence.

This is a deliberate adapter boundary, not an implementation of gradient-based or optimizer-based adaptation itself.

### 2. Existing episode tests are orchestration tests

`tests/test_structural_episode.py` uses string-valued partitions and synthetic callbacks. It verifies matched partition routing, validation-before-query call order, deterministic random selection, abstention, and finite query loss. It does not instantiate a graph learner, apply a graph edit to model inputs, train/adapt model parameters, or verify compute matching.

Those tests are valid for the orchestration contract. They must not be described as evidence of actual GNN adaptation or RID transfer benefit.

### 3. Graph editing is real, but it edits a canonical value

`src/rid/benchmarks/structural_intervention.py` applies immutable graph relationship operations and returns before/after hashes and inverse operations. The commit-transform factory can materialize a candidate payload into versioned state.

The module documentation explicitly says it edits a canonical graph value, not a PyTorch/PyG model in place. A state commit is not itself a learner update.

### 4. Two structural representations coexist

`src/rid/structure.py` defines `RIDStructure` and a single-operation `StructuralIntervention` with add/remove/set-weight semantics.

`src/rid/benchmarks/structural_intervention.py` separately defines `StructuralGraph` and a multi-operation `StructuralIntervention` with add/remove/update semantics.

They have different classes, schemas, and operation models. The older `src/rid/structural_bridge.py` imports the former; the benchmark executor imports the latter. Do not pass one type to the other or imply their hashes/state formats are interchangeable. A conversion must be explicit, loss-aware, and tested.

### 5. Dataset-specific PyG runtime adapter is retired

The current source-tree safety test explicitly checks that the old GOOD-PCBA GNN, loader, intervention, and episode modules are absent and unresolvable. Historical research documents describe capabilities that existed in an earlier revision; they are not proof that those modules are present on current `main`. The generic immutable `StructuralGraph` executor remains, but no shipped PyG graph materializer or learner adapter was found in the current runtime tree.

## Required integration contract

Before calling the episode runner a real model-adaptation experiment, add and test a concrete adapter with the following contract.

### A. One immutable episode base

- Accept one frozen base graph/model initialization per episode.
- Compute and record the base graph hash and initial model-state hash.
- Every policy/candidate starts from a fresh clone of those same bases.
- Reject mutation of shared support, discovery, validation, query, and retention objects; do not rely on convention alone where defensive cloning is feasible.

### B. Candidate-to-graph materialization

- Decode the candidate payload using the strict parser.
- Apply the intervention to the immutable base graph.
- Verify the candidate ID and intervention digest.
- Record before/after graph hashes.
- Verify the materialized model input corresponds to the returned edited graph, not merely to a committed metadata record.
- Fail closed on unsupported graph metadata or semantics.

### C. Actual adaptation

- Instantiate a fresh learner from the same initial parameters for each candidate/partition evaluation.
- Materialize the candidate graph before adaptation.
- Adapt using exactly the same support examples, optimizer policy, number of steps, stopping rule, and compute budget across compared methods.
- Keep validation and query labels outside the adaptation interface.
- Return model-state hashes and adaptation trace metadata with each measurement.
- Include a fixed-structure baseline and a sham/no-op edit control.

### D. Query isolation

- Keep the query evaluator as a separate phase after all candidate selection and validation decisions are frozen.
- Prefer a custodian-controlled query interface that exposes only aggregate evaluation output, not labels or per-example predictions to the selection process.
- Record a timestamped/hash-linked phase transition.
- Test that discovery/validation/adaptation callbacks cannot access query objects through passed arguments; acknowledge that Python cannot prevent arbitrary closure/global side channels without process isolation.

### E. Rollback and state integrity

- Verify inverse graph operations restore the exact canonical graph hash.
- Verify model state is not shared between candidates.
- Verify an unsuccessful or rejected candidate cannot mutate the episode's base graph, learner, or persistent knowledge state.
- Record all exceptions, abstentions, and failed runs rather than silently dropping them.

### F. Matched compute and inference

- Measure actual optimizer steps, examples/tokens processed, accelerator time, and relevant memory use.
- Set a predeclared tolerance for compute matching.
- Aggregate paired differences at the independent task/source cluster, not at correlated graph rows.
- Preserve all per-task and per-seed outcomes and the frozen analysis configuration.

## Acceptance tests for the adapter

A future implementation PR should include tests that:

1. Apply a candidate to a real supported graph object and prove its edge/relationship representation changes as specified.
2. Show that no-change and sham candidates preserve the expected structure.
3. Show that candidate A and candidate B receive identical initial model-state hashes.
4. Show that the adapted model state is derived from the candidate's edited graph and support examples.
5. Show that changing query labels cannot change candidate selection, validation results, or adapted model parameters.
6. Show that query evaluation occurs only after selection and validation are complete.
7. Show that rollback restores the exact graph hash and leaves the original model untouched.
8. Reject unsupported edge-aligned metadata, malformed payloads, mismatched candidate IDs, and compute-budget violations.
9. Demonstrate matched optimizer steps and support-example identities across policies.
10. Preserve abstentions, exceptions, and incomplete episodes in the output manifest.

Synthetic fixtures are appropriate for these software tests. They are not confirmatory evidence for S1.

## Ordered next implementation steps

1. Choose one canonical graph representation for the benchmark-to-learner path. Keep the legacy `RIDStructure` API explicit until a compatibility decision is made; do not silently merge the types.
2. Implement a typed adapter that takes `Candidate + base graph + learner factory + adaptation protocol` and produces an auditable adapted learner/result.
3. Wire the adapter to the episode runner through thin callbacks, with no second implementation of edit parsing or adaptation semantics.
4. Add the acceptance tests above using a tiny deterministic learner and graph fixture.
5. Add a real supported PyG fixture as a separate optional-dependency test.
6. Only after independent code review, use the adapter in a new, outcome-blind S1 feasibility workflow. Do not reuse the consumed 31-task holdout or access confirmatory labels.

## Disposition

- Immutable graph-value edit primitive: implemented.
- Versioned graph-state commit transform: implemented.
- Episode policy orchestration: implemented.
- Historical GOOD-PCBA/PyG adapter: retired and absent from current runtime source.
- Generic PyG graph materialization: not demonstrated by current runtime source.
- Actual model adaptation integrated into the episode runner: **not demonstrated**.
- Query-label isolation against callback closure/process side channels: **not demonstrated**.
- End-to-end real-data few-shot transfer: **not demonstrated**.
- S1–S6: remain **NOT PASSED**.

This audit narrows the next engineering task. It does not alter the scientific evidence status or authorize a confirmatory experiment.
