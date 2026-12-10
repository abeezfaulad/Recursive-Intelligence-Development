# RID structural future-learning experiment: implementation gap audit

**Audit date:** 2026-12-06  
**Repository revision inspected:** `03239eaeb45a3c6a69337eed8133c30902674124b4b615d8f3a062e5801883cc`  
**Status:** historical engineering audit snapshot; its GOOD-PCBA adapter references describe an earlier revision. Dataset-specific GOOD-PCBA runtime modules have since been retired and are asserted absent by `tests/test_release_workflow_safety.py`. This document is not a current runtime inventory, preregistered study, or experimental evidence of RID benefit.

## Executive finding

The repository has the pieces needed to build a defensible experiment, but it does not yet contain an end-to-end experiment in which RID chooses and applies graph-structural interventions to a few-shot learner and is compared against matched controls on held-out future-task queries.

This distinction matters. At the time of this historical audit, the code included a GOOD-PCBA GNN adapter and split-preserving loader. Those dataset-specific modules have since been removed from the distributed runtime. The current runtime retains the generic RID candidate-evaluation/selection engine, synthetic few-shot graph stability experiments, and cluster-aware inference/provenance helpers. These components are not connected into one scientific experiment.

Do not describe the current GOOD-PCBA smoke or synthetic stability benchmark as evidence that RID improves future learning.

## Code-level findings

### 1. Historical GOOD-PCBA adapter (retired)

The earlier revision included `goodpcba_gnn.py`, `goodpcba_loader.py`, and `goodpcba_smoke.py`. These files are no longer present in the current runtime tree. `tests/test_release_workflow_safety.py` explicitly asserts their absence, along with the retired GOOD-PCBA episode/intervention modules. The following bullets describe the historical state only: the former adapter trained/evaluated a fixed GNN, lacked a graph-structural intervention integration, and did not connect the smoke path to `RIDFramework`. Do not import or cite those retired modules as current capabilities.

### 2. RID selection engine

- `src/rid/engine.py` evaluates caller-supplied `Candidate` objects using caller-supplied samples of future gains and old-task damages.
- `evaluate_and_apply_validated` separates discovery selection from a fresh validation pass and applies two one-sided bounds with a Bonferroni allocation.
- The selected candidate is committed to the generic knowledge store as candidate metadata/payload. The engine does not itself transform a graph, modify a GNN, or run an adaptation episode.
- `src/rid/asse/selection.py` ranks the resulting candidate evaluations. It does not generate graph interventions.
- Consequently, a future benchmark must supply a real intervention executor and an evaluator that applies the intervention before adapting/evaluating the model. Passing candidate IDs through the current engine alone would not constitute structural evolution.

### 3. Existing few-shot benchmark

- `src/rid/benchmarks/gnn_fewshot.py` compares continuous and thresholded graph operators using a one-layer message-passing representation and a ridge readout.
- Its task generator and learner are synthetic; it checks conditional stability bounds and query-MSE behavior.
- It does not call the RID selection engine and does not evaluate the GOOD-PCBA adapter.
- Its results are useful for mathematical/software consistency, not as a RID-vs-baselines result.

### 4. Statistical utilities

- `src/rid/benchmarks/paired_inference.py` supports observation-weighted and equal-cluster-weighted paired differences via cluster bootstrap.
- `src/rid/benchmarks/preregistration.py` can freeze a completed protocol and records that the unopened-test declaration is an author attestation, not technical proof.
- These are supporting tools. They do not decide the scientific estimand, establish cluster independence, or make a study confirmatory by themselves.

## Required experiment architecture

The future runner should be built around an explicit intervention-execution boundary rather than pretending the existing engine edits graph structures.

For each independent task episode:

1. **Episode identity:** define the graph/source/scaffold cluster and a deterministic episode seed.
2. **Support:** expose only the few labelled examples permitted for adaptation.
3. **Discovery:** evaluate candidate interventions and estimate future-task gain and old-task damage. These outcomes may guide candidate ranking.
4. **Selection:** run the frozen RID policy and the predeclared controls against the same candidate set and discovery episodes.
5. **Validation:** validate the selected candidate for each method on a disjoint validation episode set. Do not use query labels to rank, tune, reject, or choose candidates.
6. **Query:** after all method choices and configurations are frozen, evaluate the selected method once on the held-out query set.
7. **Retention:** separately measure old-task damage using the predeclared retention tasks and protocol.
8. **Artifacts:** persist full revision, configuration/data hashes, episode IDs, candidate IDs, intervention payload hashes, seeds, compute, failures, abstentions, and all method outcomes.

### Required intervention executor contract

A candidate must represent a reproducible operation, not just a string label. The executor must:

- map a candidate to a deterministic, versioned structural change;
- apply that change to a copy of the same starting graph/model state for every method;
- record the before/after structural state or a canonical hash;
- reject invalid or non-applicable interventions;
- ensure candidate execution cannot inspect query labels;
- expose resource use so compute budgets can be matched.

The episode evaluator must return paired future-gain and old-task-damage observations on the declared discovery or validation tasks. It must adapt each candidate using exactly the same support examples, initialization policy, optimizer budget, and stopping rule.

## Baseline requirements

At minimum, compare:

- **No change:** ordinary few-shot adaptation with the original structure.
- **Random intervention:** a seeded intervention selected from the same eligible candidate set.
- **Greedy intervention:** the predeclared greedy structural-selection rule.
- **RID selection:** the frozen RID decision policy, including its acceptance/abstention and retention gate.
- **Ordinary adaptation control:** a non-RID learner with the same support data and compute budget; if this is identical to no-change, state that explicitly rather than reporting duplicate baselines.

All methods must share episode definitions, support/query examples, initial weights, candidate eligibility, and comparable tuning/compute budgets. Report unconditional performance including abstentions, plus acceptance coverage; otherwise an always-abstain policy can look deceptively safe.

## Leakage and holdout rules

- Keep the official GOOD-PCBA OOD test source unopened for model selection, threshold tuning, debugging, and protocol design. The existing preflight metadata inspection is documented; the model loader does not load that test file.
- Do not treat discovery, validation, or repeated exploratory query results as a fresh confirmatory test.
- Freeze episode generation, candidate set, intervention executor, primary estimand, multiplicity family, seed list, stopping/exclusion rules, and analysis before accessing a genuinely untouched confirmatory query source.
- If an untouched source cannot be demonstrated, label results exploratory.
- Resample the highest justified independent cluster, not individual episodes when episodes share a scaffold/source/graph family.
- Report cluster counts and sizes, per-cluster outcomes, uncertainty, missing/failed runs, abstentions, retention violations, and sensitivity analyses.

## Decisions still required before confirmatory execution

These are scientific-owner decisions and must not be silently invented by implementation work:

1. Primary hypothesis and minimum practically meaningful effect.
2. Primary task/episode population and independent cluster unit.
3. Future-task support size and episode construction.
4. Structural intervention family and candidate budget.
5. Retention tasks, damage definition, and non-inferiority margin.
6. Primary estimand (observation-weighted or cluster-weighted) and multiplicity family.
7. Compute budget, seeds, stopping/exclusion rules, and final untouched test source.
8. Independent protocol reviewer and sign-off.

Engineering can prepare parameterized runner components and synthetic contract tests while these choices remain open. It must not freeze a protocol, open the confirmatory test, or claim empirical RID benefit before owner decisions and independent review.

## Completion criteria for the next engineering milestone

- A tested intervention executor interface with immutable/canonical candidate identity.
- A support/discovery/validation/query episode object with enforced split separation at the API boundary where possible.
- Matched policy orchestration for no-change, random, greedy, and RID.
- Query evaluation only after candidate selection/validation is complete.
- Per-method provenance, compute accounting, abstention and retention reporting.
- Synthetic tests that deliberately detect query-label leakage and mismatched episodes.
- A GOOD-PCBA integration only after the adapter can execute actual structural interventions.
- A separate, explicit status for exploratory smoke, development benchmark, and confirmatory study.

## Bottom line

The main blocker is no longer simply “more tests.” It is the missing scientific execution bridge between RID's candidate decision engine and an actual graph learner whose structure is changed, adapted, and evaluated under a leakage-resistant few-shot protocol. Building that bridge is the next meaningful milestone.
