# RID scientific validation readiness audit and S1 preregistration preparation

> **ARCHIVED — 2026-12-13:** This is a historical S1–S6 research record, not an active experiment plan or release gate. The milestone was not proven and remains **NOT PASSED**. Preserve this document and its evidence for provenance; do not treat protocol text, code, tests, synthetic results, or CI as confirmatory proof. See [the S1–S6 archive disposition](archive/S1_S6_ARCHIVE.md).


**Snapshot:** 2026-12-11  
**Repository baseline:** `main` at `ef4b6cf8f4639f6768683343a0a9388d67bed36cd4d0e85cdf47d1785c0515cf`  
**Work branch:** `research/s1-validation-readiness-2026-12-11`  
**Status:** readiness audit and preregistration preparation only. **Not preregistered, not powered, not dataset-approved, and not executed.**  
**Execution restriction:** no confirmatory experiment, no access to unapproved datasets, no reuse of consumed holdouts.

## 1. Executive disposition

S1 is not ready for confirmatory execution. The repository contains a substantial future-task benefit protocol, a matched structural episode runner, a fail-closed confirmatory wrapper, partition identity checks, multi-seed aggregation, cluster-bootstrap utilities, a power planner, and write-once preregistration manifests.

These are meaningful engineering foundations. They do not establish an approved data source, independent future-task population, real learner adaptation, a secure query-label boundary, adequate power, or RID benefit.

This document records the source audit and the work required to reach a legitimate preregistration. It does not fill owner-controlled scientific choices with invented values.

## 2. Evidence and implementation audit

Audited current-main files:

- `docs/research/CONFIRMATORY_FUTURE_TASK_PROTOCOL.md`
- `docs/research/SCIENTIFIC_VALIDATION_BRIDGE.md`
- `docs/research/STRUCTURAL_EPISODE_RUNNER.md`
- `docs/research/STRUCTURAL_ADAPTER_INTEGRATION_AUDIT.md`
- `docs/research/STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md`
- `docs/research/POWER_PLANNING_UTILITY.md`
- `docs/research/validation/S2_S6_EVIDENCE_TRACKER.md`
- `docs/LICENSING_AND_DATA_POLICY.md`
- `src/rid/benchmarks/structural_episode.py`
- `src/rid/benchmarks/confirmatory_episode.py`
- `src/rid/benchmarks/episode_integrity.py`
- `src/rid/benchmarks/structural_aggregation.py`
- `src/rid/benchmarks/paired_inference.py`
- `src/rid/benchmarks/power_planner.py`
- `src/rid/benchmarks/preregistration.py`
- `tests/test_structural_episode.py`
- `tests/test_preregistration.py`

### 2.1 Existing capabilities

| Area | Observed implementation | Evidence boundary |
|---|---|---|
| Episode orchestration | no-change, random, one-step greedy and RID policy flow | callback orchestration, not proof that callbacks implement the intended learner |
| Partition identity | graph/cluster IDs can be checked for cross-role overlap | validates declared IDs; does not authenticate source identities or prove statistical independence |
| Confirmatory wrapper and query custodian | partition audit plus opaque `QueryCustodyReference`, frozen selection artifact, and scalar receipt verification are implemented | the external custodian service, pinned signing keys, access controls, and deployment audit are not present |
| Structural edits | immutable graph edit operations, canonical hashes and reversible operations exist | graph edits alone do not establish valid model adaptation or task benefit |
| Model adaptation | `StructuralRidgeAdapter` materializes edited `StructuralGraph` values into fixed-width features and fits a fresh ridge learner on support-only data; `tests/test_structural_ridge_adapter.py` exercises the real adapter through the episode runner | synthetic ridge integration is demonstrated; production PyG/GNN adaptation and real-data validity are not |
| Multi-seed aggregation | seeds are averaged within episode before cluster summaries | seeds are not independent sampling units |
| Paired inference | cluster-bootstrap helper supports observation- and cluster-weighted estimands | bootstrap cannot repair invalid clusters, leakage, or too few clusters |
| Power planning | normal approximation and a conservative bounded-outcome planner exist | inputs require justified development-only nuisance assumptions |
| Preregistration | write-once manifest binds protocol hash and code revision | unopened-test declaration is an author attestation, not technical proof |

### 2.2 Sign convention reconciled

The S1 canonical convention is now:

`D_c = L_c(primary comparator) - L_c(RID)`

Positive values favour RID. The primary hypothesis is `H0: E[D_c] <= delta_min` versus `H1: E[D_c] > delta_min`. `SCIENTIFIC_VALIDATION_BRIDGE.md` has been corrected to match the confirmatory protocol and aggregation/power-planning convention. A source-level check is still required before preregistration freeze to confirm every report, analysis function, plot, and test uses this direction.

### 2.3 Query-custodian client boundary implemented; deployment remains blocked

The new `rid.benchmarks.query_custodian` module requires an opaque query reference instead of a labelled query batch. The matched runner now invokes a freeze hook after all validation is complete and before the first query call. The wrapper hashes the complete policy-to-candidate selection, validation summaries, protocol hash, partition manifest, query manifest, and seed. The external custodian receives only this artifact and returns a scalar receipt; a verifier is mandatory.

The code does not deploy the external service or provide a production public-key verifier. An in-process test fake is not a security boundary.

**Required correction before confirmatory use:** deploy a separately administered custodian service; use authenticated transport and pinned public keys; retain immutable access logs; prove that selection workers have no query data, paths, credentials, or alternate retrieval route; independently verify source custody and prior exposure.

### 2.5 Runner-level compute budgets implemented; frozen study manifest still missing

The preregistration utility is separate from the confirmatory episode entry point. The current confirmatory wrapper still does not require a verified preregistration manifest, bind execution to its protocol hash/code revision, or verify a source/split manifest before it runs. The matched runner now enforces candidate count, measurement/query callback counts, wall-clock seconds, and in-process CPU seconds; it records usage and binds the compute-budget digest into the custodian selection. Candidate generation before the runner, GPU/memory, child-process use, peak RSS, energy, and optimizer-step limits remain outside the meter.

The current meter enforces only the declared runner-level limits; it does not guarantee full matched compute across all resource dimensions or prove that a caller's candidate-generation work was counted.

**Required correction before confirmatory use:** add a study-level execution entry point that requires a verified, write-once preregistration manifest and exact code revision; validates protocol/data/split/config hashes; rejects a run if any frozen field differs; and writes an immutable run manifest. Extend the current meter with candidate-generation, GPU/memory, child-process, optimizer-step, and external-service accounting. Enforce a prespecified budget or report an explicitly defined overrun/failure outcome. Do not rely on callback claims alone.

### 2.6 Retention endpoint alignment gap (still open)

The protocol's retention co-primary requires a domain-defined cluster-level old-task damage outcome and non-inferiority margin. The current per-episode runner exposes validation damage summaries and a generic `retention_budget` parameter, but that does not by itself define or calculate the study-level co-primary endpoint `epsilon_ret`, its cluster aggregation, or its multiplicity-adjusted confidence bound.

**Required correction before freeze:** specify exactly how per-old-task losses become a cluster-level retention outcome, how abstentions and missing retention measurements are handled, and how the runtime gate relates to (but does not replace) the confirmatory statistical non-inferiority analysis.

### 2.4 Actual learner integration: synthetic ridge path implemented

The repository already contains `StructuralRidgeAdapter`. It applies candidate edits to an immutable base graph, derives graph-conditioned learner features, fits a fresh `RidgeFewShotRegressor` on support data only, and records graph/input/model hashes. `tests/test_structural_ridge_adapter.py` verifies candidate-dependent model inputs/state and calls the adapter through the matched episode runner with distinct discovery and validation partitions.

This closes the narrow synthetic learner-adapter gap. It does not establish a PyG/GNN adapter, domain-valid molecular graph semantics, optimizer-based neural adaptation, compute matching, or scientific benefit.

**Remaining correction before confirmatory use:** add architecture-specific adapters only when a lawful target domain is approved; instrument exact support, model initialization, optimizer/resource budgets, and all adaptation traces; independently review model-state isolation and rollback.
Do not describe the current generic graph edit executor as an integrated GNN learning system.

## 3. Data and holdout firewall

The following are not approved as S1 confirmatory sources under the current repository policy:

- GOOD-PCBA/PCBA: retired; do not download, execute, reuse or derive new experiments from it.
- OGB MolHIV: not approved; no data access.
- Historical ToxCast/S1 task identities: development-only unless an independent custodian certifies a genuinely untouched identity set using a complete prior-exposure crosswalk.
- The previously consumed 31-task holdout: permanently unavailable for confirmatory reuse.

A dataset name change does not establish independence. A candidate source must pass a documented provenance, terms/licensing, source-lineage, entity/task overlap, prior-exposure, cluster-independence and custodian audit before data access.

No dataset has been selected or approved by this readiness audit. No dataset was downloaded or evaluated for this work.

## 4. S1 target study design

### 4.1 Narrow claim

Test one frozen RID policy, one specified learner family, one intervention grammar, one declared future-task population, and one compute budget. Do not claim universal RID superiority.

Primary question:

> Under identical few-shot support examples and a fixed, matched compute budget, does the frozen RID structural-intervention policy improve query performance on independent future-task clusters by at least a prespecified practical margin, while satisfying a separately prespecified old-task retention non-inferiority requirement?

### 4.2 Primary estimand and hypotheses

The independent sampling unit is the highest defensible task/source cluster. The default target estimand is the equal-cluster mean:

`mu_D = E_c[D_c]`

where `D_c = L_c(primary comparator) - L_c(RID)`.

The benefit hypothesis is:

`H0: mu_D <= delta_min`  
`H1: mu_D > delta_min`

`delta_min` must be strictly positive, practically meaningful in the selected domain, and justified before confirmatory access.

Retention is a co-primary safety endpoint. Define a cluster-level damage outcome relative to a frozen old-task reference and a domain-justified margin `epsilon_ret`. The multiplicity-adjusted upper confidence bound must be strictly below that margin.

### 4.3 Methods

Select exactly one primary comparator before confirmatory access. Also freeze these diagnostic/control arms:

- RID: complete frozen policy including selection, validation, commit and abstention.
- Primary comparator: one strong task-appropriate method with comparable tuning and compute.
- No-change: identical learner/support with structural intervention disabled.
- Random intervention: seeded selection from the same eligible intervention pool.
- Greedy intervention: exact rule frozen in advance and restricted to discovery data.

Any additional strong baseline is a separate prespecified comparison and belongs in the multiplicity family. Do not tune RID more heavily than comparators.

### 4.4 Episode partitions

Use five disjoint roles with disjointness enforced at the highest relevant identity level:

1. Support: only permitted labelled few-shot adaptation examples.
2. Discovery: candidate scoring and selection only.
3. Validation: fresh candidate acceptance/rejection data, not reused adaptively.
4. Query: sealed evaluation labels, unavailable to the selection process.
5. Retention: frozen old-task panel used for the retention endpoint.

Keep cluster IDs and immutable partition manifests. Multiple examples, episodes or random seeds inside one cluster do not increase the independent cluster count.

### 4.5 Outcomes and reporting

Primary benefit: cluster-level paired query-loss difference `D_c`, positive favouring RID.

Co-primary safety: cluster-level old-task retention damage and its upper confidence bound relative to `epsilon_ret`.

Always report:
- equal-cluster primary estimate and interval;
- observation-weighted estimate as a clearly labelled secondary estimand;
- all cluster-level paired outcomes and cluster-size distribution;
- unconditional performance including abstentions;
- useful coverage and abstention rate;
- conditional selected-only performance as secondary only;
- failures, missing outcomes, exclusions and sensitivity analyses;
- wall-clock, accelerator time, optimizer steps, candidate evaluations, memory and other prespecified compute measures;
- every method arm, including negative and null results.

An always-abstain policy cannot pass. Missingness and failed-run handling must be fixed before freeze; do not silently drop failed or abstained episodes.

## 5. Statistical design and power

Do not enter numerical values for `delta_min`, `epsilon_ret`, alpha, variance, effect size, cluster count or sample size until the domain, metric and development-only evidence are approved.

Before confirmatory access:
1. Justify the loss scale and mathematical bounds. Do not assume `[-1,1]` unless the metric is actually bounded there.
2. Select one primary comparator and specify the full multiplicity family.
3. Estimate nuisance variance and cluster-size/dependence structure from development-only data.
4. Simulate the exact planned analysis, including paired covariance, unequal cluster sizes, seed aggregation, missingness, failures, abstentions and both co-primary endpoints.
5. Check type-I error, interval coverage and power under plausible alternatives and sensitivity scenarios.
6. Use the actual prespecified analysis procedure to calculate the required number of independent clusters.
7. Archive the power code, assumptions, seeds, outputs and reviewer decision.

The normal-approximation planner is not the same as the distribution-free Hoeffding decision rule. Do not report a normal approximation as the required sample size for a Hoeffding-based confirmatory analyzer. The Hoeffding bound is valid only if the outcome bounds and cluster independence assumptions are defensible.

## 6. Required engineering qualification before any confirmatory access

The following must be completed using synthetic fixtures only:

- deterministic graph-conditioned ridge adapter with candidate materialization and fresh support-only learner fitting (implemented and synthetically integrated);
- identical initial model-state and support-example hashes across policies;
- real adaptation steps demonstrably depend on the edited graph;
- production query-label isolation through a separately administered custodian service (client contract and synthetic receipt tests implemented; deployment remains open);
- candidate and partition hashes recorded in a run manifest;
- correct cluster mapping and no cross-role identity overlap;
- full matched compute accounting across candidate generation, RID search, validation, adaptation, CPU/GPU, memory, and custodian calls (runner-level CPU/wall/callback limits now exist);
- deterministic replay from a frozen manifest;
- preservation of exceptions, failures, abstentions and incomplete episodes;
- rollback and no-mutation tests for rejected/failed candidates;
- independent review of the adapter and query boundary.

Passing these tests is engineering qualification only, not scientific evidence of benefit.

## 7. Preregistration completion record

These are hard blockers and must be supplied by the research owner, domain expert, data custodian or independent reviewer. They are intentionally not guessed.

| Required decision | Current state |
|---|---|
| Lawful confirmatory source, canonical citation, version and terms | BLOCKED — none approved |
| Source lineage, prior exposure and untouched identity crosswalk | BLOCKED |
| Independent cluster definition and domain rationale | BLOCKED |
| Target future-task population | BLOCKED |
| Primary comparator | BLOCKED |
| Primary metric, direction and validated range | BLOCKED |
| Practical benefit margin `delta_min` | BLOCKED — domain justification required |
| Retention outcome and margin `epsilon_ret` | BLOCKED — domain justification required |
| Alpha, multiplicity family and interval procedure | BLOCKED |
| Development-only nuisance estimates and power simulation | BLOCKED |
| Episode sizes, seed policy, candidate budget and full hardware compute budget | PARTIAL |
| Missingness, exclusions, failures and stopping rules | BLOCKED |
| Frozen code/environment/data-manifest hashes | BLOCKED — only after all prior choices |
| Independent reviewer and custodian sign-off | BLOCKED |

The existing `rid.benchmarks.preregistration.freeze_preregistration` utility should be used only after all fields are complete and the independent reviewer/custodian have signed off. Its `final_test_unopened` flag is an author attestation; it is not proof of non-access.

## 8. Full S1–S6 programme gates

The programme remains sequential. Later milestones do not repair a failed earlier gate.

| Milestone | Scientific objective | Current gate |
|---|---|---|
| S1 | Independent future-task transfer benefit with retention safety | First priority; not ready for confirmatory execution |
| S2 | Retention under sequential learning, including task-wise damage | Blocked behind S1; fresh task stream and frozen margins required |
| S3 | Real-data FLIS attribution via controlled interventions | Blocked by lawful source and valid intervention catalogue |
| S4 | Sample-, fixed-quality- and fixed-compute efficiency | Requires matched instrumentation and frozen target quality |
| S5 | Calibrated harmful-update risk with useful coverage | Requires independent calibration outcomes and full-path tests |
| S6 | Independent replication across distinct lawful task families | Requires external reproduction and family-specific limits |

Maintain separate evidence labels: protocol drafted, engineering-qualified, preregistered, confirmatory executed, independently replicated. Never infer scientific completion from passing CI.

## 9. Stop/go decision

**Current decision: STOP before dataset access and before confirmatory execution.**

Permitted next work:
- reconcile protocol sign conventions;
- implement and test the real learner adapter on synthetic fixtures;
- implement custodian-separated query evaluation;
- prepare a source-rights and prior-exposure review using metadata only;
- develop the power simulation using explicitly labelled hypothetical/development-only assumptions;
- complete S2–S6 protocol crosswalks without running confirmatory experiments.

Prohibited until the gates pass:
- downloading or evaluating unapproved datasets;
- using retired or consumed data/holdouts;
- inspecting confirmatory query labels;
- tuning against confirmatory outcomes;
- creating a freeze manifest while any preregistration decision remains unresolved;
- claiming S1 or S1–S6 validation.

**Scientific conclusion:** no empirical RID future-task benefit is established by the current code, tests, synthetic results or protocol documents.


## 10.1 Engineering update — synthetic adapter and custodian contract

The current research branch adds:
- a pre-query freeze hook in the matched and confirmatory episode runners;
- an opaque `QueryCustodyReference` type that cannot carry labels or filesystem credentials;
- a hash-bound `FrozenQuerySelection` containing protocol, partition, query-manifest, selected candidate, validation evidence, and seed hashes;
- a scalar-only `QueryCustodianReceipt` plus a required external signature-verifier interface;
- synthetic tests proving all policy validation completes before custodian release, labelled query batches are rejected by the custodied entry point, and invalid receipts are rejected.

This is an API boundary and synthetic integration test, not a deployed security boundary. Production confirmation still requires a separate custodian service and independently pinned key material.


## 10.2 Compute-budget engineering update

The current research branch adds an explicit budget for candidate count, measurement calls, query calls, wall time, and in-process CPU time. Candidate-count and query-call limits are checked before query release; measurement-call and time limits abort the run. The resulting usage record includes the budget digest and callback timing/counters. This is not yet complete hardware accounting or immutable study-manifest enforcement.


## 10.3 Resource-accounting update

The current runner enforces and records candidate count, measurement/query callback counts, wall-clock time, and in-process CPU time. The compute-budget hash is included in the frozen query-selection artifact, and query-call capacity is checked before the first query release. This improves reproducibility and prevents unbounded callback counts, but does not replace a complete immutable study run manifest or GPU/memory/child-process accounting.
