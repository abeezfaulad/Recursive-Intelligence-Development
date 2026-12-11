# RID scientific validation readiness audit and S1 preregistration preparation

**Snapshot:** 2026-12-11  
**Repository baseline:** `main` at `954ab6ead812944628c38554f79245990394754512e5613b9dc96cab1fc4662c`  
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
| Confirmatory wrapper | requires a partition audit and rejects direct object aliasing | not a sandbox; cannot inspect closures or prevent external query-label access |
| Structural edits | immutable graph edit operations, canonical hashes and reversible operations exist | graph edits alone do not establish valid model adaptation or task benefit |
| Model adaptation | adapter integration audit says actual adaptation is not demonstrated | a real learner/graph materialization adapter remains a blocker |
| Multi-seed aggregation | seeds are averaged within episode before cluster summaries | seeds are not independent sampling units |
| Paired inference | cluster-bootstrap helper supports observation- and cluster-weighted estimands | bootstrap cannot repair invalid clusters, leakage, or too few clusters |
| Power planning | normal approximation and a conservative bounded-outcome planner exist | inputs require justified development-only nuisance assumptions |
| Preregistration | write-once manifest binds protocol hash and code revision | unopened-test declaration is an author attestation, not technical proof |

### 2.2 Confirmed protocol inconsistency

The sign convention is inconsistent across current documents:

- `CONFIRMATORY_FUTURE_TASK_PROTOCOL.md`: comparator loss minus RID loss; positive favours RID.
- `SCIENTIFIC_VALIDATION_BRIDGE.md`: RID loss minus control loss; negative favours RID.
- `structural_aggregation.py` and the power-planning description use baseline/comparator loss minus comparison/RID loss; positive favours RID.

**Required correction before freeze:** use one canonical definition everywhere:

`D_c = L_c(primary comparator) - L_c(RID)`

Positive values favour RID. The primary hypothesis is `H0: E[D_c] <= delta_min` versus `H1: E[D_c] > delta_min`. Every report, analysis function, plot and test must use this direction.

### 2.3 Confirmatory isolation gap

The confirmatory wrapper verifies declared partition identities and direct object non-aliasing. It explicitly cannot authenticate the identities or inspect arbitrary callback closures. A callback may still read query labels from an external object, global state, closure, cache or shared process.

**Required correction before confirmatory use:** put query labels behind a separate custodian-controlled process or service. The training/selection process must receive no query-label bytes, file path, credentials, or callable capable of retrieving them. Query evaluation occurs only after a signed frozen selection artifact is deposited. Record access logs and verify the selection artifact hash before releasing query outcomes. A callback-order unit test alone is insufficient.

### 2.5 Freeze-manifest and compute enforcement gap

The preregistration utility is separate from the confirmatory episode entry point. The current confirmatory wrapper does not require a verified preregistration manifest, bind execution to its protocol hash/code revision, or verify a source/split manifest before it runs. Likewise, the generic runner accepts callback functions but does not enforce a shared compute budget or account for RID's candidate search and validation overhead.

The protocol describes matched compute, but the current entry point does not technically guarantee it.

**Required correction before confirmatory use:** add a study-level execution entry point that requires a verified, write-once preregistration manifest and exact code revision; validates protocol/data/split/config hashes; rejects a run if any frozen field differs; and writes an immutable run manifest. Add instrumented resource accounting for every arm, including candidate generation, RID discovery, validation, adaptation, and query evaluation. Enforce a prespecified budget or report an explicitly defined overrun/failure outcome. Do not rely on callback claims alone.

### 2.6 Retention endpoint alignment gap

The protocol's retention co-primary requires a domain-defined cluster-level old-task damage outcome and non-inferiority margin. The current per-episode runner exposes validation damage summaries and a generic `retention_budget` parameter, but that does not by itself define or calculate the study-level co-primary endpoint `epsilon_ret`, its cluster aggregation, or its multiplicity-adjusted confidence bound.

**Required correction before freeze:** specify exactly how per-old-task losses become a cluster-level retention outcome, how abstentions and missing retention measurements are handled, and how the runtime gate relates to (but does not replace) the confirmatory statistical non-inferiority analysis.

### 2.4 Actual learner integration gap

The episode runner delegates candidate measurement and query evaluation to caller callbacks. The adapter integration audit says generic PyG graph materialization and actual model adaptation integrated into the runner are not demonstrated.

**Required correction before confirmatory use:** implement and independently review one canonical adapter contract that:
1. clones an identical initial graph and model state for each candidate and policy;
2. materializes and validates the candidate intervention;
3. adapts the same learner on identical support examples and a frozen compute budget;
4. records before/after graph and model-state hashes;
5. records optimizer steps, elapsed time and resource use;
6. proves that rejected candidates cannot mutate shared state;
7. returns typed outcomes and preserves exceptions, failures and abstentions.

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

- canonical graph/model adapter with deterministic candidate materialization;
- identical initial model-state and support-example hashes across policies;
- real adaptation steps demonstrably depend on the edited graph;
- query-label isolation through process/custodian boundary, not merely callback ordering;
- candidate and partition hashes recorded in a run manifest;
- correct cluster mapping and no cross-role identity overlap;
- matched compute accounting, including RID search and validation overhead;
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
| Episode sizes, seed policy, candidate budget and compute budget | BLOCKED |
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
