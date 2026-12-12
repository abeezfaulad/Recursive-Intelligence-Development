# RID scientific validation bridge — from integrated software to tested learning claims

> **ARCHIVED — 2026-12-13:** This is a historical S1–S6 research record, not an active experiment plan or release gate. The milestone was not proven and remains **NOT PASSED**. Preserve this document and its evidence for provenance; do not treat protocol text, code, tests, synthetic results, or CI as confirmatory proof. See [the S1–S6 archive disposition](archive/S1_S6_ARCHIVE.md).


**Status:** protocol and implementation gate proposal; NOT preregistered, NOT an executed experiment, and NOT evidence of RID benefit.

**Purpose:** connect RID's mathematical claims, the actual five-module implementation, and a falsifiable evaluation of few-shot transfer on unseen tasks. This document is a decision protocol. It does not authorize access to any confirmatory labels or dataset that has not passed provenance and independence review.

## 1. The claim to test

Primary research question:

> Under a fixed compute budget and identical few-shot support examples, does a frozen RID structural-intervention policy reduce query loss on previously unseen tasks relative to a matched fixed-structure learner, without exceeding a predeclared old-task retention-damage margin?

The primary effect is paired, per independent task-cluster:

\[
D_c = L_{\mathrm{query},c}(\mathrm{matched\ control}) -
      L_{\mathrm{query},c}(\mathrm{RID}).
\]

Positive values favor RID. The target estimand (equal-cluster mean or observation-weighted mean) MUST be selected before outcome inspection and must match the intended deployment population. The primary minimum practically meaningful benefit is \(\delta_{\min}>0\), fixed before confirmatory access.

This is a test of a specific frozen RID policy, model family, task population, intervention class, and compute budget. It is not a universal proof that every RID configuration outperforms other AI systems.

## 2. Current evidence boundary and non-negotiable exclusions

The repository currently describes the five-module pipeline as an evaluator-driven research workflow. ASSE ranks caller-supplied evaluations; SDPE stores evidence references and researcher decisions; SFS evaluates caller-supplied samples; LKR provides versioned state and rollback; CKEE provides descriptive scenario comparisons. Evidence references are not authenticated, and a candidate payload does not edit a graph unless an application supplies an explicit commit-transform callback.

Therefore, an experiment claiming structural learning MUST identify and exercise the concrete structural intervention executor and verify before/after state hashes. A run that only supplies synthetic gain/damage arrays to the coordinator tests the gate software, not RID's structural-learning hypothesis.

Dataset boundaries:
- GOOD-PCBA is retired. Do not download, execute, package, or reuse it for active validation while source-specific terms remain unresolved.
- OGB MolHIV is not an approved confirmatory source; its rights and protocol gates remain unresolved.
- Historical S1/ToxCast development evidence is development evidence only. Prior S1 history includes a consumed/invalidated holdout incident and later outcome-blind feasibility work. Do not silently promote any previously inspected, reused, tuned-on, or ambiguous task identity into a confirmatory set. Require a documented identity crosswalk and an independent reviewer to certify which identities are permanently development-only.
- A new dataset name does not establish independence. Verify upstream provenance, licence/terms, population, entity overlap, task overlap, and prior exposure to all RID design and tuning.

If no lawful, untouched, adequately powered confirmatory source can be identified, stop at feasibility and report that no confirmatory result is available.

## 3. Freeze the intervention and implementation

Before study design simulation, specify and archive:

1. Exact RID commit SHA and clean environment lock.
2. Model architecture, parameter count, initialization, optimizer, training budget and deterministic settings.
3. The knowledge/graph representation and the allowed structural edit grammar.
4. The candidate-generation policy, FLIS feature/selection rule, thresholds, confidence method, retention ledger reference, and abstention behavior.
5. The exact five-module responsibilities invoked in the run. Record which modules are inactive; do not infer activity from module names.
6. The structural executor, its invariants, rollback behavior, and canonical before/after graph/state hashes.
7. A trace linking each proposed edit to its evidence, evaluation, validation decision, and committed LKR version.
8. A no-op / sham edit path and a fixed-structure path.

No parameter, threshold, feature, edit grammar, stopping rule, or outcome definition may be changed after confirmatory access. Any change after access makes subsequent use of that test exploratory and requires a fresh untouched source.

## 4. Comparators and fairness

At minimum compare on the same support episodes:

- **RID:** frozen structural-intervention policy plus the declared learner.
- **Matched fixed-structure control:** same learner, initialization policy, training data, optimizer and budget, with structural changes disabled.
- **Sham/random-edit control:** same edit count and execution overhead where meaningful, but edits are randomized or semantically neutral under a predeclared rule.
- **Strong task-appropriate baseline:** selected from literature before the confirmatory study, with comparable tuning and compute resources.

If RID's policy has a search or evaluation budget, match that budget in a compute-matched control. Report wall-clock, accelerator time, FLOPs where measurable, memory, number of candidate evaluations, and number of committed edits. Do not give RID extra tuning or compute and then attribute the gain to its architecture.

All methods receive exactly the same ordered support examples for each paired task. Query examples and labels are evaluation-only. They must not affect training, adaptation, candidate generation, threshold choice, early stopping, model selection, or the decision to commit an edit.

## 5. Data partition and leakage control

Partition at the highest defensible independent unit, not merely at row or episode level. Depending on the data-generating process this may be source, entity, assay identity, scaffold family, graph family, institution, time block, or a higher-level grouping.

Keep distinct:
- development data for implementation and hypothesis generation;
- tuning data for thresholds and hyperparameters;
- validation data for protocol debugging before freeze;
- retention tasks for measuring old-task damage;
- confirmatory support/query episodes from untouched independent clusters.

Document every overlap path and all preprocessing. Hash raw source manifests and derived split manifests. A split is not independent if related entities, source records, near-duplicates, or task identities cross partitions.

The confirmatory query labels must remain inaccessible to the implementation and analysis team until the protocol, code, environment, analysis plan, and split manifest are frozen. Use an independent custodian where possible. If the data provider cannot support this separation, downgrade the study to exploratory.

## 6. Outcomes and decision rule

Primary outcome: paired query loss difference \(D_c\), with sign convention above.

Co-primary safety outcome: old-task retention damage relative to the frozen old-task reference, with a predeclared non-inferiority margin \(\epsilon_{\mathrm{ret}}>0\). Define damage so larger is worse.

Mandatory secondary outcomes:
- few-shot query accuracy / task-appropriate metric;
- RID acceptance and commit coverage (including abstentions);
- conditional performance among accepted tasks AND unconditional performance across all eligible tasks;
- retention violations and per-task old-task damage;
- calibration / uncertainty quality if uncertainty is claimed;
- edit count, edit stability, rollback frequency and compute cost;
- subgroup and distribution-shift outcomes fixed in advance.

A positive confirmatory conclusion requires BOTH:
1. the multiplicity-adjusted lower confidence bound for the primary control-minus-RID loss difference is above \(\delta_{\min}\); and
2. the multiplicity-adjusted upper confidence bound for retention damage is below \(\epsilon_{\mathrm{ret}}\).

If the first condition fails, do not claim meaningful few-shot superiority. If the second fails, do not claim safe improvement even if query loss improves. If RID abstains on every task, coverage is zero and the experiment cannot count as a success. Report every abstention and failed run.

## 7. Power and statistical analysis

Before confirmatory access:
1. Declare the independent cluster unit and target estimand.
2. Estimate nuisance quantities only from development data.
3. Simulate the complete planned split, pairing, cluster structure, missingness, and analysis pipeline under the null and a range of plausible effects.
4. Verify type-I error / interval coverage and power for the actual cluster count and cluster-size distribution.
5. Set sample size to achieve the predeclared power for \(\delta_{\min}\), subject to data availability and the retention co-primary endpoint.
6. Freeze the analysis code and simulation report.

Do not count correlated episodes as independent samples. The repository's cluster-bootstrap helper is a starting implementation, not a guarantee of valid coverage for every design. With few clusters, highly unequal cluster sizes, or nested dependence, select and simulate an appropriate small-sample or hierarchical method before freeze. Report the number of independent clusters, their size distribution, and all cluster-level paired outcomes.

Predeclare confidence level, multiplicity family, correction, missing-run policy, outlier handling, subgroup analyses, and all exclusions. Do not stop early based on favorable interim results unless a valid sequential design has been preregistered. Caller-declared Hoeffding ranges must be justified independently and hold for the population, not merely contain observed samples.

## 8. Existing RID S1–S6 scientific gates (authoritative mapping)

The names and sequence below follow `docs/release/RID_V2_RELEASE_READINESS.md` and `docs/research/validation/S2_S6_EVIDENCE_TRACKER.md`. This bridge does not rename or reorder those project milestones.

| Gate | Scientific objective | What this bridge contributes | Current disposition |
|---|---|---|---|
| S1 — future-task few-shot adaptation | Test whether RID-selected structural adaptation improves unseen-task few-shot query performance against matched controls | Frozen intervention/executor, leakage-resistant episodes, fresh independent task population, paired query-loss estimand, power and holdout controls | NOT PASSED. The prior 31-task confirmatory holdout is consumed and must never be reused. Runner/schema repairs and ToxCast outcome-blind feasibility work are not a confirmatory result. |
| S2 — knowledge retention | Test whether sequential RID updates reduce old-task degradation while preserving future utility | Fixed old-task panel, retention damage and future-utility co-primary outcomes, non-inferiority margins and fresh task streams | NOT PASSED; blocked behind S1 under the project's sequence. |
| S3 — relational structure and FLIS attribution | Test whether FLIS-guided relational interventions produce attributable benefit beyond matched/shuffled controls | Factorial intervention design, exact-vs-approximate FLIS checks, negative controls and preregistered interaction contrast | NOT PASSED; design only and blocked behind S1/S2. |
| S4 — sample and resource efficiency | Test sample efficiency, fixed-quality compute, fixed-compute quality and resource cost | Matched compute accounting, hardware instrumentation, learning curves and practical margins | NOT PASSED; exploratory synthetic evidence only and blocked behind S3. |
| S5 — uncertainty, harmful-update control and useful coverage | Test calibrated harmful-admission risk while maintaining nonzero useful coverage, plus full-path operational recovery | Explicit false-admission/useful-coverage outcomes, repeated-decision correction and fault-injection requirements | NOT PASSED; persistence tests do not establish calibrated admission risk. |
| S6 — cross-domain generalization and independent replication | Test across independently sourced task families and obtain external reproduction | Fresh-source and domain-overlap requirements, heterogeneity reporting, independent reproduction package | NOT PASSED; no independent multi-domain replication. |

S1 prerequisites include legal provenance, identity crosswalk, leakage audit, cluster counts, and outcome-blind power simulation. They are not a separate S1 milestone. The previous 31-task holdout exposure is a permanent exclusion. Historical ToxCast preflight/development results do not automatically establish a clean confirmatory population: an independent reviewer must reconcile task identities, prior access, tuning exposure, and the actual query-label boundary before any confirmatory use. GOOD-PCBA is retired and OGB is not an approved replacement source.

Gates are sequential. A later gate cannot compensate for a failed earlier gate. This bridge is a supporting protocol and implementation plan; it does not alter the project's acceptance criteria or mark any gate passed. An S1–S6 status is never inferred from a green CI badge.

## 9. Reproducibility artifact bundle

For every run retain:
- preregistration and timestamp / hash;
- exact code commit and dirty-tree status;
- environment lock, hardware and software versions;
- upstream data citation, terms review, source hashes and access record;
- split manifest, cluster IDs (or privacy-safe stable hashes), and overlap audit;
- config, seeds, support/query identity manifests, and run command;
- before/after graph hashes and intervention trace;
- per-task paired predictions and outcomes where permitted;
- all failed runs, abstentions, exclusions, deviations and logs;
- frozen analysis code, power simulations, cluster-level outputs and confidence intervals;
- independent reviewer report and replication report.

RID's run manifest verifies supplied hashes and revision metadata; it does not prove the experiment was executed as declared or that labels are correct. Independent process review remains necessary.

## 10. Immediate execution order

1. **Protocol audit:** reconcile prior S1 holdout exposure and task identities; mark all exposed identities development-only.
2. **Implementation audit:** trace one actual structural edit end-to-end through the executor, evaluation gates, rollback and LKR commit. Add tests only for observed gaps.
3. **Dataset decision:** shortlist lawful candidate sources; complete source terms, provenance, independence and entity/task-overlap review before downloading confirmatory labels.
4. **Power simulation:** run only on development information; compare candidate cluster units and determine whether the available independent cluster count can resolve the predeclared practical effect.
5. **Freeze:** complete `docs/research/EXPERIMENT_PREREGISTRATION_TEMPLATE.md`, freeze commit/config/split/analysis hashes, and obtain independent sign-off.
6. **Confirmatory run:** a separate custodian releases support/query data according to the frozen protocol; query labels remain evaluation-only.
7. **Independent analysis and replication:** publish positive, negative or inconclusive results with all deviations.

## 11. Existing implementation map and remaining integration boundary

The bridge is intended to use, not duplicate, existing repository primitives:

| Existing component | Location | What it already provides | What it does not prove |
|---|---|---|---|
| Immutable structural graph executor | `src/rid/benchmarks/structural_intervention.py` | Deterministic add/remove/update edits, inverse operations, canonical hashes | Task utility, model adaptation, chemical/semantic validity |
| Validated graph-state bridge | `src/rid/structural_bridge.py` | FLIS coalition evaluation from a common base graph and guarded state commit | Generalization to unseen task populations |
| Matched episode runner | `src/rid/benchmarks/structural_episode.py` | No-change/random/greedy/RID policy orchestration; query callback deferred until selection/validation finish | Callback internals, actual edit execution, query-label secrecy, matched compute |
| Multi-seed aggregation | `src/rid/benchmarks/structural_aggregation.py` | Seed averaging within episode, coverage/abstention, observation/equal-cluster summaries | Confirmatory interval coverage or correct cluster choice |
| Paired inference | `src/rid/benchmarks/paired_inference.py` | Cluster bootstrap for declared paired estimands | Independence, leakage control, or adequate power |
| Study and provenance tooling | `src/rid/benchmarks/preregistration.py`, run-manifest CLI | Write-once protocol/run hashes and declared revision/config provenance | Proof that a source was never accessed or a run followed the protocol |

Relevant existing audits and protocols:
- [Structural experiment integration gap audit](STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md)
- [Matched structural episode runner](STRUCTURAL_EPISODE_RUNNER.md)
- [Structural episode aggregation](STRUCTURAL_EPISODE_AGGREGATION.md)
- [Structural intervention executor](STRUCTURAL_INTERVENTION_EXECUTOR.md)
- [S3 real-data FLIS intervention design](validation/S3_REAL_DATA_FLIS_INTERVENTION_PROTOCOL.md)
- [S1–S6 release-readiness and acceptance criteria](../release/RID_V2_RELEASE_READINESS.md)
- [S2–S6 evidence tracker](validation/S2_S6_EVIDENCE_TRACKER.md)

The missing link is not a blank orchestration API. It is a lawful fresh S1 task population plus externally auditable callback semantics, model-adaptation integration, query-label isolation, exact compute matching, and a frozen confirmatory analysis. The current callbacks are caller-supplied; source inspection and synthetic unit tests cannot certify their behavior on a real dataset.

## 12. Current disposition

- Software integration: substantial; not equivalent to a validated learning architecture.
- Five-module implementation: evaluator-driven and application-configurable; autonomous structural learning is not established.
- Mathematical guarantees: conditional and model-/assumption-specific; general FLIS certification and independent review remain open.
- S1–S6: NOT PASSED.
- Confirmatory experiment: NOT AUTHORIZED by this document.
- RID superiority: NOT ESTABLISHED.
- RIDPy 2.0.0 stable release: separate release decision; not authorized by this research protocol.

**Archived disposition (2026-12-13):** The S1–S6 programme was not proven and is closed as NOT PASSED. This bridge is retained as historical protocol material; it is not an active execution plan or a RIDPy 2.0.0 software-release gate. Any future scientific claim requires a separately approved, newly versioned research programme.
