# RID superiority-evidence programme: sequential milestones

**Status snapshot:** 2026-12-08  
**Programme state:** S1 active; S2–S6 blocked until the preceding gate passes.  
**Purpose:** establish, or falsify, specific claims that RID improves learning outcomes over named algorithmic baselines under reproducible conditions.

> This programme does not treat TensorFlow or PyTorch as individual learning algorithms. It compares specified RID learners with specified conventional learners implemented on matched backends. A framework-wide claim requires a separate systems and ecosystem comparison.

## 1. Operating rules

1. **One active milestone.** Only the earliest incomplete milestone may be active. All later milestones are blocked, not parallel workstreams.
2. **Gate before progression.** A milestone advances only when its required artifacts exist, all acceptance criteria pass, and the result is reviewed. A partially implemented component is not a completed milestone.
3. **Evidence, not activity, closes milestones.** Commits, passing unit tests, smoke runs, package builds, and synthetic runs do not by themselves satisfy a scientific gate.
4. **Freeze before confirmation.** The study-specific protocol, source revision, dataset hashes, seeds, primary estimand, practical margin, sample-size plan, exclusions, and analysis code must be frozen before confirmatory outcomes are accessed.
5. **No leakage.** Support data may be used for adaptation; discovery/validation data may be used for selection; confirmatory query data are scoring-only.
6. **Matched information and budgets.** Every comparator receives the same input information, task examples, tuning allowance, and comparable compute budget. Privileged simulator targets must either be available to all methods or be treated as an explicit information-access factor.
7. **Keep negative results.** Failed hypotheses, abstentions, regressions, and inconclusive outcomes remain in the public record.
8. **Independent verification is distinct from internal CI.** Software tests validate code paths; they do not independently establish theorem correctness, statistical validity, or research claims.
9. **No universal-framework claim from a narrow benchmark.** Results are limited to the tested task population, algorithm, backend, hardware, and budget.
10. **Do not start the next milestone early.** Later-stage work may be described in this roadmap, but its experiments and implementation are not to be opened until the active gate passes.

## 2. Milestone order and current state

| ID | Evidence area | State | Exit condition |
|---|---|---|---|
| S1 | Future-task adaptation | **CLOSED — NOT DEMONSTRATED** | The GOOD-PCBA development-only study triggered its stop rule; the superiority criterion was not met. No confirmatory OOD test was opened. S2–S6 remain blocked. |
| S2 | Knowledge retention | BLOCKED | Lower old-task degradation than matched baselines, without unacceptable new-task regression |
| S3 | Relational learning / FLIS attribution | BLOCKED | Factorial ablation demonstrates a measurable contribution attributable to relational structure and FLIS |
| S4 | Efficiency | BLOCKED | Better quality at equal resource budget, or equal quality at lower resource use, on declared workloads |
| S5 | Reliability | BLOCKED | Calibrated/valid uncertainty and bounded harmful-admission risk at useful coverage |
| S6 | Generalization | BLOCKED | Replicated improvements across independent task families and more than one domain, including independent reproduction |

The six IDs are **S1–S6 (superiority evidence)**. They are separate from the repository's existing engineering and mathematical M1–M6 numbering.

## 3. S1 — Future-task adaptation (closed: not demonstrated)

### Objective

Determine whether a frozen RID learner achieves lower held-out query risk than strong conventional learning baselines after a small support set is provided for a previously unseen task.

This milestone tests future-task adaptation. It does not, by itself, establish retention superiority, FLIS causal attribution, efficiency superiority, reliability certification, or cross-domain generalization.

### Existing starting assets

The repository already contains:
- a few-shot ridge adaptation API and support/query isolation tests;
- conditional few-shot stability mathematics and a draft theorem integration path;
- a GOOD-PCBA archive/preflight and scaffold-group audit;
- a masked multi-label GNN adapter and split-preserving train/discovery/validation loader;
- a one-epoch GOOD-PCBA smoke result.

The GOOD-PCBA smoke is only data/model plumbing evidence. It did not run a RID structural-evolution policy, did not compare matched few-shot baselines, and did not evaluate the official OOD test set. The current repository status also records that the end-to-end GOOD-PCBA few-shot adaptation path and confirmatory study are still missing.

### S1.1 — Freeze the estimand and task definition

Candidate first real-data task family: GOOD-PCBA molecular graph property prediction, with scaffold/covariate split semantics. This is a candidate, not yet a confirmed feasible benchmark.

A task is a single assay/property prediction problem. Meta-training tasks, development tasks, and unseen confirmatory tasks must be disjoint by task identity. For each unseen task:
- draw support examples only from allowed training scaffold groups;
- draw discovery/validation queries from disjoint allowed scaffold groups;
- reserve the official OOD test scaffold groups as the final confirmatory query source;
- permit only the already documented metadata-level integrity audit of the OOD-test partition (group identity/disjointness); confirmatory label values and model outcomes remain sealed until protocol freeze;
- never use query labels for adaptation, model selection, threshold selection, or early stopping.

Before training, run a **label/task feasibility audit** using the permitted training and development partitions. Record for every assay the number of observed positive and negative labels by scaffold group and partition, missing-label rate, and effective independent scaffold count. Define task eligibility using these counts, without inspecting confirmatory test outcomes.

A 5-shot-per-class episode (five positive and five negative support examples) is the proposed primary setting. The study must verify that enough eligible unseen tasks and independent query groups exist. If this is not feasible, do not silently alter the task definition after looking at outcomes: either select a different task family using a documented development-only rule, or declare S1 blocked and revise the protocol before freezing it.

### S1.2 — Primary endpoint and estimand

For task \(\tau\), let \(Q_\tau\) be the untouched query set. Use class-balanced binary log loss as the primary risk:

\[
R_\tau^{\mathrm{bal}}(f)
=\frac12\,\mathbb E[\ell(f(X),1)\mid Y=1]
+\frac12\,\mathbb E[\ell(f(X),0)\mid Y=0].
\]

This prevents the dominant negative class from overwhelming the endpoint. Report natural-prevalence log loss and average precision as secondary outcomes.

For a frozen baseline \(b\), define paired task-level difference:

\[
d_{\tau,b}
=R_\tau^{\mathrm{RID}}(5)-R_\tau^b(5).
\]

The primary estimand is the equal-task-weighted mean over the predeclared population of eligible unseen tasks:

\[
\Delta_b=\mathbb E_{\tau\sim P_{\mathrm{unseen}}}[d_{\tau,b}].
\]

Negative values favor RID. Support size, task eligibility, task weighting, and metric handling for tasks with missing or single-class queries must be fixed before confirmation.

### S1.3 — Required baselines and ablations

Run matched methods with the same graph inputs, task partitions, support examples, query examples, and tuning budget:

1. Conventional ERM graph encoder with a support-fitted linear/logistic readout.
2. Frozen conventional graph encoder with a support-fitted readout.
3. A relevant graph meta-learning baseline, if its assumptions and compute are applicable.
4. RID full learner.
5. A RID ablation without FLIS, retained for the later S3 attribution test.

Include a no-update/no-change policy where relevant. Do not mislabel an identical no-change adaptation path as a distinct baseline.

Choose the strongest conventional comparator using development/validation data only and freeze that choice before confirmation. Report every baseline result, not only the selected comparator. Use one declared primary comparison; adjust secondary comparisons for multiplicity.

### S1.4 — Statistical plan

The independent unit is the task identity or a higher-level independent task family, not each molecule, episode, or random seed. Repeated episodes nested inside a task are not independent replicates.

Estimate paired task-level differences. Use a cluster-aware interval or a justified hierarchical model that preserves the task as the sampling unit. Use a development-only pilot to estimate variability and calculate the sample size/power. If the available number of independent unseen tasks cannot reach the planned power, S1 cannot pass on that dataset alone.

Choose a practically meaningful margin \(\varepsilon_F>0\) before confirmatory evaluation. The superiority test is:

\[
H_0:\Delta_b\geq-\varepsilon_F,
\qquad
H_1:\Delta_b<-\varepsilon_F.
\]

S1's statistical criterion is an upper one-sided confidence bound satisfying

\[
\operatorname{UCB}_{1-\alpha}(\Delta_b)<-\varepsilon_F.
\]

The value of \(\varepsilon_F\), \(\alpha\), power, sample size, exclusions, and interval method must be justified and frozen before opening confirmatory outcomes. If this criterion is not met, report the result as negative or inconclusive; do not lower the margin after the run.

### S1.5 — Guardrails

Although dedicated retention and reliability research is deferred to S2 and S5, S1 must not hide catastrophic regressions. At minimum:
- report old-task damage alongside future-task query risk;
- report acceptance and abstention coverage;
- enforce the existing validated update boundary if updates are committed;
- ensure query labels are never passed into the commit decision;
- report failed runs and harmful-update events.

These are protective measurements in S1, not completion of S2 or S5.

### S1.6 — Engineering deliverables

- A task-feasibility audit with immutable dataset/archive hashes and scaffold-group counts.
- A study-specific completed preregistration, frozen against a full source revision and protocol digest.
- An end-to-end few-shot episode path connecting graph encoder, support-only adaptation, discovery/validation, and query-only scoring.
- Shared baseline interface and configuration ensuring equal information access.
- Tests that deliberately fail on support/query leakage, task-ID overlap, scaffold-group overlap, missing-label mishandling, and test-set access.
- A multi-seed run artifact with raw task-level paired results, summary tables, confidence intervals, coverage, retention guardrails, and checksums.
- A reproducibility command and environment lock/manifest.
- A limitations report describing what the result does not establish.

### S1 exit gate — every item required

- [ ] Task definition and eligible-task population are frozen.
- [ ] Support/query and scaffold-group isolation are verified.
- [ ] Confirmatory test outcomes remained sealed until freeze; any metadata-only integrity inspection is documented and did not expose labels or model results.
- [ ] Strong conventional baselines are implemented and comparably tuned.
- [ ] Full RID and no-FLIS comparator run end-to-end.
- [ ] Primary metric, practical margin, sample size, and analysis are preregistered.
- [ ] Independent task-level inference is valid for the sampling design.
- [ ] RID meets the predeclared superiority criterion against the frozen primary baseline.
- [ ] Retention/safety guardrails and coverage are reported with uncertainty.
- [ ] Raw results, code, configs, hashes, and reproduction instructions are published.
- [ ] An independent reviewer reproduces the principal result or documents any discrepancy.

Only when every applicable item passes may S1 be marked **PASSED** and S2 become active. If RID does not meet the superiority criterion, S1 is closed as **NOT DEMONSTRATED** (not silently kept active or redefined after testing); a revised protocol requires a new version and untouched confirmation.

### S1 final development outcome — 2026-12-08

The current GOOD-PCBA study design was closed as **NOT DEMONSTRATED** under its predeclared development-only stop rule.

The feasibility screen passed for 121/128 candidate assay tasks, allocated as 60 meta-training, 30 development, and 31 reserved confirmatory assay identities. The expanded-grid development pilot used three seeds and compared plain GINE with a GINE arm augmented by fixed RID latent-pair relation features. It did not access official OOD-test label values or produce OOD-test predictions.

Expanded-grid primary result (RID-minus-plain class-balanced query log loss; positive means RID worse):
- Mean across 30 development assay tasks: **+0.00268984**.
- Crossed task/scaffold/class bootstrap 95% interval: **[-0.00346884, +0.01172271]**.
- One-sided 95% upper bound: **+0.00954500**.
- 12/30 task averages favored RID; 18/30 favored plain GINE.

The interval crosses zero and the point estimate is unfavorable to RID. The bootstrap assumptions were not independently calibrated for the observed task/scaffold/missingness design, and no final practical-margin confirmatory power plan was frozen. The development results therefore do not justify a confirmatory OOD run. The stop rule was applied: do not open the 31 reserved confirmatory assay identities in search of a win, and do not continue tuning against the same development tasks.

The complete evidence, secondary endpoints, per-seed results, artifact checksum, and limitations are recorded in [S1 final development report](S1_FINAL_DEVELOPMENT_RESULT_2026-12-08.md) and [S1 progress log](S1_FUTURE_TASK_PROGRESS.md). The expanded-grid artifact is [workflow run 48072698965](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48072698965).

This closes the current study design, not the broader possibility that a different RID design may succeed on a newly preregistered task population. **S1 superiority is not demonstrated; S2–S6 remain blocked.**

## 4. S2 — Knowledge retention (blocked)

### Objective

Test whether learning new tasks with RID causes less degradation on a fixed population of previously learned tasks.

For old task \(j\), define damage after update:

\[
F_j=R_j(\theta_{\mathrm{after}})-R_j(\theta_{\mathrm{before}}).
\]

For each matched task/update pair compare RID and baseline damage:

\[
\Delta_{\mathrm{ret}}
=\mathbb E[F_j^{\mathrm{RID}}-F_j^{\mathrm{base}}].
\]

Lower values favor RID. S2 requires an upper confidence bound below a predeclared negative practical margin, while new-task performance remains within a predeclared non-inferiority margin. The old-task reference set must remain fixed, and retention damage must be measured on independent old-task evaluation samples.

**Deliverables:** sequential task stream; frozen old-task evaluation panel; matched baseline and RID runs; damage/forgetting curves; paired task-level inference; rollback and cumulative-retention audit; raw reproducible artifacts.

**Exit gate:** demonstrably less old-task degradation than the frozen baseline, without an unacceptable new-task penalty, with uncertainty and sample-selection rules valid for the declared task stream.

## 5. S3 — Relational learning and FLIS attribution (blocked)

### Objective

Determine whether any observed advantage is specifically attributable to relational structure and FLIS rather than model size, additional features, extra optimization, or compute.

Use a predeclared factorial ablation:

| Condition | Relational structure | FLIS |
|---|---:|---:|
| A | No | No |
| B | No | Yes (matched non-relational control) |
| C | Yes | No |
| D | Yes | Yes |

Let risk in condition \((r,f)\) be \(R_{r,f}\). The interaction contrast is

\[
I_{RF}
=(R_{1,1}-R_{1,0})-(R_{0,1}-R_{0,0}).
\]

A negative value means the joint relational+FLIS condition improves risk beyond the additive changes of the two components, under this design. The contrast is not causal unless assignment, data, capacity, training, and compute are controlled as preregistered.

**Deliverables:** exact and approximate FLIS variants where feasible; parameter/compute-matched ablations; interaction-order ablations; factorial analysis; negative-control tests; approximation-error audit.

**Exit gate:** a predeclared, statistically supported and practically meaningful relational-by-FLIS contribution, replicated on the confirmatory portion of the frozen task family.

## 6. S4 — Efficiency (blocked)

### Objective

Test whether RID achieves better predictive quality at the same resource budget, or the same quality with fewer resources.

Measure wall-clock training/adaptation/inference time, peak allocated and resident memory, throughput, model size, FLOPs where reliable, and energy where measurable. Fix accelerator, CPU, precision, batch size, software versions, warm-up, compilation settings, and data pipeline.

Define a quality-versus-budget curve \(Q_m(B)\) for method \(m\). The comparison must be made at predeclared budgets, not by comparing differently sized jobs after the fact.

**Exit gate:** predeclared quality improvement at matched budget, or resource reduction at matched quality, with repeated measurements and uncertainty. Report trade-offs; a single faster kernel does not establish a faster framework.

## 7. S5 — Reliability (blocked)

### Objective

Establish whether RID's uncertainty and update-admission mechanism has valid statistical coverage and controls harmful admissions at useful coverage.

Define:
- coverage: fraction of eligible candidate updates accepted;
- false-admission rate: fraction of accepted updates whose independently audited damage exceeds the declared budget;
- interval coverage: fraction of audited population quantities contained in their reported intervals.

Require a predeclared minimum useful coverage \(c_{\min}>0\), a maximum false-admission risk \(\eta\), and a valid uncertainty procedure. Report one-sided confidence bounds; do not infer reliability from zero failures when coverage is zero.

Sequential operation must use a valid confidence sequence, alpha-spending rule, or fresh independent validation. Selection among multiple candidates must be accounted for.

**Exit gate:** the upper confidence bound on harmful admissions is at most \(\eta\), the lower confidence bound on useful coverage is at least \(c_{\min}\), and the guarantees' sampling/selection assumptions hold in the actual commit path.

## 8. S6 — Generalization and independent replication (blocked)

### Objective

Establish whether the verified effects persist across independent task families and domains rather than one synthetic generator or one molecular dataset.

Require at least three independently sourced task families spanning at least two materially distinct domains for the initial cross-domain claim. Dataset variants or random splits from the same source do not count as independent domains. Use a preregistered per-domain and aggregate analysis, show heterogeneity, and publish domain-specific failures.

An independent group should reproduce the protocol from the public source, including preprocessing, task construction, training, evaluation, and analysis.

**Exit gate:** the predeclared aggregate effect is practically meaningful, independent families support the claim without concealed severe reversals, and an external reproduction succeeds. The public claim must still be limited to the domains and task classes tested.

## 9. Programme-level completion

Passing S1–S6 would support only the explicitly tested claims. It would not prove that RID universally replaces TensorFlow or PyTorch. A separate framework/ecosystem programme would be required for tensor kernels, automatic differentiation, accelerator support, distributed training, deployment, API stability, developer tooling, security, and ecosystem comparisons.

## 10. Repository baseline and links

The following existing materials are prerequisites or evidence inputs, not automatic passes:
- [M1–M6 engineering execution status](M1_M6_EXECUTION_STATUS.md)
- [M1–M6 mathematical specification](../mathematics/M1_M6_FORMAL_SPECIFICATION.md)
- [Experiment preregistration template](EXPERIMENT_PREREGISTRATION_TEMPLATE.md)
- [Few-shot transfer theorem note](few-shot-transfer-theorem.md)
- [Cluster-aware inference helper](CLUSTER_AWARE_INFERENCE.md)
- [GOOD-PCBA loader and smoke protocol](goodpcba-loader-smoke.md)
- [GOOD-PCBA dataset assessment](second-dataset-assessment.md)
- [Validation and release gates](VALIDATION_AND_RELEASE_GATES.md)

**Current decision:** the current GOOD-PCBA S1 design is closed as NOT DEMONSTRATED after its expanded-grid development result remained unfavorable/inconclusive on the primary endpoint. S1 has not passed. The official OOD-test labels/outcomes remain unopened for this study. S2–S6 remain blocked. Any new S1 attempt requires a new protocol and untouched confirmatory evidence.
