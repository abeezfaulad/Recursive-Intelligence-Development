# S2–S6 exploratory research kickoff

**Status:** EXPLORATORY ENGINEERING AND SYNTHETIC OUTCOME PILOTS ACTIVE  
**Date:** 2026-12-08  
**Branch:** `research/s2-s6-exploratory-kickoff`  
**S1 dependency:** S1 remains ACTIVE and NOT PASSED. On 2026-12-08, the project owner explicitly authorized S2–S6 exploratory outcome pilots. Synthetic pilots are now run and reported separately; they do not open S1 confirmatory data or authorize confirmatory S2–S6 claims. Real-task and confirmatory evaluations still require their own frozen protocols, data provenance, and gate release.

## 0. Scope and evidence labels

The five tracks test distinct properties. A result on one track cannot substitute for another.

- **Engineering check:** code runs and invariants hold.
- **Synthetic calibration:** generated data exercise known ground truth; this validates methods, not real-world RID performance.
- **Development experiment:** may diagnose methods and tune a protocol; not confirmatory.
- **Confirmatory experiment:** only after data identities, exclusions, code revision, analysis, practical margins, and stopping rules are frozen.

All results must retain the exact model revision, dataset version/hash, task/episode IDs, random seeds, hardware/software environment, and raw per-unit outputs. Seeds are not independent scientific units when tasks, episodes, or datasets are the sampling units. The first synthetic pilot suite is documented in [S2-S6 exploratory results](S2_S6_EXPLORATORY_RESULTS_2026-12-08.md).

## 1. S2 — Sequential knowledge retention

### Question and estimand

Given a sequence of tasks \(\mathcal T_1,\ldots,\mathcal T_K\), does structural reorganization reduce old-task risk degradation without suppressing acquisition of new tasks?

For task \(j\), let \(R_j(\theta_t)\) be the risk on a fixed held-out evaluation distribution after update \(t\). Define the old-task bank \(O_t=\{1,\ldots,t\}\) and cumulative forgetting at the end:

\[
F_K=\frac{1}{K}\sum_{j=1}^{K}
\left[R_j(\theta_K)-R_j(\theta_j)\right].
\]

The primary paired estimand is \(\Delta_{S2}=F_K^{RID}-F_K^{control}\), averaged equally over preregistered task streams. Negative favors RID. Also report the full task-by-time risk matrix and the area under the forgetting curve. New-task acquisition is a non-inferiority guardrail, not an optional secondary metric.

### Arms

1. Sequential fine-tuning, no replay.
2. Replay/rehearsal with fixed memory budget.
3. Regularization-based continual-learning baseline.
4. RID structural update.
5. RID no-op / no-reorganization control.
6. Capacity-matched conventional control.

Match model capacity, update count, task order, support examples, replay bytes, optimizer steps, and compute budget. A replay method must not receive a larger memory budget than RID.

### Data and analysis

- Freeze task order and task-stream identities before evaluation.
- Keep update/support data disjoint from the fixed old-task evaluation bank.
- Evaluate every old task after every update.
- Pair all methods on identical streams and episodes.
- Report both direct cumulative forgetting and consecutive increments \(R_j(\theta_t)-R_j(\theta_{t-1})\).
- If the retention ledger sums increments, each increment must be measured on the same fixed evaluation distribution and metric protocol; use simultaneous or alpha-spent upper bounds. Do not sum repeated comparisons against the initial model.
- Report acquisition risk on the new task at each step, and flag a method that retains knowledge only by failing to learn.

### Pass criteria to preregister

RID must improve forgetting by more than a practically meaningful margin while new-task acquisition is non-inferior and compute/memory budgets are respected. Otherwise classify as harm, inconclusive, or engineering failure—never as a pass based only on a lower forgetting score.

### Engineering work package

- Build deterministic task-stream generator and fixed-reference episode bank.
- Add a task-by-time risk matrix artifact and retention-curve report.
- Add matched replay-byte and optimizer-step accounting.
- Test telescoping retention increments, duplicate update rejection, missing-task handling, and simultaneous-bound bookkeeping.
- Reuse `rid.core.retention` only as an accounting guard; it does not validate the statistical bounds supplied to it.

## 2. S3 — Relational learning and FLIS attribution

### Question and estimand

Do RID relation interactions identify interventions that improve held-out future-task utility beyond first-order feature selection, shuffled labels, random matched interventions, and non-relational attribution?

For intervention set \(N\), let \(v(S)\) be the held-out utility gain (or negative risk) from applying coalition \(S\). Define the Möbius / FLIS dividend

\[
\phi(A)=\sum_{B\subseteq A}(-1)^{|A|-|B|}v(B).
\]

The primary estimand is the paired held-out utility difference between the relation-targeted policy and the strongest predeclared matched intervention policy. A separate attribution estimand measures calibration of predicted intervention effects against independently measured effects.

### Arms and controls

- Exact finite-set FLIS where the full coalition lattice is computationally feasible.
- First-order-only selection.
- Second-order gradient/Hessian approximation.
- Shuffled relation identities preserving degree/count.
- Random intervention sets matched on size and cost.
- Non-relational attribution / feature-selection baseline.
- No intervention.
- Oracle selection only in synthetic ground-truth calibration, never as a deployable comparator.

### Separation and mathematical checks

- Discover relations on discovery episodes only.
- Select interventions without seeing validation outcomes.
- Measure selected interventions on a separately generated/held-out validation episode bank.
- Report relation recovery, intervention effect error, rank correlation, regret, and query-risk/utility effect.
- For Taylor approximations, separately report truncation error, derivative-estimation error, and floating-point error.
- A certified remainder requires an independently justified uniform third-derivative bound over the entire intervention cube. Recomputing the Taylor formula from a caller-supplied bound is not a proof that the bound holds.
- If a valid derivative bound is unavailable, call the approximation heuristic and evaluate its error empirically on an independent grid.

### Pass criteria to preregister

The RID/FLIS-targeted policy must beat matched shuffled, random, first-order, and non-relational controls on held-out future-task utility; predicted effects must be calibrated within prespecified tolerance; and the advantage must not depend on oracle information or validation leakage.

### Engineering work package

- Add deterministic coalition-lattice and intervention-cube fixtures with known dividends.
- Add independent validation of finite-set reconstruction and permutation invariance.
- Add gradient/Hessian approximation comparisons against exact FLIS on small dimensions.
- Add derivative-bound provenance fields and mark uncertified bounds explicitly.
- Emit per-intervention predictions, observed effects, uncertainty, and provenance.

## 3. S4 — Computational efficiency

### Question and estimands

At matched predictive quality and task coverage, does RID improve resource use, or does it provide a measurable utility/compute Pareto improvement?

Primary endpoints:
- wall-clock time and energy (joules) to reach a frozen validation-quality target, where energy instrumentation is available;
- peak host and accelerator memory at that target.

Secondary endpoints:
- training and inference latency distributions;
- measured FLOPs / operation counts;
- parameter count;
- throughput;
- scaling against graph size, relation count, task count, and batch size.

### Protocol

- Use identical hardware, driver, libraries, precision, batch size, data order, and stopping rule.
- Pin CPU affinity and accelerator settings where possible.
- Warm up kernels; separate compilation/startup from steady-state measurements.
- Randomize paired method order within repeated measurement blocks.
- Report medians and tails, not just the fastest run.
- Compare both fixed-compute quality and fixed-quality compute.
- Include failed runs, out-of-memory events, and quality targets not reached.
- Do not use parameter count as a proxy for FLOPs, wall time, or energy.

### Pass criteria to preregister

Either a prespecified resource reduction at non-inferior predictive quality and coverage, or a Pareto improvement with a declared utility gain per resource cost. If no energy meter exists, report energy as unavailable rather than estimating it from runtime.

### Engineering work package

- Add a benchmark harness with warm-up, repeated paired blocks, randomized order, and environment capture.
- Add peak-memory, latency quantiles, examples/sec, and target-reaching time outputs.
- Add workload sweeps over graph nodes/edges, relation count, and batch size.
- Separate CPU and accelerator reports; never pool hardware types into one headline number.

## 4. S5 — Reliability and decision safety

### Question and estimands

Does the RID decision policy preserve useful coverage while avoiding harmful structural commits under shift, noise, missingness, and operational failures?

Primary endpoints:
- false-admission probability under a known harmful/no-benefit candidate;
- net utility under a frozen acceptance policy and cost model.

Guardrails:
- coverage / acceptance rate;
- abstention rate;
- calibration of confidence bounds;
- worst-group risk;
- retention-budget violations;
- rollback success and recovery time;
- consistency under process interruption and corrupted persistence.

### Stress matrix

Cross clean conditions with prespecified levels of:
- class imbalance and task scarcity;
- missing-at-random and missing-not-at-random observations;
- feature and relation corruption;
- covariate, scaffold, and task-family shift;
- heavy-tailed and heteroscedastic utility noise;
- delayed, duplicated, and reordered updates;
- interrupted writes, invalid state, and rollback.

Use known synthetic ground truth for calibration and separate held-out stress episodes for policy assessment. Freeze severity levels before running. Report each stress cell; a favorable pooled mean cannot hide a catastrophic subgroup.

### Pass criteria to preregister

False admissions and retention-budget violations must have upper confidence bounds below prespecified limits, while coverage and net utility exceed minimum thresholds. Abstaining on every candidate is an automatic failure. Rollback must restore a byte- or hash-identical valid prior state under tested failure modes.

### Engineering work package

- Add scenario registry with severity, seed, expected harm label, and data-generation provenance.
- Add calibration plots and risk-coverage curves.
- Add explicit all-abstain and always-accept negative controls.
- Add crash/restart and corrupted-ledger integration tests.
- Test false-admission and retention violations at the scenario level, not just aggregate.

## 5. S6 — Cross-family and cross-domain generalization

### Question and estimand

Does a frozen RID mechanism transfer across independent task families without redesigning the core mechanism for each domain?

Let domains be \(d=1,\ldots,D\), with paired task-level risk difference \(\Delta_d\). The primary estimand is the equal-domain mean \(D^{-1}\sum_d\Delta_d\), accompanied by all domain-specific effects and a heterogeneity analysis. Negative risk difference favors RID.

### Required families

- Molecular graphs (existing GOOD-PCBA / OGB-MolHIV work is one family, not two independent replications merely because datasets differ).
- A non-molecular graph family (for example, citation or program-analysis graphs).
- At least one non-graph family (tabular or sequence tasks) before claiming architecture-general transfer.

Use independent dataset/task identities. Different random splits of one dataset do not count as independent domains.

### Protocol

- Freeze a shared RID core and relation-update rule before domain-specific runs.
- Permit only preregistered input adapters and bounded hyperparameter selection.
- Match each domain's strongest appropriate conventional baseline and a structural parameter/compute-matched control.
- Allocate equal tuning budgets and report any domain-specific changes.
- Keep domain-level confirmatory tasks unopened until code and analysis are frozen.
- Report per-domain risk, effect size, interval, coverage, compute, and all failures.
- Use an equal-domain estimand; do not let the largest dataset dominate the result.

### Pass criteria to preregister

A positive pooled effect beyond the practical margin, no domain crossing a prespecified harm boundary, and independent replication on at least one family not used during mechanism development. If only graph domains pass, narrow the claim to graph-task transfer.

### Engineering work package

- Define a minimal common episode API for graph, tabular, and sequence inputs.
- Add adapters that cannot change the shared RID update semantics.
- Add domain manifests with independent dataset hashes and task identity provenance.
- Add cross-domain report with equal-domain aggregation and heterogeneity.
- Add a mechanism-freeze check so domain adapters cannot silently alter the core.

## 6. Shared implementation sequence

1. Implement shared experiment manifests and run provenance first.
2. Complete S2 deterministic stream/retention reporting and unit tests.
3. Complete S3 exact-vs-approximate FLIS calibration fixtures and attribution reports.
4. Complete S4 paired resource profiler and scaling workloads.
5. Complete S5 stress registry, risk-coverage reporting, and rollback tests.
6. Complete S6 common episode API and independent domain adapters.
7. Run only engineering checks and synthetic method calibration while the S1 gate remains active.
8. After explicit gate release, freeze separate preregistrations and run development experiments; confirmatory tests require their own release.

## 7. Status ledger

| Track | Engineering kickoff | Outcome evidence | Current classification |
|---|---|---|---|
| S1 | Five-arm GOOD-PCBA pipeline and corrected aggregation implemented | Corrected development pilot completed; no few-shot advantage demonstrated; reserved confirmatory identities remain unopened | ACTIVE — NOT PASSED |
| S2 | Existing retention accounting; stream and reporting work specified here | None for this kickoff | EXPLORATORY ENGINEERING |
| S3 | Exact FLIS, approximation, and intervention utilities exist; calibration work specified here | None for this kickoff | EXPLORATORY ENGINEERING |
| S4 | Benchmark infrastructure exists; paired profiler work specified here | No matched quality/resource study | EXPLORATORY ENGINEERING |
| S5 | Decision audit, retention guard, and rollback utilities exist; stress harness work specified here | No complete stress validation | EXPLORATORY ENGINEERING |
| S6 | Graph benchmark adapters exist; shared cross-family API specified here | No independent cross-family replication | EXPLORATORY ENGINEERING |

**No S2–S6 milestone is passed by this document.** The document records protocol and engineering kickoff only. Do not label synthetic calibration or CI success as scientific validation.
