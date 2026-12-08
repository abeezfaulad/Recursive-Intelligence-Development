# GOOD-PCBA confirmatory experiment preregistration

**Protocol ID:** RID-GOODPCBA-SC-COV-001  
**Version:** 1.0 (prospective; must be frozen before any confirmatory test access)  
**Status:** design preregistered in a draft pull request; execution is blocked until the implementation and source-data gates below are satisfied.  
**Dataset:** GOOD-PCBA, scaffold domain, covariate shift.  
**Primary purpose:** test whether an RID-selected structural update improves few-shot transfer to unseen scaffold groups, beyond a fixed model with no structural update, while respecting an explicit retention constraint.

This document is a prospective protocol. It is not a report of results and does not establish that RID improves performance. Any change after confirmatory outcomes are inspected must be versioned as a new exploratory protocol; it cannot silently replace this one.

## 1. Research question and scope

**Question.** Given the same molecular graph model, initialization, labeled support examples, and training/compute budget, does an RID-selected structural intervention improve masked prediction loss on previously unseen scaffold groups after few-shot adaptation, compared with no structural intervention and matched intervention controls?

The study tests a molecular graph OOD setting only. GOOD-PCBA and OGB MolHIV are both molecular-property datasets; this is not evidence of transfer across unrelated graph domains.

### Hypotheses

- **H1 (primary):** RID-selected structural intervention has lower confirmatory OOD query masked BCE than the no-change control, averaged over the preregistered seeds and support budgets.
- **H2 (retention):** the RID-selected intervention's increase in ID retention masked BCE relative to no-change is no greater than 0.010 absolute BCE.
- **H3 (specificity):** RID-selected intervention outperforms the matched random, greedy, and FLIS-ablation controls on confirmatory OOD query masked BCE.
- **H4 (secondary):** RID-selected intervention does not reduce macro average precision (AP) relative to no-change on the common set of evaluable tasks.

H1 is the single primary hypothesis. H2 is a required safety/retention gate. H3 and H4 are secondary and do not rescue a failed H1.

## 2. Dataset and split firewall

Use the pinned GOOD mirror snapshot and archive checksum documented in `second-dataset-assessment.md` and `GOODPCBA_LICENSE_AUDIT.md`. Dataset identity, archive hash, selected files, software versions, and loader commit must be written to every run manifest.

### Permitted split roles

- `covariate_train`: source pool for model fitting and support-example sampling.
- `covariate_val`: scaffold-disjoint OOD development pool. Split by scaffold group into discovery and validation partitions using the already implemented deterministic partition.
- `covariate_test`: confirmatory OOD query pool. It must not be loaded by model-training, candidate-selection, threshold-selection, early-stopping, or development scripts. It may be accessed only by the final frozen evaluation runner after all lock conditions are met.
- `covariate_id_val` and `covariate_id_test`: ID diagnostics only; do not describe them as scaffold-disjoint from training.

The official test split's metadata was previously inspected for group-integrity preflight. That does not authorize loading its graph tensors or labels for development. No test labels, predictions, metrics, plots, or task-wise outcomes may be inspected before the final run.

### Group isolation

Use the processed scaffold-derived `domain_id` as the group key. Verify group disjointness across training, OOD discovery, OOD validation, and official OOD test. Any violation invalidates the run and must be reported; do not repair it by silently dropping examples after seeing outcomes.

The few-shot support examples must be drawn only from the training-side pool. Query examples must be from the appropriate held-out partition. A scaffold group must never occur in both support and the corresponding OOD query partition. All methods receive exactly the same support and query graph indices for each seed and budget.

## 3. Model, task, and missing-label handling

Use the categorical/bond-aware `GoodPCBAGNN` architecture and the independently implemented RID data path. Use one common initial checkpoint per seed and support budget; all methods in a paired comparison start from that identical checkpoint.

The prediction task is multi-label binary classification. Missing targets are excluded from the loss and metrics using the explicit observation mask. Missing labels must never be converted to negative labels.

- Training loss: masked binary cross entropy averaged over observed graph-task entries.
- Primary query metric: masked BCE, computed on observed query graph-task entries.
- Secondary metric: macro AP over tasks having at least one observed positive and one observed negative in the relevant evaluation partition.
- Report the number of observed entries and number of evaluable AP tasks for every partition.
- For paired AP comparisons, use the intersection of evaluable tasks across the compared methods; report the size of that intersection. Never silently compare macro AP values computed over different task sets.

Any non-finite loss, invalid mask, or empty evaluation partition invalidates that run rather than being imputed.

## 4. Few-shot budgets and randomization

Use **10 preregistered seeds: 2026 through 2035**.

Evaluate support budgets of **256, 1,024, and 4,096 labeled support graphs**. If the training-side pool cannot supply a budget while preserving scaffold isolation, the affected budget is marked infeasible before any confirmatory test access; it must not be replaced post hoc. Within each seed and budget, sample support groups/examples deterministically from training data. Save exact graph indices and scaffold IDs in the run manifest.

All five conditions use the same support examples, query examples, initial checkpoint, architecture, optimizer, maximum update budget, candidate pool, and compute allowance. No method may gain extra labeled graphs, optimization steps, or candidate evaluations.

The primary estimand is the equal-weight mean over the three support budgets and ten seeds of the paired per-query observed-entry masked-BCE difference:

`Delta = BCE(no-change) - BCE(RID)`.

Positive `Delta` favors RID. Also report every seed-budget cell separately; do not hide heterogeneity behind the aggregate.

## 5. Conditions and matched controls

The experiment must compare these five conditions:

1. **No-change:** perform the common few-shot adaptation, but accept no RID structural intervention.
2. **RID-selected:** use the frozen RID candidate-generation and FLIS-based selection rule to choose the structural intervention.
3. **Random:** choose from the same eligible candidate pool using a seeded random selection, matched to RID on intervention count and declared intervention-cost budget.
4. **Greedy:** select candidates using the predeclared greedy baseline objective, with the same candidate pool and cost budget.
5. **FLIS ablation:** use the same candidate-generation and update pipeline but remove FLIS interaction ranking; specify the replacement ranking rule in the implementation lock record before any confirmatory run.

The exact definitions, code paths, candidate pool, intervention cost, tie-breaking, and deterministic behavior for conditions 2–5 must be implemented, unit-tested, and pinned to a commit before the confirmatory test runner is enabled. If a condition cannot be implemented faithfully, do not substitute an improvised baseline; amend this protocol before test access.

### Mandatory intervention-semantics and label-validity gate

GOOD-PCBA examples are molecular graphs and their targets are measured biological assay outcomes for the original molecules. A candidate that changes molecular atoms or bonds while retaining the original assay labels changes the underlying molecule; RDKit sanitization or valid valence alone does not establish that the old assay labels remain correct.

Therefore, confirmatory candidates must satisfy one of these routes:

1. **Model/RID-state intervention:** update RID's internal structural/relationship state while leaving the molecular graph and its assay labels unchanged; or
2. **Independently justified label-preserving representation intervention:** alter only a representation in a way proven to preserve the same molecule and task semantics; or
3. **Molecule-changing intervention:** independently obtain valid assay labels for the transformed molecule from the relevant source assays, with provenance and coverage documented.

The current low-level PyG intervention adapter preserves bidirected-edge representation but does not prove chemical valence, molecule identity, or assay-label validity. It is not sufficient to pass this gate. No molecule-mutating candidate may enter the confirmatory pool merely because it passes graph-structure checks or chemical sanitization.

The implementation must document which route is used, test it on held-out fixtures, and freeze the candidate semantics before any official OOD query access. Until then, candidate generation is exploratory only and the confirmatory study remains blocked.

## 6. Discovery, validation, and freeze procedure

1. Use the discovery partition only to develop candidate interventions and diagnose implementation behavior.
2. Use the separate OOD validation partition to select among the already declared configuration choices and calibrate the intervention acceptance threshold.
3. Choose the final configuration using a written deterministic rule; no manual choice based on a preferred result.
4. Freeze model architecture, initial checkpoint-generation procedure, optimizer, learning-rate schedule, training epochs/early-stopping rule, support indices, candidate-generation code, FLIS approximation settings, intervention cost, threshold, random seeds, baseline definitions, metric implementation, and analysis script.
5. Record the exact Git commit, dependency lock, configuration files, and SHA-256 hashes of all manifests in a signed or immutable run record.
6. Run the official OOD test once using the frozen runner. If a technical failure requires rerunning, preserve and disclose the failed attempt and explain the failure before rerun. No model or threshold changes are permitted after the first test outcome is observed.

The test runner must not be imported or called from discovery/validation workflows. Test data access should be a separate explicit command with a clear confirmation gate. The frozen runner must complete discovery and fresh validation for **all 30 seed-budget cells** before invoking any query/test callback. If any cell fails validation or any configuration remains unfrozen, no official OOD query evaluation may begin.

## 7. Retention evaluation

Define the ID retention reference before intervention using a fixed ID validation sample drawn from the training-side distribution, with scaffold groups and graph indices saved in the manifest. Use exactly the same reference examples for every condition.

Retention damage is:

`RetentionDamage = BCE_ID(after intervention) - BCE_ID(no-change)`.

The preregistered non-inferiority margin is **+0.010 absolute masked BCE**. H2 passes only if the upper bound of the two-sided 95% confidence interval for the paired retention damage is at most +0.010. Report the full interval and the raw difference.

This margin is an operational study threshold, not a universal scientific constant. It must not be altered after confirmatory test access. The fixed retention partition is the preregistered safety-gate sample used for candidate validation and H2 reporting; H2 is a predeclared retention gate, not an independent external replication of that same sample.

## 8. Statistical analysis

### Primary analysis

For each seed-budget pair, compute paired OOD query loss differences on identical query graphs and observed labels. Aggregate by equal weighting across the 30 seed-budget cells. The primary effect is `BCE(no-change) - BCE(RID)`.

Use a scaffold-clustered paired bootstrap with **10,000 replicates**, resampling scaffold groups rather than individual graphs. Preserve paired method outcomes within each resampled group. Use a fixed bootstrap RNG seed recorded in the analysis script. Report the point estimate and two-sided 95% percentile confidence interval.

H1 passes only if the lower endpoint of the 95% interval is strictly greater than zero. Also report the seed-budget cell estimates and a per-seed sensitivity analysis.

### Secondary comparisons and multiplicity

Compare RID against random, greedy, and FLIS-ablation controls using the same paired scaffold-cluster bootstrap. For each comparison, compute a two-sided scaffold-cluster sign-flip p-value: independently flip each scaffold cluster's sign jointly across all 30 seed-budget cells, recompute the equal-cell-weighted paired effect, and use the plus-one Monte Carlo estimate (1 + exceedances)/(B + 1) with B=10,000 and a fixed recorded RNG seed. This p-value requires independent scaffold clusters and sign-exchangeable cluster contributions under the null; it is not distribution-free without those assumptions. Apply Holm correction across these three secondary OOD-loss p-values. Report unadjusted effects, adjusted p-values, confidence intervals, and the sign-flip assumptions. Secondary results are descriptive if H1 fails.

For macro AP, report paired differences on the common evaluable-task set with cluster-aware uncertainty. Treat AP as secondary and do not use it to redefine the primary endpoint.

### Coverage and decision behavior

Report:
- intervention acceptance rate and abstention rate;
- number of candidate interventions considered and accepted;
- intervention cost and norm distribution;
- false-admission rate on validation, using the frozen validation acceptance rule;
- per-task AP and evaluable-task counts;
- observed-label counts and scaffold-group counts;
- runtime, peak memory, and failures;
- all seed-budget outcomes, including negative and failed runs.

No result may be excluded because it is unfavorable. Exclusion is allowed only for a predeclared technical invalidation (e.g. corrupted input, non-finite computation, or split leakage), documented without reference to whether the outcome helps RID.

## 9. Compute and fairness controls

- Use the same hardware class, software environment, and deterministic settings for paired conditions where feasible.
- Record CPU/GPU model, device, library versions, wall-clock time, and peak memory.
- Give every method the same maximum number of candidate evaluations and optimization steps.
- Hyperparameter tuning uses discovery/validation only and identical tuning budgets across methods.
- Do not tune on the official OOD test.
- Record nondeterministic operations and rerun variability; do not claim bitwise reproducibility if the backend does not provide it.

## 10. Decision rules and interpretation

A **positive confirmatory RID result** requires all of the following:

1. H1 passes: the primary 95% CI lower bound for OOD loss improvement is above zero.
2. H2 passes: the upper 95% CI bound for retention damage is no greater than +0.010.
3. No data leakage, split-integrity failure, or protocol deviation occurred.
4. The full run manifest and all seed-budget outcomes are published.

H3 and H4 determine the strength and specificity of the evidence but are not substitutes for H1/H2.

If H1 fails, report that this experiment did not establish improvement over no-change. If H1 passes but H2 fails, report an OOD gain with unacceptable or unresolved retention cost, not a successful RID result. If a baseline comparison fails, do not claim RID is better than that baseline. A positive result on GOOD-PCBA supports only this pinned molecular scaffold/covariate setting; it does not establish general graph transfer, general AI superiority, or the correctness of RID's full mathematical theory.

## 11. Reproducibility and artifacts

Publish, subject to the dataset licensing restrictions:

- protocol version and Git commit;
- environment/dependency lock and run configuration;
- seed and support/query graph indices, scaffold-group identifiers, and split-manifest hashes;
- aggregate metrics, per-seed/per-budget metrics, task-evaluability counts, uncertainty intervals, and analysis code;
- deviations, failed runs, and compute records.

Do not publish or redistribute the GOOD-PCBA archive, extracted graph tensors, or other dataset contents. The current licensing audit does not clear redistribution. Keep CI artifacts to aggregate summaries and permitted metadata only.

## 12. Mandatory implementation lock checklist

The confirmatory run is **blocked** until every item below is satisfied:

- [ ] The preliminary GOOD-PCBA licensing/provenance audit receives independent review; until then, enforce the local-use-only boundary and do not redistribute dataset-derived artifacts.
- [ ] Dataset snapshot, archive hash, and allowed files match the pinned manifest.
- [ ] Final group-disjoint support, discovery, validation, ID-retention, and OOD-test manifests are generated and independently checked for all 30 seed-budget cells.
- [x] The five policy arms (no-change, random, greedy, exact-FLIS, and singleton-only FLIS ablation) are implemented in `run_goodpcba_five_arm_episode` and exercised by unit tests. Callback contracts require matched support, initialization, and adaptation budgets; caller-supplied callbacks still need an implementation-lock audit.
- [x] The FLIS ablation uses singleton/first-order interaction scores; greedy tie-breaking and the random seed are documented in `GOODPCBA_EXECUTABLE_STUDY.md` and tested.
- [ ] Training and few-shot adaptation configuration is fixed.
- [x] Primary masked-BCE query analysis, missing-label/task-coverage checks, scaffold-cluster bootstrap, cluster sign-flip inference, and Holm multiplicity adjustment are implemented and unit-tested on synthetic fixtures.
- [ ] A test firewall is enforced by code and workflow permissions; development scripts cannot load official OOD test labels/graphs.
- [ ] A complete dry run on discovery/validation finishes and produces the expected artifact schema.
- [ ] Exact code commit, dependencies, configs, manifests, and analysis script are frozen.
- [ ] No confirmatory OOD test result has been inspected before the freeze.

**Current status:** the data adapter and small CPU smoke test exist, but the complete five-condition RID intervention study, statistical analysis runner, and test firewall have not been verified as implemented. Therefore this preregistration does not authorize an immediate confirmatory test run.

## 13. Protocol deviations

Any change to the primary endpoint, support budgets, seeds, split assignments, baselines, retention margin, statistical procedure, or test-access sequence must be documented with date, reason, and whether any confirmatory test outcome had already been observed. Material changes after test access create a new exploratory study and require a fresh untouched confirmatory source for a new confirmatory claim.
