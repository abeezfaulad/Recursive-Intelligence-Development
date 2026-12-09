# S1 few-shot transfer — confirmatory protocol candidate

**Status:** protocol draft for review; NOT preregistered, NOT frozen, and NOT authorization to access confirmatory query labels.
**Version:** candidate 0.1
**Date:** 2026-12-09

This document consolidates the currently implemented S1 design into a testable protocol candidate. It deliberately leaves unresolved scientific decisions visible rather than filling them with arbitrary values.

## 1. Research question

When the same future assay task and the same few labeled support examples are provided, does a learned RID relational molecular encoder produce lower query prediction risk than a parameter-matched learned non-relational adapter control on assay families held out from meta-training?

This is a future-task adaptation question. Training loss similarity or performance on meta-training tasks is not the target claim.

## 2. Dataset and immutable inputs

- Dataset: MoleculeNet/DeepChem ToxCast.
- Raw CSV SHA-256: `02c8b96da666884a13746e4891fc10b4f81f51fa14e0060df1db7da0223b46c6`.
- 617 assay task columns, 8,597 raw compound rows.
- 18 invalid SMILES were excluded label-blind in the preflight; 8,579 compounds remain.
- The exact dataset source, task-name list commit, task map, preflight manifest, and implementation hashes must be recorded in the final protocol.
- The current task map is provisional. No confirmatory task allocation is frozen until the EPA source-version crosswalk and independent family review pass.

## 3. Allocation and leakage controls

### Assay task/family allocation

The current provisional allocation is:

| Role | Provisional groups | Assay tasks |
|---|---:|---:|
| Meta-training | 189 | 332 |
| Development | 94 | 137 |
| Confirmatory | 95 | 148 |

These are allocation counts from a name-normalization heuristic, not validated biological-family counts.

### Compound/scaffold allocation

The grouped preflight allocated compounds by Bemis–Murcko scaffold group, with acyclic compounds grouped by canonical SMILES rather than all being assigned to one empty scaffold:

| Role | Compounds | Scaffold groups |
|---|---:|---:|
| Training | 6,509 | 3,126 |
| Discovery | 795 | 446 |
| Validation | 607 | 446 |
| Confirmatory query | 668 | 448 |

All split roles are fixed without reading outcome labels. The final protocol must pin the exact scaffold assignment manifest.

### Few-shot support

- Five positive and five negative examples per eligible task.
- Support examples are selected only from the training compound partition.
- The support selector requires ten distinct training scaffold groups when feasible.
- The same support identities must be used for all compared model arms.
- Confirmatory query compounds are held out from training, hyperparameter selection, and support selection.
- Confirmatory query labels remain inaccessible until the protocol is timestamped and all gates are passed.

## 4. Model arms

The current development runner implements:

1. Plain GINE encoder.
2. Parameter-matched non-relational control.
3. Fixed RID relational GINE.
4. Learned RID relational GINE.
5. Learned RID matched adapter control.

### Candidate primary contrast

Learned RID relational GINE versus learned RID matched adapter control.

The runner checks exact total parameter-count equality and matching head input feature counts for this pair. Confirmatory execution must also verify equal training epochs, batch sizes, support examples, tuning grid, seed schedule, data access, and compute budget. If any equality check fails, the primary comparison is invalid and must be reported as such.

### Secondary contrasts

- Learned RID versus plain GINE.
- Fixed RID versus plain GINE.
- Fixed RID versus matched non-relational control.

Secondary claims must be multiplicity-adjusted using a method fixed before confirmatory access.

## 5. Adaptation and tuning

- Fit encoder weights only on meta-training tasks and training compounds.
- For each held-out task, fit the task-specific readout from the same 5-positive/5-negative support set.
- Select logistic regularization (C) using development discovery compounds only.
- Use development validation compounds to check the selected pipeline and baselines.
- Never tune architecture, hyperparameters, exclusions, or analysis using confirmatory query outcomes.
- The current development defaults are seeds 2026, 2027, 2028 and (C in {10^{-4},10^{-3},10^{-2},10^{-1},1,10}). Final epoch count, batch size, hidden width, device, deterministic settings, and stopping behavior must be explicitly frozen from development-only validation before preregistration.

Seeds are repeated algorithmic runs, not independent experimental units. Aggregate them within task before family-level inference.

## 6. Outcome and estimands

For task (t), let (L_{t,R}) and (L_{t,C}) denote the query class-balanced log loss for learned RID and its matched control. Define:

[
Delta_t=L_{t,R}-L_{t,C}.
]

Negative values favor RID.

The runner's task-level class-balanced loss gives positive and negative classes equal weight and averages within scaffold-group cells before pairing model arms.

Two candidate aggregate estimands must be distinguished:

- **Task-weighted:** mean of (Delta_t) across assay tasks.
- **Equal-family-weighted:** mean of within-family task-average (Delta_t), with each independently validated family contributing equal weight.

The equal-family-weighted estimate is the candidate primary estimand if family is confirmed as the independent unit. The task-weighted estimate should also be reported as a secondary descriptive estimand. The final choice must be frozen before preregistration.

The revised development helper reports both estimands. Its cluster bootstrap resamples family means and targets the equal-family-weighted estimand; it does not pool task rows within sampled clusters.

## 7. Inference

Candidate plan, subject to independent review:

- Resampling unit: independently reviewed assay family or a justified higher-level cluster.
- Cluster bootstrap: 2,000 replicates, fixed seed, percentile 95% interval.
- Sensitivity analysis: a small-sample cluster-robust or family-level paired permutation/sign procedure, selected and implemented before preregistration.
- Average seeds within task; do not treat seeds or task columns within a family as independent replicates.
- Report all family-level values, task counts per family, cluster counts, uncertainty intervals, exclusions, and all model-arm outcomes.
- If the independent family count is too small or cluster structure is invalid, report descriptive results only and do not claim a confirmatory interval.

The current provisional confirmatory allocation has 95 name-based groups and 148 tasks. This does not prove 95 independent biological units.

## 8. Power and practical effect

A preliminary sensitivity calculation is recorded in [S1 independent-unit and power audit](S1_INDEPENDENT_UNITS_AND_POWER_AUDIT.md). Under an illustrative paired-cluster (t)-test with 95 independent clusters and two-sided (alpha=0.05), power ranges from about 0.49 for standardized effect 0.20 to about 0.82 for effect 0.30.

A development-only variance pilot is now available from [workflow #645](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48247227139): 60 development tasks in 39 provisional groups, 3 seeds averaged within task, 3 epochs, and 512 training graphs. For the learned RID vs matched adapter-control primary contrast, the equal-family-weighted mean was -0.00006969, the sample SD of family means was 0.00394202, and the descriptive 95% family bootstrap interval was [-0.00123060, +0.00119438] (includes zero). This is a reduced-budget development pilot; the family groups remain unreviewed and the result is not confirmatory.

The raw-effect sensitivity table in [S1 independent-unit and power audit](S1_INDEPENDENT_UNITS_AND_POWER_AUDIT.md) shows that, using this pilot SD and 39 provisional clusters, an assumed absolute improvement of 0.001 has about 0.34 power and would require approximately 124 clusters for 80% power; an assumed 0.002 improvement has about 0.87 power and would require approximately 33 clusters. These are assumption-driven scenarios, not selected practical margins.

A formal power analysis remains blocked because:
- the 95 provisional confirmatory groups are not independently validated;
- the pilot used a reduced 512-graph/3-epoch training configuration, not the final frozen development configuration;
- the practically meaningful improvement threshold has not been justified;
- exclusions, multiplicity, and uncertain family mapping may reduce effective sample size.

Before preregistration, estimate paired family-level variance from development data only, specify a scientifically justified minimum effect (delta), and calculate power for the final independent-unit structure. Do not use confirmatory outcomes to choose (delta).

## 9. Exclusions and missingness

The final protocol must freeze:
- the 18 label-blind invalid-SMILES exclusions and their row/hash audit;
- exact task and compound eligibility rules;
- minimum query examples per class and minimum distinct query scaffold groups;
- treatment of missing labels (never recode missing as inactive);
- behavior when a model arm fails, does not converge, or returns invalid predictions;
- whether any task/family is excluded for data-only feasibility reasons and how the exclusion is reported.

No exclusion may be introduced because it weakens or reverses the RID result.

## 10. Confirmatory execution and stopping

After independent family review, power analysis, code validation, and preregistration:

1. Pin source CSV, crosswalk, family map, split manifest, code commit, environment, and run configuration hashes.
2. Make confirmatory query labels accessible only to the frozen evaluation runner.
3. Execute one preregistered confirmatory run.
4. Publish all outcomes, confidence intervals, task/family counts, missingness, failures, exclusions, deviations, and artifacts.
5. Do not selectively rerun, retune, or revise the primary estimand after seeing confirmatory outcomes.
6. If the primary interval does not meet the predeclared superiority and practical-effect criteria, report the claim as not demonstrated.

## 11. Development-only pilot result (not confirmatory)

The validation workflow [#640](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48246084546) completed a 10-task development smoke using 5 provisional groups, one seed (2026), one training epoch, 512 training graphs, batch size 64, and hidden width 64.

- Primary parameter count: 68,284 for learned RID and 68,284 for its matched adapter control; exact match passed.
- Confirmatory query labels accessed: false.
- Learned RID minus matched adapter control:
  - task-weighted mean paired class-balanced query log-loss difference: -0.000755;
  - equal-family-weighted mean: -0.000486;
  - descriptive equal-family cluster-bootstrap 95% interval: [-0.001543, +0.000578].
- The interval includes zero. This tiny one-seed/one-epoch smoke is only an execution and debugging check. It is not a powered development study, not a confirmatory result, and not evidence that RID improves future-task learning.
- Other fixed/learned comparisons were also generated; they are exploratory and must not be used to select a confirmatory claim after inspecting them.

A larger development-only variance pilot [workflow #645](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48247227139) then evaluated 60 development tasks across 39 provisional groups, with 3 seeds, 3 epochs, and 512 training graphs. Exact parameter matching passed and confirmatory query labels remained inaccessible. For learned RID minus matched adapter control, the equal-family-weighted mean was -0.00006969, the family-level sample SD was 0.00394202, and the descriptive 95% family bootstrap interval was [-0.00123060, +0.00119438] (includes zero). The raw-effect power sensitivity is documented in the independent-unit audit. This remains reduced-budget development evidence only.

The exact development artifact is available from workflow #644 (artifact ID `16257370289`; SHA-256 `4075eb5ae46d18fcdae386b50e7612d67b51e2503d483fbf6760f0fba13efabd`). The 10-task pilot was repeated with the corrected CI installation and regression suite; its primary family-weighted estimate was -0.000486485 and 95% interval [-0.001543497, +0.000577548], again including zero. The artifact manifest confirms no confirmatory query labels were accessed and exact primary parameter matching passed.

Validation commit `b3ab235ae9facf4e54de92227b7aba7d949558c51b28f232a33454e1881c0177` passed all seven CI workflow families, including Python 3.10–3.13, benchmark/tests, PyTorch backend, optional GCN/GAT, ToxCast preflight and both dedicated regression-test modules, package build, OGB MolHIV, and GOOD-PCBA checks. This closes the current CI/pipeline-validation defect, not the scientific S1 gates.

Preserve the manifest and output hashes in the final run record. Do not tune against confirmatory query outcomes.

## 12. Blocking decisions and gates — updated 2026-12-09

| Gate | State | Evidence needed |
|---|---|---|
| Historical EPA v2 crosswalk | Resolved (source-verified) | 617/617 exact endpoint and hit-matrix matches, unique AEIDs, source hashes recorded |
| Assay-level split and support preflight | Passed preflight | AID-level 219-group split, 308/154/155 tasks, 155/155 confirmatory support-feasible; query labels not parsed |
| Independent-unit review | Pending | Independent scientific review of AID as the primary unit and remaining source/target-family dependencies |
| Development variance pilot | Completed (development-only) | 133 eligible tasks across 44 AID clusters; 5 seeds, 5 epochs, full training partition |
| Power and practical effect | Underpowered for small effects | 55 confirmatory AIDs; MDE80=0.00429; power≈0.257 at effect 0.002 |
| Protocol freeze and timestamp | Not started | Independent-unit decision, primary estimand, effect/decision rule, seeds, exclusions, stopping rule, runner and environment hashes |
| Confirmatory query-label access | Prohibited until freeze | Frozen protocol and one-time confirmatory execution |

The 60-task/39-provisional-group variance pilot is historical development evidence only. It is superseded for final power planning by the AID-level development pilot because the old groups did not preserve assay IDs across splits.

## 12. Decision rule

No scientific S1 pass is declared by this draft, by a successful preflight, or by CI. The only confirmatory conclusion will be based on the single preregistered analysis with the predeclared primary estimand, practical threshold, and uncertainty procedure.


## 13. AID-level protocol revision — 2026-12-09

The earlier name-heuristic grouping and 378-group allocation are superseded. The official October 2015 EPA v2 hierarchy is now available, and the exact DeepChem crosswalk maps all 617 task columns to unique AEIDs and the original hit-call matrix. The candidate confirmatory cluster unit is the EPA assay ID (`aid`), which keeps all assay components and endpoints from the same assay in one partition.

The current deterministic split uses largest-group-first task-count balancing, with SHA-256 tie-breaks and fixed 50/25/25 task proportions:

- Meta-training: 109 AID clusters, 308 tasks.
- Development: 55 AID clusters, 154 tasks.
- Confirmatory: 55 AID clusters, 155 tasks.
- Support: all 154 development tasks and all 155 confirmatory tasks have 5 positive and 5 negative support examples from distinct training scaffold groups.
- Leakage: preflight records `confirmatory_query_label_values_parsed: false`.

**Primary candidate estimand:** equal-AID-weighted mean of within-AID average paired class-balanced query log-loss differences for learned RID minus the matched adapter control. Negative values favor learned RID. The task-weighted mean remains a secondary descriptive estimand. The uncertainty interval resamples AID-level means, not pooled task rows.

**Claim scope:** transfer to unseen assay identities within a landscape where some assay sources and target families are shared across partitions. The AID split is not a source-held-out or biological-target-family-held-out test. Source-level holdout has only 12 ASID groups; target-family holdout has only 4 confirmatory target-family clusters. These remain sensitivity analyses and cannot support broad unseen-source or unseen-family claims.

**Not yet frozen:** the AID independence assumption requires an independent scientific review. The primary estimand, practical-effect threshold or estimation-only decision rule, confidence level, and power target must be frozen after the AID-level development pilot. The confirmatory query labels remain inaccessible until then.

The full-budget AID-level development pilot has completed. The loader retained 133 of 154 development tasks across 44 AID clusters after the pre-specified discovery/validation query-feasibility rule (21 tasks excluded: 16 validation-only, 4 discovery-only, 1 both). Training used five seeds (2026–2030), five epochs, batch size 128, hidden width 64, and the full training partition of 6,509 compounds. Exact parameter matching passed.


## 14. Full-budget development result and confirmatory decision rule

The full-budget primary contrast (learned RID minus matched adapter control; positive means RID has higher query loss) is:

- Equal-AID-weighted mean: +0.00083143.
- Task-weighted mean: +0.00170407.
- 10,000-resample AID bootstrap 95% interval: [−0.00261595, +0.00395633].
- AID cluster win fraction for RID: 36.4%.
- Confirmatory query labels accessed: false.

This does not demonstrate an advantage for learned RID. The lower-budget pilot's negative point estimate did not persist at full training budget.

The AID-level power analysis estimates cluster SD 0.01114967 and an 80%-power minimum detectable absolute effect of 0.00428874 with 55 confirmatory AID clusters at two-sided alpha 0.05. Power is approximately 0.257 for an absolute effect of 0.002; approximately 246 independent AIDs would be required for 80% power at that effect size, exceeding the 219 available. The current dataset is therefore underpowered for a small superiority effect of that magnitude.

**Proposed confirmatory decision rule (estimation-first):**

1. Report the equal-AID-weighted paired mean difference and a two-sided 95% AID-cluster bootstrap interval as the primary result.
2. Negative values favour learned RID; positive values favour the matched adapter control.
3. If the entire interval is below zero, report evidence favouring RID; if entirely above zero, report evidence favouring the control; if it includes zero, report the result as inconclusive.
4. Do not interpret an interval containing zero as equivalence or proof of no effect. Report the pre-study MDE and power limitation alongside the estimate.
5. Task-weighted mean, AID win fraction, and source/target-family aggregation sensitivities are secondary.
6. No hyperparameter, task inclusion, model, or stopping-rule changes are permitted after confirmatory query-label access.

The protocol remains unfrozen until the independent-unit review is complete and the user/project owner approves whether to proceed with this explicitly underpowered estimation design or add another independent dataset. No confirmatory query labels have been read.
