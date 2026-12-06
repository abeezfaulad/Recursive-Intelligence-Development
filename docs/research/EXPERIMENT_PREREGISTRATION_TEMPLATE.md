# RID independent graph-transfer experiment: preregistration template

**Status:** blank template; this is not a preregistered study and no confirmatory test has been selected.

Complete, review, timestamp, and freeze this document before accessing final-test labels or metrics. Replace every [TO COMPLETE] field. If a primary decision changes after final-test access, classify subsequent results as exploratory and obtain a new untouched test source.

## 1. Research question and hypothesis

**Primary question:** Does the frozen RID decision policy improve few-shot query loss relative to a matched fixed-structure learner while satisfying a predeclared retention constraint?

- Primary hypothesis: [TO COMPLETE]
- Minimum practically meaningful improvement: [TO COMPLETE]
- Retention non-inferiority margin: [TO COMPLETE]
- Direction of primary effect: RID loss minus control loss; negative favors RID.

## 2. Data provenance and eligibility

- Dataset name and version: [TO COMPLETE]
- Upstream source and permanent identifier: [TO COMPLETE]
- Licence and permitted use verified from upstream terms: [TO COMPLETE]
- Date terms were checked and reviewer: [TO COMPLETE]
- Label definition and known limitations: [TO COMPLETE]
- Graph/entity grouping key used to prevent leakage: [TO COMPLETE]
- Dataset preprocessing and feature construction: [TO COMPLETE]
- Exclusions and missing-data handling: [TO COMPLETE]
- Confirmation that final-test source and labels have not informed RID design, threshold tuning, or model selection: [TO COMPLETE]

Do not use the exposed OGB MolHIV official test split as a confirmatory holdout. A second dataset is not automatically independent merely because it has a different name; document source, population, task, and overlap risks.

## 3. Split and episode design

- Development split construction: [TO COMPLETE]
- Support set size and sampling: [TO COMPLETE]
- Discovery set size and sampling: [TO COMPLETE]
- Validation set size and sampling: [TO COMPLETE]
- Retention set construction: [TO COMPLETE]
- Final query/test split construction: [TO COMPLETE]
- Number of independent clusters and episodes: [TO COMPLETE]
- Cluster unit for inference (e.g. source, scaffold, graph family): [TO COMPLETE]
- Random seeds and deterministic settings: [TO COMPLETE]
- Evidence that support/discovery/validation/retention/final test are disjoint at the correct entity level: [TO COMPLETE]

Query labels must not enter proposal generation, adaptation, threshold tuning, candidate selection, early stopping, or validation.

## 4. Frozen methods and compute budget

- RID commit SHA: [TO COMPLETE]
- Python/dependency versions: [TO COMPLETE]
- Architecture and parameter count: [TO COMPLETE]
- Candidate intervention set: [TO COMPLETE]
- RID thresholds, confidence level, retention budget: [TO COMPLETE]
- Control learner: [TO COMPLETE]
- Required additional baselines: [TO COMPLETE]
- Training epochs, optimizer, batch size, early stopping: [TO COMPLETE]
- Per-method compute and memory budget: [TO COMPLETE]
- Number of seeds and episodes: [TO COMPLETE]

All methods receive the same support/query episodes and comparable tuning and compute budgets. Freeze implementation and configuration before final evaluation.

## 5. Outcomes and estimands

**Primary outcome:** paired query-loss difference
D_i = L_query(RID_i) - L_query(control_i).

- Primary aggregation (observation-weighted or cluster-weighted): [TO COMPLETE]
- Primary population of tasks: [TO COMPLETE]
- Retention damage definition: [TO COMPLETE]
- Acceptance/coverage definition: [TO COMPLETE]
- False-admission definition and reference truth: [TO COMPLETE]
- Retention violation definition: [TO COMPLETE]

Report conditional performance when RID accepts and unconditional performance including abstentions. Report acceptance coverage so an always-abstain policy cannot appear useful.

## 6. Statistical analysis plan

- Independent resampling unit: [TO COMPLETE]
- Cluster-bootstrap resamples and seed: [TO COMPLETE]
- Confidence level: [TO COMPLETE]
- Number of primary comparisons in multiplicity family: [TO COMPLETE]
- Multiplicity correction: [TO COMPLETE]
- Missing/failed runs policy: [TO COMPLETE]
- Sensitivity analyses and subgroup/task-family analyses: [TO COMPLETE]

The RID package includes a percentile cluster-bootstrap helper in rid.benchmarks.paired_inference. It resamples whole clusters and supports Bonferroni-adjusted intervals. This is a starting point, not a universal solution: validate interval coverage for the actual sampling design, report cluster counts and sizes, and use an alternative method if the design requires it.

## 7. Stopping, exclusions, and reporting

- Stopping rule: [TO COMPLETE]
- Predeclared exclusion rules: [TO COMPLETE]
- All planned runs and deviations to report: yes
- Negative results and abstentions to report: yes
- Artifact location and retention policy: [TO COMPLETE]
- Independent reviewer: [TO COMPLETE]

## 8. Sign-off

- Author/date: [TO COMPLETE]
- Independent reviewer/date: [TO COMPLETE]
- Frozen commit/configuration hash: [TO COMPLETE]
- Timestamp before final-test access: [TO COMPLETE]

**No confirmatory claim is authorized until this document is completed, frozen, and the final-test source is demonstrably untouched.**
