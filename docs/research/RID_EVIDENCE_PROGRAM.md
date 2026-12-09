# RID evidence program: theory, mechanism, and future-task transfer

**Status:** active research plan; no superiority claim is currently supported.
**Created:** 2026-12-09
**Applies to:** RIDPy v2 research, beginning with S1.
**Rule:** evidence must be capable of falsifying RID. Do not select datasets, metrics, baselines, margins, or exclusions after seeing confirmatory outcomes.

## 1. What “prove RID works” means

There are distinct claims and they require distinct evidence:

1. **Mathematical validity:** definitions are coherent; lemmas/theorems follow from stated assumptions; assumptions are measurable or independently certifiable.
2. **Implementation validity:** code implements the mathematics, is deterministic where required, and passes unit/property/regression tests.
3. **Mechanism validity:** the RID relational mechanism recovers or uses planted structural interactions under controlled conditions, and fails appropriately when those interactions are absent or shuffled.
4. **Predictive utility:** RID improves held-out task risk against strong, parameter- and compute-matched controls.
5. **Transfer utility:** the improvement persists on genuinely unseen task identities/families, with no task, scaffold, assay, or source leakage.
6. **Practical utility:** any gain is large enough to matter relative to runtime, memory, tuning, and model complexity.

Passing one level does not imply passing the next. A theorem about stability is not evidence of predictive superiority. A synthetic recovery result is not real-world transfer evidence.

## 2. Current evidence ledger

### Positive/valid evidence
- Historical EPA October 2015 invitrodb_v2 source and 617/617 DeepChem task crosswalk are verified in the S1 provenance and preflight artifacts.
- AID-level outcome-blind allocation keeps assay identities intact and has 155/155 confirmatory tasks meeting the support feasibility rule.
- The full-budget AID development pilot and its power analysis are reproducible and confirmatory query labels remain unopened.
- Existing FLIS synthetic planted-interaction tests provide mechanism-level evidence only.

### Negative or inconclusive evidence (must remain visible)
- GOOD-PCBA first relational attempt did not demonstrate lower query loss; the observed confirmatory comparison was unfavorable to RID and its interval included zero. Those consumed identities must not be reused.
- ToxCast full-budget development contrast was +0.00083143 (RID worse), with a 95% AID bootstrap interval [-0.00241921, +0.00391158]. It is inconclusive and does not support a RID advantage.
- With 55 confirmatory AIDs, estimated power is weak for small effects; approximately 0.26 at an absolute effect of 0.002 under the development variance estimate.
- The few-shot stability theorem is a conditional perturbation bound. Its constants and assumptions are not yet certified for the complete nonlinear GINE training/adaptation pipeline.

## 3. Research tracks and gates

### Track A — mathematical claims
- Maintain a claim-to-assumption table for every theorem.
- For FLIS, separately validate approximation error, gradient/Hessian truncation error, and conditions under which the third-derivative remainder bound is finite.
- For the few-shot theorem, prove only what follows from the stated common-support, smoothness, representation-sensitivity, initialization, and query-risk assumptions.
- Add counterexamples for every omitted assumption (e.g. large initial parameter gap when representation gap is zero).
- Do not label a standard perturbation lemma as novel. Novelty requires literature comparison and an explicit delta from prior work.

**Pass condition:** independent mathematical review finds no invalid inference, and every empirical constant used in a certificate is measured with a valid upper bound or explicitly labelled diagnostic.

### Track B — mechanism isolation
Compare, on identical synthetic task generators:
- RID relational mechanism;
- parameter-matched dense/MLP control;
- shuffled relation assignments;
- no-relation ablation;
- plain GNN/encoder;
- an oracle mechanism where applicable.

Generators must include (i) true planted interactions, (ii) purely additive/no-interaction tasks, (iii) irrelevant/noisy relations, (iv) correlated and redundant relations, and (v) distribution shift in relation semantics. Publish the generator equations, seeds, sample sizes, all metrics, and uncertainty.

**Pass condition:** predeclared interaction scenarios show reproducible recovery/utility; no-interaction and shuffled controls do not show a spurious RID advantage. Report every scenario, including failures.

### Track C — real-world future-task transfer
- Keep ToxCast as one assay-identity transfer study; its current AID split is not a claim of unseen assay source or unseen target family.
- Add at least one independently sourced benchmark with distinct task identities and a documented task hierarchy. Candidate datasets must be screened for leakage, support feasibility, label quality, and enough independent task clusters before any outcome comparison.
- Prefer two or more domains with different data-generation mechanisms rather than several near-duplicate toxicity datasets.
- Compare to strong conventional baselines and capacity/compute-matched controls.
- Freeze splits and all selection decisions before confirmatory query labels are loaded.

**Pass condition:** effect direction and uncertainty are reported per dataset; pooled claims require a justified hierarchical model and heterogeneity analysis. One favorable dataset cannot override unfavorable datasets.

### Track D — implementation and systems
- Test exact parameter and feature matching, optimizer-step equality, identical support IDs, seed aggregation, query-label access boundaries, and split hashes.
- Measure training FLOPs or wall-clock, inference latency, peak memory, and parameter counts.
- Add property tests for invariance, permutation behavior, gradient correctness, and numerical stability.
- Run full regression suite and preserve CI logs/artifacts.

**Pass condition:** reproducible clean runs from pinned source/data, no leakage guard violations, and all critical tests green.

## 4. Statistical discipline

- Primary endpoint, estimand, independent unit, practical effect threshold, alpha, power target, exclusions, and multiplicity correction are chosen before confirmatory access.
- Seeds are algorithmic repetitions, not independent tasks.
- Resample at the highest defensible independent unit; do not treat task columns or assay endpoints as independent merely because they are separate columns.
- Report paired effect sizes and uncertainty, not just p-values.
- Use equivalence/non-inferiority only with a justified margin and adequate power.
- A null or wide interval is inconclusive, not proof of equivalence.
- No early stopping because an interim result looks favorable; no repeated peeking at confirmatory outcomes.
- Publish complete per-task and per-cluster results, not only aggregate means.

## 5. Decision rule for the current S1

The ToxCast dataset alone is not sufficiently powered for a small-effect superiority claim under the AID split. Do not open confirmatory query labels merely to obtain a result.

Next steps:
1. Freeze the current ToxCast development evidence and hashes.
2. Identify and audit an independent benchmark candidate before model outcomes are inspected.
3. Run outcome-blind support/query feasibility and independent-cluster power calculations for that benchmark.
4. If combined evidence supports a defensible powered design, write and preregister a multi-dataset confirmatory protocol. Otherwise run an estimation-focused study with explicit inconclusive outcomes.
5. Execute each confirmatory evaluation once, then publish all results.

## 6. Publication language

Until the relevant gates pass, use:
- “candidate RID mechanism”
- “development evidence”
- “conditional mathematical bound”
- “not demonstrated”
- “inconclusive”

Do not use:
- “proven to outperform”
- “guaranteed better learning”
- “independent biological families” unless the unit and evidence justify it
- “validated general intelligence architecture”

## 7. Immediate deliverables

- [ ] Independent benchmark selection and provenance audit
- [ ] Outcome-blind task hierarchy and leakage audit
- [ ] Multi-dataset power analysis
- [ ] Synthetic interaction/no-interaction benchmark suite
- [ ] Parameter/compute-matched baseline suite
- [ ] Model-specific theorem/assumption audit
- [ ] Public preregistration before confirmatory access
- [ ] Reproducible full result package with negative and null findings

## 8. Independent benchmark candidates (literature screen only; not yet admitted)

### Primary candidate: FS-Mol
FS-Mol is a few-shot molecular bioactivity benchmark derived from ChEMBL27. A published benchmark description reports 5,120 target tasks, with 4,938 training, 40 validation, and 157 test tasks, and 489,133 measurements across 233,786 compounds. It is much larger at the task level than ToxCast and is sourced from a distinct data-generation pipeline. It is therefore the first candidate for an independent task-transfer replication.

Source: https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/8d3bba7425e7c98c50f52ca1b52d3735-Paper-round2.pdf

Official-source audit (2026-12-09):
- The Microsoft repository is the primary project source and identifies the dataset as a ChEMBL27-derived few-shot benchmark. Its README specifies the official archive at `https://figshare.com/ndownloader/files/31345321`, with train/valid/test folders and a versioned task-list file `datasets/fsmol-0.1.json`.
- The repository's `datasets/targets/target_info.csv` metadata schema includes ChEMBL assay ID, target ID, assay type, organism, target protein family and super-family annotations, EC classifications, and target confidence. This is a usable starting point for task-to-target hierarchy reconstruction, but its fields are incomplete for some rows and must be audited rather than assumed complete.
- The dataset directory is explicitly licensed CC BY-SA 3.0; the remainder of the repository code is MIT. Dataset redistribution and derivative artifacts must preserve the dataset license obligations.
- A later Hugging Face mirror identifies itself as version 1.1.0 and reports RDKit/MolVS sanitization plus removal of invalid SMILES; it is therefore a transformed mirror, not a drop-in replacement for the original FS-Mol 0.1 release. Do not mix its processed molecules with the official task-list metadata without a separate provenance and split audit.
- The GitHub repository was archived on 2026-10-21. The source is therefore a frozen historical release rather than an actively maintained feed.
Outcome-blind metadata/task-list audit (official repository `main`, read-only files only; no molecule labels or query outcomes loaded):
- The versioned `fsmol-0.1.json` task list contains 4,938 train + 40 validation + 157 test = **5,135 tasks**. These are exactly the per-fold counts stated in the 2021 paper, but the same paper separately reports 5,120 total assays; the headline total and fold counts are arithmetically inconsistent. Resolve this source-level count discrepancy before freezing a protocol.
- Task-list blob SHA: `4e25a58f7e7a62d4ab09f6ea520eefe286c9dc3c`. Target metadata blob SHA: `d47c228ec1c029bb08a4514edf6e7839d069f15e`. Both files are pinned to the archived Microsoft FS-Mol repository commit `92aa95daba3f43863227e65be85a07b4a2ee754f`.
- All 5,135 task IDs map to rows in `target_info.csv`. Within the task-list folds, distinct target IDs are 1,517 train / 40 validation / 157 test. The current metadata mapping reports one train-test target-ID overlap (ID `10608`); validation target IDs do not overlap either other fold. The paper explicitly says target IDs were intended to be disjoint between pretraining and test. ID `10608` is annotated only as broad preferred name “Ligase” in the current metadata, so this may be a target-record/type or metadata-version issue rather than proof that the benchmark's original split leaked. Resolve against the original ChEMBL27 target records and dataset extraction code before declaring leakage or excluding tasks.
- Protein-family metadata is incomplete for the training fold: 1,898/4,938 training tasks lack `protein_family`; all 40 validation and 157 test tasks have a nonempty family annotation.
- Observed nonempty family categories: 66 train, 19 validation, 29 test. Train-test family overlap is 28/29 test categories; train-validation overlap is 19/19; validation-test overlap is 18/19. Thus the published task split is **not protein-family-disjoint** and cannot support a claim of unseen-family transfer as-is. This is not itself a defect in FS-Mol: the paper's stated split goal is target-disjoint tasks, not protein-family-disjoint tasks. These broad metadata categories must not be mistaken for independent biological families.
- The full metadata table contains 27,004 assay rows, 2,696 distinct target IDs, and 78 distinct nonempty `protein_family` strings; most rows lack family annotation (17,715/27,004). These are source metadata counts, not counts of independent biological families.
- Preliminary decision: FS-Mol remains a plausible **target-held-out few-shot replication** consistent with the benchmark's published intent, but the metadata's single apparent target-ID overlap and total-count inconsistency must be resolved against the original ChEMBL27 release. It is not an off-the-shelf family-held-out benchmark. Family-level redesign would need an explicit missing-family policy and independent-unit review.
- The published FS-Mol evaluation uses repeated stratified random support/query splits within each held-out test task (ten folds; support sizes 16, 32, 64, 128, 256) and reports task-level ΔAUPRC relative to the random-classifier baseline. Any RID evaluation must either reproduce that protocol or clearly preregister a different estimand; scaffold-held-out support/query evaluation is not directly comparable to the paper's primary benchmark.
- Reproducibility utility: `scripts/research/audit_fsmol_metadata.py`. After obtaining the pinned official task-list and target metadata files, run:
  ```bash
  python scripts/research/audit_fsmol_metadata.py \
    --task-list datasets/fsmol-0.1.json \
    --target-info datasets/targets/target_info.csv \
    --output artifacts/fsmol_metadata_audit.json
  ```
  Its test suite uses synthetic metadata only and is included in the S1 validation workflow. It reads no molecule datapoint files or labels.


- **Admission remains pending.** The official download endpoint could not be independently retrieved in this audit environment, so no archive checksum, molecular overlap, scaffold overlap, or support-feasibility result is claimed. The S1 workflow now fetches only the two pinned metadata files, runs the outcome-blind audit, and preserves its JSON result as a CI artifact; it does not fetch task datapoints or labels. A GitHub issue also records a past report that the download link had failed; the link must be tested and pinned before any use.
- The published task split is an assay/task split, not proof of target-family-disjoint evaluation. The 5,120 task count must not be treated as 5,120 independent biological units.

Admission gates before model outcomes:
- Pin the official archive, release, license, checksums, and exact task metadata.
- Establish whether the published train/validation/test target split can be reproduced exactly.
- Define target-family clustering using target identifiers and protein-family annotations; do not equate target IDs with independent biological families automatically.
- Check compound identity overlap with ToxCast after canonicalization/InChI standardization, and separately report scaffold overlap.
- Audit task label counts, support feasibility, assay heterogeneity, and family counts outcome-blind.
- Recompute power at the defensible target-family cluster level.
- Do not inspect test labels or run RID/control comparisons until the protocol is frozen.

### Secondary candidate: TopU-LBVS
TopU-LBVS advertises target-specific few-shot tiers, including graph-ML representations and small active pools. It could provide a modern prospective-style virtual-screening stress test, but its task definitions, target-family overlap, license, and split construction need independent review. It is not yet an admitted confirmatory dataset.

Sources:
- https://huggingface.co/datasets/topu-benchmark/topu-lbvs
- https://huggingface.co/datasets/topu-benchmark/topu-lbvs-few-tier1

### Not sufficient as independent primary evidence by themselves
Tox21, SIDER, MUV, and other MoleculeNet collections are useful secondary stress tests, but some have few tasks or may share compound sources and assay ecosystems. They must not be treated as independent replications without compound/source overlap analysis.
