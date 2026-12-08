# S2 actual RID structural-update pilot protocol

**Branch:** `research/s2-s6-exploratory-kickoff`  
**Status:** exploratory synthetic implementation; outcome run pending.

## Why this extension exists

The first S2 pilot compared fine-tuning, uniform replay, relation-weighted replay, and diagonal EWC. Relation-weighted replay was a proxy and did not alter RID's explicit relationship graph. This extension adds an actual graph-update arm.

## Implemented mechanism

1. Generate a sequential task stream with a shared planted nonlinear relation and task-specific linear drift.
2. On the first task only, split its training partition into discovery and validation halves.
3. Construct four candidate typed relationships over feature nodes: (0,1), (2,3), (4,5), and (6,7).
4. For every subset of candidate relationship additions, apply StructuralIntervention to an immutable RIDStructure, transform the discovery and validation features with RIDStructure.transform, and measure validation ridge-regression loss.
5. Compute exact finite-set FLIS over all 16 coalition losses. Select the coalition maximizing reconstructed FLIS improvement minus a fixed 0.002-per-edge complexity penalty.
6. Freeze the selected graph for the complete sequential stream. Transform every task's train and fixed evaluation bank through that graph.
7. Compare against a non-relational quadratic feature control with the same number of added feature columns, alongside fine-tuning, replay, and EWC baselines.

## Important limitations

- The structure is selected once from the first task and frozen; this is not yet an online graph-revision policy.
- The non-relational control matches added feature count, not runtime, FLOPs, optimization geometry, or inductive bias.
- Selection uses a first-task train split, not an independent external dataset; all tasks are generated synthetic tasks.
- The task generator deliberately plants a shared interaction. The experiment therefore tests whether the implementation can discover/use that designed signal, not whether such a signal exists in natural data.
- The current S2 outcomes are exploratory and cannot establish a scientific milestone pass.
- The primary S2 decision must jointly consider forgetting, final old-task risk, and new-task acquisition. A retention improvement that materially harms acquisition is not a pass.

## Next required validation

Run the complete deterministic test suite and the 30-seed S2-S6 workflow. Inspect per-seed paired results, relation selection stability, and both retention and acquisition outcomes. If the result is promising, extend to task-wise online updates and at least one independent real continual-learning dataset before freezing any confirmatory protocol.


## Control stability correction

The first full 30-seed execution of the new arm showed that the unstandardized non-relational square/product control diverged under the common SGD step size. That run is invalid for the RID-versus-control contrast and is retained only as a failed engineering attempt. The control now standardizes each added square feature using its own training-partition mean/scale and standardizes pairwise products using training-partition moments; the same training moments are applied to evaluation features. The revised control remains feature-count matched. A fresh CI and 30-seed run is required before interpreting S2.


## Retention-focused matched replay extension

The first valid 30-seed structural run showed a substantial reduction in acquisition risk and final old-task risk, but **no reduction in the forgetting metric** versus fine-tuning. This means the structural representation helps fit the planted shared relation, but does not yet demonstrate improved retention. The next pilot therefore adds two matched arms: (a) FLIS-selected RID structure plus relation-weighted replay, and (b) the feature-count-matched non-relational control plus the same relation-weighted replay algorithm. Both use the same 80-example memory cap and same SGD schedule. This isolates whether the structural representation adds retention benefit when paired with replay. It remains a synthetic exploratory test, not a milestone pass.


## Retention-focused EWC extension

The relation-replay extension did not demonstrate a statistically clear forgetting reduction. A final exploratory arm adds diagonal EWC to the RID structural representation and compares it with the same EWC penalty on the feature-count-matched non-relational representation. The EWC coefficient remains fixed at the existing pilot value (0.12); this is a mechanism check, not discovery-tuned optimization. Both arms share the same task stream, update count, and feature budgets. The experiment will report forgetting and acquisition together because the prior EWC-only arm reduced forgetting while harming acquisition.


## Independent real-data extension: rotated handwritten digits

A small domain-incremental benchmark is added in `src/rid/benchmarks/s2_real_digits.py` using scikit-learn's real handwritten-digits dataset (8×8 images). A stratified train/test split is made once per seed; four 90-degree rotations of the training partition form a sequential domain stream, and the correspondingly rotated held-out partition is the fixed evaluation bank. The first domain's training partition alone selects among four candidate pixel-interaction edges by exact FLIS. The benchmark compares fine-tuning, uniform replay, diagonal EWC, RID structure, feature-count-matched non-relational controls, and RID/non-relational EWC variants. It records the full 4×4 domain-risk matrix, forgetting, final old-domain risk, and acquisition risk. This is real source data under controlled synthetic domain transformations, not a natural task-incremental benchmark; it is an initial external-data check, not sufficient to pass S2.


## Independent subject-incremental dataset: UCI HAR

A second real-data benchmark is added in `src/rid/benchmarks/s2_uci_har.py` using the UCI Human Activity Recognition Using Smartphones dataset. It preserves the official subject-disjoint train/test partition. The 21 official training subjects become sequential domain tasks; each subject's training examples are split into task-train and within-subject query sets. The nine official test subjects remain untouched until final external-subject evaluation.

Four candidate semantic sensor-feature relationships are defined from the published feature names (body acceleration axes, gravity acceleration axes, and gyroscope axes). Exact FLIS evaluates all 16 candidate coalitions on a discovery/validation split from the first training subject only. The selected structure is frozen across the stream. A feature-count-matched non-relational control uses endpoint-square channels and their pairwise interactions; both augmented feature families are standardized from the first training subject's training partition and held fixed thereafter. Fine-tuning, uniform replay, diagonal EWC, RID, matched controls, and EWC-matched arms are compared with paired random streams.

The benchmark reports forgetting, final old-subject risk, acquisition risk, official held-out-subject risk, and paired seed-level t intervals. It is a real human-activity dataset with natural subject variation and an official external-subject split, but it remains a single dataset and the task stream is subject-incremental rather than a broad set of unrelated tasks. Its result alone cannot pass S2.
