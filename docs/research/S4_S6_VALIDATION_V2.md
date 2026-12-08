# S4–S6 validation v2: protocol and implementation kickoff

**Status:** exploratory engineering branch. No S4, S5, or S6 confirmatory result is claimed. Historical S4–S6 synthetic outcomes remain unchanged and NOT PASSED.

## S4 — efficiency at fixed development quality

### Problem with v1
The prior pilot compared one linear model with one six-product model at one workload. It showed a quality/overhead trade-off, not an efficiency improvement. A single workload and Python tracemalloc cannot establish compute efficiency.

### v2 implementation
The new S4 harness adds a paired fixed-development-quality curve:
- independent train, development, and query draws per seed;
- a predeclared quality target and increasing training-size grid;
- training-size selection uses development loss only;
- query labels are first used after the selected training size is fixed;
- records target attainment, query MSE, selected sample count, median fit-plus-development-prediction time, Python allocation peak, and parameter count;
- paired seed-level differences are reported; seeds are not represented as independently sampled real-world tasks.

The 20-seed exploratory pilot and interleaved timing repeat are recorded in docs/research/S4_FIXED_QUALITY_PILOT_V2_2026-12-08.md. It reached the fixed development target in 20/20 relational seeds versus 17/20 linear seeds; relational-minus-linear selected sample count was -179.2 [−253.47, −104.93], query MSE was -0.17211 [−0.18174, −0.16248], and traced allocation was about +90.6 KB [83.4, 97.7 KB]. Two corrected interleaved runs reported +8.39 microseconds [−1.95, +18.72] and +9.02 microseconds [−1.32, +19.36], both crossing zero. The first fixed-order timings varied across reruns and are superseded. Expanded regression run #48150283974 passed 45 tests. This is a sample-efficiency/predictive-quality trade-off, not a computational-efficiency win. The harness remains a synthetic CPU microbenchmark. It does not measure accelerator time, FLOPs, energy, end-to-end RID graph operations, or a real workload.

### Required next S4 gate
1. Add a matched real-data workload and freeze data/feature pipeline.
2. Profile plain, strongest conventional, and RID on identical hardware/software and identical episode order.
3. Report fixed-quality and fixed-compute curves, warm-up, repeated randomized method order, median/tail latency, peak resident memory, parameter count, FLOPs where profiler support is reliable, and energy only where measured.
4. Use at least 20 independent task/source clusters; repeated timing loops are technical replicates, not independent samples.
5. Freeze a practical compute or Pareto margin before confirmatory evaluation.

## S5 — operational reliability and decision safety

### Historical evidence retained
The v1 policy stress pilot had only 0.78% coverage for the conservative policy and a 42.9% false-admission rate conditional on its seven admissions. It did not establish useful safe coverage. Existing SQLite tests cover thread-level concurrent writers, transactional failure rollback, process-exit recovery, checksum corruption, backup, and state-size constraints.

### v2 implementation
A separate-process concurrent-writer stress test is added. Four independent Python processes write through separate SQLite connections to one WAL database. The test requires all four commits, a valid version chain, checksum verification, and SQLite integrity check.

This tests one local SQLite deployment configuration. It does not certify multi-host operation, power-loss durability on arbitrary filesystems, malicious tampering resistance, authentication, or decision-policy calibration.

### Required next S5 gate
1. Add delayed, duplicated, reordered, stale-parent, and interrupted policy decisions to the stress harness.
2. Define idempotency keys and expected-parent/version semantics before claiming duplicate-delivery safety.
3. Test backup restore, disk-full, permission loss, corrupt checkpoints, rollback failure, and restart after interrupted commit on supported OS/filesystem combinations.
4. Evaluate false admission, retention-budget violation, useful coverage, worst-group utility, and calibration jointly on independently sourced real task episodes.
5. Set severity-specific failure budgets and minimum useful coverage before testing.

## S6 — cross-family generalization

### Historical evidence retained
The shared synthetic relation core improved three constructed families but harmed the constructed tabular family. The result is heterogeneous and S6 remains not passed.

### v2 study design
Use a frozen relation mechanism selected only on source-level development partitions, then evaluate without changing the shared core on independent datasets from molecular graph, non-molecular graph, tabular, and sequence/time-series families.

Candidate datasets are not yet approved for execution. The source/licensing/provenance audit must select at least two independently sourced datasets per claimed family, verify their units and official split rules, and ensure none reuses a consumed confirmatory holdout. OGB MolHIV official test is quarantined and is not an eligible S6 test source.

For each family, require:
- task/source-level train, discovery, validation, and final test partitions;
- no entity, scaffold, subject, or temporal leakage across partitions;
- train-only preprocessing;
- one frozen shared relation dictionary and weights, identified by a content hash;
- a domain-appropriate conventional baseline, parameter/compute-matched non-relational control, no-change, and family-specific oracle only as a descriptive ceiling;
- identical support/query episodes across methods;
- per-dataset and per-family effects, with source clusters—not episodes or seeds—as the inferential unit;
- a predeclared non-inferiority/harm margin per family and no pooling away a harmed family.

The candidate source matrix and exclusions are recorded in docs/research/S6_DATASET_SOURCE_CANDIDATES.md. No raw data are downloaded or test partitions opened by this protocol draft.

### Required next S6 gate
1. Complete source, license, provenance, and data-schema review.
2. Freeze source IDs, versions, hashes, group definitions, preprocessing, and split indices.
3. Run loader-only integrity checks and synthetic leakage tests.
4. Freeze the common architecture, relation dictionary, adaptation rule, compute budget, and analysis.
5. Obtain independent protocol review before test access.

## Shared stop rules
- Any schema mismatch, duplicate group, split overlap, missing source hash, or unapproved data license stops the run.
- Any change to the relation dictionary after seeing a final test result invalidates that test for confirmatory use.
- A family that crosses its harm margin cannot be rescued by a favorable pooled average.
- Failed CI is an engineering failure; it is not a negative scientific result.
- These drafts do not change S1–S3 protocols, historical outcomes, or consumed-holdout quarantines.
