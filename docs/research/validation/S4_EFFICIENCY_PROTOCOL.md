# S4 — Sample and resource efficiency protocol

> **ARCHIVED — 2026-12-13:** This is a historical S1–S6 research record, not an active experiment plan or release gate. The milestone was not proven and remains **NOT PASSED**. Preserve this document and its evidence for provenance; do not treat protocol text, code, tests, synthetic results, or CI as confirmatory proof. See [the S1–S6 archive disposition](../archive/S1_S6_ARCHIVE.md).


**Status:** exploratory evidence only; no general efficiency claim established.

## Hypotheses

H1: At a fixed target quality, RID requires fewer independent training examples than matched baselines.  
H2: At fixed compute budget, RID attains higher quality than matched baselines.  
These are separate claims and must not be conflated.

## Experimental design

Use at least one frozen task family from an S3-eligible study and a separate replication family. Compare RID with no-change, random, greedy, and a conventional matched baseline. Match model size, initialization, optimizer, data access, tuning budget, and stopping rule. Interleave randomized method order on the same declared hardware; warm up; repeat across seeds and independent data clusters. Use learning curves over prespecified sample sizes and compute budgets. Tune only on discovery data.

## Measurements (report separately)

- Sample efficiency: examples/labels and independent clusters required to reach a fixed quality target; include failure-to-reach-target rate.
- Fixed-quality compute: wall-clock time, accelerator/CPU time, FLOPs or clearly labelled FLOP estimates, peak resident/accelerator memory, and energy (joules) measured with calibrated hardware instrumentation.
- Fixed-compute quality: query metric at equal measured compute budgets.
- Throughput and latency distributions; cold-start and steady-state separately.
- Hardware, drivers, compiler/library versions, precision, batch size, thread settings, power mode, and measurement tool/calibration.

Do not use FLOPs as a proxy for energy or memory. Report unavailable metrics as unavailable, not estimated silently. Include uncertainty across runs and clusters; seeds alone do not establish independent data uncertainty.

## Acceptance criteria

Before measurement, freeze quality target, practical sample/compute improvement margins, hardware, resource definitions, measurement instrumentation, and primary comparisons. Pass sample efficiency only if the upper one-sided interval for RID/baseline sample ratio is below the preregistered threshold while quality is non-inferior. Pass fixed-compute efficiency only if the lower one-sided interval for quality difference exceeds its practical margin at equal measured compute. Pass resource efficiency only for each individually claimed resource with an interval clearing its margin. Correct for multiplicity across primary resources and baselines.

## Existing evidence and blockers

The synthetic fixed-quality pilot suggested fewer training rows and lower query error in that microbenchmark, but timing intervals crossed zero and traced allocation increased by approximately 90.6 KB. This is not a general runtime or memory advantage. Runtime, memory, FLOPs, and energy require separate measurement. S4 remains NOT PASSED and, under the release sequence, is exploratory until S3 passes.
