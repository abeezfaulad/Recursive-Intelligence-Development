# S2-S6 implementation harnesses

This document describes the first executable engineering layer for the S2-S6
exploratory programme. The implementation is intentionally backend-agnostic
and dependency-light. It provides accounting and protocol validation; it does
not run confirmatory studies or certify any RID milestone.

## S2 — sequential knowledge retention

`make_task_stream` creates a deterministic ordering of task identifiers.
`summarize_retention` accepts a risk matrix with one baseline row followed by
one row per sequential update. Every row must contain exactly the same task
identifiers. The caller must evaluate every checkpoint on one unchanged,
versioned old-task reference bank and metric.

For task i, reported forgetting is

```
F_i = R_i(final) - min_{t >= 1} R_i(t)
```

where lower risk is better. Backward transfer is the mean final-minus-baseline
risk; acquisition gain is the mean baseline-minus-best-post-update risk.
The helper also returns each task's consecutive checkpoint risk changes; those
changes telescope exactly to final-minus-baseline risk. They are descriptive
quantities, not causal estimates. The function cannot
verify that the supplied rows really use the same old-task examples. The
existing `rid.core.retention` ledger remains the cumulative-bound enforcement
mechanism and requires valid consecutive risk-increment bounds from its caller.

## S3 — relational learning and FLIS attribution

`audit_relational_attribution` wraps the exact finite-set Möbius/FLIS
decomposition already implemented in `rid.core.compute_flis`. It checks the
reconstruction residual and records the number of possible intervention
orders. An optional shuffled-control loss table is accepted only when the
caller supplies it; no shuffle is generated or represented as an experiment
by this helper.

The exact computation requires all 2^m coalition losses. Hessian/Taylor
approximations remain governed by `rid.core.approximate_flis_from_loss_derivatives`
and its explicit third-derivative-bound assumptions. A finite-set decomposition
is attribution under the supplied intervention/evaluation protocol, not proof
that FLIS is a causal mechanism or that it improves transfer.

## S4 — efficiency

`measure_efficiency` records warm-up count, repetition count, mean/median/
population-standard-deviation wall-clock time, and Python `tracemalloc` peak.
The report explicitly limits its scope to a single-process Python measurement.
It does not claim FLOPs, accelerator utilization, energy, end-to-end latency,
or cross-machine comparability. Those require dedicated profilers and
controlled hardware/software blocks.

## S5 — reliability

`summarize_reliability` reports admission count, false admissions conditional
on admission, coverage, and mean net utility. Abstention is represented by
`None`. An all-abstain policy receives zero coverage and an explicit
`all_abstain` flag; it cannot be described as a successful policy merely
because it made no false admissions.

`RELIABILITY_STRESS_SCENARIOS` is a scenario registry, not a completed
stress test. Each scenario still needs a frozen data-generation/intervention
specification, severity levels, seeds, expected failure modes, and recovery
criteria.

## S6 — cross-family generalization

`FamilyEpisode` requires disjoint support/query identifiers and records the
family, task, frozen core identity, and family adapter identity.
`validate_cross_family_suite` requires molecular graphs, non-molecular
graphs, tabular tasks, and sequence tasks by default, and rejects core drift.
`paired_family_effects` keeps effects separate by family rather than pooling
domains into one headline number.

The helpers validate metadata and partition identifiers only. They cannot
prove that IDs identify independent source groups, that preprocessing avoids
leakage, or that the core weights were actually frozen; the training runner
must enforce and record those facts.

## Status and gate

- S1 remains ACTIVE and NOT PASSED.
- S2-S6 are EXPLORATORY ENGINEERING only.
- Unit tests and synthetic calibration are engineering checks, not milestone
  outcomes.
- Do not open confirmatory datasets or claim an outcome for S2-S6 without a
  separate explicit protocol/gate release and preregistered evaluation.
