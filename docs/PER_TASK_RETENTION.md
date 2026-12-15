# Per-task retention gates

**RIDPy V2 support status:** Per-task retention is supported by the one-shot evaluation and commit paths, but is **not supported by the durable sequential PostgreSQL commit API**. This is an explicit V2 limitation, not a fallback to aggregate-only evidence. The sequential API rejects a configured per-task retention policy before opening a validation round. Do not collapse per-task samples into the aggregate vector to bypass this restriction.

The durable sequential extension is tracked separately in [issue #176](https://github.com/abeezfaulad/Recursive-Intelligence-Development/issues/176) and is deferred beyond RIDPy 2.0.0. This exclusion does not remove or weaken the one-shot per-task gates.

RID's aggregate old-task damage statistic is not a per-task guarantee. A positive
aggregate can conceal severe degradation on an individual protected task.

The engine now supports an optional task-identified evidence path. Configure
`per_task_retention_budgets` on `RIDFramework` and return an
`old_task_damage_by_task` mapping from the discovery evaluator:

```python
RIDEngine(
    ...,
    per_task_retention_budgets={
        "classification": 0.10,
        "calibration": 0.05,
    },
)
```

The evaluator must return:

```python
{
    "future_gains": [...],
    "old_task_damages": [...],  # legacy aggregate gate remains active
    "old_task_damage_by_task": {
        "classification": [...],
        "calibration": [...],
    },
}
```

Each task must have at least two finite observations. Task identifiers must be
non-empty, trimmed strings, and the observation and budget mappings must have
exactly the same keys. The aggregate retention gate remains active in addition
to each task-specific gate.

## Confidence allocation

For a candidate with (m) protected tasks, the aggregate damage claim and
the (m) task-specific damage claims share the damage-side error allocation
equally. The future-gain claim receives the other half of the per-candidate
allocation. Across candidates, the engine retains its existing Bonferroni
familywise allocation. This prevents adding task claims without paying for
their multiplicity.

For Hoeffding inference, each task must have bounded observations. A common
`old_task_damage_bounds` range may be used, or supply
`per_task_old_task_damage_bounds` keyed by the exact task IDs. The
caller is responsible for the truth of the range and IID sampling assumptions;
the implementation only checks that observations lie inside the declared
range.

For normal inference, the implementation uses a Bonferroni-adjusted
one-sided normal quantile. This is an asymptotic approximation, not a
finite-sample distribution-free guarantee.

## Sequential validation limitation

Per-task retention is deliberately rejected by the sequential commit API for
now. Its durable PostgreSQL reservation and commit-boundary recomputation currently
bind a single aggregate old-task observation vector. Supporting per-task
sequential guarantees requires persisting task identities, per-task unit
manifests, task-specific ranges and the full task-to-observation mapping, then
recomputing every task gate inside the same PostgreSQL transaction. Do not work
around this restriction by collapsing task samples into one aggregate.

## Interpretation

A passing per-task gate establishes only that the configured statistical
upper bound for each supplied task is within its declared budget, conditional
on the inference assumptions and the integrity of the supplied samples. It
does not prove deterministic preservation of every task, authenticate the
dataset, or establish generalization to unobserved tasks.
