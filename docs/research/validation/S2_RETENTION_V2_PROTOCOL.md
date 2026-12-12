# S2 — Retention v2 hypothesis and protocol

> **ARCHIVED — 2026-12-13:** This is a historical S1–S6 research record, not an active experiment plan or release gate. The milestone was not proven and remains **NOT PASSED**. Preserve this document and its evidence for provenance; do not treat protocol text, code, tests, synthetic results, or CI as confirmatory proof. See [the S1–S6 archive disposition](../archive/S1_S6_ARCHIVE.md).


**Status:** protocol proposal; NOT preregistered, NOT executed, NOT PASSED.  
**Historical record:** S2 v1 remains NOT PASSED. Its mixed/negative evidence is preserved and must not be pooled with v2.

## Hypothesis

On a prespecified sequential task stream, RID v2 structural updates reduce degradation on a fixed panel of previously learned tasks relative to matched update policies, while maintaining future-task utility within a prespecified non-inferiority margin.

This is a new hypothesis/version, not a reinterpretation or correction of v1.

## Estimands and metrics

For old-task panel task j at update t, define loss risk L(j,t). Report:
- **Retention damage:** change from the frozen pre-stream reference, Δ_old(t) = mean_j[L(j,t) - L(j,0)].
- **Incremental damage:** mean_j[L(j,t) - L(j,t-1)] (report separately; do not sum cumulative differences).
- **Worst-task damage:** max_j of the per-task change, plus task-level distribution.
- **Future utility:** prespecified future-task query metric, with higher-is-better orientation.
- **Retention budget breach rate:** fraction of runs/updates exceeding the frozen budget.
- Coverage, admission/abstention, cumulative damage, and uncertainty intervals.

Use a fixed old-task evaluation population and metric protocol throughout. Keep task-level and cluster-level estimands explicit. If a cumulative ledger sums increments, each increment must compare adjacent states on comparable paired episodes and simultaneous bounds must be valid; otherwise gate the direct cumulative difference from the original state.

## Baselines and design

Minimum arms: no-update/no-change; matched random update; discovery-greedy update; RID v2; and a retention-aware ablation with RID selection disabled or its retention gate removed. Add a capacity/compute-matched conventional continual-learning baseline where technically comparable. Match initial checkpoints, task order, support/query examples, parameter count, optimizer steps, and allowed compute.

Use fresh task streams and fresh old-task panel instances not used in v1 or prior exploratory runs. Split by independent source/group, not rows. Seeds are algorithmic repeats, not independent sampling units. Freeze primary estimand, margins, task population, cluster unit, sample-size/power rationale, multiplicity, stopping rule, and analysis before outcomes.

## Acceptance criteria (must be frozen before data)

1. Upper one-sided confidence bound for RID-minus-best-matched-baseline retention damage is below zero (or a stricter preregistered practical margin).
2. Lower one-sided confidence bound for future utility difference exceeds the preregistered non-inferiority margin.
3. Upper confidence bound for retention-budget breach probability is below the prespecified maximum.
4. Results are robust across prespecified task families and not driven by one seed/cluster; all arms, abstentions, and failures are reported.
5. Independent protocol review and untouched confirmatory evaluation source are documented.

No numerical margin is selected here: choose it from domain costs and pilot-free power analysis, then freeze it. Failure of any primary gate means NOT PASSED; inconclusive intervals mean INCONCLUSIVE, not success.

## Evidence and blockers

Existing S2 evidence is mixed/negative. Adaptive policies have abstained in stationary/no-shift settings; risk-adjusted-single has performed better under some shifts but exceeded retention budgets in some shifted scenarios. These are exploratory observations, not v2 validation. Preserve raw run records and do not reuse consumed holdouts. A fresh experiment is blocked on S1's sequential release gate, frozen stream definition, untouched data, and independent review.
