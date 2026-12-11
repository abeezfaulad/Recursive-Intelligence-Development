# Paired-cluster confirmatory analysis

This module is the analysis layer for Priority 6. It consumes one row per independent cluster and calculates equal-cluster paired benefit plus old-task retention damage.

## Input

CSV columns:

- `cluster_id`: unique, preregistered independent cluster identity.
- `comparator_loss`: primary comparator's query loss for that cluster.
- `rid_loss`: RID's matched query loss for that cluster.
- `retention_damage`: old-task damage for that cluster, under the frozen retention metric.

Benefit is comparator loss minus RID loss, so positive values favor RID. The module rejects duplicate cluster IDs. Aggregate seeds/examples within a cluster before analysis; do not submit them as separate rows.

## Inference

For each of the two co-primary one-sided claims, the module uses a Hoeffding radius with alpha/2, applying Bonferroni familywise control at the requested alpha:

`r = (b-a) * sqrt(log(2/alpha)/(2n))`

The future-task lower bound must be strictly greater than the minimum worthwhile superiority margin. The retention-damage upper bound must be strictly below the maximum acceptable damage margin. Both must pass for a joint PASS.

## Example

```bash
python -m rid.benchmarks.paired_cluster_analysis outcomes.csv \
  --superiority-margin 0.05 --retention-margin 0.10 --alpha 0.05 \
  --benefit-bounds -1 1 --retention-bounds 0 1
```

Bounds are not tuning knobs. They must follow from the metric's mathematical range and be frozen before confirmatory outcomes are examined.

## Limits

- Independence of clusters is a scientific/data-provenance assumption; the program cannot prove it.
- This is a conservative distribution-free confidence-bound procedure, not a power calculation.
- It does not handle additional endpoints or comparisons; extend the preregistered multiplicity family before use.
- It does not validate source licences, holdout custody, missingness, or the correctness of the experiment runner.
- A NOT_ESTABLISHED result is not evidence of equivalence or no effect.
- No current RID dataset or result is certified by this tool.
