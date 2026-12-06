# OGB MolHIV pull-request smoke result

- Workflow: RID OGB MolHIV Real-Data Experiment
- Run ID: 47694918815
- Commit tested: `571b0b63408f0a42f4fdec291d2d6622253d8689515f2da3afaf46137b805d4d`
- Dataset: OGB `ogbg-molhiv`, official scaffold split
- Status: `real_dataset_experiment_descriptive_not_confirmatory`
- Configuration: one seed, one epoch, CPU, 64 support graphs
- Runtime reported by runner: 11.86 seconds
- Workflow conclusion: success

## Observed output

| Architecture | Baseline test ROC-AUC | RID test ROC-AUC | Difference | RID committed |
|---|---:|---:|---:|---|
| GCN | 0.67544 | 0.67544 | 0.00000 | No |
| GAT | 0.45312 | 0.45312 | 0.00000 | No |

The RID gate abstained for both architectures and retained the no-change
configuration. Consequently, the final RID and baseline models were identical
for this run, and the observed test differences are exactly zero. This is not
evidence that RID improves or harms generalization; it shows that this
single-episode gate did not authorize either tested edge-thinning candidate.

## Split and sample details

- Official train: 32,901 graphs
- Official validation: 4,113 graphs
- Official test: 4,113 graphs
- Support: 64 graphs
- Discovery: 256 graphs
- Validation gate: 256 graphs
- Retention per gate: 256 graphs

## Limitations

1. One seed and one epoch are only a pipeline smoke test.
2. Internal gate partitions are random stratified subsets of official train;
   they are not mutually scaffold-disjoint.
3. Edge thinning is training-time structural regularization, not a general
   knowledge-graph intervention.
4. The support-only setup may underfit.
5. No confidence interval or superiority claim is justified.
6. Confirmatory work needs preregistered multi-seed replication, an explicitly
   defined independent-cluster estimand, adequate training, and independent
   review.

The full machine-readable evidence is the workflow artifact
`rid-ogb-molhiv-2e7b5cf293a0619228e4c8249ded426566ab1195335a041da4a2b4f52327f9`.
