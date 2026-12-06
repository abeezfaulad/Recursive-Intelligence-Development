# GOOD-PCBA paired episode callbacks

`make_goodpcba_episode_callbacks` creates the two callbacks consumed by
`run_matched_structural_episode`:

- `measure_candidate(candidate, support, future, retention)`
- `query_evaluator(candidate, support, query)`

For each candidate, both the no-change and edited learner are deep copies of
the same initial model. Python, NumPy, and Torch random states are temporarily
set to the same seed for each adaptation and restored afterward. The helper
records a SHA-256 digest of the initial model state.

The returned paired measurements are:

`future_gain = baseline_future_loss - candidate_future_loss`

`old_task_damage = candidate_retention_loss - baseline_retention_loss`

Candidate transforms apply to support and future partitions. Retention data is
left structurally unchanged to measure interference on old tasks. Query
transformation and loss evaluation are isolated in the query callback, which
the episode runner calls only after candidate selection and validation.

## Caller-owned requirements

The caller must still supply a valid task/episode population, disjoint
partitions, adaptation and evaluation functions, candidate intervention family,
chemical validity constraints, and compute budget. The default transform
supports PyG Data, Batch, and sequences of Data. Other partition types require
a custom transform function.

The helper enforces paired model initialization and data-flow structure; it
cannot inspect custom callbacks for leakage, verify cluster independence,
guarantee equal compute beyond the caller's adaptation function, or establish
population-level inference. This is an engineering bridge, not experimental
evidence of RID benefit.
