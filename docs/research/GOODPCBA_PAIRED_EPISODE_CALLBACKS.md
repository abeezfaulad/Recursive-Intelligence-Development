# GOOD-PCBA matched episode callbacks

`make_goodpcba_episode_callbacks` creates the two callbacks consumed by
`run_matched_structural_episode`:

- `measure_candidate(candidate, support, future, retention)`
- `query_evaluator(candidate, support, query)`

For each candidate, both the no-change and edited learner are deep copies of
the same initial model. Python, NumPy, and Torch random states are temporarily
set to the same seed for each adaptation and restored afterward. The helper
records a SHA-256 digest of the initial model state.

The returned measurements estimate two separate quantities:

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

The helper enforces matched model initialization and data-flow structure. Future-gain and retention-damage vectors are estimated separately and may have different sample counts; it
cannot inspect custom callbacks for leakage, verify cluster independence,
guarantee equal compute beyond the caller's adaptation function, or establish
population-level inference. This is an engineering bridge, not experimental
evidence of RID benefit.


## Wiring into the matched episode runner

```python
from rid.benchmarks.structural_episode import run_matched_structural_episode
from rid.benchmarks.goodpcba_episode import make_goodpcba_episode_callbacks

callbacks = make_goodpcba_episode_callbacks(
    initial_model,
    no_change_candidate_id="no-change",
    adapt_fn=adapt_on_support,
    evaluate_losses_fn=per_graph_losses,
    random_seed=2026,
)

result = run_matched_structural_episode(
    episode,
    candidates,
    no_change_candidate_id="no-change",
    measure_candidate=callbacks.measure_candidate,
    query_evaluator=callbacks.query_evaluator,
    random_seed=2026,
)
```

This composes the immutable intervention adapter, matched model-copy callbacks,
and the existing no-change/random/greedy/RID orchestration. The example is an
API wiring pattern, not a preregistered protocol or a reported experiment.


## Intervention provenance

For the default PyG transform, the callback object exposes
`get_intervention_audits()`. It returns an immutable snapshot of ordered
per-graph records containing candidate ID, partition role (support/future/query),
graph index, candidate payload hash, before/after graph hashes, and operation
counts. This makes the actual graph edits auditable after a run. The log is
local to the callback factory instance and records the order in which the
synchronous callbacks applied edits. Entries for a partition are committed
only after every graph in that partition transforms successfully, so a failed
multi-graph transform does not leave a misleading partial audit batch.

When a custom transform function is supplied, this default audit log cannot
inspect its internal edits; the custom transform must provide its own
provenance records. The audit log does not by itself certify chemical validity
or prove that the caller's evaluation callbacks are leakage-free.


## Statistical sample counts

Future-task gains and old-task retention damages are calculated on different
partitions. They are not paired observation-by-observation and do not need
equal lengths. Each receives its own uncertainty bound. The engine allocates
familywise error across the two one-sided claims and across candidate
multiplicity. CandidateEvaluation exposes the future sample count through
observations/future_observations and the retention sample count through
retention_observations.

Pairing is used later for policy comparisons on the same held-out query
episodes: the cluster-aware bootstrap resamples each episode's RID-minus-control
query-loss difference as a matched unit.
