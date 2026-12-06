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

This composes the immutable intervention adapter, paired model-copy callbacks,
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


## Built-in few-shot GNN functions

The optional GNN adapter now provides:

- `adapt_goodpcba_gnn(model, support, steps, learning_rate, weight_decay, device)`
  performs a fixed full-support-batch Adam adaptation budget. It sees support
  labels only; the paired callback factory clones and identically seeds the
  model before invoking it.
- `goodpcba_per_graph_losses(model, partition, device)` returns finite
  per-graph observed-label mean BCE values for paired RID gate measurements.
  Graphs with no observed assay labels are omitted; the same labels are
  preserved by the graph intervention executor.

A direct composition is:

```python
from functools import partial
from rid.benchmarks.gnn_lab.goodpcba_gnn import (
    adapt_goodpcba_gnn,
    goodpcba_per_graph_losses,
)
from rid.benchmarks.goodpcba_episode import make_goodpcba_episode_callbacks

callbacks = make_goodpcba_episode_callbacks(
    pretrained_model,
    no_change_candidate_id="no-change",
    adapt_fn=partial(adapt_goodpcba_gnn, steps=20, learning_rate=1e-3),
    evaluate_losses_fn=goodpcba_per_graph_losses,
    random_seed=2026,
)
```

The pretrained model, support partition, episode partitions, candidate set,
and adaptation budget remain explicit caller inputs. This provides a usable
GNN adaptation/evaluation path but does not choose the scientific episode
population, generate chemically valid interventions, or create a confirmatory
test split. A topology intervention changes the GCN propagation graph; changing
only `edge_attr` does not affect the current GCNConv architecture because
that layer does not consume edge attributes.
