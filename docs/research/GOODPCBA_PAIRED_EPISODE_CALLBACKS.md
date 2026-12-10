# GOOD-PCBA paired episode callbacks (archived)

> **Archived status:** this describes a historical callback implementation. `rid.benchmarks.goodpcba_episode` and related GOOD-PCBA runtime modules are intentionally absent from current `main`; `tests/test_release_workflow_safety.py` asserts they cannot be imported. Do not treat the examples below as executable current APIs.

`make_goodpcba_episode_callbacks` creates the two callbacks consumed by
`run_matched_structural_episode`:

- `measure_candidate(candidate, support, future, retention)`
- `query_evaluator(candidate, support, query)`

For each candidate, both the no-change and edited learner are deep copies of
the same initial model. Python, NumPy, and Torch random states are temporarily
set to the same seed for each adaptation and restored afterward. The helper
records a SHA-256 digest of the initial model state.

The returned measurements are two separate vectors:

`future_gain = baseline_future_loss - candidate_future_loss`

`old_task_damage = candidate_retention_loss - baseline_retention_loss`

Each vector is paired internally because the baseline and candidate are
evaluated on the same examples within that partition. Future-task and retention
partitions are distinct populations and may have different sample counts;
they are not paired against each other. The engine computes separate marginal
confidence bounds and applies multiplicity correction to their joint gate.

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


## Scaffold-cluster aggregation

Graph-level molecules may share a scaffold and therefore should not
automatically be treated as independent observations for confidence bounds.
The callback factory defaults `cluster_id_fn` to
`goodpcba_scaffold_cluster_ids`. It averages paired per-graph future gains
within each scaffold and independently averages retention damages within each
retention scaffold. Held-out query loss is also averaged equally across query
scaffolds. The resulting gate vectors can have different lengths because the
future and retention partitions contain different numbers of scaffold groups.
Pass `cluster_id_fn=None` only when individual graphs are the justified
independent sampling unit; another cluster definition can be supplied with a
custom function.

For the pinned GOOD-PCBA loader, use
`goodpcba_scaffold_cluster_ids`. It reads each graph's scalar `domain_id`
(scaffold-group ID) and omits graphs with no observed assay labels, matching
the finite per-graph loss vector:

```python
from rid.benchmarks.goodpcba_episode import (
    make_goodpcba_episode_callbacks,
    goodpcba_scaffold_cluster_ids,
)

callbacks = make_goodpcba_episode_callbacks(
    pretrained_model,
    no_change_candidate_id="no-change",
    adapt_fn=adapt_fn,
    evaluate_losses_fn=per_graph_losses,
    cluster_id_fn=goodpcba_scaffold_cluster_ids,
)
```

This changes the within-episode gate sample unit from molecule to scaffold
cluster and gives each represented scaffold equal weight. The caller must
still justify scaffold groups as the independent sampling unit; grouping does
not itself prove statistical independence or representativeness.


## Built-in few-shot graph adaptation

The historical GNN module exposed `adapt_goodpcba_gnn` and
`goodpcba_per_graph_losses`. The adaptation helper accepts a PyG
`Data`, `Batch`, or non-empty sequence of graphs and performs a fixed
number of full-support-batch Adam steps using observed assay labels only.
Missing labels are masked; a support partition with no observed labels is
rejected. The loss helper returns one observed-label mean BCE value per
evaluable graph and omits graphs with no observed labels.

These helpers are model-agnostic: the supplied model must accept a PyG batch
and return one row of logits per graph. This keeps the adaptation path
compatible with the current categorical, bond-aware GINE model rather than
hard-coding the retired continuous-feature GCN constructor. The caller remains
responsible for supplying a model whose categorical vocabularies were fitted
on training data only, a valid episode population, disjoint partitions,
chemically valid interventions, and an untouched confirmatory test source.

This is an executable adaptation utility and integration test surface; it is
not evidence that RID improves few-shot transfer or outperforms a baseline.
