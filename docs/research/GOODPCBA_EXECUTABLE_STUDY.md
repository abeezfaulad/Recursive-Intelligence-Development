# Executable GOOD-PCBA five-arm study runner

> **Archived status (2026-12-10):** GOOD-PCBA is retired from active RID research and runtime distribution. The referenced study runner and adapter modules are absent from current `main`; this document preserves historical implementation/design details only and is not an executable current API or evidence for new experiments.

This implementation wires the preregistered five policy conditions to the
existing immutable graph-intervention adapter, paired few-shot GNN callbacks,
and exact finite-set FLIS implementation.

## Implemented policy semantics

`run_goodpcba_five_arm_episode` runs five policies over the same candidate
pool and episode partitions:

| Arm | Selection rule |
|---|---|
| no-change | Common few-shot adaptation with no graph intervention |
| random | Uniform seeded draw from the declared intervention pool |
| greedy | Highest discovery conservative net-gain score among candidates passing the discovery gate |
| rid_flis | Highest exact-FLIS Shapley allocation among candidates passing the discovery gate |
| flis_ablation | Highest singleton/first-order FLIS interaction among candidates passing the discovery gate |

The exact FLIS score for intervention (i) is its Shapley allocation of
Möbius interaction dividends:

[
\phi_i=\sum_{S
i i}\frac{\Delta(S)}{|S|}.
]

The ablation retains only `Delta({i})` and discards interactions of order two
and above. This makes the ablation meaningfully different from full FLIS.
All arms use the same discovery gate, fresh validation gate, and query loss
callback. If a selected intervention fails validation, that arm abstains.
Query callbacks are not invoked until every policy selection and validation
measurement has completed.

Exact FLIS requires (2^k) coalition-loss evaluations for (k) intervention
candidates. The runner caps (k\leq8) (at most 256 coalitions) to prevent
unbounded exponential work. This is an explicit engineering limit, not a
claim that larger FLIS problems are solved.

## Wiring the actual GOOD-PCBA GNN

The following is the intended API composition. The caller must create the
model using categorical vocabularies fitted on training data only and must
construct a `StructuralEpisode` with graph IDs and scaffold IDs for all five
roles. Do not pass the official OOD test partition until the protocol,
implementation, manifests, and commit are frozen.

```python
from rid.core.evaluation import Candidate
from rid.core.evaluation import Candidate
from rid.benchmarks.gnn_lab.goodpcba_gnn import (
    adapt_goodpcba_gnn,
    goodpcba_per_graph_losses,
)
from rid.benchmarks.goodpcba_episode import (
    make_goodpcba_episode_callbacks,
    make_goodpcba_coalition_loss_callback,
)
from rid.benchmarks.goodpcba_study import run_goodpcba_five_arm_episode

def adapt_fn(model, support):
    return adapt_goodpcba_gnn(
        model, support, steps=20, batch_size=32, learning_rate=1e-3, weight_decay=1e-5
    )

def loss_fn(model, graphs):
    return goodpcba_per_graph_losses(model, graphs)

candidates = [
    Candidate("no-change", "few-shot baseline"),
    # Add the preregistered, chemically admissible candidate payloads here.
]

paired = make_goodpcba_episode_callbacks(
    initial_model,
    no_change_candidate_id="no-change",
    adapt_fn=adapt_fn,
    evaluate_losses_fn=loss_fn,
    random_seed=2026,
)

coalition_loss = make_goodpcba_coalition_loss_callback(
    initial_model,
    adapt_fn=adapt_fn,
    evaluate_losses_fn=loss_fn,
    random_seed=2026,
)

result = run_goodpcba_five_arm_episode(
    episode,
    candidates,
    no_change_candidate_id="no-change",
    measure_candidate=paired.measure_candidate,
    query_loss_vector_evaluator=paired.query_loss_vector_evaluator,
    coalition_loss_evaluator=coalition_loss,
    random_seed=2026,
)
```

The code sample shows the composition only; it is not a completed experiment.
The candidate pool must contain at least one non-no-change candidate and no
more than eight intervention candidates for exact FLIS. Every candidate must
have a valid intervention JSON payload accepted by
`apply_goodpcba_candidate`. The adapter preserves bidirected bond structure
and fails closed on unsupported edge attributes; it does not prove chemical
valence validity or molecular sanitization. A chemical validity filter is
still required before candidate evaluation.

## Required callback contract

- `adapt_fn(model, support)`: adapts a fresh deep copy of the common initial
  model using exactly the supplied support graphs and fixed compute budget.
- `evaluate_losses_fn(model, graphs)`: returns one finite observed-label
  masked BCE loss per evaluable graph, preserving graph order.
- `measure_candidate(candidate, support, future, retention)`: returns paired
  future gains, retention damages, and aligned retention scaffold IDs; it must
  use the same initial model, support examples, optimizer, and adaptation
  budget for baseline and candidate.
- `coalition_loss_evaluator(coalition, support, discovery)`: adapts from the
  same initial model for every coalition and returns the discovery masked BCE
  under that coalition. The supplied
  `make_goodpcba_coalition_loss_callback` implements this callback with
  scaffold-equal weighting when scaffold IDs are available.
- `query_loss_vector_evaluator(candidate, support, query)`: returns per-graph
  masked BCE values plus aligned scaffold IDs, only after the full grid has
  completed discovery and fresh validation. It must not use query labels for
  candidate generation, FLIS, threshold tuning, or selection. The scalar
  `query_evaluator` remains available for legacy single-episode callers.

When the vector query callback is used, each arm retains the per-graph masked
BCE vector and aligned scaffold IDs (not only a scalar mean), allowing paired
scaffold-aware downstream inference. The reported `query_loss` is the equal-
scaffold-weighted mean of that vector.

The runner requires a `StructuralEpisode.partition_audit` generated from
explicit graph/scaffold identities. It does not load files or infer split
membership; the caller is responsible for constructing correct partitions.

## Statistical utilities and boundaries

`holm_adjust` implements Holm's step-down adjusted p-values for a supplied
family of precomputed valid p-values. It does not compute p-values itself.
Use `analyze_goodpcba_grid` for the preregistered paired per-graph query
vectors. It computes a scaffold-cluster bootstrap interval, a scaffold-level
sign-flip p-value (which additionally assumes sign-exchangeability under the
null), and Holm adjustment across the three secondary controls. It reports the
retention gate separately and combines H1/H2 into a statistical-gates result. Positive
`no-change minus method` differences favor the intervention. Abstentions are
reported as incomplete comparisons and are never silently dropped. The
existing `rid.benchmarks.paired_inference.cluster_bootstrap_mean` remains
available for standalone paired analyses. Do not treat graph rows as
independent when scaffold groups are the sampling unit.

## Per-molecule candidate mapping

The default `_default_transform` applies the same explicit node-index
intervention payload separately to every graph in a PyG partition. Node index
`0` in one molecule is not the same semantic atom as node index `0` in
another molecule. Therefore, fixed source/target node IDs are suitable only
for controlled fixtures or a specifically justified shared node schema; they
are not a general GOOD-PCBA candidate template.

A real molecular candidate generator must use a graph-aware
`transform_fn(candidate, partition)` that resolves each candidate against
each molecule independently, preserves graph/label alignment, and records
which examples were changed or left unchanged. It must also pass the
molecule/label-validity gate below. The current study runner deliberately
leaves this candidate semantics to a separately reviewed implementation.

The callback factories now expose an optional
`candidate_model_transform_fn(model, candidate)` hook. When supplied without
a data `transform_fn`, candidate updates are applied to a fresh model copy
and the molecular graph partitions are only cloned, not structurally edited.
The exact-FLIS coalition callback supports the same hook, so the full-FLIS and
ablation conditions evaluate identical model-state intervention semantics.
This is an integration point, not an implementation of RID's final internal
state update: the caller must connect it to a defined, validated RID state
representation and provide deterministic candidate payloads.

## Molecular intervention validity: hard research gate

GOOD-PCBA is a molecular graph benchmark whose labels are measured assay
outcomes for the original molecules. Editing a molecule's atoms or bonds while
keeping its original assay labels can invalidate the target, even if the
edited graph remains chemically sanitizable. Chemical validity is not the
same as label validity.

For a confirmatory RID claim, candidate interventions must either update RID's
internal structural/relationship state while leaving the molecular graph
unchanged, be independently justified as representation-only and
label-preserving, or have assay labels re-derived for each transformed
molecule. The current low-level PyG adapter only enforces graph representation
invariants such as bidirected bonds; it does not establish valence, molecule
identity, or assay-label validity. A graph-edit candidate pool is therefore
not ready for confirmatory use.

The current `RIDFramework`/`RIDPipeline` is a guarded research workflow
coordinator with a versioned knowledge store; it does not directly participate
in the `GoodPCBAGNN` forward pass. The new model-state hook therefore does not
mean that the existing RID knowledge store is already a learned GNN memory.
A separate, explicit adapter must define how a versioned RID relationship
state changes message passing or another model computation, and tests must
show that the same state update is used in discovery, validation, coalition,
and query evaluation.

The callback architecture permits a custom `transform_fn`, but that hook is
not itself a scientific justification. The candidate semantics, mapping from
candidate to per-example action, and label-validity evidence must be specified
and tested before confirmatory test access.

## Current implementation limits

- The 10-seed × 3-support-budget grid driver is implemented with an exact-FLIS
  total-compute preflight cap. It is still unverified on the full pinned dataset.
- The exact coalition callback can be computationally expensive: each subset
  retrains/adapts a model. Candidate count is capped at eight per cell and the
  grid driver defaults to a total budget of 2,048 coalition evaluations.
- The current callback contract expects caller-supplied, correctly paired
  support/discovery/validation/retention/query partitions.
- The grid runner defers all query callbacks until every seed-budget cell has
  completed discovery and fresh validation. It is not a separate permissioned
  test-data service; the caller still controls which query partition is passed.
- The confirmatory run remains blocked pending complete candidate generation,
  chemical validity checks, batch/compute feasibility for all support budgets,
  frozen manifests, and final CI verification on the latest commit.

No dataset archive or graph tensors are bundled by this module.


## Label-preserving GINE model-state intervention path

The GINE adapter now provides
`propose_goodpcba_gine_state_interventions(model)`. It returns a bounded,
deterministic candidate pool and a `candidate_model_transform_fn` suitable for
both `make_goodpcba_episode_callbacks` and
`make_goodpcba_coalition_loss_callback`.

The default pool scales selected bond-embedding and message-MLP weight tensors.
Each intervention is applied to a fresh copy of the initial GINE model before
few-shot adaptation. It does not edit molecular graphs or assay labels. The
pool is capped at eight interventions so exact FLIS remains within its
256-coalition guard.

Example composition:

```python
from rid.core.evaluation import Candidate
from rid.benchmarks.gnn_lab.goodpcba_gnn import (
    adapt_goodpcba_gnn,
    goodpcba_per_graph_losses,
    propose_goodpcba_gine_state_interventions,
)
from rid.benchmarks.goodpcba_episode import (
    make_goodpcba_episode_callbacks,
    make_goodpcba_coalition_loss_callback,
)
from rid.benchmarks.goodpcba_study import run_goodpcba_five_arm_episode

interventions, model_state_transform = propose_goodpcba_gine_state_interventions(
    initial_model,
    scales=(0.9, 1.1),
    max_candidates=8,
)
candidates = (Candidate("no-change", "common few-shot adaptation"), *interventions)

def adapt_fn(model, support):
    return adapt_goodpcba_gnn(
        model, support, steps=20, batch_size=32,
        learning_rate=1e-3, weight_decay=1e-5,
    )

def loss_fn(model, graphs):
    return goodpcba_per_graph_losses(model, graphs)

paired = make_goodpcba_episode_callbacks(
    initial_model,
    no_change_candidate_id="no-change",
    adapt_fn=adapt_fn,
    evaluate_losses_fn=loss_fn,
    candidate_model_transform_fn=model_state_transform,
    random_seed=2026,
)
coalition_loss = make_goodpcba_coalition_loss_callback(
    initial_model,
    adapt_fn=adapt_fn,
    evaluate_losses_fn=loss_fn,
    candidate_model_transform_fn=model_state_transform,
    random_seed=2026,
)

result = run_goodpcba_five_arm_episode(
    episode,
    candidates,
    no_change_candidate_id="no-change",
    measure_candidate=paired.measure_candidate,
    query_evaluator=paired.query_evaluator,
    coalition_loss_evaluator=coalition_loss,
    random_seed=2026,
)
```

These are **parameter-state interventions**, not semantic graph edits and not
proof that a tensor corresponds to a scientifically meaningful relationship.
They provide a label-preserving path for testing whether bounded changes to
bond/message representations affect future-task adaptation while retaining
previous-task performance. Candidate paths, scales, model initialization,
adaptation budget, and episode partitions must be frozen before validation.
The official OOD test remains unopened. This implementation makes the
experiment executable in principle; it does not report a completed real-data
result.


## Direct RID latent-relationship integration in GINE

`GoodPCBAGNN` now accepts an optional `rid_structure`. Its nodes correspond
to the GINE pooled hidden channels. After global mean pooling, the model
applies the same differentiable RID feature map used by
`RIDStructure.transform`:

[
z_e=w_e h_{u_e}h_{v_e},\
z_{e,f}=z_ez_f.
]

The relationship and pair-interaction features are concatenated with the
pooled GINE representation before the task head. The constructor checks the
resulting feature width against `max_structural_features` (default 4,096)
before allocating the task head, preventing accidental quadratic feature
expansion from a large relationship superset. The implementation uses
Torch tensor operations, so gradients flow through the relationship features.
Relationship indices, weights, and activation gates are persistent model
buffers and therefore participate in model-state hashing/checkpointing.

To let exact FLIS evaluate candidate latent relationships without changing
the GINE head dimension, construct a fixed *superset* structure and initialize
candidate gates to zero:

```python
from rid.structure import RIDStructure, Relationship
from rid.benchmarks.gnn_lab.goodpcba_gnn import (
    GoodPCBAGNN,
    propose_goodpcba_rid_relationship_gate_interventions,
)

latent_candidates = RIDStructure(
    nodes=tuple(f"h{i}" for i in range(64)),
    relationships=(
        Relationship("h0", "h7", "latent-candidate-a", 0.8),
        Relationship("h3", "h11", "latent-candidate-b", 1.1),
    ),
)
initial_model = GoodPCBAGNN(
    atom_feature_cardinalities=atom_cardinalities,
    bond_feature_cardinalities=bond_cardinalities,
    num_tasks=num_tasks,
    hidden_channels=64,
    rid_structure=latent_candidates,
    rid_relationship_gates=(0.0, 0.0),
)
candidates, candidate_model_transform_fn = (
    propose_goodpcba_rid_relationship_gate_interventions(
        initial_model, target_gate=1.0, max_candidates=8
    )
)
```

Pass `candidate_model_transform_fn` to both GOOD-PCBA callback factories.
Each coalition starts from the same initial GINE state and activates only its
selected relationship gates. When two gates are active, their pairwise
relationship-interaction feature is also present. This keeps model dimensions
fixed across coalitions and leaves molecular graphs and assay labels
unchanged.

These are relationships between learned latent channels, not chemical bonds.
The feature map's endpoint product is symmetric; direction/type are retained
as metadata but are not separately encoded in the scalar product. The
candidate superset, channel identities, weights, gate initialization, and
adaptation budget must be frozen from training-only evidence before
validation. The code and CPU integration tests establish an executable,
differentiable path, not a completed GOOD-PCBA scientific result or a claim
that the latent channels have human-interpretable meaning.
