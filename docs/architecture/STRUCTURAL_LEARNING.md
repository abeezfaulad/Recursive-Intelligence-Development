# RID structural learning bridge

## Purpose

This milestone makes relationship structure an explicit, immutable object that
can be changed through candidate interventions, evaluated against task episodes,
and committed only after a separate validation gate. It is a first bridge from
RID's knowledge-relationship representation to an actual model-facing feature
map. It is not yet a complete autonomous structural learner.

## Representation

A relationship is a directed, typed, weighted tuple
\[
e=(u,v,r,w)
\]
where u and v are existing graph nodes, r is a relation type, and w is a
finite scalar weight. A structure is a finite node set and a set of unique
relationships.

For an input row x, RID's deterministic relationship feature is
\[
z_e(x)=w_e x_u x_v.
\]
For two relationships e_i and e_j, RID can additionally construct
\[
z_{ij}(x)=z_{e_i}(x)z_{e_j}(x).
\]
This explicitly exposes pairwise interaction between knowledge relationships
to a downstream learner. In this scalar feature map, the product is symmetric
in its endpoints: source/target direction is preserved in relationship identity
and serialization, but is not yet encoded in the numeric relation feature.
A future directed message-passing encoder must add directional semantics.
The feature map is a modeling choice, not a causal claim: an edge does not
prove that its endpoints cause one another.

With E relationships, the number of pairwise relationship-interaction features
is E(E-1)/2. The API therefore has a configurable feature-count limit.
Higher-order interactions beyond pairs are not implemented in this milestone.

## Exact structural FLIS

`compute_structural_flis(base_structure, interventions, loss_evaluator)`
enumerates all coalitions of up to the configured intervention cap. Every
coalition starts from the same immutable base graph. For each coalition S,
the caller's evaluator returns a scalar loss V(S) using a fixed protocol.
The function returns the exact finite-set Möbius interaction decomposition
using RID's existing `compute_flis` implementation.

The evaluator must hold fixed the task episodes, support/query protocol,
training budget, model initialization policy, and all other factors that could
confound a coalition comparison. The caller is responsible for preventing
query leakage. The exact method needs 2^k evaluator calls for k interventions;
the subset transform does not remove that expensive model-evaluation cost.
The default cap is eight interventions (256 coalitions).

## Validated commit bridge

`StructuralLearningBridge` registers proposed add/remove/reweight operations.
Its discovery and validation callbacks receive both the candidate and its
proposed graph. The bridge delegates statistical gates, retention budgets,
ranking, versioning, and commit/rollback to `RIDFramework`. The candidate's
graph is materialized in the versioned knowledge state only after the
framework's independent validation gate accepts it.

Each evaluator returns paired episode vectors:
- `future_gains`: candidate improvement on future-task episodes;
- `old_task_damages`: damage measured against the declared old-task reference.

The framework's existing assumptions still apply. In particular, the normal
confidence method is an approximation; Hoeffding mode requires genuinely
independent, identically distributed outcomes inside valid deterministic
bounds. The API cannot prove those protocol properties.

## Minimal use

```python
from rid import (
    RIDStructure, Relationship, StructuralIntervention,
    StructuralLearningBridge, compute_structural_flis,
)

base = RIDStructure(("concept_a", "concept_b", "concept_c"))
proposal = StructuralIntervention(
    "connect-a-b", "add", Relationship("concept_a", "concept_b", "supports")
)

def fixed_protocol_loss(graph):
    # The caller trains/evaluates a model on the same frozen episodes here.
    return 1.0

flis = compute_structural_flis(base, [proposal], fixed_protocol_loss)
bridge = StructuralLearningBridge(base, confidence_z=0.0)
candidate = bridge.register(proposal)

def evaluator(candidate, proposed_graph):
    # Replace these illustrative values with real paired task measurements.
    return {
        "future_gains": [0.3, 0.4, 0.35],
        "old_task_damages": [0.01, 0.02, 0.01],
    }

run = bridge.run_validated([candidate], evaluator, evaluator)
```

The values above are API examples, not empirical results. A real experiment
must use disjoint discovery and validation episodes; do not pass the same
episodes to both callbacks.

## Current limitations

- Candidate relationship proposals are supplied by the caller; automatic
  candidate discovery is not implemented.
- The bridge does not choose or train a neural architecture. Evaluators supply
  the downstream learning procedure.
- The feature map uses scalar node features and multiplicative interactions.
  It does not yet support arbitrary vector-valued node embeddings, attention,
  typed neural message passing, or sparse interaction selection.
- The model-facing wrapper now integrates with the optional RID MLP API and
  backend registry. The scalar feature map remains a simple representation,
  not a general message-passing architecture.
- The bridge does not establish causality, universal transfer, or a guarantee
  that a selected structural edit improves all future tasks.
- Exact FLIS is exponential in the number of interventions; approximate
  methods and error-controlled screening are future work.

## What would establish a meaningful advantage?

The relevant claim is not that PyTorch or TensorFlow cannot represent graphs
or feature interactions. They can, with user-written models and tooling.
RID's research hypothesis is that a first-class pipeline combining explicit
relationship interactions, exact/approximate FLIS, future-task evaluation,
retention constraints, and validated versioned structural commits can make
structural evolution easier to express and potentially more effective.

That claim requires comparisons against strong baselines, including:
polynomial feature crossing, kernel methods, gradient-based feature selection,
graph neural networks, greedy structural search, and FLIS ablations. RID must
win on predeclared metrics without using information unavailable to those
baselines. A synthetic mechanism-isolation result is only a first diagnostic.


For the differentiable GINE realization, feature-width proof, gradient formula, and local Lipschitz bound, see [Mathematical properties of the GINE relationship map](../research/GINE_RELATIONSHIP_MAP_THEORY.md).
