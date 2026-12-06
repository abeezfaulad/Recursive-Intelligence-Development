# RID structural intervention executor

**Status:** deterministic immutable graph-value executor; experimental adapter
primitive, not yet a live GOOD-PCBA GNN intervention pipeline.

## Data model

- `StructuralGraph` is a tuple of unique string node IDs and typed directed
  `Relationship` values.
- Relationship identity is the triple (source, target, relation); weight is
  part of the value. Duplicate identities are rejected.
- `StructuralIntervention` is an immutable, ordered sequence of add, remove,
  or update operations with unique operation IDs.
- Every graph and intervention has a canonical SHA-256 digest.

## Execution contract

`apply_intervention` validates all operations against a private working copy.
It returns a new graph, before/after hashes, intervention hash, operation
counts, and reverse-ordered inverse operations. The input graph is never
mutated. If any operation fails, no result is returned and the input remains
unchanged. `reverse_intervention` constructs an intervention that restores
the exact prior canonical graph when applied to the result.

Operations are sequential: later operations see earlier operations in the
same intervention. Node creation/deletion, graph normalization, feature
mutation, and model-weight mutation are intentionally outside this primitive.

## Important scope

A separate PyTorch Geometric adapter now maps molecular `Data` objects into
this canonical form and applies interventions to a cloned graph. It preserves
node features, labels, and supported `edge_attr` rows; it fails closed when
other edge-aligned metadata would become misaligned. It does not adapt a GNN,
measure future-task/retention outcomes, or certify chemical validity. The
structural episode runner still relies on caller callbacks to clone and adapt
a learner under matched support/query protocols. No empirical RID advantage
follows from executor or adapter tests.
