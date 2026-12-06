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

This first executor is backend-neutral and does not yet clone or edit a
PyTorch Geometric `Data` object, invoke GOOD-PCBA, adapt a GNN, or measure
future-task/retention outcomes. A dataset adapter must define a deterministic
mapping between its graph representation and this canonical form, preserve
feature and split semantics, and materialize a fresh learner for each policy.
The structural episode runner still relies on caller callbacks to perform
those actions. No empirical RID advantage follows from executor tests.
