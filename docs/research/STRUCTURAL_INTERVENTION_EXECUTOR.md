# RID structural intervention executor

**Status:** deterministic immutable graph-value executor only. The historical GOOD-PCBA/PyG adapter is retired and absent from the current runtime source tree; this module is not a PyG materializer or live GNN intervention pipeline.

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

This module operates only on its own immutable, backend-agnostic `StructuralGraph` value. It does not currently include a PyTorch Geometric `Data`/`Batch` converter, graph materializer, learner factory, optimizer loop, or model adaptation routine.

Earlier GOOD-PCBA research documents describe a dataset-specific PyG adapter and callback package. Those runtime modules have since been retired: `tests/test_release_workflow_safety.py` explicitly asserts that the GOOD-PCBA GNN, loader, episode, and intervention modules are absent and cannot be imported. Treat those documents as historical design/evidence records, not current API documentation.

The structural episode runner still relies on caller callbacks to execute real graph/model adaptation. The current generic executor tests establish immutable graph-value edit/reversal behavior only. They do not establish PyG materialization, learner adaptation, future-task/retention outcomes, chemical validity, or empirical RID advantage.
