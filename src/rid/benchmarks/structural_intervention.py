"""Deterministic, immutable graph-relationship interventions for RID.

This module is deliberately backend-agnostic: it edits a canonical graph value,
not a PyTorch/PyG model in place. Adapters can translate molecular or knowledge
graphs into this representation and materialize the result for a learner.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, order=True)
class Relationship:
    source: str
    target: str
    relation: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("source", "target", "relation"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise ValueError("weight must be a finite number")
        if not math.isfinite(float(self.weight)):
            raise ValueError("weight must be a finite number")
        object.__setattr__(self, "weight", float(self.weight))


@dataclass(frozen=True)
class StructuralGraph:
    nodes: tuple[str, ...]
    relationships: tuple[Relationship, ...]

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        relationships = tuple(self.relationships)
        if any(not isinstance(node, str) or not node.strip() for node in nodes):
            raise ValueError("node IDs must be non-empty strings")
        if len(set(nodes)) != len(nodes):
            raise ValueError("node IDs must be unique")
        if any(not isinstance(edge, Relationship) for edge in relationships):
            raise TypeError("relationships must contain Relationship values")
        node_set = set(nodes)
        if any(edge.source not in node_set or edge.target not in node_set for edge in relationships):
            raise ValueError("relationship endpoints must exist in nodes")
        keys = [(edge.source, edge.target, edge.relation) for edge in relationships]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate relationship keys are not allowed")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "relationships", tuple(sorted(relationships)))

    def canonical_hash(self) -> str:
        payload = {
            "nodes": sorted(self.nodes),
            "relationships": [
                [edge.source, edge.target, edge.relation, edge.weight]
                for edge in sorted(self.relationships)
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RelationshipOperation:
    operation_id: str
    action: Literal["add", "remove", "update"]
    relationship: Relationship
    replacement: Relationship | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.operation_id, str) or not self.operation_id.strip():
            raise ValueError("operation_id must be a non-empty string")
        if self.action not in {"add", "remove", "update"}:
            raise ValueError("action must be add, remove, or update")
        if not isinstance(self.relationship, Relationship):
            raise TypeError("relationship must be a Relationship")
        if self.action == "update":
            if not isinstance(self.replacement, Relationship):
                raise ValueError("update operations require a replacement relationship")
        elif self.replacement is not None:
            raise ValueError("replacement is only valid for update operations")


@dataclass(frozen=True)
class StructuralIntervention:
    candidate_id: str
    operations: tuple[RelationshipOperation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        operations = tuple(self.operations)
        if not operations:
            raise ValueError("an intervention must contain at least one operation")
        if any(not isinstance(op, RelationshipOperation) for op in operations):
            raise TypeError("operations must contain RelationshipOperation values")
        ids = [op.operation_id for op in operations]
        if len(ids) != len(set(ids)):
            raise ValueError("operation IDs must be unique within an intervention")
        object.__setattr__(self, "operations", operations)

    def canonical_hash(self) -> str:
        def edge(value: Relationship):
            return [value.source, value.target, value.relation, value.weight]
        payload = {
            "candidate_id": self.candidate_id,
            "operations": [
                {
                    "operation_id": op.operation_id,
                    "action": op.action,
                    "relationship": edge(op.relationship),
                    "replacement": edge(op.replacement) if op.replacement else None,
                }
                for op in self.operations
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class InterventionResult:
    candidate_id: str
    intervention_hash: str
    before_hash: str
    after_hash: str
    graph: StructuralGraph
    inverse_operations: tuple[RelationshipOperation, ...]
    added: int
    removed: int
    updated: int


def apply_intervention(
    graph: StructuralGraph, intervention: StructuralIntervention
) -> InterventionResult:
    """Apply an intervention atomically, returning a new graph and inverse ops.

    The input graph and intervention are immutable. Any invalid operation
    raises before a result is returned; the original graph remains unchanged.
    Operations are interpreted in their declared order.
    """
    if not isinstance(graph, StructuralGraph):
        raise TypeError("graph must be a StructuralGraph")
    if not isinstance(intervention, StructuralIntervention):
        raise TypeError("intervention must be a StructuralIntervention")

    original = {(e.source, e.target, e.relation): e for e in graph.relationships}
    working = dict(original)
    inverse: list[RelationshipOperation] = []
    added = removed = updated = 0
    node_set = set(graph.nodes)

    def check_endpoints(edge: Relationship) -> None:
        if edge.source not in node_set or edge.target not in node_set:
            raise ValueError("operation relationship endpoints must exist in graph nodes")

    for op in intervention.operations:
        edge = op.relationship
        check_endpoints(edge)
        key = (edge.source, edge.target, edge.relation)
        if op.action == "add":
            if key in working:
                raise ValueError("cannot add an existing relationship")
            working[key] = edge
            inverse.append(RelationshipOperation(
                f"undo:{op.operation_id}", "remove", edge
            ))
            added += 1
        elif op.action == "remove":
            if key not in working:
                raise ValueError("cannot remove a missing relationship")
            actual = working[key]
            if actual != edge:
                raise ValueError("remove relationship must match the current value")
            del working[key]
            inverse.append(RelationshipOperation(
                f"undo:{op.operation_id}", "add", actual
            ))
            removed += 1
        else:
            replacement = op.replacement
            assert replacement is not None
            check_endpoints(replacement)
            if key not in working:
                raise ValueError("cannot update a missing relationship")
            if working[key] != edge:
                raise ValueError("update source must match the current value")
            replacement_key = (
                replacement.source, replacement.target, replacement.relation
            )
            if replacement_key != key and replacement_key in working:
                raise ValueError("update would create a duplicate relationship")
            del working[key]
            working[replacement_key] = replacement
            inverse.append(RelationshipOperation(
                f"undo:{op.operation_id}", "update", replacement, edge
            ))
            updated += 1

    result_graph = StructuralGraph(graph.nodes, tuple(working.values()))
    return InterventionResult(
        candidate_id=intervention.candidate_id,
        intervention_hash=intervention.canonical_hash(),
        before_hash=graph.canonical_hash(),
        after_hash=result_graph.canonical_hash(),
        graph=result_graph,
        inverse_operations=tuple(reversed(inverse)),
        added=added,
        removed=removed,
        updated=updated,
    )


def reverse_intervention(result: InterventionResult) -> StructuralIntervention:
    """Construct the exact inverse intervention for a successful result."""
    if not isinstance(result, InterventionResult):
        raise TypeError("result must be an InterventionResult")
    return StructuralIntervention(
        candidate_id=f"undo:{result.candidate_id}",
        operations=result.inverse_operations,
    )


__all__ = [
    "InterventionResult",
    "Relationship",
    "RelationshipOperation",
    "StructuralGraph",
    "StructuralIntervention",
    "apply_intervention",
    "reverse_intervention",
]
