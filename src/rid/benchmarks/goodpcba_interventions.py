"""PyTorch Geometric bridge for applying RID interventions to molecular graphs.

This adapter edits a cloned Data object through the canonical immutable
StructuralGraph executor. It does not train or mutate a GNN.
"""
from __future__ import annotations

import json
import math
from typing import Any

from rid.benchmarks.structural_intervention import (
    InterventionResult,
    Relationship,
    StructuralGraph,
    StructuralIntervention,
    RelationshipOperation,
    apply_intervention,
)


def _numeric_values(value: Any) -> list[float | int]:
    values = value.detach().cpu().reshape(-1).tolist()
    result = []
    for item in values:
        number = float(item)
        if not math.isfinite(number):
            raise ValueError("edge attributes must be finite")
        result.append(int(item) if number.is_integer() else number)
    return result


def edge_relation(edge_attributes: Any | None) -> str:
    """Encode one edge-attribute row as a deterministic relationship type."""
    if edge_attributes is None:
        return "edge"
    payload = json.dumps(
        _numeric_values(edge_attributes), separators=(",", ":"), allow_nan=False
    )
    return f"edge_attr:{payload}"


def _decode_edge_relation(relation: str) -> list[float | int] | None:
    if relation == "edge":
        return None
    prefix = "edge_attr:"
    if not relation.startswith(prefix):
        raise ValueError("unsupported relationship type for GOOD-PCBA")
    values = json.loads(relation[len(prefix):])
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(float(value)) for value in values
    ):
        raise ValueError("encoded edge attributes must be a finite numeric list")
    return values


def intervention_from_candidate(candidate: Any) -> StructuralIntervention:
    """Decode a Candidate payload JSON object into a validated intervention.

    The top-level object contains only an operations array. Each operation
    has operation_id, action, source, target, relation, optional weight, and
    an optional replacement relationship (required for update operations).
    """
    candidate_id = getattr(candidate, "candidate_id", None)
    payload = getattr(candidate, "payload", None)
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate must expose a non-empty candidate_id")
    if not isinstance(payload, str) or not payload.strip():
        raise ValueError("candidate.payload must contain intervention JSON")
    try:
        raw = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("candidate.payload must be valid JSON") from exc
    if not isinstance(raw, dict) or set(raw) != {"operations"}:
        raise ValueError("candidate payload must contain only an operations array")
    if not isinstance(raw["operations"], list):
        raise ValueError("candidate operations must be a JSON array")

    def parse_edge(value: Any) -> Relationship:
        if not isinstance(value, dict):
            raise ValueError("relationship payload must be an object")
        if not {"source", "target", "relation"}.issubset(value):
            raise ValueError("relationship payload is missing required fields")
        if set(value) - {"source", "target", "relation", "weight"}:
            raise ValueError("relationship payload contains unknown fields")
        return Relationship(value["source"], value["target"], value["relation"], value.get("weight", 1.0))

    operations = []
    for item in raw["operations"]:
        if not isinstance(item, dict):
            raise ValueError("each operation payload must be an object")
        required = {"operation_id", "action", "source", "target", "relation"}
        if not required.issubset(item):
            raise ValueError("operation payload is missing required fields")
        if set(item) - (required | {"weight", "replacement"}):
            raise ValueError("operation payload contains unknown fields")
        relationship = parse_edge({key: item[key] for key in ("source", "target", "relation", "weight") if key in item})
        replacement = parse_edge(item["replacement"]) if "replacement" in item else None
        operations.append(RelationshipOperation(item["operation_id"], item["action"], relationship, replacement))
    return StructuralIntervention(candidate_id, tuple(operations))


def apply_goodpcba_candidate(data: Any, candidate: Any):
    """Apply a RID Candidate payload to a cloned PyG molecular graph."""
    return apply_goodpcba_intervention(data, intervention_from_candidate(candidate))


def goodpcba_data_to_structural_graph(data: Any) -> StructuralGraph:
    """Convert a PyG molecular Data object to canonical directed relationships."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError('Install optional dependencies with "ridpy[gnn]".') from exc

    edge_index = getattr(data, "edge_index", None)
    if edge_index is None or edge_index.ndim != 2 or tuple(edge_index.shape[:1]) != (2,):
        raise ValueError("data.edge_index must have shape (2, number_of_edges)")
    num_nodes = getattr(data, "num_nodes", None)
    if num_nodes is None:
        x = getattr(data, "x", None)
        if x is None:
            raise ValueError("cannot determine node count without data.num_nodes or data.x")
        num_nodes = int(x.shape[0])
    if int(num_nodes) < 1:
        raise ValueError("GOOD-PCBA graph must contain at least one node")

    indices = edge_index.detach().cpu().to(dtype=torch.long).numpy()
    edge_attr = getattr(data, "edge_attr", None)
    if edge_attr is not None:
        if edge_attr.ndim == 1:
            edge_attr = edge_attr.reshape(-1, 1)
        if edge_attr.ndim != 2 or edge_attr.shape[0] != indices.shape[1]:
            raise ValueError("edge_attr must have one row per edge")
    relationships = []
    for position, (source, target) in enumerate(indices.T.tolist()):
        attributes = None if edge_attr is None else edge_attr[position]
        relationships.append(Relationship(
            str(int(source)), str(int(target)), edge_relation(attributes)
        ))
    return StructuralGraph(
        nodes=tuple(str(index) for index in range(int(num_nodes))),
        relationships=tuple(relationships),
    )


def _validate_bidirected_bonds(graph: StructuralGraph) -> None:
    """Require each molecular bond edge to have an equal reverse edge.

    PyG molecular graphs represent an undirected chemical bond as two directed
    message-passing edges. This check preserves that representation invariant;
    it does not establish chemical valence or sanitization.
    """
    edges = {
        (edge.source, edge.target): (edge.relation, edge.weight)
        for edge in graph.relationships
    }
    for (source, target), attributes in edges.items():
        reverse = edges.get((target, source))
        if reverse != attributes:
            raise ValueError(
                "molecular bond edges must have a reverse edge with identical attributes"
            )


def _reject_unsupported_edge_attributes(data: Any) -> None:
    """Fail closed rather than leave non-edge_attr tensors misaligned."""
    is_edge_attr = getattr(data, "is_edge_attr", None)
    keys = getattr(data, "keys", None)
    if not callable(is_edge_attr) or not callable(keys):
        return
    for key in keys():
        if key in {"edge_index", "edge_attr"}:
            continue
        if is_edge_attr(key):
            raise ValueError(
                f"additional edge-level attribute {key!r} is unsupported; "
                "only edge_attr can currently be remapped by interventions"
            )


def apply_goodpcba_intervention(
    data: Any, intervention: StructuralIntervention
) -> tuple[Any, InterventionResult]:
    """Return a structurally edited clone and its immutable execution audit.

    Node features, labels, graph-level metadata, and the input Data object are
    preserved. Edge ordering becomes canonical. If edge_attr exists, added or
    updated relationship types must encode attributes of the same width.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError('Install optional dependencies with "ridpy[gnn]".') from exc

    _reject_unsupported_edge_attributes(data)
    original_graph = goodpcba_data_to_structural_graph(data)
    _validate_bidirected_bonds(original_graph)
    result = apply_intervention(original_graph, intervention)
    _validate_bidirected_bonds(result.graph)
    clone = data.clone()
    ordered_edges = result.graph.relationships
    if ordered_edges:
        edge_index = torch.tensor(
            [[int(edge.source) for edge in ordered_edges],
             [int(edge.target) for edge in ordered_edges]],
            dtype=data.edge_index.dtype,
            device=data.edge_index.device,
        )
    else:
        edge_index = torch.empty(
            (2, 0), dtype=data.edge_index.dtype, device=data.edge_index.device
        )
    clone.edge_index = edge_index

    original_edge_attr = getattr(data, "edge_attr", None)
    if original_edge_attr is not None:
        width = 1 if original_edge_attr.ndim == 1 else int(original_edge_attr.shape[1])
        rows = []
        for edge in ordered_edges:
            values = _decode_edge_relation(edge.relation)
            if values is None or len(values) != width:
                raise ValueError("all edited edges must preserve edge_attr width")
            rows.append(values)
        shape = (len(rows), width)
        clone.edge_attr = torch.tensor(
            rows, dtype=original_edge_attr.dtype, device=original_edge_attr.device
        ).reshape(shape)
        if original_edge_attr.ndim == 1:
            clone.edge_attr = clone.edge_attr.reshape(-1)
    elif any(_decode_edge_relation(edge.relation) is not None for edge in ordered_edges):
        raise ValueError("cannot add edge attributes when input graph has no edge_attr")
    return clone, result


__all__ = [
    "apply_goodpcba_candidate",
    "apply_goodpcba_intervention",
    "intervention_from_candidate",
    "edge_relation",
    "goodpcba_data_to_structural_graph",
]
