"""RID's explicit, dependency-free knowledge-relationship structure."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from typing import Iterable, Sequence


@dataclass(frozen=True, order=True)
class Relationship:
    source: str
    target: str
    relation_type: str = "related"
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("relationship source must be a non-empty string")
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("relationship target must be a non-empty string")
        if self.source == self.target:
            raise ValueError("self relationships are not supported")
        if not isinstance(self.relation_type, str) or not self.relation_type.strip():
            raise ValueError("relation_type must be a non-empty string")
        value = float(self.weight)
        if not isfinite(value):
            raise ValueError("relationship weight must be finite")
        object.__setattr__(self, "weight", value)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.source, self.target, self.relation_type)


@dataclass(frozen=True)
class RIDStructure:
    """Immutable directed, typed, weighted relationship graph."""

    nodes: tuple[str, ...]
    relationships: tuple[Relationship, ...] = ()

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        if any(not isinstance(node, str) or not node.strip() for node in nodes):
            raise ValueError("node identifiers must be non-empty strings")
        if len(set(nodes)) != len(nodes):
            raise ValueError("node identifiers must be unique")
        rels = tuple(self.relationships)
        if any(not isinstance(rel, Relationship) for rel in rels):
            raise TypeError("relationships must contain Relationship values")
        keys = [rel.key for rel in rels]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate relationship keys are not allowed")
        node_set = set(nodes)
        for rel in rels:
            if rel.source not in node_set or rel.target not in node_set:
                raise ValueError("relationship endpoints must exist in nodes")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "relationships", tuple(sorted(rels)))

    def add_relationship(self, relationship: Relationship) -> "RIDStructure":
        if relationship.key in {rel.key for rel in self.relationships}:
            raise ValueError("relationship already exists")
        return RIDStructure(self.nodes, (*self.relationships, relationship))

    def remove_relationship(self, source: str, target: str,
                            relation_type: str = "related") -> "RIDStructure":
        key = (source, target, relation_type)
        if key not in {rel.key for rel in self.relationships}:
            raise ValueError("relationship does not exist")
        return RIDStructure(self.nodes, tuple(
            rel for rel in self.relationships if rel.key != key
        ))

    def set_relationship_weight(self, source: str, target: str, weight: float,
                                relation_type: str = "related") -> "RIDStructure":
        key = (source, target, relation_type)
        if key not in {rel.key for rel in self.relationships}:
            raise ValueError("relationship does not exist")
        updated = tuple(
            Relationship(rel.source, rel.target, rel.relation_type, weight)
            if rel.key == key else rel for rel in self.relationships
        )
        return RIDStructure(self.nodes, updated)

    def to_dict(self) -> dict:
        return {
            "schema": "rid-structure-v1",
            "nodes": list(self.nodes),
            "relationships": [
                {"source": rel.source, "target": rel.target,
                 "relation_type": rel.relation_type, "weight": rel.weight}
                for rel in self.relationships
            ],
        }

    @classmethod
    def from_dict(cls, value: dict) -> "RIDStructure":
        if not isinstance(value, dict) or value.get("schema") != "rid-structure-v1":
            raise ValueError("unsupported or malformed RID structure schema")
        try:
            relationships = tuple(
                Relationship(item["source"], item["target"],
                             item.get("relation_type", "related"),
                             item.get("weight", 1.0))
                for item in value["relationships"]
            )
            return cls(tuple(value["nodes"]), relationships)
        except (KeyError, TypeError) as exc:
            raise ValueError("malformed RID structure data") from exc

    def transform(self, rows: Iterable[Sequence[float]], *,
                  include_relationship_interactions: bool = True,
                  max_interaction_features: int = 10000) -> tuple[tuple[float, ...], ...]:
        """Append relation features and pairwise relation-interaction features.

        For x and relationship e=(u,v,w), feature(e)=w*x[u]*x[v].
        For two relationships e_i,e_j, interaction(i,j)=feature(e_i)*feature(e_j).
        The interaction count is quadratic in the number of relationships;
        max_interaction_features prevents accidental unbounded expansion.
        """
        if not isinstance(max_interaction_features, int) or max_interaction_features < 0:
            raise ValueError("max_interaction_features must be a non-negative integer")
        rels = self.relationships
        count = len(rels) * (len(rels) - 1) // 2 if include_relationship_interactions else 0
        if count > max_interaction_features:
            raise ValueError(
                f"relationship interaction count {count} exceeds "
                f"max_interaction_features={max_interaction_features}"
            )
        indices = {node: index for index, node in enumerate(self.nodes)}
        output = []
        for raw_row in rows:
            row = tuple(float(value) for value in raw_row)
            if len(row) != len(self.nodes):
                raise ValueError("each feature row must have one value per graph node")
            if any(not isfinite(value) for value in row):
                raise ValueError("feature rows must contain only finite values")
            relation_values = tuple(
                rel.weight * row[indices[rel.source]] * row[indices[rel.target]]
                for rel in rels
            )
            values = [*row, *relation_values]
            if include_relationship_interactions:
                values.extend(relation_values[i] * relation_values[j]
                              for i, j in combinations(range(len(relation_values)), 2))
            output.append(tuple(values))
        return tuple(output)


@dataclass(frozen=True)
class StructuralIntervention:
    intervention_id: str
    operation: str
    relationship: Relationship

    def __post_init__(self) -> None:
        if not isinstance(self.intervention_id, str) or not self.intervention_id.strip():
            raise ValueError("intervention_id must be a non-empty string")
        if self.operation not in {"add", "remove", "set_weight"}:
            raise ValueError("operation must be add, remove, or set_weight")
        if not isinstance(self.relationship, Relationship):
            raise TypeError("relationship must be a Relationship")

    def apply(self, structure: RIDStructure) -> RIDStructure:
        rel = self.relationship
        if self.operation == "add":
            return structure.add_relationship(rel)
        if self.operation == "remove":
            return structure.remove_relationship(rel.source, rel.target, rel.relation_type)
        return structure.set_relationship_weight(
            rel.source, rel.target, rel.weight, rel.relation_type
        )


__all__ = ["Relationship", "RIDStructure", "StructuralIntervention"]
