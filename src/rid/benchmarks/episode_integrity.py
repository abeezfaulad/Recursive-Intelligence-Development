"""Fail-closed identity audit for matched structural-learning episodes.

The validator checks caller-supplied graph and cluster identities across
support/discovery/validation/query/retention roles. It does not infer a
scientific episode definition or prove statistical independence.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence


REQUIRED_PARTITION_ROLES = (
    "support",
    "discovery",
    "validation",
    "query",
    "retention",
)


@dataclass(frozen=True)
class PartitionIdentityAudit:
    role: str
    graph_count: int
    cluster_count: int
    graph_identity_sha256: str
    cluster_identity_sha256: str
    graph_cluster_assignment_sha256: str
    graph_order_sha256: str = ""


@dataclass(frozen=True)
class EpisodePartitionAudit:
    partitions: tuple[PartitionIdentityAudit, ...]
    manifest_sha256: str

    def for_role(self, role: str) -> PartitionIdentityAudit:
        for partition in self.partitions:
            if partition.role == role:
                return partition
        raise KeyError(role)


def _identity_list(value: object, *, role: str, name: str) -> tuple[str, ...]:
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{role}.{name} must be a sequence of non-empty strings")
    items = tuple(value)
    if not items:
        raise ValueError(f"{role}.{name} must not be empty")
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"{role}.{name} must contain only non-empty strings")
    return items


def _digest(values: Sequence[str]) -> str:
    encoded = json.dumps(sorted(values), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_episode_partition_integrity(
    partitions: Mapping[str, Mapping[str, Sequence[str]]],
) -> EpisodePartitionAudit:
    """Validate five explicit episode roles at graph and cluster level.

    The mapping must contain exactly the required role keys. Each role maps
    to a record with graph_ids and cluster_ids, with one cluster ID per graph.
    Graph IDs must be unique globally. Cluster IDs may repeat within a role
    (multiple graphs from one cluster) but may not cross role boundaries.

    Only hashes and counts are returned; raw IDs are not copied into the
    audit. Cluster disjointness is a data-integrity check, not proof that
    clusters are statistically independent or representative.
    """
    if not isinstance(partitions, Mapping):
        raise TypeError("partitions must be a mapping")
    actual_roles = set(partitions)
    expected_roles = set(REQUIRED_PARTITION_ROLES)
    if actual_roles != expected_roles:
        missing = sorted(expected_roles - actual_roles)
        extra = sorted(actual_roles - expected_roles)
        raise ValueError(f"partition roles mismatch; missing={missing}, extra={extra}")

    seen_graphs: dict[str, str] = {}
    seen_clusters: dict[str, str] = {}
    audits: list[PartitionIdentityAudit] = []
    manifest_rows = []

    for role in REQUIRED_PARTITION_ROLES:
        value = partitions[role]
        if not isinstance(value, Mapping):
            raise TypeError(f"{role} identity record must be a mapping")
        if set(value) != {"graph_ids", "cluster_ids"}:
            raise ValueError(f"{role} must contain only graph_ids and cluster_ids")
        graph_ids = _identity_list(value["graph_ids"], role=role, name="graph_ids")
        cluster_ids = _identity_list(value["cluster_ids"], role=role, name="cluster_ids")
        if len(graph_ids) != len(cluster_ids):
            raise ValueError(f"{role} graph_ids and cluster_ids must have equal length")
        if len(set(graph_ids)) != len(graph_ids):
            raise ValueError(f"{role} contains duplicate graph IDs")

        for graph_id in graph_ids:
            previous = seen_graphs.get(graph_id)
            if previous is not None:
                raise ValueError(
                    f"graph ID {graph_id!r} occurs in both {previous} and {role}"
                )
            seen_graphs[graph_id] = role

        role_clusters = set(cluster_ids)
        for cluster_id in role_clusters:
            previous = seen_clusters.get(cluster_id)
            if previous is not None and previous != role:
                raise ValueError(
                    f"cluster ID {cluster_id!r} crosses {previous} and {role} partitions"
                )
            seen_clusters[cluster_id] = role

        graph_hash = _digest(graph_ids)
        cluster_hash = _digest(cluster_ids)
        ordered_graph_payload = json.dumps(list(graph_ids), separators=(",", ":"), ensure_ascii=True)
        graph_order_hash = hashlib.sha256(ordered_graph_payload.encode("utf-8")).hexdigest()
        assignments = sorted(zip(graph_ids, cluster_ids))
        assignment_payload = json.dumps(
            assignments, separators=(",", ":"), ensure_ascii=True
        )
        assignment_hash = hashlib.sha256(assignment_payload.encode("utf-8")).hexdigest()
        audits.append(PartitionIdentityAudit(
            role=role,
            graph_count=len(graph_ids),
            cluster_count=len(role_clusters),
            graph_identity_sha256=graph_hash,
            cluster_identity_sha256=cluster_hash,
            graph_cluster_assignment_sha256=assignment_hash,
            graph_order_sha256=graph_order_hash,
        ))
        manifest_rows.append({
            "role": role,
            "graph_ids": sorted(graph_ids),
            "cluster_ids": sorted(cluster_ids),
            "graph_cluster_assignments": assignments,
        })

    manifest = json.dumps(
        manifest_rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return EpisodePartitionAudit(
        partitions=tuple(audits),
        manifest_sha256=hashlib.sha256(manifest.encode("utf-8")).hexdigest(),
    )


__all__ = [
    "EpisodePartitionAudit",
    "PartitionIdentityAudit",
    "REQUIRED_PARTITION_ROLES",
    "validate_episode_partition_integrity",
]
