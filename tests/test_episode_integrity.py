import pytest

from rid.benchmarks.episode_integrity import (
    REQUIRED_PARTITION_ROLES,
    validate_episode_partition_integrity,
)


def valid_partitions():
    return {
        "support": {"graph_ids": ["g1", "g2"], "cluster_ids": ["s1", "s2"]},
        "discovery": {"graph_ids": ["g3", "g4"], "cluster_ids": ["d1", "d1"]},
        "validation": {"graph_ids": ["g5", "g6"], "cluster_ids": ["v1", "v2"]},
        "query": {"graph_ids": ["g7", "g8"], "cluster_ids": ["q1", "q2"]},
        "retention": {"graph_ids": ["g9", "g10"], "cluster_ids": ["r1", "r2"]},
    }


def test_episode_integrity_accepts_disjoint_scaffold_groups_and_hashes_ids():
    audit = validate_episode_partition_integrity(valid_partitions())
    assert tuple(item.role for item in audit.partitions) == REQUIRED_PARTITION_ROLES
    assert audit.for_role("discovery").graph_count == 2
    assert audit.for_role("discovery").cluster_count == 1
    assert len(audit.manifest_sha256) == 64
    assert all(len(item.graph_identity_sha256) == 64 for item in audit.partitions)
    assert all(len(item.cluster_identity_sha256) == 64 for item in audit.partitions)


def test_episode_integrity_is_deterministic_and_order_invariant():
    first = valid_partitions()
    second = {
        role: {
            "graph_ids": list(reversed(value["graph_ids"])),
            "cluster_ids": list(reversed(value["cluster_ids"])),
        }
        for role, value in reversed(list(first.items()))
    }
    assert (
        validate_episode_partition_integrity(first).manifest_sha256
        == validate_episode_partition_integrity(second).manifest_sha256
    )


def test_episode_integrity_rejects_cross_role_graph_reuse():
    values = valid_partitions()
    values["query"]["graph_ids"][0] = "g1"
    with pytest.raises(ValueError, match="graph ID"):
        validate_episode_partition_integrity(values)


def test_episode_integrity_rejects_scaffold_overlap_between_roles():
    values = valid_partitions()
    values["query"]["cluster_ids"][0] = "d1"
    with pytest.raises(ValueError, match="crosses discovery and query"):
        validate_episode_partition_integrity(values)


def test_episode_integrity_rejects_duplicate_graphs_inside_a_role():
    values = valid_partitions()
    values["support"]["graph_ids"] = ["g1", "g1"]
    with pytest.raises(ValueError, match="duplicate graph IDs"):
        validate_episode_partition_integrity(values)


def test_episode_integrity_rejects_missing_extra_roles_and_bad_lengths():
    values = valid_partitions()
    values.pop("query")
    with pytest.raises(ValueError, match="roles mismatch"):
        validate_episode_partition_integrity(values)

    values = valid_partitions()
    values["query"]["graph_ids"].append("g11")
    with pytest.raises(ValueError, match="equal length"):
        validate_episode_partition_integrity(values)


def test_episode_integrity_rejects_empty_and_non_string_id_values():
    values = valid_partitions()
    values["support"]["graph_ids"] = []
    with pytest.raises(ValueError, match="must not be empty"):
        validate_episode_partition_integrity(values)

    values = valid_partitions()
    values["query"]["cluster_ids"][0] = 42
    with pytest.raises(ValueError, match="non-empty strings"):
        validate_episode_partition_integrity(values)



def test_episode_manifest_hash_preserves_graph_to_cluster_pairing():
    original = valid_partitions()
    reassigned = valid_partitions()
    reassigned["support"]["cluster_ids"] = ["s2", "s1"]

    first = validate_episode_partition_integrity(original)
    second = validate_episode_partition_integrity(reassigned)
    assert first.for_role("support").graph_identity_sha256 == second.for_role("support").graph_identity_sha256
    assert first.for_role("support").cluster_identity_sha256 == second.for_role("support").cluster_identity_sha256
    assert (
        first.for_role("support").graph_cluster_assignment_sha256
        != second.for_role("support").graph_cluster_assignment_sha256
    )
    assert first.manifest_sha256 != second.manifest_sha256


def test_graph_order_hash_is_order_sensitive_while_identity_set_hash_is_not():
    original = valid_partitions()
    reordered = valid_partitions()
    reordered["query"]["graph_ids"] = list(reversed(reordered["query"]["graph_ids"]))
    reordered["query"]["cluster_ids"] = list(reversed(reordered["query"]["cluster_ids"]))
    first = validate_episode_partition_integrity(original).for_role("query")
    second = validate_episode_partition_integrity(reordered).for_role("query")
    assert first.graph_identity_sha256 == second.graph_identity_sha256
    assert first.graph_cluster_assignment_sha256 == second.graph_cluster_assignment_sha256
    assert first.graph_order_sha256 != second.graph_order_sha256
