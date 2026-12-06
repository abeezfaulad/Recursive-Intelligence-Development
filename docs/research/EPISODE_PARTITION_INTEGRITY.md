# Episode partition identity integrity

The matched structural episode runner deliberately treats support, discovery,
validation, query, and retention partitions as opaque caller inputs. The runner
controls callback data flow, but cannot infer whether the caller accidentally
reused examples or scaffold/source clusters across roles.

The helper in \`rid.benchmarks.episode_integrity\` adds a fail-closed identity
check before a study runner is invoked:

- requires all five explicit roles;
- requires one graph ID and one cluster ID per example;
- rejects repeated graph IDs within or across roles;
- rejects cluster IDs that cross role boundaries, while allowing multiple
  examples from one cluster within a single role;
- returns only role counts and SHA-256 digests, not raw IDs. The manifest also
hashes the graph-to-cluster pairings, so reassigning the same set of cluster
IDs to different graphs changes the audit digest.

Example:

\`\`\`python
from rid.benchmarks.episode_integrity import validate_episode_partition_integrity

audit = validate_episode_partition_integrity({
    "support": {"graph_ids": support_graph_ids, "cluster_ids": support_scaffolds},
    "discovery": {"graph_ids": discovery_graph_ids, "cluster_ids": discovery_scaffolds},
    "validation": {"graph_ids": validation_graph_ids, "cluster_ids": validation_scaffolds},
    "query": {"graph_ids": query_graph_ids, "cluster_ids": query_scaffolds},
    "retention": {"graph_ids": retention_graph_ids, "cluster_ids": retention_scaffolds},
})
print(audit.manifest_sha256)
\`\`\`

This is a data-integrity guard, not proof of statistical independence,
representativeness, no leakage through unrecorded metadata, or a valid
scientific episode definition. The caller still chooses the population,
partition roles, independent-cluster unit, and estimand. No official GOOD-PCBA
OOD test source is loaded or accessed by this helper.
