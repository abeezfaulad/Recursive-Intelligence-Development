# Sequential SQLite reservation protocol

The low-level `SQLiteKnowledgeStore.reserve_sequential_round(...)` API requires
an explicit `decision_config` mapping for every new reservation. The
`RIDFramework.evaluate_and_apply_sequential(...)` orchestration path builds
this mapping from its frozen configuration.

The mapping must contain exactly these fields:

- `confidence_method`: `"hoeffding"`
- `confidence_z`: finite, non-negative real number
- `retention_weight`: finite, non-negative real number
- `retention_budget`: non-negative real number; positive infinity is allowed
- `future_gain_bounds`: two finite ordered endpoints
- `old_task_damage_bounds`: two finite ordered endpoints

Equal lower and upper endpoints are valid. A zero-width interval is a valid
bounded outcome range and has zero Hoeffding range width. Reversed endpoints,
NaN, infinite endpoints, negative weights, and negative budgets are rejected.

## Persistence and integrity

A protocol-v1 reservation atomically stores:

1. the SHA-256 digest of the canonical decision configuration;
2. the canonical configuration payload used to compute that digest; and
3. the sequential round's protocol version.

The commit boundary recomputes the digest from the actual gate parameters
passed to the commit method and rejects any substitution. On database reopen
and explicit `verify_integrity()`, the store checks that each v1 round has
both records, validates the payload shape and numeric representation,
recomputes the digest, and rejects orphaned records.

Databases created before this binding use explicit protocol version 0 for
their existing sequential rounds. Such rows remain readable as legacy
history; they are not silently upgraded to v1 and do not acquire a fabricated
decision configuration. All new reservations use protocol v1.

These checks detect missing, malformed, or accidentally mismatched metadata.
SQLite metadata and SHA-256 values are not an external trust anchor: a party
able to maliciously rewrite the database can rewrite both the payload and its
digest. This mechanism does not authenticate evaluator code, data provenance,
or sampling independence.
