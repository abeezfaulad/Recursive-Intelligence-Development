# Durable sequential validation and atomic commit protocol

**Status:** implemented for the local PostgreSQL knowledge store; independent scientific assumptions remain caller-declared.  
**API:** RIDFramework.evaluate_and_apply_sequential  
**Date:** 2026-12-10

## 1. Purpose and guarantee boundary

The standalone sequential_hoeffding_bounds helper computes a valid round-specific bound when its sampling assumptions hold. It does not remember which round or validation observations were already used. This protocol adds a durable ledger and a commit path that atomically records validation-unit consumption with a successful state update.

The implementation provides:

- monotone, durable round allocation;
- candidate and evaluator/configuration SHA-256 digests recorded before validation;
- unique validation-source IDs, rejected on replay;
- unique sampling-unit IDs, rejected if previously consumed;
- alpha allocation persisted before the validation callback is invoked;
- fail-closed abstention for rejected, interrupted, stale-version, and failed-commit rounds;
- atomic commit of the knowledge version, consumed sampling IDs, and committed round status;
- integrity checks linking committed rounds to the exact knowledge version they created.

This is a PostgreSQL transaction guarantee for clients using the same store/schema and respecting its locking contract. It is not a distributed consensus protocol, a multi-primary protocol, or a proof that caller-declared samples are scientifically independent.

## 2. API and construction

Use a persistent PostgresKnowledgeStore, not the in-memory store, and bounded Hoeffding inference:

    import hashlib
    from rid import Candidate, RIDFramework, PostgresKnowledgeStore

    with PostgresKnowledgeStore("rid-knowledge.sqlite", {"revision": 0}) as store:
        rid = RIDFramework(
            {},
            knowledge_store=store,
            confidence_method="hoeffding",
            future_gain_bounds=(0.0, 1.0),
            old_task_damage_bounds=(0.0, 0.2),
            familywise_alpha=0.05,
            retention_budget=0.1,
        )

        candidate = Candidate("edge-policy-17", "evaluate frozen edge policy")

        result = rid.evaluate_and_apply_sequential(
            candidate,
            discovery_evaluator,
            validation_evaluator,
            evaluator_digest=hashlib.sha256(frozen_evaluator_and_config).hexdigest(),
            validation_source_id="study-2026-12-10-confirmatory-batch-01",
            validation_unit_manifest={
                "future_unit_ids": ["future-cluster-001", "future-cluster-002"],
                "old_task_unit_ids": ["retention-cluster-001", "retention-cluster-002"],
            },
        )

The discovery evaluator returns future_gains and old_task_damages for the candidate. If discovery rejects the candidate, no validation round is opened.

Before the validation callback is opened, the caller must provide validation_unit_manifest: the complete future-gain and retention sampling-unit IDs. The ledger durably consumes those IDs in the same transaction that reserves the round and source. The validation evaluator must return the two observation vectors and exactly the same IDs:

    {
        "future_gains": [...],
        "old_task_damages": [...],
        "future_unit_ids": ["future-cluster-001", "future-cluster-002"],
        "old_task_unit_ids": ["retention-cluster-001", "retention-cluster-002"],
    }

Each ID must identify the actual independent sampling unit, not merely a row, episode, random seed, or repeated measurement nested inside a dependent cluster. IDs are canonicalized using Unicode NFC, surrounding-whitespace removal, and Unicode case-folding before uniqueness checks; identifiers differing only by canonical Unicode form, surrounding whitespace, or case therefore collide. Future-gain and retention unit IDs must be disjoint. The source ID must identify the holdout/source partition and must not be reused.

## 3. Round state machine

A round follows this state machine:

    discovery accepted
          |
          v
    reserve candidate + evaluator identity + source + unit manifest
          |
          v
    persist round index, consume all declared unit IDs,
    and freeze the familywise alpha/evaluator identity
          |
          v
    open fresh validation source
          |
          v
    validate sample ranges and unit identifiers
          |
          +--------------------------+
          |                          |
          v                          v
    confidence gate fails       confidence gate passes
          |                          |
          v                          v
    record abstention            atomic PostgreSQL transaction
                                     - consume unit IDs
                                     - append knowledge version
                                     - mark round committed

The alpha schedule is

\[
\delta_t=\frac{6\delta}{\pi^2t^2},
\qquad
\alpha_{t,\mathrm{claim}}=\frac{\delta_t}{2}
=\frac{3\delta}{\pi^2t^2}.
\]

The PostgreSQL ledger allocates round_index using its identity column. The reservation transaction locks the shared current-version metadata row with SELECT ... FOR UPDATE before checking the expected version and consuming the source and units; alpha allocation is persisted before calling the validation evaluator. The engine recomputes the bound from that durable index and uses the stored per-claim alpha in the candidate evaluation. The commit transaction verifies that the candidate digest, evaluator digest, confidence method, confidence alpha, and expected knowledge version match the reservation.

A validation source and every declared sampling-unit ID are consumed in the same durable reservation transaction, before the callback is invoked. If the process exits or is interrupted while the round is reserved, neither the source nor any declared unit is recycled. The next attempt receives a new round index and must declare genuinely new units and a new source. This deliberately prefers abstention over accidentally reusing a holdout. The callback's returned IDs are checked against the pre-reserved manifest.

## 4. Atomicity and persistence

PostgreSQL uses its normal transactional commit path. RID locks the shared current-version metadata row with SELECT ... FOR UPDATE for reservations and state-changing commits, and locks the sequential round row during finalization or abstention. Durability depends on the PostgreSQL server's fsync and synchronous_commit settings; synchronous replication and failover are deployment-specific. On successful commit, one transaction:

1. checks the round is still reserved;
2. checks candidate/evaluator digests and pre-validation alpha;
3. checks the current version still equals the pre-validation version;
4. verifies that the returned sampling-unit IDs and observation counts match the pre-reserved manifest;
5. recomputes the Hoeffding evaluation from the raw observations and the stored per-claim alpha, rather than trusting a caller-constructible CandidateEvaluation;
6. builds the candidate patch against the current state;
7. inserts the new version and updates the current-version pointer;
8. marks the round committed and records its committed version.

If any operation fails, the commit transaction rolls back. The engine records the round as abstained; the source and unit IDs were already consumed at reservation and remain consumed. A process crash before finalization leaves a reserved round whose IDs remain unavailable. A concurrent knowledge update or retention-budget failure cannot silently commit the candidate.

PostgresKnowledgeStore.verify_integrity() also checks alpha-schedule consistency and that every committed sequential round points to a real version whose parent is the version recorded at reservation.

## 5. Fail-closed conditions

The API rejects or abstains when:

- the store is not a durable store implementing the sequential-ledger methods;
- confidence method is not Hoeffding or deterministic ranges are missing;
- evaluator digest is not exactly 64 lowercase hexadecimal characters, or differs from the frozen evaluator identity;
- validation source ID is empty or already consumed;
- sampling-unit IDs are missing, duplicated, reused, or inconsistent with observation counts;
- the sample values are outside declared bounds or are not valid finite observations;
- the candidate or evaluator digest does not match the reservation;
- the knowledge version changed during validation;
- the candidate fails future-gain, retention, or net-gain gates;
- the commit transform, retention ledger, or PostgreSQL transaction fails.

A failed validation consumes its round allocation. A failed or interrupted callback cannot retry against the same source ID.

## 6. What the implementation cannot prove

The following remain explicit scientific/protocol obligations:

1. **Independence:** unique strings do not prove independent sampling. The researcher must aggregate dependent observations to the correct task/scaffold/family cluster and supply those cluster IDs before validation is opened.
2. **Freshness:** source IDs are only as meaningful as the source registry. The caller must ensure the validation source was not used for tuning, candidate generation, or earlier evaluation.
3. **Evaluator digest correctness:** the ledger freezes one caller-supplied evaluator artifact digest across all rounds and verifies strict SHA-256 syntax. The engine separately computes a canonical configuration digest from its RID settings and inspectable callback code identities, then freezes that digest in PostgreSQL. Neither digest can authenticate mutable closure contents, imported globals, remote evaluator behavior, or external services. The caller-supplied digest must cover those dependencies; it remains an identity assertion, not code authentication.
4. **Range validity:** observed values are checked against declared bounds, but the engine cannot prove that the population outcomes always lie in those ranges.
5. **Target population:** the evaluator and caller must define the population to which the guarantee refers and justify that validation samples represent it.
6. **External side effects:** callbacks and commit transforms must not perform irreversible external actions. PostgreSQL can atomically commit records in its own database, not arbitrary remote services or filesystems.
7. **Deployment and failover:** multiple RID processes can use the same PostgreSQL database as one transactional authority, provided they use this store's locking contract. High availability, synchronous replication, point-in-time recovery, failover fencing, and disaster recovery depend on the PostgreSQL deployment and are not configured or certified by this adapter.
8. **Legacy SQLite ledger migration:** the one-time importer preserves version history, metadata, sequential rounds, and sampling-unit records into an empty PostgreSQL schema. It validates source checksums and target integrity. Import does not turn a legacy protocol-v0 round into protocol-v1 or fabricate missing decision-configuration evidence.

Standard in-memory and PostgreSQL commit boundaries also verify that accepted/rejected status and reported net gain are arithmetically consistent with the evaluation's reported bounds. The sequential PostgreSQL path goes further by recomputing its decision from raw observations. Neither check authenticates the caller's data source or reported non-sequential bounds.

The guarantee is therefore: conditional time-uniform statistical coverage under fresh independent bounded sampling, with durable PostgreSQL enforcement of round/source/unit non-reuse and atomic database commit. The ledger is not rollback-resistant against an attacker able to restore or rewrite the PostgreSQL database and its metadata; no externally anchored append-only hash chain or signed checkpoint is provided. It is not an unconditional guarantee of scientific validity or autonomous self-improvement.

## 7. Tests

tests/test_sequential_commit_protocol.py covers:

- durable round and alpha allocation;
- alpha persistence before the validation callback;
- successful atomic commit and reopen;
- failed validation and callback exceptions;
- replay of source IDs and sampling-unit IDs;
- injected PostgreSQL commit failure and fail-closed abstention;
- rejection of in-memory stores and malformed evaluator digests.

The existing one-shot evaluate_and_apply and evaluate_and_apply_validated APIs remain available, but they do not inherit this all-round guarantee. Use the new sequential API when a repeated adaptive commit process requires time-uniform validation control.
