# Matched structural episode runner

**Status:** experimental orchestration API; not a completed GOOD-PCBA integration or confirmatory study.

The module rid.benchmarks.structural_episode provides a matched-episode harness for four policies:

- **no_change:** ordinary few-shot adaptation with the unchanged structure.
- **random:** a seeded intervention from the supplied non-no-change candidate set.
- **greedy:** a one-step baseline choosing the candidate with the highest discovery mean future gain (ties: lower cost, then candidate ID).
- **rid:** the existing RID candidate evaluation, conservative ranking, acceptance/abstention, and validation gate.

No-change is the ordinary adaptation control. It is excluded from RID's intervention candidate set, so RID must either select a real intervention or abstain; it is not counted twice.

## What this runner does

For one episode it:

1. Evaluates every non-no-change intervention candidate using the same support data and discovery partition.
2. Lets RID select and validate its candidate through RIDFramework.evaluate_and_apply_validated.
3. Selects random and one-step-greedy controls from the same intervention pool.
4. Obtains validation measurements for each selected policy candidate.
5. Only after all selections and validation measurements are complete, calls the query evaluator.
6. Caches query results for identical candidate IDs so duplicate policy selections do not receive artificial extra evaluation work.

The discovery/validation callback receives only support, the selected future partition, and retention data. No-change is evaluated as a validation/query control after RID has selected among actual interventions. Query data is passed only to the query evaluator after selection. The result preserves per-policy candidate IDs, validation means, query losses, and RID's detailed evaluation record.

## Minimal integration shape

~~~python
from rid.benchmarks.structural_episode import (
    StructuralEpisode,
    run_matched_structural_episode,
)
from rid.core.evaluation import Candidate

episode = StructuralEpisode(
    episode_id="episode-0001",
    support=support_examples,
    discovery=discovery_tasks,
    validation=validation_tasks,
    query=held_out_query_tasks,
    retention=old_task_examples,
)

candidates = [
    Candidate("unchanged", "original graph structure"),
    Candidate("add-edge-family-a", "candidate graph edit", payload="..."),
    Candidate("remove-edge-family-b", "candidate graph edit", payload="..."),
]

result = run_matched_structural_episode(
    episode,
    candidates,
    no_change_candidate_id="unchanged",
    measure_candidate=measure_candidate,
    query_evaluator=evaluate_query,
    random_seed=2026,
)
~~~

measure_candidate(candidate, support, future_partition, retention) must apply the candidate to a fresh copy of the same initial learner, adapt with the same support examples and compute budget, and return two arrays named future_gains and old_task_damages. Each array must contain at least two finite observations. Baseline/candidate measurements are paired within each outcome array, but future and retention observations come from distinct partitions and may have different lengths.

query_evaluator(candidate, support, query) must independently reproduce the same candidate operation and adaptation protocol, then return one finite query loss. It is not called for RID when RID abstains.

## Critical limitations

- The runner cannot inspect callback internals. It cannot prove that a callback really applies the candidate, clones the initial model, uses equal compute, or avoids hidden query-label access.
- The caller must prove that support, discovery, validation, query, and retention partitions are disjoint at the correct graph/source/scaffold level.
- The runner passes the original partition objects to callbacks; callbacks must treat them as read-only and clone learner/model state internally. Mutation of a shared partition could break matching between policies.
- RIDFramework remains metadata-only by default. An explicitly configured candidate_commit_transform can materialize an accepted graph intervention in versioned state after the applicable gate; it does not train a GNN. The episode callbacks still need to apply the same intervention during candidate adaptation/evaluation.
- Greedy is a one-step discovery-gain baseline, not sequential forward selection.
- This is a per-episode orchestration primitive. A multi-seed aggregation runner and cluster-aware inference helpers now exist, and the GOOD-PCBA callback can aggregate at scaffold level. A confirmatory GOOD-PCBA run, exact compute accounting, and persistent immutable experiment artifacts remain open.
- Passing synthetic callback tests demonstrates orchestration behavior only. It is not evidence of RID's learning advantage.

Do not use this runner to access the official GOOD-PCBA OOD test source during design or tuning. A confirmatory protocol still requires owner decisions and independent review.


## Statistical unit and distinct outcome samples

Future-task gains and old-task retention damages are two separate marginal
outcome families. Within each family, baseline and candidate losses are
measured on the same examples, so the candidate-minus-baseline differences
are paired within that partition. The future partition and retention partition
are not paired with each other and need not contain the same number of
observations. RID computes a separate standard error or bounded Hoeffding
radius for each vector, then applies its familywise error allocation across
the two one-sided gates.

When examples within a partition share an independent source cluster (for
example, multiple molecules from one scaffold), aggregate graph-level paired
differences to one mean per independent cluster before passing them to the
gate. The GOOD-PCBA callback factory supports this through its optional
cluster-ID function. Treating correlated graph rows as independent would
understate uncertainty; the software cannot infer or certify the correct
independent sampling unit for arbitrary datasets.


## Optional episode-construction integrity check

A caller can pass `partition_identity` to `StructuralEpisode` using the
five-role graph-ID/scaffold-ID mapping accepted by
`validate_episode_partition_integrity`. The episode constructor then rejects
cross-role graph reuse and scaffold overlap before the matched runner starts,
and stores only the resulting hashed/count audit as `episode.partition_audit`.
The matched `StructuralEpisodeResult` carries the same audit so it remains
available with the experiment output.
For list/tuple and common PyG partitions, it also checks identity counts
against the supplied graph count. For opaque custom partition types, the
caller remains responsible for aligning the identity lists with the data.

The raw identity mapping is an initialization-only argument and is not retained
on the episode object. This guard verifies recorded identity disjointness; it
does not prove statistical independence or detect unrecorded leakage paths.


## Custodian-controlled query mode

For a confirmatory workflow, do not place query labels in `StructuralEpisode.query`. Use `QueryCustodyReference` from `rid.benchmarks.query_custodian` and call `run_custodied_confirmatory_structural_episode`. The opaque reference contains only a custodian reference ID and query-manifest hash.

The matched runner invokes its pre-query freeze hook only after all selected methods have completed validation. The custodied wrapper hashes the complete policy-to-candidate mapping, validation summaries, protocol hash, partition manifest, query manifest, and random seed. The external custodian receives this frozen selection plus the opaque query reference and returns a scalar-only signed receipt. The selection process verifies the receipt and receives no per-example query labels or predictions.

The repository provides the client contract and synthetic fake-custodian tests only. Confirmatory use still requires a separately administered service, an independently pinned public key, authenticated transport, immutable custodian access logs, and independent verification that the query labels were not previously exposed. A fake in-process custodian is not a security boundary.

The optional `before_query_evaluation` hook is called after validation and before the first query callback. Do not use it to inspect or export query labels; it is intended to freeze the selection artifact.


## Frozen compute budget and usage record

The matched episode runner accepts an explicit `ExecutionBudget` with maximum wall-clock seconds, in-process CPU seconds, candidate count, measurement callback count, and query callback count. It enforces candidate count before any callback, enforces measurement counts before each measurement, and preflights the number of unique query candidates before releasing the first query request. The budget digest is included in the frozen custodian selection artifact. A completed result carries an `ExecutionUsage` record with total and per-callback wall/CPU time and call counts.

This is a useful minimum resource-control layer, not full hardware accounting. The current meter does not include candidate generation performed before the runner, GPU kernel time/memory, child-process usage, peak RSS, energy, or external-service infrastructure cost. Confirmatory runs must additionally freeze the full environment/data manifest and use platform-specific GPU/host telemetry where those resources are used. Resource-budget overruns abort the episode and raise `ResourceBudgetExceeded` with a partial `ExecutionUsage` snapshot; retain that snapshot and the failure rather than silently retrying or excluding it. Limits are checked before/after callbacks, not by forcibly interrupting a callback that hangs.
