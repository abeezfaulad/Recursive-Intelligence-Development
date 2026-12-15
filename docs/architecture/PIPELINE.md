# RID integrated pipeline

The five initial RID modules now have a single research-workflow coordinator,
`rid.RIDPipeline`. It is intentionally conservative and transparent.

## Lifecycle

1. **SDPE — register a hypothesis.** A proposal must carry at least one
   non-empty string evidence reference. References are identifiers supplied
   by the caller; RID does not verify that a file, dataset, or result exists.
2. **Researcher review.** The hypothesis must be explicitly marked supported
   by a researcher before candidate evaluation. A rejected or unreviewed
   hypothesis cannot enter the pipeline run.
3. **ASSE/SFS — evaluate proposals.** Candidate ranking and sample-based
   future-gain / retention evaluation are delegated to the existing engine.
4. **Independent validation gate.** The selected candidate is evaluated once
   on caller-supplied validation episodes. A failed validation abstains.
5. **LKR — guarded state commit.** Only a candidate passing both statistical
   gates is committed to the configured version store (in-memory or PostgreSQL).
6. **CKEE — scenario comparison.** Available as an explicit descriptive
   comparison. Its output is not a causal effect estimate.

## Minimal example

```python
from rid import Candidate, Hypothesis, RIDPipeline

rid = RIDPipeline({"knowledge_version": "initial"})
rid.register_proposal(
    Candidate("relation-01", "test a structural relation"),
    Hypothesis("hypothesis-01", "the relation improves future-task utility"),
    evidence_refs=["experiment:run-17", "dataset:revision-3"],
)
rid.review_hypothesis(
    "hypothesis-01", accepted=True, note="Reviewed by researcher"
)

def discovery_evaluator(_candidate):
    return {
        "future_gains": [0.20, 0.24, 0.22, 0.21],
        "old_task_damages": [0.01, 0.00, 0.01, 0.02],
    }

def validation_evaluator(_candidate):
    return {
        "future_gains": [0.19, 0.23, 0.22, 0.20],
        "old_task_damages": [0.01, 0.01, 0.01, 0.02],
    }

# Demonstration only: real discovery and validation episodes must be disjoint.
run = rid.run_validated(discovery_evaluator, validation_evaluator)
print(run.engine_run.committed_version)
```

Real experiments must provide genuinely disjoint discovery and validation
episodes, keep validation labels out of proposal generation and tuning, and
preregister the protocol. The software cannot prove those independence
conditions.

## Optional validated state transformation

The framework can be configured with an explicit
`candidate_commit_transform(candidate, current_state)` callback. The callback
receives the selected candidate and a deep copy of the current state, and must
return a mapping containing the state patch to commit. It runs only after the
candidate passes the applicable evaluation gates; for
`evaluate_and_apply_validated`, that means after the independent validation
callback passes. The transformation patch and the normal candidate metadata
are committed together as one knowledge-store version.

A graph-backed application can use the immutable structural intervention
executor inside this callback, serialize the resulting graph, and return the
new graph plus its before/after hash audit. If the executor raises or returns
an invalid patch, the knowledge-store version is not advanced. The callback
must be deterministic and side-effect-free: external side effects cannot be
rolled back by the knowledge store. Reserved candidate metadata and the
cumulative-retention ledger cannot be overwritten.

Without this explicit callback, candidate payloads remain provenance metadata
and the default engine does not edit graph structures. The callback does not
make the generic engine a graph learner; it is an application-supplied commit
boundary.

## Safety and scientific boundaries

- By default, proposal payloads are data and are not executed; only an
  explicitly configured commit-transform callback consumes them.
- Evidence references are provenance pointers, not proof of truth.
- Researcher review is an explicit gate, not an automated truth detector.
- A successful commit means the configured statistical gates passed under
  their assumptions; it does not establish generalization, causality, or
  scientific novelty.
- The default confidence bounds use a normal approximation and require
  additional calibration for small, dependent, heavy-tailed, or shifted data.
- RID is a research orchestrator, not an autonomous self-modifying AI.


## Optional cumulative retention budget

A fixed-reference ledger can be enabled on the framework used by the pipeline:

```python
from rid import RIDFramework, RIDPipeline

framework = RIDFramework(
    {"knowledge_version": "initial"},
    cumulative_retention_budget=0.05,
    retention_reference_id="old-tasks-v1",
)
rid = RIDPipeline({"knowledge_version": "initial"}, framework=framework)
```

Every committed update records its supplied old-task-damage upper bound.
The caller must measure every update against the same fixed old-task
reference. Bounds must be valid simultaneously across the sequence for the
sum to bound cumulative risk. The built-in normal approximation is not a
time-uniform confidence sequence. This ledger is an arithmetic commit gate,
not a statistical certification. See
[decision audit and retention](../research/DECISION_AUDIT_AND_RETENTION.md).


## Sequentially controlled PostgreSQL commits

For repeated adaptive updates that require time-uniform validation, use RIDFramework.evaluate_and_apply_sequential with PostgresKnowledgeStore and Hoeffding bounds. The API requires a strict evaluator/configuration digest, unique validation-source ID, and complete validation-unit manifest before the validation callback is opened. The source and all declared unit IDs are consumed atomically at reservation, and one familywise alpha/evaluator identity is frozen across rounds. The callback must return exactly the predeclared IDs. A passing evaluation is recomputed from raw observations at the commit boundary before the knowledge version and round status are atomically committed. Failed or interrupted rounds abstain and their source is not reusable. See [durable sequential validation protocol](../mathematics/DURABLE_SEQUENTIAL_VALIDATION_PROTOCOL.md).

This does not prove independence, holdout freshness, target-population validity, or correctness of the caller-supplied evaluator digest. It is a PostgreSQL transactional enforcement mechanism, not a consensus or high-availability guarantee.
