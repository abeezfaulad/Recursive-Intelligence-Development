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
   gates is committed to the configured version store (in-memory or SQLite).
6. **CKEE — scenario comparison.** Available as an explicit descriptive
   comparison. Its output is not a causal effect estimate.

## Minimal example

```python
from relavect import Candidate, Hypothesis, RIDPipeline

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
print(run.engine_run.committed_version)
```

Real experiments must provide genuinely disjoint discovery and validation
episodes, keep validation labels out of proposal generation and tuning, and
preregister the protocol. The software cannot prove those independence
conditions.

## Safety and scientific boundaries

- Proposal payloads are data; they are not executed.
- Evidence references are provenance pointers, not proof of truth.
- Researcher review is an explicit gate, not an automated truth detector.
- A successful commit means the configured statistical gates passed under
  their assumptions; it does not establish generalization, causality, or
  scientific novelty.
- The default confidence bounds use a normal approximation and require
  additional calibration for small, dependent, heavy-tailed, or shifted data.
- RID is a research orchestrator, not an autonomous self-modifying AI.
