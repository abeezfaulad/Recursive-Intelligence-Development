# RID integrated pipeline

The initial five RID modules now have a single research-workflow coordinator,
`rid.RIDPipeline`. It is intentionally conservative and transparent.

## Lifecycle

1. **SDPE — register a hypothesis.** A proposal must carry at least one
   non-empty evidence reference. References are identifiers supplied by the
   caller; RID does not verify that a file, dataset, or result exists.
2. **ASSE/SFS — evaluate proposals.** Candidate ranking and sample-based
   future-gain / retention evaluation are delegated to the existing engine.
3. **Independent validation gate.** The selected candidate is evaluated once
   on caller-supplied validation episodes. A failed validation abstains.
4. **LKR — guarded state commit.** Only a candidate passing both gates is
   committed to the configured version store (in-memory or SQLite).
5. **CKEE — scenario comparison.** Available as an explicit descriptive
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

def evaluator(_candidate):
    return {
        "future_gains": [0.20, 0.24, 0.22, 0.21],
        "old_task_damages": [0.01, 0.00, 0.01, 0.02],
    }

run = rid.run_validated(evaluator, evaluator)
print(run.engine_run.committed_version)
```

The example intentionally uses the same function only to demonstrate API
shape. Real experiments must provide genuinely disjoint discovery and
validation samples, keep validation labels out of proposal generation and
tuning, and preregister the protocol. The software cannot prove those
independence conditions.

## Safety and scientific boundaries

- Proposal payloads are data; they are not executed.
- Evidence references are provenance pointers, not proof of truth.
- Hypotheses remain proposed unless a researcher explicitly reviews them.
- A successful commit means the configured statistical gates passed under
  their assumptions; it does not establish generalization, causality, or
  scientific novelty.
- The default confidence bounds use a normal approximation and require
  additional calibration for small, dependent, heavy-tailed, or shifted data.
- RIDPipeline is a research orchestrator, not an autonomous self-modifying AI.
