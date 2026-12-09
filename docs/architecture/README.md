# RID architecture and current implementation

RID (Recursive Intelligence Development) is an experimental, evaluator-driven
research framework for testing whether controlled structural changes improve
future-task learning while preserving previously learned capabilities.

The core coordinator does not invent task results or execute candidate payloads.
A host application supplies the evaluator, data partitions, and candidate
representations. The five modules have callable interfaces and a guarded
integration path, but their independent scientific validation is incomplete.

## Research execution loop

1. **SDPE — hypothesis registration.** Register a structural hypothesis with
   evidence references. A reference is a provenance pointer, not proof.
2. **Researcher review.** A hypothesis must pass explicit human review before
   entering candidate evaluation.
3. **ASSE/SFS — proposal and evaluation.** Rank candidate proposals and evaluate
   paired future-task gains and old-task retention damage using caller-supplied
   discovery episodes.
4. **Independent validation gate.** Evaluate the selected proposal on a separate
   validation set. A failed or inconclusive gate abstains.
5. **LKR — guarded state commit.** Commit only accepted changes to a versioned
   in-memory or SQLite store. Earlier versions remain available for rollback.
6. **CKEE — scenario comparison.** Compare measured or simulated scenarios as
   descriptive evidence; do not interpret the difference as causal without a
   valid causal design.
7. **FLIS — interaction analysis.** Compute exact finite-set Möbius interactions
   from complete coalition measurements, or use the second-order
   gradient/Hessian approximation with a caller-supplied uniform
   third-derivative bound. The approximation's deterministic error interval is
   valid only if that bound is valid over the full intervention cube.

## Public API example

```python
from rid import RIDFramework
from rid.sfs import Candidate

framework = RIDFramework(
    {"knowledge_items": 3},
    retention_budget=0.1,
)
candidate = Candidate("candidate-1", "evaluate a possible relation")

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

run = framework.evaluate_and_apply_validated(
    [candidate],
    discovery_evaluator,
    validation_evaluator,
)
```

The sample values are illustrative only. Real discovery and validation
episodes must be genuinely independent, use predeclared sampling units, and
keep query labels out of proposal generation and tuning.

## Current implementation boundaries

- Candidate payloads are recorded as metadata; the engine does not execute them.
- The statistical decision bounds use normal approximations. They are not
  distribution-free guarantees and require calibration for dependent,
  heavy-tailed, small, or shifted samples.
- The few-shot transfer theorem is a conditional stability result for
  regularized linear-readout adaptation. It does not prove query generalization,
  deep-GNN stability, RID utility, or novelty.
- The GCN/GAT and OGB MolHIV workflows are software/pipeline checks. The
  one-seed/one-epoch OGB run is not confirmatory performance evidence.
- SQLite has automated tests for concurrent writers, injected transaction
  failure, and process-exit recovery. Broader production operations,
  multi-process contention, disk/I/O failures, backup/restore drills, and
  external reliability review remain open.
- GOOD-PCBA and OGB MolHIV are retired from active research and release
  validation because source-specific rights are unresolved. Dataset-specific
  adapters, loaders, runners, tests, workflows, and stale trigger files have
  been removed from the active source tree. Historical protocol documents and
  Git history remain for provenance only; no dataset access or experiments are
  permitted under the current project decision.
- RID is a research framework, not a production autonomous intelligence
  system. It has not been shown to outperform established AI frameworks.

## Scientific and governance boundaries

- Every claim must be tied to an artifact, test, proof, or experiment.
- A successful CI run establishes software behavior for the tested cases, not
  scientific validity.
- Human review is a gate, not an automated truth detector.
- Structural changes must remain inspectable, versioned, and reversible.
- High-impact, irreversible, privacy-sensitive, or externally consequential
  changes require human approval and controls outside ordinary self-modification
  pathways.
