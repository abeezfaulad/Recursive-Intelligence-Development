# RID architecture and current implementation

RID (Recursive Intelligence Development) is an experimental, evaluator-driven
research framework for testing whether controlled structural changes improve
future-task learning while preserving previously learned capabilities.

The core coordinator does not invent task results or execute candidate payloads.
A host application supplies the evaluator, data partitions, and candidate
representations. The five modules have callable interfaces and a guarded
integration path, but their independent scientific validation is incomplete.

## Persistent LKR storage

The in-memory store is dependency-free. PostgreSQL is the only persistent runtime backend; install the optional `ridpy[postgres]` extra. Existing SQLite databases are imported using the [PostgreSQL LKR migration guide](LKR_POSTGRESQL_STORAGE.md). The adapter and its database-specific limits are described in [PostgreSQL LKR storage](LKR_POSTGRESQL_STORAGE.md).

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
   in-memory or PostgreSQL store. Earlier versions remain available for rollback.
6. **CKEE — scenario comparison.** Compare measured or simulated scenarios as
   descriptive evidence; do not interpret the difference as causal without a
   valid causal design.
7. **FLIS — interaction analysis.** Compute exact finite-set Möbius interactions
   from complete coalition measurements, or use the second-order
   gradient/Hessian approximation with a uniform third-derivative bound. For
   affine-logit binary logistic loss, `binary_logistic_affine_third_derivative_bound`
   derives a global bound from the intervention design matrix. Baseline
   gradient/Hessian values and their numerical errors remain caller
   responsibilities; general nonlinear/neural/multiclass objectives still
   require independently justified bounds. Any deterministic error interval is
   valid only when its derivative assumptions hold over the full intervention cube.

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
- The default statistical decision bounds use normal approximations. An
  optional Hoeffding mode provides finite-sample bounds only under independent,
  identically distributed observations inside valid caller-declared ranges;
  the implementation can check observed values against ranges but cannot prove
  independence or range validity. The one-shot `RIDFramework` modes do not supply time-uniform coverage
  across repeated adaptive rounds. A separate alpha-spending helper exists for
  sequential fresh-validation rounds and has stricter frozen-candidate and
  conditionally independent sampling requirements.
- The few-shot transfer theorem is a conditional stability result for
  regularized linear-readout adaptation. It does not prove query generalization,
  deep-GNN stability, RID utility, or novelty.
- The synthetic GCN/GAT workflow is an engineering/pipeline check. The
  historical one-seed/one-epoch OGB run was not confirmatory performance
  evidence; the OGB data workflow and package path have been removed from the
  V2 candidate, and OGB data use remains disabled pending a new rights decision.
- PostgreSQL has automated integration tests for concurrent writers, injected transaction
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
