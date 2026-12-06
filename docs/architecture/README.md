# RELAVECT architecture and current implementation

RELAVECT is an experimental, evaluator-driven research loop. The current Python
prototype is intentionally explicit: it does not invent task results, train a
model, or execute a candidate payload without an application-provided evaluator.

## Execution loop

1. **ASSE — proposal ranking:** order candidate evaluations by acceptance and
   conservative net gain.
2. **SFS — structural evaluation:** consume paired future-task gain and old-task
   damage observations; calculate means, standard errors, and normal-approximation
   lower/upper bounds. At least two paired observations are required; the engine
   applies a Bonferroni correction across both decision bounds and all submitted
   candidates. These are still normal-approximation bounds, not distribution-free guarantees.
3. **Decision gate:** require a positive future-gain lower bound, old-task damage
   upper bound within the retention budget, and positive conservative net gain.
4. **LKR — version control:** apply an accepted metadata patch to a new version; retain earlier versions and
   permit rollback. Both an in-memory reference store and a checksummed SQLite
   WAL adapter are available.
5. **SDPE — hypothesis registry:** store hypotheses with evidence references and
   explicit researcher review. Registration does not imply truth.
6. **CKEE — scenario comparison:** compare measured or simulated outcomes while
   explicitly labelling the comparison descriptive, not causal.
7. **FLIS — interaction analysis:** calculate exact finite-set Möbius interactions
   and optional exact order variance from complete coalition measurements.

## API sketch

```python
from rid import RELAVECTFramework
from rid.sfs import Candidate

framework = RELAVECTFramework({"knowledge_items": 3}, retention_budget=0.1)
candidate = Candidate("candidate-1", "evaluate a possible relation")

def evaluator(candidate):
    # Return task-level paired measurements from the host application.
    return {
        "future_gains": [0.2, 0.3, 0.25],
        "old_task_damages": [0.01, 0.02, 0.01],
    }

run = framework.evaluate_and_apply([candidate], evaluator)
```

The sample values above are illustrative. In real experiments, future tasks and
retention tasks must be held out appropriately, task-level dependence must be
accounted for, and confidence procedures must match the sampling design.

## Safety and scientific boundaries

- Candidate payloads are recorded as metadata; the engine does not execute them.
- The in-memory LKR store is not crash-durable. The SQLite adapter uses WAL,
  FULL synchronous commits, checksums, and backup support, but still needs
  concurrent-writer and fault-injection validation before production use.
- Normal-approximation intervals can be miscalibrated for small, heavy-tailed,
  or dependent samples.
- The synthetic benchmark is a policy simulation, not a trained-model benchmark.
- A supported hypothesis means a researcher marked it supported; RELAVECT does not
  independently establish scientific truth.
- Scenario differences are not causal effects without an appropriate causal design.
- These modules are research components, not a production autonomous system.
