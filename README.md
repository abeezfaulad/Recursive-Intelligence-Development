# RID — Recursive Intelligence Development

**Learn. Evolve. Discover.**

RID is an experimental research framework exploring how structured knowledge representations can be evaluated and reorganized to improve learning on future, previously unseen tasks.

> **Research status:** Experimental. The mathematical components are conditional results under stated assumptions; the software modules are scaffolding until implemented and independently validated. RID is not a production-ready autonomous intelligence system.

## Research objective

RID investigates whether changes to a knowledge structure can improve future-task learning while controlling uncertainty, computational cost, and damage to previously learned capabilities.

The central research question is not simply whether a change improves current training loss, but whether it improves adaptation and performance on held-out future tasks.

## Proposed architecture

The research architecture is organized into five candidate modules:

| Module | Name | Intended responsibility |
|---|---|---|
| ASSE | Autonomous Structural Self-Evolution | Propose and evaluate candidate changes to knowledge structure. |
| SDPE | Scientific Discovery Possibility Engine | Register testable hypotheses about possible relationships; never present unverified hypotheses as facts. |
| SFS | Structural Future Simulator | Estimate possible consequences of structural interventions before applying them. |
| LKR | Lifelong Knowledge Reorganization | Reorganize knowledge while measuring retention of prior capabilities. |
| CKEE | Counterfactual Knowledge Evolution Engine | Compare alternative structural histories and clearly label simulated counterfactuals. |

The repository now includes minimal callable research components for all five modules. They are experimental building blocks, not autonomous or production-grade implementations.


## Runnable research prototype (v0.2.0)

The Python package exposes an evaluator-driven loop. The application supplies
paired future-task gain and old-task damage observations; RID computes
normal-approximation bounds, ranks candidates, and commits only an accepted
candidate to an in-memory version store.

```python
from rid import RIDFramework
from rid.sfs import Candidate

rid = RIDFramework({"knowledge_items": 3}, retention_budget=0.10)
candidate = Candidate("add-relation", "Test a candidate relation", payload="edge:a-b")

def evaluate(candidate):
    # Replace these illustrative values with actual held-out task evaluations.
    return {
        "future_gains": [0.40, 0.50, 0.45],
        "old_task_damages": [0.01, 0.02, 0.01],
    }

run = rid.evaluate_and_apply([candidate], evaluate)
print(run.selected, run.committed_version)
```

The example values are illustrative only; they are not benchmark results.

### Implemented module interfaces

- **ASSE:** ranks candidate evaluations by acceptance and conservative net gain.
- **SDPE:** stores hypotheses, evidence references, and explicit researcher review.
- **SFS:** evaluates paired future-gain and old-task-damage samples with approximate bounds.
- **LKR:** keeps isolated in-memory knowledge versions and supports rollback.
- **CKEE:** compares labelled scenario outcomes without claiming causal identification.
- **Core:** exact finite-set FLIS analysis and candidate evaluation primitives.

### Known limitations

- The five modules are functional minimal interfaces, not autonomous AI agents.
- The LKR store is in-memory; it is not yet a production durable database adapter.
- Confidence bounds currently use a normal approximation and are not distribution-free.
- The engine requires an external evaluator and does not train a neural model itself.
- The benchmark is synthetic and cannot establish superiority over existing AI frameworks.
- Security, multi-user access control, large-scale performance, and independent
  scientific validation remain open work.

## Benchmark findings

The initial synthetic benchmark has been executed. It includes important negative results: the current conservative policy abstains too often and did not outperform the no-change baseline on average. Read the [full benchmark report](docs/research/benchmark-report.md) before interpreting the results.

## Development

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m rid.benchmarks.synthetic --seeds 20
```

## Core research concepts

- **Knowledge structures:** graphs and related representations of concepts and relationships.
- **Future-task evaluation:** measure adaptation on held-out tasks rather than relying only on training loss.
- **FLIS — Future Learning Interaction Signature:** a candidate analysis framework for measuring interactions and order sensitivity among structural interventions.
- **Continuous-to-discrete transfer:** derive conditions under which results for continuous graph representations transfer to discrete structures.
- **Controlled evolution:** evaluate expected future benefit against retention risk, cost, and uncertainty.
- **Reproducibility:** fixed seeds, explicit assumptions, baselines, held-out evaluation, and transparent failure reporting.

## Safety and governance principles

RID's development should follow these principles:

1. **Human priority:** the system serves legitimate human purposes; autonomy never outranks human safety, rights, or control.
2. **Legal compliance:** development and use must respect applicable law and third-party rights.
3. **User control:** structural changes must be inspectable, testable, and reversible where technically possible.
4. **Privacy and security:** minimize data collection, protect sensitive information, and restrict access.
5. **Controlled evolution:** no unrestricted self-modification; candidate changes pass independent validation gates.
6. **Honesty and reliability:** distinguish measured results, mathematical assumptions, hypotheses, and speculation.
7. **Human oversight and fail-safe:** provide abstention, rollback, and safe shutdown paths.
8. **Accountability and integrity:** preserve provenance, version history, and audit records.

These are design principles, not a guarantee of absolute safety or legal compliance. Governance controls should be enforced outside the ordinary self-modification pathway.

## Repository layout

- `src/rid/` — Python package and core interfaces.
- `docs/` — architecture, mathematics, research notes, and governance.
- `benchmarks/` — benchmark protocol and evaluation definitions.
- `experiments/` — reproducible experiment records.
- `tests/` — automated tests.
- `examples/` — minimal usage examples.

## Development

Python 3.10 or newer is targeted.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
```

The initial package is a scaffold. Benchmark results must not be reported until experiments have actually been run and their configurations, data splits, seeds, and outputs are recorded.

## Roadmap

- [x] Establish the initial mathematical research direction.
- [x] Formulate candidate FLIS definitions and approximation bounds.
- [x] Develop conditional transfer and retention theorem directions.
- [x] Define the five-module research architecture.
- [ ] Implement and validate the benchmark harness.
- [ ] Compare against random, greedy, gradient-based, FLIS, and no-change baselines.
- [ ] Test distribution shift, noisy observations, heavy tails, skew, and task dependence.
- [ ] Validate modules independently and report limitations.
- [ ] Publish a reproducible technical specification.

## Contributing

Contributions should prioritize mathematical precision, clear assumptions, reproducible experiments, tests, and honest reporting. Do not describe a proposed capability as implemented or a hypothesis as a proven result.

## License

RID is distributed under the Apache License 2.0. See [LICENSE](LICENSE).
