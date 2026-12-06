# RELAVECT — Structural Intelligence Framework

**Understand relationships. Evolve intelligence.**

RELAVECT is an experimental research framework exploring whether structured knowledge
representations can be evaluated and reorganized to improve learning on future,
previously unseen tasks while controlling retention risk, uncertainty, and cost.

> **Current status: v0.3.0a1 pre-release research prototype.** The package has callable
> interfaces for all five modules, an integrated evaluator-driven loop, exact
> finite-set FLIS analysis, and reproducible synthetic and few-shot GNN benchmarks. It is not a production
> autonomous intelligence system, and it has not been shown to outperform
> established AI frameworks.

## Research objective

RELAVECT focuses on future-task learning rather than only current training loss.
Its central research question is whether a structural change improves adaptation
on held-out tasks without damaging previously learned capabilities.

## Five-module architecture

| Module | Full name | Current implementation |
|---|---|---|
| ASSE | Autonomous Structural Self-Evolution | Candidate evaluation ranking |
| SDPE | Scientific Discovery Possibility Engine | Evidence-linked hypothesis registry with explicit researcher review |
| SFS | Structural Future Simulator | Sample-based future-gain and retention evaluation |
| LKR | Lifelong Knowledge Reorganization | In-memory and checksummed SQLite WAL version stores with guarded updates and rollback |
| CKEE | Counterfactual Knowledge Evolution Engine | Descriptive comparison of labelled scenarios |

These are minimal functional research components, not autonomous agents. FLIS
(Future Learning Interaction Signature) provides exact finite-set interaction
analysis through Möbius inversion and optional order-variance computation.

## Integrated API

The application supplies paired future-task gain and old-task damage samples.
RELAVECT calculates approximate confidence bounds, ranks proposals, and commits only
a candidate that passes the configured gates.

```python
from relavect import RIDFramework
from relavect.sfs import Candidate

rid = RIDFramework({"knowledge_items": 3}, retention_budget=0.10)
candidate = Candidate(
    "add-relation",
    "Test a candidate relation",
    payload="edge:a-b",
)

# Illustrative samples only; real experiments must use disjoint episodes.
def discovery_evaluator(candidate):
    return {
        "future_gains": [0.40, 0.50, 0.45, 0.48],
        "old_task_damages": [0.01, 0.02, 0.01, 0.015],
    }

def validation_evaluator(candidate):
    return {
        "future_gains": [0.38, 0.47, 0.44, 0.46],
        "old_task_damages": [0.01, 0.015, 0.02, 0.01],
    }

run = rid.evaluate_and_apply_validated(
    [candidate], discovery_evaluator, validation_evaluator
)
print(run.selected, run.committed_version)
```

RELAVECT does not fabricate evaluation data or execute candidate payloads. The
example values above are not experimental results.

## Five-module research pipeline

The `RIDPipeline` coordinator connects the initial module implementations:
register an evidence-referenced SDPE hypothesis, require explicit researcher
review, evaluate candidates through ASSE/SFS, validate the selected candidate
on caller-supplied independent episodes, and commit accepted state through LKR.
CKEE scenario comparisons remain descriptive rather than causal.

```python
from relavect import Candidate, Hypothesis, RIDPipeline

rid = RIDPipeline({"knowledge_version": "initial"})
rid.register_proposal(
    Candidate("relation-01", "test a structural relation"),
    Hypothesis("hypothesis-01", "the relation improves future-task utility"),
    evidence_refs=["experiment:run-17"],
)
rid.review_hypothesis(
    "hypothesis-01", accepted=True, note="Reviewed by researcher"
)

def evaluator(_candidate):
    return {
        "future_gains": [0.20, 0.24, 0.22, 0.21],
        "old_task_damages": [0.01, 0.00, 0.01, 0.02],
    }

# Illustrative only: real discovery and validation episodes must be disjoint.
run = rid.run_validated(evaluator, evaluator)
```

The API cannot verify evidence truth or prove that evaluation sets are
independent. See [integrated pipeline documentation](docs/architecture/PIPELINE.md).

## Public Python API

RELAVECT provides the canonical `relavect` Python import namespace. The former `rid` namespace remains as a compatibility layer, and existing `RIDFramework`/`RIDPipeline` API names are preserved. The distribution name remains `rid-framework` for this migration because PyPI availability of the new distribution name has not been authoritatively confirmed.

RELAVECT is distributed as one package, `rid-framework`, with optional `dev`, `gnn`, and `ogb` extras. The five modules share one core framework and should remain version-aligned rather than becoming independently versioned packages. Common components are available from `relavect.api`:

```python
from relavect.api import (
    Candidate,
    RIDFramework,
    SQLiteKnowledgeStore,
    Hypothesis,
    HypothesisRegistry,
    ScenarioOutcome,
    compare_scenarios,
    compute_flis,
)
```

See [Python packaging and installation](docs/architecture/PACKAGING.md) for the package boundaries and install commands. Optional GNN dependencies are not required for importing the core API.

## Install and run

Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
python -m rid.benchmarks.synthetic --seeds 20
```

The optional deep GCN/GAT laboratory is separate from the lightweight core install:

```bash
python -m pip install -e ".[gnn]"
rid-gnn-lab --seeds 3 --epochs 20
```

The optional OGB MolHIV experiment downloads the public OGB dataset on first run:

```bash
python -m pip install -e ".[ogb]"
rid-ogb-molhiv --seeds 3 --epochs 20
```

It uses the official scaffold validation/test splits and archives run-level CSV/JSON evidence. The internal RELAVECT gate is confined to the official training partition. See the [OGB experiment protocol](docs/research/gnn-gat-lab-protocol.md). The real-data workflow is manual and must be run before claiming a real-data result.

For paired graph outcomes with dependent observations, use the [cluster-aware inference helper](docs/research/CLUSTER_AWARE_INFERENCE.md). The [preregistration template](docs/research/EXPERIMENT_PREREGISTRATION_TEMPLATE.md) must be completed and frozen before any future confirmatory test is accessed. The [second-dataset assessment](docs/research/second-dataset-assessment.md) selects OGB PPA as a candidate and records the species-split requirements; no PPA adapter or experiment is claimed complete. The [PPA species-metadata gate](docs/research/ppa-species-metadata-gate.md) documents why a verified graph-to-species mapping is required before a species-disjoint experiment can run. Neither helper is a substitute for validating the statistical design.

See [the GCN/GAT lab protocol](docs/research/gnn-gat-lab-protocol.md) for the synthetic smoke test and real-data experiment design. Neither is evidence of RELAVECT superiority until independent analysis supports that conclusion.

## Package and releases

RELAVECT uses a standard `pyproject.toml` package build and produces both a wheel
and source distribution. Current source checkout install:

```bash
python -m pip install .
```

After a release is published, the intended installs are:

```bash
python -m pip install --pre rid-framework
python -m pip install --pre "rid-framework[gnn]"
python -m pip install --pre "rid-framework[ogb]"
```

Version `0.3.0a1` is a pre-release candidate, not yet a published PyPI
release. See [CHANGELOG](CHANGELOG.md), [release checklist](RELEASE_CHECKLIST.md),
and [package build workflow](.github/workflows/package.yml).

The benchmark writes `runs.csv`, `summary.csv`, and `results.json` into
`benchmark-results/`.

## Benchmark status

The latest verified core workflow completed the automated test suite and the
synthetic benchmark suite. The optional GCN/GAT workflow passed its model smoke
tests and executed the synthetic few-shot runner on CPU. The OGB MolHIV adapter has now completed a one-seed/one-epoch real-data smoke
run; RELAVECT abstained for both GCN and GAT. The official OGB test split is recorded
as exposed and is not a future confirmatory holdout. The Python package build,
Twine metadata check, isolated wheel installation, and release automation are
verified on the research branch; the public release still requires PyPI
Trusted Publishing setup and a version tag.
The GNN experiment checks the conditional parameter-stability bounds and compares
continuous and discrete graph propagation under balanced teacher-task modes. Its
results show that performance depends on the task generator; neither representation
wins universally. Results are retained as a workflow artifact.

Read [the synthetic policy benchmark report](docs/research/benchmark-report.md), [the few-shot GNN benchmark report](docs/research/gnn-fewshot-report.md), [the few-shot transfer theorem audit](docs/research/few-shot-transfer-theorem.md), and [the validation and release gates](docs/research/VALIDATION_AND_RELEASE_GATES.md). The current
conservative policy abstains frequently and did not outperform the no-change
baseline on average. This negative result is part of the research record, not
something to hide. The benchmark is synthetic and is not a comparison with
trained foundation models or established AI frameworks.

[View GitHub Actions](https://github.com/abeezfaulad/relavect/actions)

## Mathematical and research foundations

- Knowledge structures and relationships.
- Future-task and few-shot transfer evaluation.
- FLIS interaction analysis and gradient/Hessian approximation.
- Continuous-to-discrete transfer conditions.
- Retention-aware, uncertainty-aware structural evolution.
- Reproducible experiments, held-out tasks, and explicit failure reporting.

Mathematical results are conditional on their stated assumptions. They require
independent review before being treated as publication-ready results or novel
contributions.

## Safety and governance principles

1. **Human priority:** autonomy never outranks human safety, rights, or control.
2. **Legal compliance:** respect applicable law and third-party rights.
3. **User control:** make structural changes inspectable and reversible where possible.
4. **Privacy and security:** minimize data collection and restrict access.
5. **Controlled evolution:** prohibit unrestricted self-modification; require validation.
6. **Honesty and reliability:** distinguish measurements, assumptions, hypotheses, and speculation.
7. **Human oversight and fail-safe:** provide abstention, rollback, and shutdown paths.
8. **Accountability and integrity:** preserve provenance, version history, and audit records.

These are design principles, not a guarantee of absolute safety or legal
compliance. Governance controls should be enforced outside ordinary
self-modification pathways.

## Roadmap

- [x] Establish the initial mathematical research direction.
- [x] Formulate FLIS and conditional transfer/retention theorem directions.
- [x] Implement exact finite-set FLIS analysis.
- [x] Implement minimal interfaces for all five modules.
- [x] Integrate an evaluator-driven RELAVECT research loop.
- [x] Add a two-stage discovery/validation API that commits only after the validation gate passes (automated tests verified in CI).
- [x] Implement and execute the first synthetic benchmark.
- [x] Formalize the conditional few-shot representation-stability theorem and add a numerical audit protocol.
- [x] Add a one-layer message-passing few-shot GNN benchmark comparing continuous and discrete graph representations.
- [ ] Improve conservative-policy power without increasing false admissions.
- [x] Add an optional two-layer GCN/GAT synthetic few-shot lab with a RELAVECT discovery/validation adapter.
- [x] Run and archive the optional GCN/GAT synthetic workflow.
- [x] Implement the OGB MolHIV official-scaffold-split experiment adapter and manual workflow.
- [x] Execute the OGB MolHIV one-seed/one-epoch pipeline smoke test and archive the result (not confirmatory evidence).
- [ ] Run a preregistered multi-seed real-data experiment using a fresh independent test source.
- [ ] Extend the GCN/GAT lab to a second independent graph-level dataset.
- [x] Add a checksummed SQLite WAL persistence adapter with backup and rollback.
- [ ] Validate concurrent writers, crash recovery under fault injection, and production database operations.
- [x] Add a cluster-bootstrap paired-inference helper with Bonferroni-adjusted intervals and tests; validate coverage for the eventual study design before confirmatory use.
- [x] Add a preregistration template for a future independent graph-transfer experiment.
- [x] Prepare package metadata, optional extras, console entry points, citation metadata, changelog, and tag-triggered release automation.
- [ ] Verify package build on CI, confirm PyPI project-name availability, configure Trusted Publishing, and publish the first release.
- [ ] Validate each module independently and obtain external mathematical review.
- [ ] Complete security, performance, and production-readiness audits.

## Repository layout

- `src/relavect/` — canonical Python import facade; `src/rid/` — compatibility implementation and legacy imports.
- `docs/` — architecture, mathematics, research, and governance.
- `benchmarks/` — benchmark protocol.
- `experiments/` — experiment records.
- `tests/` — automated tests.
- `examples/` — usage examples.

## Contributing

Prioritize mathematical precision, clear assumptions, reproducible experiments,
tests, and honest reporting. Do not describe a proposed capability as
implemented or a hypothesis as proven.

## License

Apache License 2.0. See [LICENSE](LICENSE).
