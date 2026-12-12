## Public Python API

### Train a first RID neural network

The backend-neutral factory is available as `from rid import create_model`; built-in backends are `numpy` and optional `torch` (registered when PyTorch is installed). Third-party backends can register through `rid.nn.register_backend`.

The optional `ridpy[nn]` extra provides a NumPy MLP; `ridpy[torch]` provides a PyTorch MLP using autograd and CPU/CUDA when available. Both support classification, regression, mini-batch SGD, prediction, evaluation, persistence, portable model-state transfer, and exact FLIS analysis over model-state interventions. Install either backend with:

```bash
python -m pip install "ridpy[nn]"  # NumPy backend
python -m pip install "ridpy[torch]"  # PyTorch backend
```

See the [RID AI Engine v0.1 scope and limitations](docs/architecture/AI_ENGINE_V0_1.md) and run `python examples/rid_mlp_quickstart.py` for a working example. These are early MLP backends, not a PyTorch/TensorFlow replacement and not yet evidence of RID-specific learning advantages.

# RID — Structural Intelligence Framework

**Understand relationships. Evolve intelligence.**

RID is an experimental research framework exploring whether structured knowledge
representations can be evaluated and reorganized to improve learning on future,
previously unseen tasks while controlling retention risk, uncertainty, and cost.

> **RIDPy V2 — experimental software integration; stable publication is not authorised.** Last code-bearing main commit before PR #199's documentation-only status refresh: `ab5e8e0f86f679928da5d90121dd34d2f92e7aff32cc253b2560f2ab83624eef`. Merged: #173 (FLIS subnormal fix), #175 (one-shot task-wise retention), #180 (Rust canonical JSON dependency), #183 (fresh-validation task-wise gate and FLIS rounding), #186 (exact approved-release-SHA publisher guard), #188 (release status reconciliation), #190 (query-custodian client contract and S1 sign-convention correction), #192 (sequential/one-shot extreme-alpha hardening), #194 (custodian protocol exports), #196 (power-planner and paired-cluster extreme-alpha hardening), and #198 (runner-level compute budgets and usage records). Per-task retention remains supported in one-shot evaluation paths. The durable sequential SQLite API explicitly rejects per-task configurations before validation or reservation; this is an intentional RIDPy V2 limitation, not an aggregate-only fallback. The extension is deferred under [issue #176](https://github.com/abeezfaulad/Recursive-Intelligence-Development/issues/176). PR #159 remains a separate draft research branch. No `v2.0.0` tag or stable GitHub/PyPI release is authorised. The `main` branch ruleset is active and has been inspected: pull requests, zero required approving reviews (a documented solo-maintainer policy), no latest-push approval requirement, conversation resolution, strict required checks (`Core tests (Python 3.10)`, `Core tests (Python 3.11)`, `Core tests (Python 3.12)`, `Core tests (Python 3.13)`, `benchmark-and-test`, `optional-gnn-smoke`, and `package`), and deletion/force-push blocking are enabled. Bypass actors are empty. An active `refs/tags/v*` ruleset blocks tag updates and deletion with zero bypass actors; tag creation is permitted. No independent human review is recorded; maintainer self-review and passing CI are not independent review. The exact release SHA secret, protected `pypi` environment, and Trusted Publisher configuration still require owner verification. S1–S6 remain NOT PASSED and general FLIS F-13 remains open. Do not claim scientific superiority, production readiness, or validated autonomous intelligence.

## Research objective

RID focuses on future-task learning rather than only current training loss.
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

These are minimal functional research components, not autonomous agents.
Their names describe the intended research direction, not capabilities already
demonstrated by the current implementation: ASSE ranks caller-supplied
evaluations; SDPE stores evidence-reference strings and human review decisions
but does not authenticate or verify evidence; SFS evaluates caller-supplied
samples and does not simulate future tasks; LKR provides local versioned state
and rollback rather than a complete lifelong-learning algorithm; and CKEE
compares labelled scenario utilities descriptively, not causally. The integrated
pipeline is an evaluator-driven research workflow, not an autonomous learning
architecture. FLIS (Future Learning Interaction Signature) provides exact
finite-set interaction analysis through Möbius inversion and optional
order-variance computation.

## Integrated API

The application supplies paired future-task gain and old-task damage samples.
RID supports normal-approximation confidence bounds by default and an optional
finite-sample Hoeffding mode for independently sampled outcomes with valid
caller-declared deterministic ranges. It ranks proposals and commits only a
candidate that passes the configured gates.

```python
from rid import RIDFramework
from rid.sfs import Candidate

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

RID does not fabricate evaluation data or execute candidate payloads. The
example values above are not experimental results.

## Five-module research pipeline

The `RIDPipeline` coordinator connects the initial module implementations:
register an evidence-referenced SDPE hypothesis, require explicit researcher
review, evaluate candidates through ASSE/SFS, validate the selected candidate
on caller-supplied independent episodes, and commit accepted state through LKR.
CKEE scenario comparisons remain descriptive rather than causal.

```python
from rid import Candidate, Hypothesis, RIDPipeline

rid = RIDPipeline({"knowledge_version": "initial"})
rid.register_proposal(
    Candidate("relation-01", "test a structural relation"),
    Hypothesis("hypothesis-01", "the relation improves future-task utility"),
    evidence_refs=["experiment:run-17"],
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

# Illustrative only: use genuinely independent episodes and freeze validation data.
run = rid.run_validated(discovery_evaluator, validation_evaluator)
print(run.engine_run.committed_version)
```

The API cannot verify evidence truth or prove that evaluation sets are
independent. See [integrated pipeline documentation](docs/architecture/PIPELINE.md).

## Decision auditing, cumulative retention, and reproducibility

RID exposes decision-explanation and FLIS-approximation audit helpers:
`explain_candidate_evaluation` checks that a recorded decision agrees with
the supplied per-update policy, while `audit_flis_approximation` recomputes
the stated Taylor remainder formula. The separate
`binary_logistic_affine_third_derivative_bound` helper derives a uniform bound
for affine-logit binary logistic loss only. Neither the audit helper nor that
narrow certificate establishes statistical coverage, certifies caller-supplied
baseline gradient/Hessian values, or proves bounds for arbitrary neural/GNN or
multiclass objectives.

An optional fixed-reference cumulative retention ledger can be enabled with
`cumulative_retention_budget` and `retention_reference_id` on
`RIDFramework`. It prevents commits whose accumulated supplied damage
upper bounds exceed the configured budget. This is conditional on every
upper bound being valid and measured against the same fixed old-task
reference. The normal-approximation evaluator is asymptotic; the optional
Hoeffding evaluator requires independent, identically distributed outcomes
inside valid deterministic ranges. The one-shot RIDFramework modes do not provide time-uniform statistical
coverage across repeated adaptive rounds. For a durable local commit protocol,
use RIDFramework.evaluate_and_apply_sequential with SQLiteKnowledgeStore:
it atomically reserves the source and a caller-declared unit manifest before
validation, freezes one familywise alpha and evaluator identity across rounds,
and recomputes the sequential decision at commit from raw observations. Its
statistical guarantee still depends on genuinely fresh independent bounded
sampling and a correctly identified evaluator; IDs and caller-supplied digests
do not prove those scientific assumptions. The standalone sequential_hoeffding_bounds
helper remains available for calculations without commit enforcement. See
[durable sequential validation](docs/mathematics/DURABLE_SEQUENTIAL_VALIDATION_PROTOCOL.md)
and [bounded inference](docs/research/BOUNDED_INFERENCE.md).
The `rid-record-run` command creates write-once manifests of the code
revision, seed, configuration/data hashes, and software environment.
See [decision auditing and retention](docs/research/DECISION_AUDIT_AND_RETENTION.md)
and [experiment reproducibility](docs/research/REPRODUCIBILITY.md).


RID provides the canonical `rid` Python import namespace. The public API exposes the names listed in `rid.api.__all__` from the canonical `rid` namespace. The PyPI distribution name is `ridpy`; install it with `pip install ridpy`. See the [v1 API compatibility policy](docs/architecture/API_COMPATIBILITY.md). The previously published `relavect` distribution remains separate and unchanged.

RID is distributed as one package, `ridpy`, with optional `dev`, `structural`, `gnn`, `nn`, and `torch` extras. There is no supported `[ogb]` extra. OGB data access is not part of the current supported release path because source-specific data rights and S1 preregistration have not been verified. The five modules share one core framework and should remain version-aligned rather than becoming independently versioned packages. Common components are available from `rid.api`:

```python
from rid.api import (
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

See [Python packaging and installation](docs/architecture/PACKAGING.md) for the package boundaries and install commands, [the V2 migration guide](docs/release/V2_MIGRATION.md) for changes from RIDPy 1.x, and [the protected V2 publication runbook](docs/release/V2_PUBLISH_RUNBOOK.md) for the guarded release procedure. Optional GNN dependencies are not required for importing the core API.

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

**OGB MolHIV data experiments are currently disabled and are not an approved RID benchmark.** Upstream source-specific data rights have not been independently verified and S1 has not passed. The OGB data workflow, manual dispatch, package extra, and console entry point are removed from the V2 integration branch. Do not download or run the real-data experiment or report its historical smoke output as evidence. The historical protocol remains in [the OGB experiment design](docs/research/gnn-gat-lab-protocol.md).

For paired graph outcomes with dependent observations, use the [cluster-aware inference helper](docs/research/CLUSTER_AWARE_INFERENCE.md). The [preregistration template](docs/research/EXPERIMENT_PREREGISTRATION_TEMPLATE.md) must be completed and frozen before any future confirmatory test is accessed; a write-once SHA-256/revision manifest helper is available through `rid-freeze-protocol`. **GOOD-PCBA is retired** from active RID research and release validation: 128 PubChem assay source terms remain unresolved, and the linked dataset licence text was not independently inspectable. Its prior preflight and CPU smoke are historical engineering checks only; do not run new experiments or reuse their metrics. Dataset-specific GOOD-PCBA/OGB Python adapters, loaders, runners, tests, workflows, and obsolete trigger files have been removed from the active source tree; historical documentation and Git history remain for provenance only. See the [licensing and dataset-use policy](docs/LICENSING_AND_DATA_POLICY.md). The [PPA species-metadata gate](docs/research/ppa-species-metadata-gate.md) retains the earlier OGB PPA blocker because per-graph species metadata was not verified. Neither assessment is a substitute for validating the statistical design.

See [the GCN/GAT lab protocol](docs/research/gnn-gat-lab-protocol.md) for the synthetic smoke test and real-data experiment design. Neither is evidence of RID superiority until independent analysis supports that conclusion.

## Package and releases

RID uses a standard `pyproject.toml` package build and produces both a wheel
and source distribution. Current source checkout install:

```bash
python -m pip install .
```

Install the latest stable release from public PyPI without pinning a version:

```bash
pip install ridpy
```

Optional graph-learning extra:

```bash
pip install "ridpy[gnn]"
```

The `[ogb]` extra and `rid-ogb-molhiv` entry point are intentionally absent from the V2 integration candidate because data rights remain unverified. Pip selects the latest stable release by default; a version pin or `--pre` is not needed for normal installation. The `relavect` distribution is a separate historical project and remains unchanged. See [CHANGELOG](CHANGELOG.md), [release checklist](RELEASE_CHECKLIST.md),
[the v1.0.0 software release plan](docs/V1_RELEASE_PLAN.md), and [package build workflow](.github/workflows/package.yml).

The benchmark writes `runs.csv`, `summary.csv`, and `results.json` into
`benchmark-results/`.

The corrected exploratory policy simulator is available separately as
`python -m rid.benchmarks.synthetic_v2 --seeds 100`; it writes to
`benchmark-results-v2/`. The adaptive-FLIS update adds observable cost
estimates and a singleton-plus-pair policy. A separate optional PyTorch
experiment trains a DeepSets-style interaction scorer on disjoint synthetic
training episodes and evaluates on held-out test seeds:

```bash
python -m pip install -e ".[torch]"
python -m rid.benchmarks.synthetic_v2_neural --train-seeds 100 --validation-seeds 40 --test-seeds 100
```

This neural experiment is synthetic research, not evidence of real-world
transfer or superiority. See
[adaptive FLIS and neural scorer](docs/research/ADAPTIVE_FLIS_AND_NEURAL_SCORER.md)
and the [v2 protocol](docs/research/SYNTHETIC_BENCHMARK_V2_PROTOCOL.md).


The simulator matches target support/validation/query distributions, estimates
retention and cost from independent noisy observations, and reports coverage
plus conditional false-admission. It is exploratory, not confirmatory.

## Benchmark status

The v1.0.0 tag workflow and public-PyPI installation checks are historical software-release evidence. The prior OGB one-seed/one-epoch smoke was non-confirmatory and OGB data use is now disabled pending source-rights review and S1 preregistration. GOOD-PCBA preflight/CPU-smoke checks are also historical and the benchmark is retired. None of these runs establish scientific superiority or confirmatory real-data transfer. Passing software CI does not establish scientific superiority. The v1.0.0 exact release wheel passed its then-current base and optional-extra installation checks; those historical checks do not authorize current OGB or GOOD-PCBA data use.
The GNN experiment checks the conditional parameter-stability bounds and compares
continuous and discrete graph propagation under balanced teacher-task modes. Its
results show that performance depends on the task generator; neither representation
wins universally. Results are retained as a workflow artifact.

Read [the synthetic policy benchmark report](docs/research/benchmark-report.md), [the few-shot GNN benchmark report](docs/research/gnn-fewshot-report.md), [the few-shot transfer theorem audit](docs/research/few-shot-transfer-theorem.md), [the conditional transfer/FLIS guarantees](docs/research/RID_FEWSHOT_TRANSFER_GUARANTEE.md), [the interaction-based conditional improvement theorem](docs/research/RID_INTERACTION_IMPROVEMENT_THEOREM.md), and [the validation and release gates](docs/research/VALIDATION_AND_RELEASE_GATES.md). The current
conservative policy abstains frequently and did not outperform the no-change
baseline on average. The published 0.3.1a1 GNN extra predates the scikit-learn dependency required by the adapter; the 1.0.0 release included corrected metadata. This negative result is part of the research record, not
something to hide. The benchmark is synthetic and is not a comparison with
trained foundation models or established AI frameworks.

[View GitHub Actions](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions)

## M1–M6 implementation status

See the [M1–M6 engineering execution status](docs/research/M1_M6_EXECUTION_STATUS.md) for what is implemented, tested, smoke-validated, and still awaiting scientific or independent review. The separate [M1–M6 mathematical specification](docs/mathematics/M1_M6_FORMAL_SPECIFICATION.md) formalises the theorem milestones; the two documents use different numbering. The [repository stability status](docs/STABILITY_STATUS.md) separates the supported v1 software API from experimental internals and unfinished research claims.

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
- [x] Implement a second-order gradient/Hessian FLIS approximation with deterministic truncation bounds conditional on a caller-supplied uniform third-derivative bound.
- [x] Derive and implement a uniform third-derivative bound for affine-logit binary logistic loss from its intervention design matrix; general nonlinear/neural/GNN/multiclass objectives and baseline gradient/Hessian numerical-error certification remain open.
- [x] Implement minimal interfaces for all five modules.
- [x] Integrate an evaluator-driven RID research loop.
- [x] Add a two-stage discovery/validation API that commits only after the validation gate passes (automated tests verified in CI).
- [x] Implement and execute the first synthetic benchmark.
- [x] Formalize the conditional few-shot representation-stability theorem and add a numerical audit protocol.
- [x] Add a one-layer message-passing few-shot GNN benchmark comparing continuous and discrete graph representations.
- [x] Add sequential empirical-Bernstein bounds as a lower-variance alternative to Hoeffding; they can tighten low-variance decisions while preserving alpha-spending coverage under bounded, fresh, independent sampling assumptions (not a universal power improvement).
- [x] Add an optional two-layer GCN/GAT synthetic few-shot lab with a RID discovery/validation adapter.
- [x] Run and archive the optional GCN/GAT synthetic workflow.
- [x] (Historical) Implement the OGB MolHIV official-scaffold-split experiment adapter; real-data use is now disabled pending rights review.
- [x] (Historical, non-confirmatory) Execute an OGB MolHIV one-seed/one-epoch pipeline smoke; do not reuse as research evidence.
- [ ] Run a preregistered multi-seed real-data experiment using a fresh independent test source.
- [x] (Historical) Audit GOOD-PCBA; subsequently retired because source-specific rights remain unresolved.
- [x] (Historical engineering check only) Implement and execute the pinned GOOD-PCBA preflight; benchmark now retired, no further use.
- [x] (Historical engineering check only) Implement the masked multi-label adapter/loader and execute a one-epoch smoke; GOOD-PCBA is retired and its unresolved source terms prohibit further RID use.
- [x] (Historical) Extend the GCN/GAT lab to OGB MolHIV; real-data workflow is disabled pending rights review and preregistration.
- [x] Add a checksummed SQLite WAL persistence adapter with backup and rollback.
- [x] Add automated tests for concurrent SQLite writers, injected transaction failure, and process-exit recovery.
- [ ] Complete production database operations review, including multi-process contention, disk/I/O failure behavior, schema migrations, backup/restore drills, and external reliability review.
- [x] Add a cluster-bootstrap paired-inference helper with Bonferroni-adjusted intervals and tests; validate coverage for the eventual study design before confirmatory use.
- [x] Add a preregistration template and a write-once SHA-256/code-revision freeze-and-verify helper for future independent experiments.
- [x] Add an optional fixed-reference cumulative retention ledger that blocks commits exceeding the configured sum of supplied per-update upper bounds.
- [x] Add candidate decision explanations and FLIS approximation internal-consistency audits.
- [x] Add write-once run-provenance manifests for source revision, configuration/data hashes, seed, and environment metadata.
- [x] Implement time-uniform alpha-spending Hoeffding bounds for sequential fresh-validation rounds (`sequential_hoeffding_bounds`); the guarantee requires frozen pre-round candidates, fresh conditionally independent sampling units, and valid declared ranges.
- [x] Prepare package metadata, optional extras, console entry points, citation metadata, changelog, and tag-triggered release automation.
- [x] Verify package build on CI, configure PyPI Trusted Publishing, and publish RID `0.3.1a1` through the successful tag-triggered release workflow.
- [x] Verify clean public PyPI base installation, core import, and `rid-benchmark --help` in an isolated Python 3.11 environment.
- [ ] Verify public PyPI installation of optional `[gnn]` extra only; OGB extra is not distributed in the V2 candidate.
- [ ] Validate each module independently and obtain external mathematical review.
- [ ] Complete security, performance, and production-readiness audits.

## Repository layout

- `src/rid/` — canonical Python implementation and public import namespace.
- `docs/` — architecture, mathematics, research, and governance.
- `benchmarks/` — benchmark protocol.
- `experiments/` — experiment records.
- `tests/` — automated tests.
- `examples/` — usage examples.

## Contributing

Prioritize mathematical precision, clear assumptions, reproducible experiments,
tests, and honest reporting. Do not describe a proposed capability as
implemented or a hypothesis as proven.

## License and third-party data

RID's original software is licensed under the Apache License 2.0. See [LICENSE](LICENSE) and the [licensing and dataset-use policy](docs/LICENSING_AND_DATA_POLICY.md). This software license does not relicense or grant rights to third-party datasets. GOOD-PCBA is retired and not bundled; its source-specific terms remain unresolved. OGB MolHIV is also not approved for V2 data use because source-specific rights have not been verified.

## Few-shot regression adaptation (experimental)

RIDPy includes a dependency-free ridge baseline and a support/query task
evaluator. Each task gets a fresh estimator; fitting uses support data only,
and query data is used only for scoring.

```python
from rid import FewShotRegressionTask, evaluate_few_shot_regression

tasks = [FewShotRegressionTask(
    "task-1",
    support_features=[[0.0], [1.0], [2.0]],
    support_targets=[1.0, 3.0, 5.0],
    query_features=[[3.0], [4.0]],
    query_targets=[7.0, 9.0],
)]
result = evaluate_few_shot_regression(tasks)
print(result.mean_mse)
```

The reported across-task standard error is descriptive, not a confidence
certificate. Correct task sampling and support/query separation remain the
caller's responsibility. See
[the few-shot adaptation guide](docs/architecture/FEW_SHOT_ADAPTATION.md).


## RID research v2.1 (experimental research release)

**Published:** [RID Research v2.1.0 — Experimental](https://github.com/abeezfaulad/Recursive-Intelligence-Development/releases/tag/research-v2.1.0). The release includes the reproducibility evidence archive and is explicitly a prerelease.

The corrected v2.1 synthetic benchmark completed 500-seed classical and neural runs across seven scenarios. Raw CSV/JSON outputs, checksums, negative findings, and the conditional admission theorem are documented in the [v2.1 500-seed results report](docs/research/RID_V2_1_500_SEED_RESULTS.md). See the [release-readiness record](docs/research/RID_V2_RELEASE_READINESS.md).

The results do **not** show RID superiority: risk-adjusted-single has higher mean utility and coverage in the two shifted scenarios, while adaptive FLIS has lower coverage and often abstains entirely in stationary scenarios. The neural scorer uses privileged synthetic supervision and its predicted spread is not a calibrated confidence interval. These experiments do not prove real-world transfer or general safety.

**Versioning:** “RID research v2.1.0” labels the research protocol/results generation. The current source package metadata on `main` is `ridpy==2.0.0`, but that version has not been tagged or published; public PyPI remains at `ridpy==1.0.0` until the separately protected and explicitly authorised stable release.

## Multi-language direction

Python remains the research reference. Rust `rid-core` and TypeScript `@rid-ai/core` are 0.1.0 finite-set FLIS kernel prototypes. The V2 remediation branch adds common RFC 8785 JCS result/error wire adapters and byte-for-byte shared-fixture tests across Python, Rust, and TypeScript. This is finite-set FLIS interoperability only: these packages are not full ports of ASSE, SDPE, SFS, LKR, CKEE, or the neural training stack. See the [multi-language implementation plan](docs/architecture/MULTI_LANGUAGE_IMPLEMENTATION_PLAN.md).
