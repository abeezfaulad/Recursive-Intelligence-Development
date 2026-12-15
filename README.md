# RID — Recursive Intelligence Development

**Beyond learning. Toward improving how intelligence learns.**

RID is a research programme for studying structural knowledge, adaptation, transfer, retention, and controlled improvement of learning processes. Its Python implementation is RIDPy (distribution name: `ridpy`; import namespace: `rid`).

## Current published PyPI release: RIDPy 1.0.0

PyPI currently publishes `ridpy==1.0.0`. The repository's root package metadata targets `2.0.0`, but that version is **not yet published**. The 2.0.0 source candidate remains subject to its software/release gates. A repository branch, tag, or pull request is not evidence of a PyPI publication; use the published release record when reporting installable versions.

Install the current published release:

```bash
python -m pip install --upgrade "ridpy==1.0.0"
```

RIDPy is an experimental research framework, not a validated scientific breakthrough, production AI platform, or autonomous self-improving system. Its research claims and limitations are described below and in the linked research records.

## What the RIDPy 2.0.0 source candidate contains

RIDPy V2 integrates five research modules into an evaluator-driven workflow:

| Module | Role |
|---|---|
| **ASSE** | Ranks candidate structural changes for evaluation. |
| **SDPE** | Maintains evidence-linked hypotheses and researcher review. |
| **SFS** | Evaluates candidate changes against future-task and retention criteria. |
| **LKR** | Stores versioned knowledge with guarded updates and rollback. |
| **CKEE** | Compares scenario outcomes descriptively. |

The integrated pipeline makes proposals and evaluates them through explicit gates. It is **not an autonomous self-improving agent**: evidence quality, data provenance, task construction, and final research decisions remain the responsibility of the operator.

## RID v3 — Architecture programme

RID v3 is a separate, long-term research and engineering programme. Its goal is to develop an independently engineered AI framework with RID-owned:

- numerical and tensor engines;
- tensor operation kernels and memory/runtime foundations;
- automatic differentiation;
- neural-network abstractions and layers;
- transformer and attention systems;
- optimization, training, and inference infrastructure;
- model serialization and data interfaces;
- structural knowledge, adaptation, evaluation, and recursive-development systems.

The intended core runtime will not depend on NumPy, PyTorch, TensorFlow, JAX, or an external automatic-differentiation/neural-network framework. Python is the planned public API; native implementation choices remain subject to prototypes and evidence.

**RID v3 is not released.** The repository contains limited research prototypes for dense owning CPU float64 tensors, selected reference operations, and first-order reverse-mode autodiff. The broader framework described above—including neural-network layers, transformer/attention systems, optimization, training, inference, serialization, and integrated recursive-development systems—remains planned or specified, not implemented as a complete framework. The architecture documents are research proposals/specifications, not claims of production readiness or validated intelligence capabilities. RIDPy 2.0.0 remains an unreleased source candidate and is not silently redefined by the v3 programme.

- [RID v3 master architecture](docs/rid-v3/MASTER_ARCHITECTURE.md)
- [RID v3 Phase 0 foundations specification](docs/rid-v3/PHASE_0_FOUNDATIONS.md)
- [RID v3 tensor semantics contract](docs/rid-v3/TENSOR_SEMANTICS.md)
- [RID v3 CPU storage experiment results](docs/rid-v3/STORAGE_EXPERIMENT_RESULTS.md)
- [RID v3 dependency baseline and independence plan](docs/rid-v3/V2_DEPENDENCY_AUDIT.md)
- [Initial V2 source import audit](docs/rid-v3/V2_SOURCE_IMPORT_AUDIT.md)

## Install

Install the current published release:

```bash
python -m pip install --upgrade "ridpy==1.0.0"
```

To test the unpublished 2.0.0 source candidate, use the repository checkout instructions below.

To work from the repository source:

```bash
git clone https://github.com/abeezfaulad/Recursive-Intelligence-Development.git
cd Recursive-Intelligence-Development
python -m pip install .
```

### RIDPy 2.0.0 source-candidate optional model backends

V2 includes early optional MLP backends:

```bash
python -m pip install "ridpy[nn]"     # NumPy MLP backend
python -m pip install "ridpy[torch]"  # PyTorch MLP backend
```

These are **V2-only optional integrations**. They are not RID-native tensor/autograd systems and are not the architectural direction for the RID v3 core. The base V2 package does not require PyTorch. See [AI Engine v0.1: scope and limitations](docs/architecture/AI_ENGINE_V0_1.md).

## Quick start: support/query regression

The dependency-light few-shot evaluator fits a fresh ridge estimator on each task's support partition and scores it on that task's query partition:

```python
from rid import FewShotRegressionTask, evaluate_few_shot_regression

tasks = [
    FewShotRegressionTask(
        task_id="task-a",
        support_features=[[0.0], [1.0], [2.0]],
        support_targets=[1.0, 3.0, 5.0],
        query_features=[[3.0], [4.0]],
        query_targets=[7.0, 9.0],
    ),
]

result = evaluate_few_shot_regression(tasks)
print(result.mean_mse, result.standard_error, result.n_tasks)
```

The reported standard error is descriptive, not a confidence certificate. The caller is responsible for genuinely disjoint support/query data, defensible task sampling, and any confirmatory inference. See the [few-shot adaptation guide](docs/architecture/FEW_SHOT_ADAPTATION.md).

## FLIS and implementation boundaries

RIDPy provides exact finite-set interaction analysis (FLIS) and a second-order approximation under documented, caller-supplied derivative-bound assumptions. A narrow third-derivative bound is established for the affine-logit binary-logistic subcase; the general F-13 claim remains open. An approximation or certificate is only as sound as its stated assumptions and the caller's evidence for them.

Python is the research reference implementation. Rust and TypeScript currently provide finite-set FLIS kernel prototypes and shared interoperability fixtures; they are **not** full implementations of the five RID modules or the neural training stack.

## Explicit V2 limitations

- One-shot per-task retention evaluation is supported in the relevant evaluation path.
- The durable sequential PostgreSQL API does **not** support per-task sequential retention in the current implementation. It rejects per-task configurations before validation or reservation; it does not silently substitute aggregate retention. This limitation is intentional and the extension is deferred.
- The framework cannot independently establish the truth or provenance of caller-supplied evidence, the independence of data splits, or the validity of assumed statistical bounds.
- The structural ridge adapter is a synthetic integration fixture, not a graph-neural-network adapter or evidence of transfer improvement.
- GOOD-PCBA is retired and OGB MolHIV is not approved for V2 data use under the current source-rights policy. Neither is part of the V2 runtime distribution.

## Research status and claims

The historical S1–S6 scientific validation programme is archived as **NOT PROVEN / NOT PASSED**. This means the required confirmatory evidence was not obtained; it does not prove the hypotheses false. Unit tests, CI, synthetic experiments, and software fault tests do not establish scientific benefit.

RIDPy 2.0.0 must not be presented as demonstrating:

- superior learning or general future-task transfer;
- general or sequential retention benefit;
- sample, compute, or resource efficiency superiority;
- calibrated harmful-update risk or general safety;
- cross-domain generalization or independent replication;
- production readiness or autonomous intelligence improvement.

See the [S1–S6 archive](docs/research/archive/S1_S6_ARCHIVE.md) and the [V2 release-readiness record](docs/release/RID_V2_RELEASE_READINESS.md).

## Development and verification

The repository includes Python 3.10–3.13 compatibility tests, package/build checks, benchmark and integration tests, optional GNN smoke tests, optional PyTorch backend tests, and Rust/TypeScript kernel checks. Passing these establishes software behavior for the tested configurations; it does not validate the research hypotheses.

Useful commands from a development checkout:

```bash
python -m pip install ".[dev]"
pytest -q
python -m build
python -m twine check dist/*
```

## Project links

- [Architecture and module documentation](docs/architecture/)
- [RID v3 architecture programme](docs/rid-v3/)
- [Research notes and evidence](docs/research/)
- [Changelog](CHANGELOG.md)
- [License](LICENSE)
- [Issue tracker](https://github.com/abeezfaulad/Recursive-Intelligence-Development/issues)

RID's original software is licensed under Apache-2.0. That license does not grant rights to third-party datasets; consult the [licensing and data policy](docs/LICENSING_AND_DATA_POLICY.md).
