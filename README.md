# RID — Recursive Intelligence Development

**Beyond learning. Toward improving how intelligence learns.**

RID is an experimental research framework for studying how structured knowledge and candidate changes can be evaluated, validated, and governed during learning. Its Python distribution is RIDPy (ridpy); the Python import namespace is rid.

> **RIDPy 2.0.0 status:** release candidate under final software and publication checks. The package metadata is aligned at 2.0.0, but the stable tag and PyPI 2.0.0 publication have not yet been created. This is an experimental software release, not a validated scientific result or production system.

## What RIDPy contains

RIDPy V2 integrates five research modules into an evaluator-driven workflow:

| Module | Role |
|---|---|
| **ASSE** | Ranks candidate structural changes for evaluation. |
| **SDPE** | Maintains evidence-linked hypotheses and researcher review. |
| **SFS** | Evaluates candidate changes against future-task and retention criteria. |
| **LKR** | Stores versioned knowledge with guarded updates and rollback. |
| **CKEE** | Compares scenario outcomes descriptively. |

The integrated pipeline makes proposals and evaluates them through explicit gates. It is **not an autonomous self-improving agent**: evidence quality, data provenance, task construction, and final research decisions remain the responsibility of the operator.

## Install

When RIDPy 2.0.0 is published:

\`\`\`bash
python -m pip install ridpy
\`\`\`

Until then, the public PyPI project still serves the previously published version. To test the V2 source candidate:

\`\`\`bash
git clone https://github.com/abeezfaulad/Recursive-Intelligence-Development.git
cd Recursive-Intelligence-Development
python -m pip install .
\`\`\`

Optional model backends:

\`\`\`bash
python -m pip install "ridpy[nn]"     # NumPy MLP backend
python -m pip install "ridpy[torch]"  # PyTorch MLP backend
\`\`\`

The base package does not require PyTorch. These are early MLP implementations, not replacements for PyTorch or TensorFlow and not evidence of a RID-specific learning advantage. See [AI Engine v0.1: scope and limitations](docs/architecture/AI_ENGINE_V0_1.md).

## Quick start: support/query regression

The dependency-light few-shot evaluator fits a fresh ridge estimator on each task's support partition and scores it on that task's query partition:

\`\`\`python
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
\`\`\`

The reported standard error is descriptive, not a confidence certificate. The caller is responsible for genuinely disjoint support/query data, defensible task sampling, and any confirmatory inference. See the [few-shot adaptation guide](docs/architecture/FEW_SHOT_ADAPTATION.md).

## FLIS and implementation boundaries

RIDPy provides exact finite-set interaction analysis (FLIS) and a second-order approximation under documented, caller-supplied derivative-bound assumptions. A narrow third-derivative bound is established for the affine-logit binary-logistic subcase; the general F-13 claim remains open. An approximation or certificate is only as sound as its stated assumptions and the caller's evidence for them.

Python is the research reference implementation. Rust and TypeScript currently provide finite-set FLIS kernel prototypes and shared interoperability fixtures; they are **not** full implementations of the five RID modules or the neural training stack.

## Explicit V2 limitations

- One-shot per-task retention evaluation is supported in the relevant evaluation path.
- The durable sequential SQLite API does **not** support per-task sequential retention in V2. It rejects per-task configurations before validation or reservation; it does not silently substitute aggregate retention. This limitation is intentional and the extension is deferred.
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

\`\`\`bash
python -m pip install ".[dev]"
pytest -q
python -m build
python -m twine check dist/*
\`\`\`

## Project links

- [Architecture and module documentation](docs/architecture/)
- [Research notes and evidence](docs/research/)
- [Changelog](CHANGELOG.md)
- [License](LICENSE)
- [Issue tracker](https://github.com/abeezfaulad/Recursive-Intelligence-Development/issues)

RID's original software is licensed under Apache-2.0. That license does not grant rights to third-party datasets; consult the [licensing and data policy](docs/LICENSING_AND_DATA_POLICY.md).
