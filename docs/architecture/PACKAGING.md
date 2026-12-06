# RELAVECT Python packages and installation

## Distribution strategy

RELAVECT is intended to be published as one Python distribution, **`relavect`**, with the import
package **`relavect`**. The five research modules are components of one framework,
not five independent products. Keeping them in one distribution preserves a
single compatible version of the shared state, evaluation, provenance, and
commit interfaces.

Optional capabilities are installed through extras:

| Install extra | Intended contents | Use |
|---|---|---|
| none | Core engine, ASSE, SDPE, SFS, LKR, CKEE, FLIS | Lightweight framework |
| `[dev]` | Tests, linting, build and release tools | Contributors |
| `[gnn]` | PyTorch and PyTorch Geometric | GCN/GAT research lab |
| `[ogb]` | Compatible PyTorch, PyG and OGB | OGB graph benchmarks |

The core package must not import PyTorch, PyTorch Geometric, OGB, or other
optional research dependencies during a normal `import relavect`.

## Install from a source checkout

Core:

```bash
python -m pip install .
```

Contributor environment:

```bash
python -m pip install -e ".[dev]"
pytest -q
```

Graph-learning research:

```bash
python -m pip install ".[gnn]"
```

OGB experiments:

```bash
python -m pip install ".[ogb]"
```

## Public imports

Use the stable API facade for common research components:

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

Specialist APIs remain available from their module namespaces, for example
`relavect.sfs`, `relavect.lkr`, `relavect.sdpe`, `relavect.ckee`, and `relavect.core`.

## Package boundaries

- `relavect`: canonical public import namespace backed by the framework implementation.
- `relavect.benchmarks`: synthetic benchmark and paired inference utilities.
- `relavect.benchmarks.gnn_lab`: optional GNN and OGB experiment adapters.
- Dataset downloads and experiment outputs do not belong in the wheel.
- The wheel and source distribution must be inspected before each release.

## Release discipline

The source version in `pyproject.toml` and `relavect.__version__` must match.
The release tag, changelog, citation metadata, and built artifacts must identify
the same version and commit. A package build passing does not establish research
validity. PyPI publication remains a separate, owner-approved action after
Trusted Publishing and project-name availability are confirmed.

## Current status

This document describes the intended packaging boundary. It does not mean a
new package version has been published. See [the release checklist](../../RELEASE_CHECKLIST.md).


The historical `rid` import namespace and `rid-*` console commands remain available as compatibility aliases.
