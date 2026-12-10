# Migrating from RIDPy 1.x to 2.0.0

RIDPy 2.0.0 is a major software/API release of an experimental research framework. The distribution name remains `ridpy`; the Python import namespace remains `rid`.

## Installation

```bash
python -m pip install "ridpy==2.0.0"
```

Optional extras in V2 are:

| Extra | Purpose |
|---|---|
| `dev` | Tests, build and development tools |
| `structural` | NumPy-backed structural benchmark utilities |
| `gnn` | Optional PyTorch Geometric research lab |
| `nn` | NumPy neural-network backend |
| `torch` | Optional PyTorch neural-network backend |

The `ogb` extra is removed. Do not use old installation instructions that request `ridpy[ogb]`.

## Public Python API

The canonical import remains `rid`. The names in `rid.api.__all__` remain the supported public surface. The V2 public export list retains the V1 names and adds the model/backend interfaces, FLIS v2 serialization and error-envelope helpers, additional inference utilities, structural model interfaces, and few-shot regression utilities.

Prefer explicit imports from `rid.api` or the top-level `rid` namespace. Do not depend on specialist internal modules unless they are separately documented as experimental.

## Removed dataset integrations

V2 retires GOOD-PCBA and OGB dataset-specific loaders, adapters, workflows, tests, and console entry points. This is deliberate: source-specific rights and attribution were not cleared, and the previous dataset paths are not approved for new experiments or redistribution.

The following old commands are not part of V2:

- `rid-ogb-molhiv`
- `rid-goodpcba-preflight`
- `rid-goodpcba-smoke`

Do not copy historical dataset artifacts into the V2 package or treat old smoke results as scientific evidence.

## Structural representation boundary

The legacy `RIDStructure` / `StructuralIntervention` schema and the benchmark `StructuralGraph` / multi-operation intervention schema are distinct. They are not interchangeable. Convert between them explicitly using a reviewed adapter; do not pass one representation where the other is expected.

The structural ridge learner adapter is a deterministic synthetic integration fixture. It is not a production GNN adapter or a real-data benchmark.

## Backends

The core package import does not require PyTorch. The NumPy and PyTorch MLP implementations are optional backends. Installing `ridpy[torch]` is optional for V2 and does not change the canonical API. V3's planned PyTorch independence is a separate future architecture decision; it is not a reason to rewrite or remove the optional V2 backend.

## Persisted state

Back up SQLite knowledge stores and model checkpoints before upgrading. V2 does not promise automatic migration of arbitrary V1 database files, private SQLite schemas, or experimental checkpoint formats. Restore from a verified backup and test the result before replacing an existing store.

## Research and evidence boundary

The five modules remain evaluator-driven research components. S1–S6 scientific validation gates are NOT PASSED; general FLIS F-13 remains open outside its proved affine-logit binary-logistic subcase. Synthetic benchmarks and software smoke tests establish execution behavior only. They do not establish transfer benefit, scientific superiority, general safety, or production readiness.
