# RID Python packages and installation

## Distribution strategy

RID is published as one Python distribution, **`ridpy`**, with the import
package **`rid`**. The five research modules are components of one framework,
not five independent products. Keeping them in one distribution preserves a
single compatible version of the shared state, evaluation, provenance, and
commit interfaces.

Optional capabilities are installed through extras:

| Install extra | Intended contents | Use |
|---|---|---|
| none | Core engine, ASSE, SDPE, SFS, LKR, CKEE, FLIS | Lightweight framework |
| `[dev]` | Tests, linting, build and release tools | Contributors |
| `[postgres]` | Psycopg 3 PostgreSQL driver | Persistent LKR storage and SQLite import migration |
| `[gnn]` | NumPy, PyTorch, PyTorch Geometric, scikit-learn | GCN/GAT research lab |
| `[structural]` | NumPy | Structural benchmark utilities |
| `[nn]` | NumPy | NumPy MLP backend |
| `[torch]` | NumPy and PyTorch | Optional PyTorch MLP backend |

The core package must not import PyTorch, PyTorch Geometric, OGB, or other
optional research dependencies during a normal `import rid`.

## Install from public PyPI

Install the latest stable RIDPy release without specifying a version:

```bash
pip install ridpy
```

Upgrade an existing installation to the latest stable release:

```bash
pip install --upgrade ridpy
```

PostgreSQL persistence is an optional capability and is not imported by the
lightweight core install. Install the PostgreSQL driver only when a persistent
LKR store is required:

```bash
python -m pip install "ridpy[postgres]"
```

Pass a PostgreSQL libpq connection URI or connection string to
`PostgresKnowledgeStore`. The in-memory `VersionedKnowledgeStore` remains
available without the PostgreSQL extra.

Optional GNN dependencies are not included in the lightweight core
install. Install them only when needed. The OGB extra is not distributed in
the V2 candidate because source-specific data rights are unverified:

```bash
pip install "ridpy[gnn]"
```

Pip normally selects the latest stable release and excludes pre-releases unless
the user explicitly opts in. Users should not need `--pre` or a pinned version
for the normal installation.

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

Graph-learning research from a source checkout:

```bash
python -m pip install ".[gnn]"
```

## Public imports

Use the stable API facade for common research components:

```python
from rid.api import (
    Candidate,
    RIDFramework,
    PostgresKnowledgeStore,
    Hypothesis,
    HypothesisRegistry,
    ScenarioOutcome,
    compare_scenarios,
    compute_flis,
)
```

### Migrating an existing knowledge database

SQLite is no longer a supported runtime persistence backend. Existing LKR
SQLite databases can be imported once into an empty PostgreSQL database.
The importer opens the source in read-only mode, validates its integrity and
version checksums, copies version history, current-version pointer, metadata,
sequential validation rounds and sampling-unit records in one PostgreSQL
transaction, then performs row-level and semantic integrity verification.

Set `RID_POSTGRES_DSN` to the destination connection string and run:

```bash
rid-migrate-sqlite-to-postgres ./rid-knowledge.sqlite3
```

The importer never mutates the SQLite source. It refuses a non-empty
PostgreSQL destination rather than merging or overwriting records. Keep a
separate backup of the source until the migrated store has been independently
verified in the target environment.

Specialist APIs remain available from their module namespaces, for example
`rid.sfs`, `rid.lkr`, `rid.sdpe`, `rid.ckee`, and `rid.core`; these are experimental
unless re-exported by `rid.api.__all__`. See the [v1 API compatibility policy](API_COMPATIBILITY.md)
and [V2 API compatibility policy](API_COMPATIBILITY_V2.md) for the supported surfaces.

## Package boundaries

- `rid`: canonical public import namespace backed by the framework implementation.
- `rid.benchmarks`: synthetic benchmark and paired inference utilities.
- `rid.benchmarks.gnn_lab`: optional synthetic GNN research code; OGB/GOOD-PCBA real-data workflows are retired or disabled.
- Dataset downloads and experiment outputs do not belong in the wheel.
- The previously published `relavect` distribution remains separate and unchanged.
- The wheel and source distribution must be inspected before each release.

## Release discipline

The source version in `pyproject.toml` and `rid.__version__` must match.
The release tag, changelog, citation metadata, and built artifacts must identify
the same version and commit. A package build passing does not establish research
validity. PyPI publication is verified separately from GitHub Release creation.

## Current status

RIDPy 1.0.0 has a successful GitHub tag workflow, including the Trusted
Publishing upload step. The public PyPI project page and its release files
should be checked independently before declaring public installation verified.
See [the release checklist](../../RELEASE_CHECKLIST.md).


## Software license and third-party datasets

The RIDPy distribution's own source code is licensed under Apache-2.0,
declared by the SPDX license expression and the repository's root LICENSE
file. The package metadata must retain that declaration and include the
license file in built distributions.

That declaration applies to RID's own software; it does not grant rights in
datasets, model weights, papers, or other third-party materials. Dataset
downloads, extracted records, graph tensors, and experiment outputs are not
package contents. Do not add GOOD-PCBA archives or extracted dataset files to
the wheel, source distribution, repository, or public CI artifacts.

See the [licensing and dataset-use policy](../LICENSING_AND_DATA_POLICY.md)
for the current GOOD-PCBA boundary and required provenance checks. Inspect
both the wheel and source distribution before every release to confirm that
no local dataset or generated data artifact has entered the package.


## Dataset restrictions for the V2 release scope

GOOD-PCBA is retired from active research and release validation because 128
PubChem assay source terms remain unresolved and the linked dataset licence
text could not be independently inspected. OGB MolHIV data rights are also
not cleared for RID use. The V2 candidate therefore exposes no OGB package
extra or `rid-ogb-molhiv` console entry point, and automated workflows do not
download, train on, or upload either dataset. Historical adapter code and
engineering smoke results are not permission, confirmatory evidence, or a
supported data-use path.


## V2 publication status snapshot — 2026-12-10

The public PyPI package remains `ridpy==1.0.0`. The default branch currently carries unpublished `2.0.0a1` development metadata; a separate release-preparation branch aligns metadata at `2.0.0` and prepares a protected manual PyPI publisher. No V2 tag or package upload has been created. See the [V2 release checklist](../release/RID_V2_RELEASE_READINESS.md) and [protected publication runbook](../release/V2_PUBLISH_RUNBOOK.md). A successful software release will not imply that S1–S6 have passed.
