# RIDPy v1.0.0 public API and compatibility policy

**Status:** Effective for RIDPy 1.0.0 and the 1.x supported public API. The
specialist internals, research adapters, and persistence schema remain outside
the compatibility guarantee as described below.

## Supported public surface

The supported Python API is the explicit export list in `rid.api.__all__`.
The same names are re-exported by the top-level `rid` package. Prefer:

```python
from rid import RIDFramework, RIDPipeline, Candidate, Hypothesis, compute_flis
```

or:

```python
from rid.api import (
    Candidate, CandidateEvaluation, RIDFramework, RIDPipeline,
    Hypothesis, HypothesisRegistry, SQLiteKnowledgeStore,
    ScenarioOutcome, compare_scenarios, compute_flis,
)
```

The complete supported export list is maintained in `src/rid/api.py`.
New public exports may be added during the 1.x series. Existing documented
exports will not be removed or have incompatible required arguments changed
during 1.x except to correct a security or data-integrity defect; such an
exception must be documented in the changelog.

## Experimental interfaces

The following remain experimental and may change without a 1.x compatibility
guarantee:

- implementation details and private names in specialist module packages;
- GCN/GAT, OGB, GOOD-PCBA, and other benchmark adapters and result schemas;
- research-only approximation methods and protocol-specific helpers not
  explicitly listed in `rid.api.__all__`;
- internal SQLite schema and serialized state representation.

The stable API does not make the research claims experimentally validated.
Candidate payloads are metadata and are not executed by RID. Evaluation
functions, sampling protocols, evidence truth, and statistical assumptions
remain the caller's responsibility.

## Command-line interface

The installed command names are part of the supported interface:

- `rid-benchmark`
- `rid-freeze-protocol`
- `rid-record-run`
- `rid-gnn-lab` (requires `[gnn]`)
- `rid-ogb-molhiv` (requires `[ogb]`)
- `rid-goodpcba-preflight` (requires `[gnn]`)
- `rid-goodpcba-smoke` (requires `[gnn]`)

Documented options are supported for the 1.x series. New optional flags may
be added; removal or incompatible reinterpretation requires a major version
unless a security or data-integrity fix requires otherwise.

## Runtime and optional dependencies

- Python: 3.10 or newer; CI is required on Python 3.10, 3.11, 3.12, and 3.13.
- Core import must not require PyTorch, PyTorch Geometric, or OGB.
- Install graph learning with `ridpy[gnn]`; install OGB experiments with
  `ridpy[ogb]`.
- The OGB extra currently constrains the supported PyTorch range to below 2.6.

## Persistence and upgrade safety

The public store classes and their documented methods are supported, but the
on-disk SQLite schema is not yet a cross-major-version interchange format.
Before upgrading, users must create and verify a backup. Automatic migration
of arbitrary historical database files is not promised in v1.0.0. A future
schema migration contract must be published before such a guarantee is made.

## Versioning

RIDPy follows semantic versioning for the supported public API:

- patch releases fix defects without intentional API breaks;
- minor releases add backward-compatible public functionality;
- major releases may change the supported API or persistence contract.

This policy does not imply production certification, autonomous learning,
scientific novelty, or demonstrated superiority. RID remains an experimental
research framework, and all theorem assumptions and empirical limitations
remain in the research documentation.
