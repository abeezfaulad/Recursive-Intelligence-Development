# RIDPy 2.0.0 public API and compatibility policy

**Status:** Prepared for the RIDPy 2.0.0 software release. This policy becomes effective only when the stable 2.0.0 package is published. It governs the 2.x supported Python API, not research validity or production suitability.

## Supported Python surface

The supported public API is the explicit export list in `rid.api.__all__`, re-exported by the top-level `rid` namespace. The V2 export list retains the supported V1 public names and adds the V2 model/backend, FLIS v2, inference, structural-model, and few-shot regression interfaces.

Prefer:

```python
from rid import (
    Candidate,
    RIDFramework,
    RIDPipeline,
    Hypothesis,
    SQLiteKnowledgeStore,
    compute_flis,
    compute_flis_v2,
    create_model,
)
```

The authoritative export list is `src/rid/api.py`. New public exports may be added in a 2.x minor release. Existing documented 2.x exports will not be removed or have incompatible required arguments changed in a 2.x release except to correct a security or data-integrity defect; any such exception must be documented in the changelog.

## Experimental interfaces

The following remain outside the 2.x compatibility guarantee unless separately documented in `rid.api.__all__`:

- specialist implementation internals and private module paths;
- benchmark-only adapters, synthetic episode runners, and experiment result schemas;
- the structural ridge learner adapter, which is a synthetic integration fixture;
- internal SQLite schema, model checkpoints, and serialized research state;
- Rust and TypeScript FLIS kernel packages, which are prototypes and not full five-module language ports.

The legacy `RIDStructure` / `StructuralIntervention` representation and benchmark `StructuralGraph` / multi-operation intervention representation are distinct. They are not interchangeable.

## Command-line interface

The installed commands are:

- `rid-benchmark`
- `rid-freeze-protocol`
- `rid-record-run`
- `rid-gnn-lab` (requires `[gnn]`)
- `rid-structural-transfer`
- `rid-flis-scaling`
- `rid-neural-benchmark-v2`

The GOOD-PCBA and OGB commands are removed. There is no supported `[ogb]` extra.

## Runtime and optional dependencies

- Python 3.10 or newer; CI covers Python 3.10–3.13.
- The core import must not require PyTorch or PyTorch Geometric.
- `[structural]` provides NumPy-backed structural utilities.
- `[nn]` provides the NumPy MLP backend.
- `[torch]` provides the optional PyTorch MLP backend.
- `[gnn]` provides the optional GCN/GAT research laboratory.
- `[dev]` provides development, testing, and build dependencies.

PyTorch is optional in V2. The planned PyTorch-independent V3 architecture is a separate future compatibility target and does not alter the V2 optional-backend contract.

## Persistence and upgrade safety

The public classes and methods in `rid.api.__all__` are supported. The internal SQLite schema and experimental model-state formats are not promised as cross-major-version interchange formats. Users must back up and verify persisted stores before upgrading. Automatic migration of arbitrary V1 databases or research checkpoints is not promised.

## Versioning

RIDPy follows semantic versioning for the supported 2.x public API:

- patch releases fix defects without intentional API breaks;
- minor releases add backward-compatible public functionality;
- major releases may change the supported API or persistence contract.

The distribution name is `ridpy`; the Python import namespace is `rid`.

## Research and safety boundary

This compatibility policy is a software/API promise only. It does not imply that RID has passed S1–S6, that general FLIS F-13 is closed, that the five modules are fully autonomous, or that RID outperforms established AI systems. No production-readiness or general-safety guarantee is made.
