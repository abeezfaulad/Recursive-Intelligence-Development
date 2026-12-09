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
- the synthetic GCN/GAT laboratory and other research-only benchmark helpers;
- OGB and GOOD-PCBA dataset adapters, which were removed from the current V2
  candidate source tree because source-specific dataset rights are unresolved;
  historical Git objects are not supported interfaces and must not be restored
  without a new rights and protocol decision;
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

The OGB and GOOD-PCBA commands are not part of the current supported package
surface. Historical source and research records are not authorization to run
those retired dataset workflows.

Documented options are supported for the 1.x series. New optional flags may
be added; removal or incompatible reinterpretation requires a major version
unless a security or data-integrity fix requires otherwise.

## Runtime and optional dependencies

- Python: 3.10 or newer; CI is required on Python 3.10, 3.11, 3.12, and 3.13.
- Core import must not require PyTorch, PyTorch Geometric, or OGB.
- Install the synthetic graph-learning laboratory with `ridpy[gnn]`.
- There is no supported `[ogb]` extra. OGB and GOOD-PCBA adapters and their
  dataset-specific experiment workflows have been removed from the V2 candidate;
  they must not be restored without a new rights and protocol decision.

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


## RIDPy V2 candidate boundary

This document remains the compatibility policy for the published RIDPy 1.0.0
release and its 1.x API. It does not grant a compatibility promise to the V2
candidate. The principal V2 integration branch currently carries an unpublished
`2.0.0a1` alpha candidate; its public API, persistence contract, and packaging
remain subject to exact-head review. Do not describe the alpha candidate as a
stable `2.0.0` release or infer a V2 compatibility guarantee from this 1.x
policy. A separate V2 compatibility policy must be approved before stable
publication.
