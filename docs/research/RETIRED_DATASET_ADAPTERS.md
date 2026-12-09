# Retired GOOD-PCBA and OGB adapters: runtime removal

**Decision date:** 2026-12-10  
**Status:** retired; no active RID use is approved.

## Reason

GOOD-PCBA remains unresolved at source level: 128 PubChem assay source terms were not independently cleared, and the linked GOOD dataset licence text was not independently inspectable. OGB MolHIV source-specific rights were also not reviewed to a standard sufficient for RID's intended experiments and redistribution boundary. No permission requests or clearance work are planned.

This is a conservative project/data-governance decision, not a legal finding that every possible use is prohibited.

## Runtime and packaging action

The following dataset-specific Python modules have been removed from the active `src/rid` tree:

- `rid.benchmarks.gnn_lab.goodpcba_gnn`
- `rid.benchmarks.gnn_lab.goodpcba_loader`
- `rid.benchmarks.gnn_lab.goodpcba_preflight`
- `rid.benchmarks.gnn_lab.goodpcba_smoke`
- `rid.benchmarks.gnn_lab.ogb_molhiv`
- `rid.benchmarks.goodpcba_episode`
- `rid.benchmarks.goodpcba_interventions`
- `rid.benchmarks.goodpcba_study`

The retired OGB workflow, dataset-specific tests, and obsolete GOOD-PCBA smoke-trigger file were removed as well. The package metadata contains no OGB extra, no dataset-specific console entry points, and no GOOD-PCBA/OGB source adapters. A regression test asserts that these files and import specifications are absent from the V2 source tree.

This is stronger than a runtime guard: the dataset-specific Python modules are not part of the source package and cannot be imported from an installed V2 wheel.

## Historical record

Prior study designs, metadata audit reports, licensing notes, and non-confirmatory smoke summaries remain in `docs/research` as historical evidence. The removed implementation files remain recoverable through Git history but are not active source files. Historical results must not be treated as confirmatory results, evidence of RID superiority, or permission to resume dataset access.

## Reconsideration

Reconsideration requires a new explicit project decision and independent source-specific rights review before any data access. The Rule Book remains a separate waiting-list item and has not been drafted or modified. Current RID experiments and release validation must not depend on GOOD-PCBA or OGB.
