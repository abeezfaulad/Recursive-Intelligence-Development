# S1 EPA assay crosswalk — provenance and compatibility audit

**Status:** official current-release source located and checksummed from published metadata; workbook bytes not yet retrieved or inspected; no endpoint mapping completed.
**Date:** 2026-12-09

## Pinned S1 dataset

The S1 experiment currently uses the MoleculeNet/DeepChem ToxCast CSV:

- Source URL: `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/toxcast_data.csv.gz`
- SHA-256: `02c8b96da666884a13746e4891fc10b4f81f51fa14e0060df1db7da0223b46c6`
- DeepChem task-name list: 617 assay task columns, from `ACEA_T47D_80hr_Negative` through `Tanguay_ZF_120hpf_YSE_up`.
- Source implementation: DeepChem `TOXCAST_TASKS` in `deepchem/molnet/load_function/toxcast_datasets.py`, pinned for the current task map at commit `455d07f3e17e880a4d980b5b0365e4a02b417e14`.

The DeepChem documentation describes the processed collection as qualitative results from more than 600 experiments on approximately 8,000 compounds and identifies the raw task columns as bioassay results. See [DeepChem ToxCast loader](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/toxcast_datasets.py) and [MoleculeNet API documentation](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html).

## Official EPA metadata located

The US EPA's ToxCast data page identifies invitrodb v4.3, released August 2025, as its most recent release and links to the assay annotation and assay target mapping files:

- [EPA — Exploring ToxCast Data](https://www.epa.gov/comptox-tools/exploring-toxcast-data)
- [EPA-linked invitrodb v4.3 space](https://clowder.edap-cluster.com/spaces/687e388ce4b02565bc3e28e4)
- [Assay annotation workbook record](https://clowder.edap-cluster.com/files/68af6bd3e4b02565fc7c3aa8)
- Workbook name: `assay_annotations_invitrodb_v4_3_AUG2024.xlsx`
- Published workbook size: approximately 1.1 MB.
- Published SHA-256: `eecbdac47fe4b4c3db765d412d15526331c269d36c7d79dde938f59ea60461f9`.
- The v4.3 release includes assay description documentation for 1,647 endpoints.
- The companion assay target-mapping workbook is listed in the v4.3 summary archive as `assay_target_mappings_invitrodb_v4_3_AUG2024.xlsx`.

EPA's published page states that v4.3 is the most recent release and that previous ToxCast releases remain available for ongoing analyses. The Clowder file record exposes the workbook checksum and size. These metadata establish a traceable official source record, **not** that the workbook contents have been inspected in this work session.

## Compatibility finding

Do not treat the current v4.3 annotation workbook as automatically compatible with the 617 task columns in the pinned MoleculeNet/DeepChem matrix.

The pinned CSV is a named task matrix associated with the historical ToxCast/MoleculeNet data collection. The current EPA release is a later database version with its own assay-source, assay, assay-component, endpoint, and target-mapping schema. Endpoint names may be revised, retired, split, merged, or absent between releases. A superficial text match is not proof of identical assay identity or measurement semantics.

Therefore:

- No v4.3 `aeid` or endpoint identifier is assigned to a legacy task unless the source-version relationship is evidenced.
- The crosswalk must identify the historical EPA release underlying the pinned matrix, then connect source-version identifiers to v4.3 where a defensible continuity record exists.
- Record exact, normalized-name, alias, many-to-one, one-to-many, ambiguous, retired, and unmatched outcomes separately.
- A task may map to an assay component or endpoint only after confirming its readout, cell model, species, technology, direction, timepoint, and assay provenance.
- Target mappings are supporting metadata; target identity alone does not establish that two assay endpoints are the same independent experimental unit.

## Required crosswalk fields

Each of the 617 legacy task columns must have one row with at least:

- `legacy_task_name`
- `legacy_source_release`
- `legacy_source_identifier` (when recoverable)
- `legacy_assay_source`
- `legacy_assay_name`
- `legacy_assay_component`
- `legacy_endpoint_name`
- `current_invitrodb_version`
- `current_aeid`
- `current_assay_component_endpoint_name`
- `current_assay_component_id`
- `target_mapping`
- `match_type` (`exact_id`, `documented_alias`, `name_only`, `many_to_one`, `one_to_many`, `ambiguous`, `retired`, `unmatched`)
- `evidence_reference`
- `reviewer`
- `review_status`
- `notes`

A name-only match remains provisional. Unmatched and ambiguous rows must remain visible; do not silently drop tasks or force a match.

## Retrieval blocker

The official annotation workbook record is public and its checksum is published, but the file bytes were not successfully retrieved by the available download path during this run. The 7.5 GB summary ZIP is unnecessary for the first crosswalk step if the individual 1.1 MB annotation workbook and companion target-mapping workbook can be downloaded directly. Until the workbook bytes are downloaded and the SHA-256 is verified, no parser output or endpoint-level crosswalk can honestly be claimed.

## Next reproducible action

1. Download the individual annotation workbook from the official EPA-linked Clowder record.
2. Verify SHA-256 equals `eecbdac47fe4b4c3db765d412d15526331c269d36c7d79dde938f59ea60461f9`.
3. Inspect workbook sheet names, headers, identifier fields, and row counts; record them in a versioned extraction report.
4. Locate the historical source-version annotation tables used by the legacy MoleculeNet matrix.
5. Build a deterministic 617-row crosswalk, retaining ambiguous/unmatched rows.
6. Have an independent reviewer assess the mapping and the resulting family hierarchy before changing task allocation.

## Scientific status

The current 378-group map remains a task-name heuristic. It is not an EPA-curated assay ontology and does not establish independent biological families. The 95 provisional confirmatory groups are suitable for design sensitivity calculations only; they are not yet approved confirmatory resampling units. S1 remains **NOT PASSED**.
