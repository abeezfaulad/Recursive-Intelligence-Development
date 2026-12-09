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

## Historical release candidates identified

The current v4.3 workbook is not the only relevant official source. The EPA archive exposes historical releases, and a 2022 v3.5 summary archive provides a plausible intermediate annotation reference:

- [EPA previous ToxCast releases](https://www.epa.gov/comptox-tools/exploring-toxcast-data) links to the official previous-release archive, DOI `10.23645/epacomptox.6062551`.
- The EPA's older data page documents historical invitrodb v1/v2 releases and a 2015 example citation; the DeepChem loader's cited ToxCast chemical landscape paper is Richard et al. (2016). This suggests that a 2015/2016 release should be investigated first, but does not prove which release generated the processed MoleculeNet matrix.
- The [June 2022 v3.5 summary archive record](https://clowder.edap-cluster.com/files/62c43680e4b01d27e3b2b645?dataset=62c435afe4b01d27e3b2b603) identifies `INVITRODB_V3_5_SUMMARY.zip` (1.7 GB, SHA-256 `c497260e158b01f8b04276e720b7baa48140e7492c2105a5a2130aef925f1bde`). Its inventory includes `assay_annotation_information_invitrodb_v3_5.xlsx`, `assay_methods_invitrodb_v3_5.xlsx`, and gene-target information.
- The archive's [README/file inventory](https://clowder.edap-cluster.com/files/62fa82fee4b055edffc39680/blob#page=1) describes the v3.5 summary files as the same structure as v3.4 with updates for v3.5.

The v3.5 archive is a later release than the 2016 source paper and should be treated as a bridge/candidate source, not automatically the original source version. The historical v1/v2 archive and the v3.5 annotation are candidates to compare against the pinned 617 task names. We must identify the best-supported original release before assigning source-version IDs.

The v4.3 Clowder file page marks the workbook as processed and public, but its license field is blank. Do not redistribute the workbook as part of RID artifacts unless its reuse terms are confirmed; record only the checksum, extracted metadata, and derived crosswalk as permitted.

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

## Retrieval attempts

- The public Clowder file pages are accessible and identify both workbooks as Public and PROCESSED. Their published SHA-256 values match the metadata listed above; the license field is blank.
- GitHub Actions workflow #647 attempted the three plausible download routes `/clowder/api/files/{id}/download`, `/api/files/{id}/download`, and `/files/{id}/download`; all returned HTTP 404 for both file IDs.
- Workflow #648 is capturing the raw file-page HTML and references to download/API routes so the actual UI download path can be identified. Until the resulting artifact is inspected, the file bytes remain unavailable and no local checksum verification is claimed.
- The captured HTML from workflow #648 revealed the actual JavaScript download route: `/files/{id}/blob` (the `downloadFile()` function opens this path). Validation workflow #649 now tries that route first and records the bytes plus checksum verification in its artifact. The workbook remains unverified until that artifact is inspected.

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
