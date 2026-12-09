# S1 EPA assay crosswalk — provenance and compatibility audit

**Status:** both official v4.3 workbook bytes retrieved and SHA-256 verified; a 617-row candidate crosswalk was generated; historical source-release identity and 142 task mappings remain unresolved. S1 is not eligible for confirmatory use.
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

EPA's published page states that v4.3 is the most recent release and that previous ToxCast releases remain available for ongoing analyses. The Clowder file record exposes the workbook checksum and size. The downloaded workbook bytes were independently hashed in the CI artifact and match both published SHA-256 values. The workbooks were parsed successfully after bypassing an incorrect worksheet dimension (`A1`) in their XML metadata.

## Historical release candidates identified

The current v4.3 workbook is not the only relevant official source. The EPA archive exposes historical releases, and a 2022 v3.5 summary archive provides a plausible intermediate annotation reference:

- [EPA previous ToxCast releases](https://www.epa.gov/comptox-tools/exploring-toxcast-data) links to the official previous-release archive, DOI `10.23645/epacomptox.6062551`.
- The EPA's older data page documents historical invitrodb v1/v2 releases and a 2015 example citation; the DeepChem loader's cited ToxCast chemical landscape paper is Richard et al. (2016). This suggests that a 2015/2016 release should be investigated first, but does not prove which release generated the processed MoleculeNet matrix.
- The [June 2022 v3.5 summary archive record](https://clowder.edap-cluster.com/files/62c43680e4b01d27e3b2b645?dataset=62c435afe4b01d27e3b2b603) identifies `INVITRODB_V3_5_SUMMARY.zip` (1.7 GB, SHA-256 `c497260e158b01f8b04276e720b7baa48140e7492c2105a5a2130aef925f1bde`). Its inventory includes `assay_annotation_information_invitrodb_v3_5.xlsx`, `assay_methods_invitrodb_v3_5.xlsx`, and gene-target information.
- The archive's [README/file inventory](https://clowder.edap-cluster.com/files/62fa82fee4b055edffc39680/blob#page=1) describes the v3.5 summary files as the same structure as v3.4 with updates for v3.5.

The v3.5 archive is a later release than the 2016 source paper and should be treated as a bridge/candidate source, not automatically the original source version. The historical v1/v2 archive and the v3.5 annotation are candidates to compare against the pinned 617 task names. We must identify the best-supported original release before assigning source-version IDs.

The v4.3 Clowder file page marks the workbook as processed and public, but its license field is blank. Do not redistribute the workbook as part of RID artifacts unless its reuse terms are confirmed; record only the checksum, extracted metadata, and derived crosswalk as permitted.

## v4.3 extraction and candidate crosswalk (2026-12-09)

Validation workflow [#48248779080](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48248779080) completed successfully. Its artifact [rid-s1-toxcast-preflight-and-development-smoke](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48248779080/artifacts/16256579422) contains both workbooks, checksum output, the task manifest, and development-only pilot outputs.

Verified workbook SHA-256 values:

- `assay_annotations_invitrodb_v4_3_AUG2024.xlsx`: `eecbdac47fe4b4c3db765d412d15526331c269d36c7d79dde938f59ea60461f9`.
- `assay_target_mappings_invitrodb_v4_3_AUG2024.xlsx`: `bf45c47dc383c16aea9c4cf92993f7034a3141a252aa02d9f7aa7216ac84c394`.

The annotation workbook contains four populated sheets: `annotations_combined` (1,647 rows × 63 columns), `assay` (742 data rows × 18 columns), `assay_component` (1,647 data rows × 16 columns), and `assay_component_endpoint` (1,647 data rows × 17 columns). The target-mapping workbook contains 2,187 data rows × 8 columns. The files' XML declares each sheet dimension as `A1` despite populated row data; parsers must reset or infer worksheet dimensions rather than trust that field.

A deterministic candidate comparison of the 617 DeepChem task names against v4.3 endpoint/component names produced:

| Match class | Tasks |
|---|---:|
| Exact endpoint-name matches | 241 |
| Exact component-name-only matches | 0 |
| Normalized alias candidates | 234 |
| Unmatched | 142 |
| Ambiguous under this normalization | 0 |
| Total candidate matches | 475 |

The normalization only removes terminal `_dn`/`_up` suffixes and normalizes `h`/ `hr` time notation. The 475 candidate task matches map to 400 distinct v4.3 AEIDs. Target metadata is available for these candidates, but it does not establish assay identity or historical continuity. The CSV candidate crosswalk and JSON audit were generated locally from the verified artifact; the original EPA workbooks are not redistributed.

**Critical limitation:** these are name-based current-release candidates, not a validated historical crosswalk. In particular, direction suffixes may encode materially different task labels, and mapping both to a bidirectional EPA endpoint does not prove label equivalence. The DeepChem loader pins the 617 task names and S3 CSV URL but does not establish the exact invitrodb release underlying that processed matrix. The 142 unmatched tasks are concentrated in assay groups such as BSK, with further unresolved APR, Tanguay, TOX21, NCCT, ACEA, ATG, OT, and NHEERL tasks. Do not use this candidate mapping to define independent clusters or to alter the confirmatory split.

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
- The captured HTML from workflow #648 revealed the actual JavaScript download route: `/files/{id}/blob` (the `downloadFile()` function opens this path). Validation workflow #649 (run ID `48248779080`) used that route successfully for both workbooks, and the downloaded bytes match the published SHA-256 values. The artifact was downloaded and inspected; the candidate crosswalk statistics are recorded above.

## Historical release candidate identified — 2026-12-09

The strongest historical candidate is now the **October 2015 invitrodb_v2 release**, not v4.3:

- EPA's archived 2017 data page identifies the October 2015 release as `invitrodb_v2` and reports 821 assay endpoints. [EPA historical release page](https://19january2017snapshot.epa.gov/chemical-research/toxicity-forecaster-toxcasttm-data_.html).
- EPA's October 2015 summary archive index exposes `INVITRODB_V2_SUMMARY.zip` (88 MB) and `README_INVITRODB_V2_SUMMARY.pdf`. The README lists `Assay_Summary_151020.csv`, `Chemical_Summary_151020.csv`, and the result matrices. [EPA October 2015 summary archive](https://gaftp.epa.gov/COMPTOX/High_Throughput_Screening_Data/Previous_Data/ToxCast_Data_Release_Oct_2015/Summary_Files/).
- The EPA README identifies the 2015 assay summary as containing all annotations and quality statistics for the released assay set. The 2014 EPA annotation guide explains that endpoint names encode assay/component/analysis and that analysis direction and signal direction are distinct fields. [EPA ToxCast assay annotation guide](https://www.epa.gov/sites/default/files/2015-08/documents/toxcast_assay_annotation_data_users_guide_20141021.pdf).
- The DeepChem loader's 617 task names and S3 matrix URL are explicit, and its cited paper is Richard et al. (2016), but the loader itself does not identify the source invitrodb release or a source-file checksum. The 617 tasks may be a filtered subset of the 821 endpoints, but this has not yet been tested against the original `Assay_Summary_151020.csv`.

A third-party parser schema for the 2015 file places `assay_component_endpoint_name` at column 38, `analysis_direction` at 44, `signal_direction` at 47, and `intended_target_family` at 50. This is a useful independent description of the file layout, not a substitute for the original file. [Parser schema](https://github.com/DouglasConnect/opentox-toxcast/blob/004f7fbb3535971ff08371210e11aca47b3598bc/importer/releases/2015-10-20/parser-schema.yaml).

**Current limitation:** the 88 MB 2015 ZIP and its assay-information companion were identified but not retrieved in this run. Therefore, do not yet promote the v2 candidate to verified source provenance. The next step is to obtain `Assay_Summary_151020.csv` (or the official 2015 assay-information archive), verify its checksum and row/column structure, and compare the 617 task names against the exact endpoint-name field before using its family/direction annotations.

## Remaining provenance blocker

Workbook retrieval is no longer blocked. The remaining blocker is historical compatibility: October 2015 invitrodb_v2 is the strongest source-release candidate, but the original Assay_Summary_151020.csv has not yet been retrieved or matched. v4.3 remains a later-release bridge only. Until then, retain the 142 unmatched tasks and all normalized matches as unresolved candidates; do not treat the current 378 task-name groups as verified independent units.

## Next reproducible action

1. Retrieve the October 2015 invitrodb_v2 assay-information archive and extract the original Assay_Summary_151020.csv; record file and archive checksums.
2. Compare the 617 task names against the exact v2 assay_component_endpoint_name column, retaining direction, intended target family, assay source, cell model, organism, timepoint, and AEID.
3. Reconcile unmatched and duplicate/alias cases; preserve one-to-many and many-to-one relationships.
4. Compare the v2 result to the v4.3 bridge crosswalk and document additions, removals, and renames.
5. Have an independent reviewer assess the historical mapping and family hierarchy before changing task allocation or freezing the confirmatory protocol.

## Scientific status

The current 378-group map remains a task-name heuristic. It is not an EPA-curated assay ontology and does not establish independent biological families. The 95 provisional confirmatory groups are suitable for design sensitivity calculations only; they are not yet approved confirmatory resampling units. S1 remains **NOT PASSED**.


## Secondary metadata cross-check (not the historical source of record)

A separate cross-check was retrieved from the USGS `DOI-USGS/toxEval` repository at commit
`74f5164ba75bddbc74237e6ae39946ded8b5daff`, file `R/sysdata.rda`. The retrieved
file SHA-256 is `36699b527d0471cb8b41dabca4aa2f13d34d36b752247e9bf43ea4565255f0de`.
Its `end_point_info` object contains 1,499 rows and 14 columns.

This object is **not** the October 2015 invitrodb_v2 assay summary. The same repository's
`vignettes/update_data.Rmd` documents that `end_point_info` is assembled from
`prod_internal_invitrodb_v4_1`. It is therefore a v4.1 cross-check only. Against the
617 DeepChem task identities, 247 names match exactly; 477 match only after removing
direction suffixes and normalizing hour notation; 140 remain unmatched. These normalized
matches are aliases, not proof of endpoint identity. The object exposes 51 target
families, 26 assay sources, and 40 tissues, but none of these later-release groupings
may define the v2 confirmatory split or independent units.

The cross-check artifact is GitHub Actions run
`48254696625` (artifact `16260371057`). Its successful extraction confirms the
secondary package file is readable and hash-pinned; it does not resolve the historical
v2 crosswalk.

## S1 inference implementation correction

The protocol branch had regressed from the validated family-bootstrap implementation
used in the 60-task development pilot. The corrected implementation now reports the
task-weighted estimate separately, computes within-family means first, and resamples
family means for the equal-family-weighted interval. Regression tests cover unequal
family sizes, deterministic resampling, missing family mappings, invalid replicate
counts, and the one-cluster no-interval case.

The 60-task pilot artifact (workflow run `48247227139`, commit
`b2a223e5244bca1e25e9141207e0821347e7beab63c80ab3dce977b016e8b7f8`) used the
correct equal-family bootstrap and reported both estimands. The protocol-branch
restoration is committed, but its dedicated regression job has not yet produced a
green result. Treat the earlier 60-task descriptive result as development-only,
not confirmatory evidence.
