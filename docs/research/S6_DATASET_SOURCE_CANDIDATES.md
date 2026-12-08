# S6 v2 candidate dataset source audit

**Status: candidate registry only. No dataset was downloaded, hashed, split, or evaluated in this change. This is not a frozen data manifest.**

## Candidate matrix

| Family | Candidate datasets | Public source / identifiers | Known design issues to resolve before freeze |
|---|---|---|---|
| Molecular graphs | ESOL; FreeSolv | MoleculeNet / PyG dataset loaders | Both are small graph-regression datasets. Freeze one graph featurizer, invalid-SMILES handling, duplicate-compound policy, scaffold split algorithm, and exact source archive hashes. Do not reuse OGB MolHIV's quarantined official test. |
| Non-molecular graphs | COLLAB; IMDB-BINARY | TU Dortmund graph benchmark collection | Social-network graph classification. Verify graph provenance, node/edge feature semantics, duplicate/isomorphic graphs, and source-group split rules. The TUDataset catalog classifies COLLAB under social networks. |
| Tabular | Adult; Bank Marketing | UCI IDs 2 and 222 | Adult has missing categorical values and demographic attributes; predeclare feature exclusions and fairness reporting. Bank Marketing has chronological structure and a known post-call duration leakage variable; exclude duration for a prospective prediction claim and use a time-aware split. |
| Sequence / time series | CharacterTrajectories; NATOPS (BasicMotions as pilot-only) | UEA time-series classification archive | CharacterTrajectories has 1,422 train and 1,436 test series; NATOPS has 180 train and 180 test series. BasicMotions has only 40/40 series and four student participants, so it is too small for the primary inferential study unless only used as a feasibility pilot. Verify writer/subject/session identities, archive version, channel semantics, and each dataset's own license/citation before use. |

## Source review notes

- The UEA archive lists CharacterTrajectories (1,422/1,436 train/test) and NATOPS (180/180) as larger sequence candidates. BasicMotions is a very small wearable-activity dataset (40/40, four student participants) and is restricted to a feasibility pilot unless a stronger sampling justification is approved.
- The TU Dortmund catalog lists both COLLAB (5,000 graphs, three classes) and IMDB-BINARY (1,000 graphs, two classes) under social networks. These are graph collections, but dataset-level provenance and any overlapping source graph identities still require audit.

- UCI Adult is listed as 48,842 instances and 14 features, with missing values and CC BY 4.0 on the repository page.
- UCI Bank Marketing is listed as 45,211 instances and 16 features, with a CC BY 4.0 license. The full dataset includes campaign variables; the duration feature is known to be unavailable before a call is completed and must be excluded for a pre-call prediction estimand.
- The TUDataset catalog lists COLLAB as a social-network graph dataset with 5,000 graphs and three classes.
- MoleculeNet ESOL and FreeSolv are graph-regression datasets with 1,128 and 642 molecules, respectively. Their featurization and scaffold-split implementations must be pinned because these choices affect results.
- UEA archive licensing and citation requirements may differ across datasets; archive membership alone is not a license grant.

## Exclusions / quarantine

- UCI HAR is not a fresh S6 confirmatory candidate: it has already been used in the S2 v1 real-data evaluation, including the official external-subject partition.
- OGB MolHIV official test data remain quarantined following the earlier runner defect. Do not reuse that test partition.
- Dry Bean and Rice are currently reserved for the S3 v0.3 intervention study design; do not add them to S6 until cross-study data reuse and multiplicity implications are explicitly reviewed.

## Freeze requirements

For every selected dataset, commit:
1. canonical source URL, dataset ID, source version/date, license text, citation, and archive SHA-256;
2. raw schema, target definition, row/graph/series unit, group identifiers, duplicate handling, and exclusions;
3. deterministic train/discovery/validation/test assignment file and its SHA-256;
4. preprocessing fit only on training data, including categorical encoding and missingness handling;
5. a source-level leakage audit and tests proving group disjointness;
6. common relation representation, frozen shared-core hash, matched controls, and task-specific metric;
7. independent review sign-off before final-test access.

A dataset is not approved merely because a library can download it. This registry does not authorize test access and does not claim cross-family generalization.
