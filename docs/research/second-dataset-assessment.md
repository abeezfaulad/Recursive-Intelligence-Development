# Second graph-level dataset assessment

**Status:** GOOD-PCBA selected for a metadata/provenance preflight. No RID adapter or experiment is complete. No confirmatory run has been performed.

## Recommendation: GOOD-PCBA, covariate shift, scaffold domain

GOOD-PCBA is the next candidate because it is a graph-level multi-label molecular property task derived from MoleculeNet PCBA, distinct from the previously explored HIV task. It is not a different graph domain: both are molecular graphs, so success here would be cross-dataset evidence within molecular property prediction, not broad cross-domain replication.

The GOOD benchmark documentation describes GOOD-PCBA as graph-level prediction with Average Precision, and supports scaffold and size domain selections with covariate and concept shifts. The released GOOD-PCBA archive includes explicit processed split files for train, OOD validation, OOD test, ID validation, and ID test.

Use the **covariate shift with scaffold domain** for the first adapter. Do not use concept shift for the initial study because its split-generation procedure uses label-dependent statistics to construct environments.

## Provenance and size

The pinned GOOD mirror snapshot is:

- Dataset repository: `citrinegui/GOOD`
- Snapshot: `29cf40c24604cefaf95f9bd8eb055608ad09da86`
- Archive: `GOODPCBA.zip`
- Compressed size: 437,884,944 bytes
- Uncompressed archive size: 12,591,427,498 bytes
- SHA-256: `fea58cf7450da618768bb739c381acd2d059aa49285257deecaa739800b0e234`

The archive is large. A preflight should download and hash the complete archive, then extract only the required scaffold/covariate processed files rather than expanding the entire archive. The required selected split files are materially smaller than the full 12.6 GB archive expansion.

The GOOD repository README explicitly states that its datasets are under MIT and its code is under GPLv3. The pinned mirror manifest points to a separate dataset-license source document. The linked document could not be independently inspected in this audit, and the upstream PCBA/PubChem contributors may have source-specific terms. RID must consume the data artifacts without importing, copying, or vendoring GOOD's GPL-licensed implementation. See [the preliminary GOOD-PCBA licensing audit](GOODPCBA_LICENSE_AUDIT.md); do not redistribute the archive or extracted data until the upstream terms and attribution requirements are resolved.

## Group metadata and split semantics

The upstream GOOD-PCBA preprocessing source documents the following procedure:

1. Read each molecule's SMILES string.
2. Compute a Bemis-Murcko scaffold using RDKit.
3. Sort examples by the selected domain value.
4. Assign an explicit integer `domain_id` to each distinct scaffold.
5. For the covariate split, advance the train/OOD-validation/OOD-test partition only when the scaffold domain changes.

Therefore, the scaffold group identifier is an explicit field in the processed graph objects, generated deterministically from molecular structure; RID must read and validate that field, not infer groups from row order, labels, or filenames.

The intended upstream semantics are:

- `covariate_train`: training-side scaffold groups.
- `covariate_val`: held-out OOD validation scaffold groups.
- `covariate_test`: held-out OOD test scaffold groups.
- `covariate_id_val` and `covariate_id_test`: random ID subsets drawn from the training-side pool; these are not guaranteed to be scaffold-disjoint from `covariate_train`.

The adapter must independently verify that scaffold IDs are disjoint across train, OOD validation, and OOD test. It must not incorrectly describe the ID validation/test subsets as scaffold-disjoint.

## Preflight implementation status

A standalone metadata preflight command and manual GitHub Actions workflow have been added in `src/rid/benchmarks/gnn_lab/goodpcba_preflight.py` and `.github/workflows/goodpcba-preflight.yml`. They verify the pinned archive SHA-256, selectively extract the three scaffold/covariate split files, validate label/domain metadata, check group disjointness, and partition the OOD validation scaffold groups into discovery and validation sets. See [the preflight procedure](goodpcba-preflight.md).

**The archive preflight has not yet been executed.** Do not mark the metadata gate complete until the manual workflow passes and its artifact is reviewed. This is not a model adapter or performance experiment.

## RID experiment design

1. Freeze the GOOD mirror snapshot, archive SHA-256, selected files, loader versions, and dataset license/attribution record.
2. Load the processed PyG objects without importing GOOD's Python package.
3. Validate graph counts, label dimensions, missing-label masks, scaffold IDs, and split coverage.
4. Within `covariate_train`, make a deterministic scaffold-group-disjoint partition for few-shot support and old-task retention.
5. Split `covariate_val` by scaffold ID into disjoint discovery and validation groups. The same scaffold must never appear in both.
6. Keep `covariate_test` untouched until the code, model, thresholds, task metric, and analysis are frozen.
7. Implement multi-label loss with an explicit missing-label mask. Do not treat missing labels as negative labels.
8. Predeclare macro average-precision handling for tasks with no positive or no negative labels in a partition. Report the number of evaluable tasks and use the same task set for paired comparisons.
9. Report paired per-graph losses for RID's decision gate, retention degradation, acceptance coverage, abstention rate, and false-admission rate. Report task-level average precision separately.
10. Include a small CPU data/model smoke workflow and a separately scheduled full experiment. A smoke test proves data plumbing only.

Because the dataset is multi-label, the binary MolHIV adapter cannot be reused unchanged. The new adapter needs a multi-output head, masked binary-cross-entropy training, and a predeclared average-precision evaluator.

## Non-goals and limitations

- Do not claim that GOOD-PCBA proves transfer to non-molecular graph domains.
- Do not reuse the already exposed OGB MolHIV test split for confirmatory inference.
- Do not claim GOOD-PCBA results before the archive, split metadata, and loader pass preflight.
- Do not import GOOD's GPL-3.0 code into the Apache-2.0 RID runtime.
- Do not tune on `covariate_test`; if test results are inspected during development, they become exploratory.

The earlier OGB ogbg-ppa candidate remains blocked for species-disjoint evaluation because the required per-graph species metadata has not been verified. Its metadata gate is retained separately as an audit record.

## Evidence sources

- GOOD project and dataset documentation: https://github.com/divelab/GOOD
- GOOD-PCBA source documentation: https://good.readthedocs.io/en/latest/_modules/GOOD/data/good_datasets/good_pcba.html
- Pinned dataset manifest: https://huggingface.co/datasets/citrinegui/GOOD/blob/29cf40c24604cefaf95f9bd8eb055608ad09da86/dataset-manifest.json
- GOOD NeurIPS 2022 paper: https://papers.nips.cc/paper_files/paper/2022/hash/0dc91de822b71c66a7f54fa121d8cbb9-Abstract-Datasets_and_Benchmarks.html
