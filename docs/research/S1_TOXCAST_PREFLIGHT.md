# S1 ToxCast fresh-task preflight

**Status:** the pinned real dataset has passed both an initial identity-level preflight and a provisional family-grouped preflight. Neither run is preregistered or confirmatory evidence.

## Why this dataset

MoleculeNet ToxCast contains 617 binary assay tasks over approximately 8.6k compounds. Labels are sparse and missing values must remain missing, never be recoded as negatives. DeepChem documents the raw source as `toxcast_data.csv.gz` and describes over 600 qualitative assays. The EPA's current ToxCast resource documents a newer invitrodb v4.3 release (August 2025); this S1 candidate deliberately uses the named MoleculeNet/DeepChem release for comparability, not an unpinned mixture of current EPA tables.

Sources:
- DeepChem ToxCast loader and source URL: https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/toxcast_datasets.py
- DeepChem MoleculeNet documentation: https://deepchem.readthedocs.io/en/stable/api_reference/moleculenet.html
- Dataset card: https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_ToxCast
- EPA ToxCast data release information: https://www.epa.gov/comptox-tools/exploring-toxcast-data
- ToxCast primary dataset paper: Richard et al. (2016), https://doi.org/10.1021/acs.chemrestox.6b00135
- MoleculeNet benchmark: Wu et al. (2018), https://doi.org/10.1039/C7SC02664A

## Frozen design implemented by the preflight

The command `rid-s1-toxcast-preflight` takes a local CSV/CSV.GZ and requires the independently verified SHA-256 as an explicit argument. It will not silently download or accept an unpinned changing dataset.

1. Assay identities are allocated by a seed-namespaced SHA-256 ordering, before any label values are parsed: 50% meta-training, 25% development, 25% confirmatory. By default this is an individual-assay split and is explicitly marked exploratory. A provisional JSON task-to-assay-family map is supplied with `--task-group-map`; all assays in a family are then kept in the same role. The current map is a name-normalization heuristic, not an EPA-curated ontology, and requires independent metadata review before confirmatory use.
2. Molecules are assigned to scaffold groups independently of labels: 70% training, 10% discovery, 10% validation, 10% confirmatory. RDKit Bemis-Murcko scaffolds are computed unless an independently audited scaffold column is supplied.
3. Empty Murcko scaffolds are represented by a per-molecule acyclic canonical-SMILES group, avoiding the pathological assignment of all acyclic compounds to one shared scaffold.
4. The first CSV pass reads only SMILES/compound/scaffold metadata. After task and scaffold roles are fixed, a second pass accesses label cells only for training-partition rows. Missing labels remain missing. Each held-out assay receives five positive and five negative support compounds, selected from ten distinct training scaffold groups when feasible.
5. The confirmatory task identities and confirmatory compound-scaffold groups are frozen in the manifest. Query label values in discovery, validation, and confirmatory partitions are not inspected by this preflight.
6. No GOOD-PCBA task identities or outcomes are reused.

The exact MoleculeNet/DeepChem source bytes have SHA-256 `02c8b96da666884a13746e4891fc10b4f81f51fa14e0060df1db7da0223b46c6` (404,948 bytes); the CI workflow now fails closed if the upstream file differs. The first run exposed invalid RDKit SMILES. The completed label-blind preflight excluded 18 parse/sanitization failures, records their original CSV rows and SMILES hashes, and preserves the raw row count in the manifest. These exclusions must be independently reviewed before preregistration.

The default minimum of 80 support-feasible confirmatory assay tasks is an operational feasibility floor only. It is not a power calculation. Even after family grouping, task dependence within the confirmatory population requires cluster-aware inference and a documented effective-sample-size/power analysis.

## Run

First obtain the exact MoleculeNet/DeepChem source file from its documented source URL. Record the source release, retrieval date, source URL, file size, and SHA-256 in the experiment record. Independently review the source/license and attribution before use. Then:

```bash
python -m pip install -e ".[toxcast,dev]"
rid-s1-toxcast-preflight \
  --csv toxcast_data.csv.gz \
  --expected-sha256 <independently-verified-sha256> \
  --task-group-map data/protocols/toxcast_task_group_map.provisional.json \
  --output s1-toxcast-preflight/manifest.json
```

The generated manifest contains the dataset checksum, task roles and family roles, scaffold roles, exact development/confirmatory support examples, per-task training-side support feasibility, pipeline source hash, and explicit leakage policy.

## Companion audits

- [EPA assay crosswalk provenance and version-compatibility audit](S1_EPA_CROSSWALK_PROVENANCE.md)
- [Independent-unit and power sensitivity audit](S1_INDEPENDENT_UNITS_AND_POWER_AUDIT.md)

These companion documents make the official-source retrieval state, provisional cluster-size distribution, and design-only power assumptions explicit. They do not authorize confirmatory access.

## What this does not establish

- The initial identity-level run meets the support feasibility threshold, but this does not establish that the provisional assay-family grouping is valid or that the grouped confirmatory population retains enough independent tasks.
- It does not establish statistical power or independent task sampling; assay dependencies require analysis.
- It does not train a model, compare RID against a parameter/compute-matched control, or establish transfer.
- It does not authorize opening confirmatory query labels.
- It does not constitute a formal preregistration. Before confirmation, freeze the exact data hash, featurizer, training code, baseline-selection rule, primary endpoint, missing-label policy, inference procedure, practical margin, stopping rule, and analysis code in a public timestamped protocol.

## Next experimental sequence

1. Independently review the provisional name-normalization map against official EPA/invitrodb assay-component and endpoint metadata; correct and freeze it.
2. Run and review the family-grouped preflight on the exact source file; independently audit task allocation, scaffold separation, support selection, and missing-label handling.
3. Freeze a parameter- and compute-matched comparison: plain GINE, conventional capacity-matched control, RID first-order, RID second-order, shuffled-relation control, and no-relation ablation.
4. Use only meta-training tasks for encoder fitting and development tasks/discovery compounds for hyperparameter exploration and validation compounds for model and baseline selection.
5. Validate the complete adaptation-map assumptions needed by the few-shot transfer theorem; graph similarity alone is not sufficient.
6. Publish the exact protocol and code revision before opening confirmatory task/compound query labels.
7. Run the confirmatory comparison once. If it fails, report NOT DEMONSTRATED; do not retune on the same confirmatory population.


## Observed real-data preflight result

The pinned source was successfully downloaded and the preflight completed in [workflow run 48235699392](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48235699392). Manifest/checksum artifact: [rid-s1-toxcast-preflight](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48235699392/artifacts/16252008978).

| Quantity | Observed |
|---|---:|
| Raw compounds | 8,597 |
| RDKit-valid compounds | 8,579 |
| Invalid SMILES excluded label-blind | 18 |
| Assay tasks | 617 |
| Meta-training / development / confirmatory tasks | 308 / 154 / 155 |
| Support-feasible development tasks | 154 / 154 |
| Support-feasible confirmatory tasks | 155 / 155 |
| Train / discovery / validation / confirmatory scaffold groups | 3,126 / 446 / 446 / 448 |
| Train / discovery / validation / confirmatory compounds | 6,509 / 795 / 607 / 668 |

All 155 identity-level confirmatory tasks have a five-positive/five-negative support set selected from ten distinct training scaffold groups. All 154 development tasks also meet this training-side support feasibility rule. The manifest confirms that query label values in discovery, validation, and confirmatory compound partitions were not parsed.

**Critical limitation:** this run used `individual_assay_identity_only` task allocation because no independently reviewed assay-family mapping was supplied. Related assay endpoints may therefore appear in different task roles. The result is a successful data-feasibility preflight, **not** an independent task-family holdout, preregistration, model comparison, or scientific S1 pass. A curated family map and cluster-aware confirmatory inference plan are still mandatory.


## Provisional family-grouped real-data preflight

A second run used the provisional map `data/protocols/toxcast_task_group_map.provisional.json`. It completed successfully in [workflow run 48236135897](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48236135897); artifact: [grouped preflight manifest and checksum](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48236135897/artifacts/16252439038).

| Quantity | Observed |
|---|---:|
| Task-name families in provisional map | 378 |
| Meta-training / development / confirmatory families | 189 / 94 / 95 |
| Meta-training / development / confirmatory assay tasks | 332 / 137 / 148 |
| Support-feasible development tasks | 137 / 137 |
| Support-feasible confirmatory tasks | 148 / 148 |
| Provisional task-map SHA-256 | `fe5439f58d35ec36b50659d6d7bbc787b4501fa516bcfa36d3366b6166635815` |
| Preflight implementation SHA-256 | `f0229cf6d0a6779e41ddf22f37c966785d95f5079c2c60627f09308f6ee4fd38` |

The grouped run used the same pinned data bytes and the same 70/10/10/10 scaffold partition as the identity-level run. All 148 assay tasks in the provisional confirmatory family partition have five positive and five negative support molecules drawn from ten distinct training scaffold groups. The manifest again confirms that query labels in discovery, validation, and confirmatory compound partitions were not parsed.

**Interpretation:** this is a successful *provisional family-grouped feasibility screen*. The grouping map is generated from task-name normalization rules, not an independently reviewed EPA assay ontology. The 95 groups are not proven independent statistical units, and the 148 assay tasks are not 148 independent observations. Do not preregister or open confirmatory outcomes until the map is crosswalked against official assay-component/endpoint metadata, the family allocation is independently reviewed, and inference is clustered at an appropriate family level.
