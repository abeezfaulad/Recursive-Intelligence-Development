# S1 ToxCast fresh-task preflight

**Status:** implementation and synthetic regression tests; not yet executed on the pinned real dataset, not preregistered, and not confirmatory evidence.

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

1. Assay identities are allocated by a seed-namespaced SHA-256 ordering, before any label values are parsed: 50% meta-training, 25% development, 25% confirmatory. By default this is an individual-assay split and is explicitly marked exploratory. A curated JSON task-to-assay-family map can be supplied with `--task-group-map`; all assays in a family are then kept in the same role. Family grouping is required before confirmatory use because correlated assays must not cross task roles.
2. Molecules are assigned to scaffold groups independently of labels: 70% training, 10% discovery, 10% validation, 10% confirmatory. RDKit Bemis-Murcko scaffolds are computed unless an independently audited scaffold column is supplied.
3. Empty Murcko scaffolds are represented by a per-molecule acyclic canonical-SMILES group, avoiding the pathological assignment of all acyclic compounds to one shared scaffold.
4. The first CSV pass reads only SMILES/compound/scaffold metadata. After task and scaffold roles are fixed, a second pass accesses label cells only for training-partition rows. Missing labels remain missing. Each held-out assay receives five positive and five negative support compounds, selected from ten distinct training scaffold groups when feasible.
5. The confirmatory task identities and confirmatory compound-scaffold groups are frozen in the manifest. Query label values in discovery, validation, and confirmatory partitions are not inspected by this preflight.
6. No GOOD-PCBA task identities or outcomes are reused.

The exact MoleculeNet/DeepChem source bytes downloaded in the initial CI retrieval have SHA-256 `02c8b96da666884a13746e4891fc10b4f81f51fa14e0060df1db7da0223b46c6`; the CI workflow now fails closed if the upstream file differs. The first run exposed an invalid RDKit SMILES at CSV row 1041. The preflight now excludes RDKit parse/sanitization failures before label access and records the original row, compound ID, and SMILES hash in the manifest. This is a label-blind featurization eligibility filter; its exact exclusions must be reviewed before preregistration.\n\nThe default minimum of 80 support-feasible confirmatory assay tasks is an operational feasibility floor only. It is not a power calculation. Even after family grouping, task dependence within the confirmatory population requires cluster-aware inference and a documented effective-sample-size/power analysis.

## Run

First obtain the exact MoleculeNet/DeepChem source file from its documented source URL. Record the source release, retrieval date, source URL, file size, and SHA-256 in the experiment record. Independently review the source/license and attribution before use. Then:

```bash
python -m pip install -e ".[toxcast,dev]"
rid-s1-toxcast-preflight \
  --csv toxcast_data.csv.gz \
  --expected-sha256 <independently-verified-sha256> \
  --output s1-toxcast-preflight/manifest.json
```

The generated manifest contains the dataset checksum, task roles and family roles, scaffold roles, exact development/confirmatory support examples, per-task training-side support feasibility, pipeline source hash, and explicit leakage policy.

## What this does not establish

- It does not prove that the real data meet the support feasibility threshold until run against the pinned source file.
- It does not establish statistical power or independent task sampling; assay dependencies require analysis.
- It does not train a model, compare RID against a parameter/compute-matched control, or establish transfer.
- It does not authorize opening confirmatory query labels.
- It does not constitute a formal preregistration. Before confirmation, freeze the exact data hash, featurizer, training code, baseline-selection rule, primary endpoint, missing-label policy, inference procedure, practical margin, stopping rule, and analysis code in a public timestamped protocol.

## Next experimental sequence

1. Run and review this preflight on the exact source file.
2. Curate and independently audit an assay-family mapping from source metadata; independently audit task allocation, scaffold separation, support selection, and missing-label handling.
3. Freeze a parameter- and compute-matched comparison: plain GINE, conventional capacity-matched control, RID first-order, RID second-order, shuffled-relation control, and no-relation ablation.
4. Use only meta-training tasks for encoder fitting and development tasks/discovery compounds for hyperparameter exploration and validation compounds for model and baseline selection.
5. Validate the complete adaptation-map assumptions needed by the few-shot transfer theorem; graph similarity alone is not sufficient.
6. Publish the exact protocol and code revision before opening confirmatory task/compound query labels.
7. Run the confirmatory comparison once. If it fails, report NOT DEMONSTRATED; do not retune on the same confirmatory population.
