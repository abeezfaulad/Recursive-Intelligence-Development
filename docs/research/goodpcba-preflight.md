# GOOD-PCBA metadata preflight

**Status:** implementation and manual workflow added; the pinned archive has not yet been downloaded and the workflow has not yet run. This is not a GNN adapter or an experiment.

## What the preflight does

The command `rid-goodpcba-preflight`:

1. Requires the exact pinned GOODPCBA archive size and SHA-256.
2. Checks the three selected scaffold/covariate split members against the pinned manifest's uncompressed sizes and ZIP CRC values.
3. Extracts only `covariate_train.pt`, `covariate_val.pt`, and `covariate_test.pt`; it does not expand the full 12.6 GB archive.
4. Loads the PyG collated objects only after the complete archive hash has passed.
5. Requires an explicit non-negative integer `domain_id` per graph and a consistent binary multi-label matrix with missing labels represented as NaN.
6. Checks that scaffold domain IDs are disjoint across official train, OOD validation, and OOD test.
7. Splits the official OOD validation set into deterministic, scaffold-disjoint discovery and validation partitions.
8. Saves a JSON summary and the exact group/graph indices used for the internal validation split.

The script imports PyTorch Geometric only when it loads the pinned processed files. It does not import or vendor GOOD's GPL-3.0 loader code.

## Run locally

Download the exact `GOODPCBA.zip` file from the pinned mirror snapshot documented in [the dataset assessment](second-dataset-assessment.md). Then install the optional graph dependencies and run:

```bash
python -m pip install "ridpy[gnn]"
rid-goodpcba-preflight \
  --archive /path/to/GOODPCBA.zip \
  --output-dir goodpcba-preflight-results \
  --seed 2026
```

The command fails closed on archive hash/size mismatch, missing split members, metadata shape errors, missing scaffold IDs, label-format errors, or group leakage.

## GitHub Actions

The manual workflow is `.github/workflows/goodpcba-preflight.yml`. It downloads the pinned archive, installs the optional graph stack, runs the preflight, and uploads the JSON evidence artifact. It is deliberately not part of ordinary pull-request CI because the archive and extracted splits are large.

Run it only after reviewing the dataset terms and confirming that the upstream artifact remains available at the pinned snapshot. The workflow's successful completion will establish data provenance/split preflight only.

## What it does not establish

- It does not train a GNN or measure RID performance.
- It does not prove that the dataset license permits redistribution; verify source terms and attribution separately.
- It does not create a fully independent graph-domain replication: GOOD-PCBA is molecular, as is MolHIV.
- It does not establish that a future-task policy has adequate power, calibrated false-admission risk, or useful coverage.
- It does not access or tune on the official OOD test labels; those remain reserved for a later frozen experiment.
