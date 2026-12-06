# Second graph-level dataset assessment

**Status:** dataset candidate selected for adapter design; no experiment has been run and no licence review has been independently signed off.

## Recommendation: OGB ogbg-ppa

Use OGB's graph-property dataset ogbg-ppa as the next graph-level dataset candidate, subject to pinning the OGB release and verifying the downloaded package's current terms before execution.

The official OGB graph-property documentation describes:

- 158,100 protein-association neighborhood graphs.
- Approximately 243 nodes and 2,266 edges per graph on average.
- A 37-class graph-level classification task.
- A species split: validation and test graphs come from species not present in training, while retaining the same broad taxonomic classes.
- Seven-dimensional edge features describing confidence across association evidence types.
- CC0 licence as stated in the official OGB documentation.

Official source: https://ogb.stanford.edu/docs/graphprop/

## Why it is a useful second dataset

It differs materially from ogbg-molhiv:

| Dimension | ogbg-molhiv | ogbg-ppa |
|---|---|---|
| Domain | Molecular compounds | Protein-association neighborhoods |
| Prediction | Binary graph classification | 37-class graph classification |
| Split | Molecular scaffold | Species |
| Main metric | ROC-AUC | Accuracy |
| Edge information | Categorical bond features | Seven-dimensional continuous edge features |

This is a distinct graph-level task and data source, not a second split of MolHIV. It can test whether any RID effect transfers beyond molecular property prediction. It is still an OGB benchmark, so it should not be described as fully independent external replication by itself.

## Required adapter design

The current MolHIV adapter cannot be reused unchanged: it assumes binary labels and categorical atom/bond embeddings. The PPA adapter must be a separate implementation with:

1. A graph-level 37-class output head and cross-entropy objective.
2. Correct handling of PPA node features and its seven-dimensional continuous edge features.
3. Matched GCN and edge-aware GAT baselines, with clearly documented treatment of edge attributes in each architecture.
4. A deterministic, species-aware split inside the official training pool for support, discovery, validation, and retention. Do not randomly split individual graphs if this lets the same species leak across decision partitions.
5. Official validation and test indices held outside RID selection. The official test is evaluated only after code, model, thresholds, and analysis are frozen.
6. Episode-level paired outputs and the correct cluster identifier (species, not graph row) for inference.
7. A CPU smoke configuration and a separately scheduled longer run; graph sizes make the PPA run materially more expensive than MolHIV.
8. Dataset release/version, split indices, licence terms, exact commit, package versions, hardware, and all failed/abstained runs archived.

## Blocking issue: species metadata

Before implementing the split helper, inspect the pinned OGB release and confirm how the dataset exposes species membership for each graph. The official train/validation/test index lists alone are not sufficient to construct species-disjoint discovery and validation partitions inside training. If species identifiers cannot be recovered from documented metadata, do not claim internal species-disjoint validation; instead redesign the experiment around the strongest documented grouping available and state the limitation.

## Confirmatory status

The OGB MolHIV official test split has already been exposed by the one-epoch development smoke run. Do not reuse it for confirmatory inference. The PPA official test split has not been run by RID in this repository at the time of this assessment, but it must remain untouched until the PPA adapter, preregistration, and analysis are frozen. Opening its metrics for development makes it exploratory thereafter.

A successful adapter smoke test would verify data plumbing only. It would not establish RID performance, superiority, or novelty.
