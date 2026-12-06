# OGB PPA species-metadata gate and split protocol

**Status:** species-aware split utility implemented; the full PPA model/experiment is blocked pending a verified graph-to-species mapping.

## Dataset metadata audit

OGB documents ogbg-ppa as 158,100 protein-association neighborhood graphs, 37-way taxonomic-group classification, and a species-based official split. It describes seven-dimensional edge attributes and states the dataset is CC0. See the [official OGB graph-property documentation](https://ogb.stanford.edu/docs/graphprop/).

The standard OGB PyG graph-property loader's metadata for this dataset declares edge attributes, no node attributes, and no additional node files. The graph object exposes graph structure, edge attributes, and graph label; the documented loader does not expose a per-graph species identifier. The 37-way label is a taxonomic group, not an individual species identifier. See the [OGB loader source](https://github.com/snap-stanford/ogb/blob/master/ogb/graphproppred/dataset_pyg.py) and [metadata table](https://github.com/snap-stanford/ogb/blob/master/ogb/graphproppred/master.csv).

Therefore, stratifying on the 37-class label would not establish species-disjoint internal partitions. It would allow the same species to occur in multiple partitions.

## Implemented safeguards

The ppa_protocol module provides a complete CSV mapping loader and a deterministic, label-stratified, species-disjoint partitioner. The loader rejects missing, duplicate, out-of-range, or blank graph indices. The partitioner rejects species with inconsistent class labels, requires enough species per class for each partition, assigns each graph exactly once, and checks for species overlap.

The mapping loader validates structure only. It cannot establish authenticity, source alignment, or correspondence to the exact OGB release. Independent provenance audit is mandatory.

## Blocking prerequisite

Do not run a PPA RID experiment until a verified graph-index-to-species mapping is obtained from an authoritative source and reconciled with the exact OGB release. Archive its source, checksum, licence/terms, graph count, dataset release, and validation procedure. If no such mapping can be obtained, PPA cannot support a claim of internal species-disjoint validation using the public OGB loader. Choose a different dataset with documented group identifiers.

## Model design after the metadata gate

- OGB exposes no native node attributes for ogbg-ppa. Any node features must be explicitly derived from graph structure (for example, degree and log-degree) and applied identically to all models.
- GCN and GAT comparisons must document their use of seven-dimensional edge confidence features. GAT can consume the full edge vector; GCN requires an explicitly defined scalar edge-weight reduction or separate edge-feature aggregation. These are different inductive biases.
- The output layer must predict 37 classes and use cross-entropy; report accuracy as the official metric.
- Keep official validation and test species outside model selection, RID gates, and threshold tuning. Once official test metrics are viewed, they are exploratory.

## Reproduction gates

1. Verify dataset release and CC0 statement against official OGB documentation.
2. Verify and checksum the species mapping.
3. Freeze partition proportions, support budget, candidate interventions, retention tolerance, seeds, and analysis in the preregistration.
4. Mechanically test species disjointness across all internal partitions.
5. Run a small CPU pipeline smoke test before any long run.
6. Archive run-level predictions, group assignments or a privacy-safe checksum/index map, environment, exact commit, and all abstentions/failures.

A successful smoke run is not evidence of improved transfer. No PPA experiment or RID superiority claim is reported.
