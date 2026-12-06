# GOOD-PCBA categorical GINE model

The GOOD-PCBA smoke model uses a bond-aware GINE architecture rather than
feeding integer atom-category IDs directly into a floating-point GCN.

## Feature contract

- Atom and bond feature columns must be finite integer category IDs.
- The loader derives each column's vocabulary from the official training
  partition only. Discovery and validation features never expand the
  vocabulary.
- Embedding index zero is reserved for unknown categories. Known training
  category IDs are shifted by one before embedding lookup.
- Non-integral feature matrices are rejected. They require a separately
  specified continuous-feature encoder rather than implicit truncation.
- If a graph dataset has no bond attributes, zero edge embeddings are used;
  the current GOOD-PCBA path should be checked against the actual archive
  schema before treating this fallback as appropriate.

## Model

The model sums per-column atom embeddings, applies two GINE message-passing
layers with embedded bond features, mean-pools node states per graph, and
predicts all PCBA tasks. The masked BCE objective ignores unobserved labels.
Tasks without both observed classes are omitted from macro average precision.

## Validation status and limitations

The unit tests exercise vocabulary construction, unknown-category mapping,
non-integral feature rejection, forward propagation, and masked-label
metrics. A passing test suite does not establish that the pinned GOOD-PCBA
archive uses the expected categorical schema; the data preflight and a real
archive smoke run must still confirm that. This model change is not a
confirmatory RID-versus-baseline result and does not establish a performance
gain.
