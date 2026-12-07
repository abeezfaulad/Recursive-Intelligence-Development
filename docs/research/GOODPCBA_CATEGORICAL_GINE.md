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

## Pinned-archive smoke evidence (2026-12-06)

The revised model completed the pinned GOOD-PCBA CPU smoke workflow:

- Workflow run: `47695042894`
- Tested code commit: `109d2237276ca823832f3b22ed2e78b81fbc801d500e632e890ded902ce3592c`
- Workflow conclusion: success
- Dataset: pinned GOOD-PCBA scaffold-covariate archive
- Seed: 2026; one epoch; CPU
- Sampled graphs: 256 train, 128 discovery, 128 validation
- Tasks: 128; train-fitted atom vocabulary widths: 9; bond vocabulary widths: 3
- Scaffold audit: 83,440 train groups; 9,796 OOD-validation groups, split into 4,898 discovery and 4,898 validation groups

Observed smoke metrics:

| Partition | Mean masked BCE | Macro average precision | Evaluable tasks |
|---|---:|---:|---:|
| Discovery | 0.57233 | 0.11266 | 60 |
| Validation | 0.57273 | 0.10673 | 46 |

The official OOD test data was not loaded by the model loader or used for
training/evaluation. The archive preflight inspected OOD-test metadata only.

These numbers establish that the pinned archive loads, train-only categorical
vocabularies can be constructed, the bond-aware GINE completes a forward and
backward pass, and the masked multi-label metrics execute. They do not
establish a gain over a baseline: this was a one-epoch, small-subset smoke
test without tuning, paired RID intervention comparison, or confirmatory
inference.


## Final-head CPU smoke rerun

- Workflow run: 47696316631 (success)
- PR branch revision: 2cedb6c1f6a6975659d60605d8374815a36cb3f999ec04c877feb174f61fdb75
- Pinned archive snapshot: 29cf40c24604cefaf95f9bd8eb055608ad09da86
- Archive SHA-256: fea58cf7450da618768bb739c381acd2d059aa49285257deecaa739800b0e234
- CPU, seed 2026, one epoch, batch size 32
- 256 training, 128 discovery, 128 validation graphs; 128 tasks
- Train loss: 0.64210
- Discovery masked BCE: 0.57233; macro AP: 0.11266 (60 evaluable tasks)
- Validation masked BCE: 0.57273; macro AP: 0.10673 (46 evaluable tasks)
- Scaffold groups: 83,440 train; 9,796 OOD-validation, split into 4,898 discovery and 4,898 validation groups.

The loader did not load the official OOD test partition. The workflow confirms
the pinned categorical/bond-aware GINE loads, trains, and evaluates on the
declared small partitions. It is not a candidate-intervention experiment and
does not establish RID benefit.
