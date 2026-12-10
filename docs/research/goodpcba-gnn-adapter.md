# GOOD-PCBA multi-label GNN adapter

> **Archived status (2026-12-10):** this GOOD-PCBA model adapter is historical. Its dataset-specific runtime module has been removed from current `main` under the retired-dataset decision; do not treat the code examples as a supported installable API.

**Status:** reusable model, masked loss, and metrics implemented. Dataset-scale training and confirmatory experiments remain pending.

## Design

GOOD-PCBA has 128 binary assay tasks with missing labels. Missing values are NaN and must never be interpreted as negative labels.

- GoodPCBAGNN: two-layer graph convolutional encoder, graph mean pooling, and a configurable multi-output logit head.
- masked_bce_with_logits: averages binary cross-entropy only over finite targets. An all-missing batch contributes differentiable zero.
- per_task_average_precision: computes average precision independently for each task using observed labels only. Tasks without both classes are marked NaN and excluded from macro AP.
- evaluate: returns per-graph masked losses as well as aggregate metrics; graph losses are intended for later RID discovery/retention gates.

## Install

```bash
python -m pip install "ridpy[gnn]"
```

Scikit-learn is used for average precision and will be included in the optional GNN extra. Core RID imports do not require the graph stack.

## Limitations

This is the first reusable dataset-specific adapter, not a complete GOOD-PCBA experiment runner. Next, implement a dataset loader and frozen train/discovery/validation/retention protocol using exact scaffold group indices from the preflight artifact. The official OOD test split must remain unopened until protocol, candidate policy, seeds, and analysis are frozen. No RID performance result is claimed.
