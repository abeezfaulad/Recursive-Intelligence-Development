# OGB MolHIV: first real-data pipeline smoke report

**Date:** 2026-12-06  
**Dataset:** OGB `ogbg-molhiv`  
**Split:** official scaffold split  
**Workflow:** [GitHub Actions run 47614212983](https://github.com/abeezfaulad/recursive-intelligence-development/actions/runs/47614212983)  
**Artifact:** `rid-ogb-molhiv-7ac29ae4756b15e77da2a7c8606b9cd9969871031ec2449df867b62162169177`

## Execution configuration

- One seed, one training epoch, CPU-only
- 64 support graphs
- 256 discovery graphs
- 256 validation graphs
- 256 retention graphs for each gate
- 4,113 official validation graphs
- 4,113 official test graphs
- 41,127 total graphs

## Result

| Architecture | Baseline test ROC-AUC | RID test ROC-AUC | Difference | RID committed |
|---|---:|---:|---:|---|
| GCN | 0.675451 | 0.675451 | 0.000000 | No |
| GAT | 0.453108 | 0.453108 | 0.000000 | No |

RID abstained for both architectures and retained the no-edge-thinning baseline. The identical baseline/RID scores are therefore expected. They do not demonstrate equivalence, improvement, or non-inferiority.

## What this establishes

- OGB MolHIV downloaded and loaded successfully.
- Categorical atom and bond features passed through the model implementations.
- GCN and GAT training, discovery, validation, and official-split evaluation completed.
- The RID decision gate abstained without making an unsupported structural change.
- The workflow archived machine-readable CSV/JSON results and environment metadata.

## What this does not establish

- No statistically meaningful estimate: one seed and one epoch are inadequate.
- No useful GNN benchmark: the models were trained from scratch on only 64 support graphs.
- No advantage for RID: no candidate passed the gate.
- No validation of the full five-module RID architecture: the intervention is training-time stochastic edge thinning.
- No confirmatory result: internal gate partitions are random stratified subsets of official train, not scaffold-disjoint from each other.

## Test-set exposure and future protocol

This smoke workflow evaluated the official OGB test split and its metrics were inspected. Therefore, this split is now considered exposed for research-development purposes and must not be presented as an untouched confirmatory test in later work. Future confirmatory claims must use a fresh independent dataset or a new pre-registered external test source not used for development decisions.

## Software compatibility finding

OGB 1.3.6 loads its cached PyG dataset using `torch.load` without explicitly setting `weights_only`. PyTorch 2.6 changed that default and the initial run failed. The optional `ogb` extra therefore constrains PyTorch to `>=2.2,<2.6`, avoiding a global unsafe deserialization override. The subsequent compatible run succeeded with PyTorch 2.5.1+cpu, PyG 2.8.1, OGB 1.3.6, and NumPy 2.4.6.

This report is a transparent software smoke record, not a performance claim.
