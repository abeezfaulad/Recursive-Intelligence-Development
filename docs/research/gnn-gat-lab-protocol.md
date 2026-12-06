# RID GCN/GAT Few-Shot Laboratory Protocol

**Status:** implementation protocol and synthetic smoke harness; not real-data evidence.

## Primary question

Does a RID-governed structural intervention improve few-shot performance on
previously unseen graph examples, relative to a matched fixed-structure GNN,
while keeping performance on a retained/old-task set within a predeclared
tolerance?

The first implementation uses two-layer graph-level GCN and GAT encoders.
PyTorch Geometric provides the convolution operators; RID is evaluated as a
decision layer around a bounded structural intervention (stochastic edge
thinning during support training).

## Experimental separation

Each seed creates five disjoint graph collections:

1. **Support:** 12 graphs used to fit each candidate model.
2. **Discovery:** 24 future-task graphs used to rank candidate interventions.
3. **Validation:** 24 fresh future-task graphs used only to validate the single
   candidate selected on discovery.
4. **Retention-discovery:** 24 old-task graphs used to measure damage during discovery.
5. **Retention-validation:** 24 separately generated old-task graphs used only during validation.
6. **Final query:** 48 untouched future-task graphs used only after the RID
   decision has been made.

The same generated collections are paired across GCN/GAT candidate comparisons.
The support set is shared by candidates. Discovery and validation future-task
graphs are separate, retention graphs are separately generated for each gate,
and the final query generator uses a separate seed range.

## Baselines and intervention

- **Fixed baseline:** edge keep probability 1.0 (no edge thinning).
- **RID candidates:** edge keep probabilities 0.9 and 0.75 during training.
- **Architectures:** two-layer GCN and two-layer GAT, each with a graph-level
  mean-pooling readout.
- **Decision:** RIDFramework.evaluate_and_apply_validated; validation is
  called for only the top discovery candidate that passed the initial gate.
  Failed validation results in abstention. The final query set is not passed
  to RID and does not influence candidate selection.

The current adapter records the chosen intervention in RID's versioned state
and consumes its payload in the GNN training loop. It is not a complete
five-module integration.

## Primary metrics

- Paired final-query accuracy difference: accuracy(RID) - accuracy(fixed).
- Retention damage on old-task graphs.
- RID commit/acceptance rate (coverage).
- Per-architecture and per-seed results.
- Training epochs and device are recorded.

The CLI writes runs.json, runs.csv, summary.json, and environment.json. Run-level
query correctness is retained for later paired/cluster-aware analysis; environment
metadata records Python, PyTorch, PyG, NumPy, platform, device, and commit SHA when
provided by CI. The included 95% normal interval
across seeds is descriptive only. Small seed counts are underpowered; use
paired task-level and graph-cluster-aware inference for confirmatory work.

## Cluster-aware inference helper

The RID package includes a paired percentile cluster-bootstrap helper in
rid.benchmarks.paired_inference. It resamples independent clusters rather than
individual observations and can widen intervals with a predeclared Bonferroni
family size. See [the statistical-method notes](CLUSTER_AWARE_INFERENCE.md).
This helper is not yet validated for the eventual graph sampling design; check
coverage and power by simulation before using it for confirmatory inference.

## Run

Install the optional graph stack:

~~~bash
python -m pip install -e ".[gnn]"
python -m rid.benchmarks.gnn_lab.synthetic --seeds 3 --epochs 20
~~~

For a quick CPU smoke test:

~~~bash
python -m rid.benchmarks.gnn_lab.synthetic --seeds 2 --epochs 2 --output-dir gnn-lab-smoke
~~~

No public dataset is downloaded by this command. It is suitable for validating
the code path, not for a scientific performance claim.

## Real-data stages still required

1. **Development only:** Cora, CiteSeer, and PubMed can verify node-level
   GCN/GAT plumbing, but Planetoid experiments are transductive on one graph.
   They do not establish transfer to unseen graphs.
2. **Graph-level transfer:** use multiple independently sourced graph-level
   datasets (for example MUTAG, PROTEINS, and NCI1) with graph-level splits.
   Check dataset licences, provenance, label definitions, and feature
   compatibility before use. Run within-dataset few-shot tasks first.
3. **External temporal test:** ogbn-arxiv is a large temporal node-prediction
   benchmark, but it is transductive; use its official temporal split and do
   not describe it as unseen-graph generalization.
4. Freeze preprocessing, support/query protocol, hyperparameters, candidate
   set, retention tolerance, analysis, and commit before the final test.
5. Report paired effect sizes, confidence intervals, task-family results,
   retention violations, false admissions, acceptance coverage, compute,
   memory, failures, and negative outcomes.

## Evidence classification

- Passing unit tests means the software path behaves as tested.
- A synthetic smoke run means the training/evaluation pipeline executes on a
  generated toy task.
- Real-data validation requires archived raw configuration, dataset/version
  and licence metadata, exact commit SHA, environment, all run-level results,
  and independent test splits.
- A result supports a performance claim only if the preregistered real-data
  analysis demonstrates a practically meaningful advantage over matched
  baselines with retention constraints satisfied.

Do not claim RID outperforms GCN, GAT, PyTorch Geometric, or other AI systems
from the synthetic smoke harness.

## Dataset source notes (preliminary, not a licence clearance)

- PyG documents Cora, CiteSeer, and PubMed as Planetoid citation networks with
  node masks; each is one graph, so these are transductive node-classification
  development checks, not independent unseen-graph transfer tests.
- PyG's TUDataset loader includes graph-level collections such as MUTAG
  (188 graphs, 2 classes), PROTEINS (1,113 graphs, 2 classes), and IMDB-BINARY
  (1,000 graphs, 2 classes). Some datasets have no node labels/attributes;
  feature construction must be declared and identical across methods.
- OGB lists ogbn-arxiv under CC-0 and specifies a publication-year split:
  train through 2017, validation in 2018, and test from 2019 onward. It remains
  one visible citation graph and is a temporal transductive test, not an
  unseen-graph test.
- PyG loader documentation is not itself proof that every upstream dataset's
  licence permits every intended use or redistribution. Before downloading or
  publishing artifacts, verify the upstream terms for each selected dataset
  and record the exact version and source.

Sources:
- PyG Planetoid: https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.datasets.Planetoid.html
- PyG TUDataset: https://pytorch-geometric.readthedocs.io/en/stable/generated/torch_geometric.datasets.TUDataset.html
- OGB node-property datasets (ogbn-arxiv): https://ogb.stanford.edu/docs/nodeprop/

### First real-data candidate: OGB ogbg-molhiv

The first licence-cleared candidate to investigate is OGB's graph-level
ogbg-molhiv dataset: 41,127 molecular graphs, binary classification, ROC-AUC
evaluation, and a scaffold split intended to separate molecular frameworks.
The official OGB graph-property documentation marks the dataset family
including ogbg-molhiv as MIT-licensed. This makes it a stronger first choice
than assuming a TU Dortmund dataset is unrestricted.

Before running it, pin the OGB release and loader, verify the current dataset
terms in the downloaded package/source, and archive the official scaffold split.
Do not use the official test labels for candidate selection. Create nested,
scaffold-disjoint adaptation/support, discovery, validation, and retention
partitions only within the permitted development pool; reserve the official
test split for the final untouched evaluation. Use a categorical atom-feature
encoder rather than treating integer category IDs as continuous measurements.
The optional real-data adapter is implemented at
rid.benchmarks.gnn_lab.ogb_molhiv; it is not considered executed until the
manual workflow completes and its artifact is reviewed.

Official source: https://ogb.stanford.edu/docs/graphprop/

## OGB MolHIV implementation and execution

Install and run locally (the dataset is downloaded by OGB on first use). The
ogb extra currently constrains PyTorch to below 2.6 because OGB 1.3.6's cached
PyG dataset loader calls torch.load without explicitly setting weights_only;
PyTorch 2.6 changed that default. The project avoids unsafe global
deserialization overrides and pins a compatible version instead:

~~~bash
python -m pip install -e ".[ogb]"
rid-ogb-molhiv --seeds 3 --epochs 20 --output-dir ogb-molhiv-results
~~~

Or run the manual GitHub Actions workflow named **RID OGB MolHIV Real-Data
Experiment**. It installs CPU PyTorch, runs the test suite, executes the
experiment, and archives CSV/JSON results. This workflow has not been run
merely by adding it to the repository; its completion and artifact review are
required before reporting a real-data result.

The adapter uses OGB's categorical atom and bond feature vocabularies, a
two-layer GCN or edge-aware GAT, binary cross-entropy training, and OGB's
ROC-AUC evaluator. It takes support/discovery/validation/retention samples only
from OGB's official training indices. The official scaffold validation and test
splits are never passed to the RID selection gate. The official test split is
evaluated only after the decision. Internal partitions are stratified random
subsets of official train, not scaffold-disjoint from each other; this is a
known limitation. The intervention is stochastic edge thinning during
training, so it tests one narrow regularization action rather than general
knowledge-structure evolution.

## First OGB MolHIV smoke execution (2026-12-06)

GitHub Actions run:
https://github.com/abeezfaulad/recursive-intelligence-development/actions/runs/47614212983

Artifact: rid-ogb-molhiv-7ac29ae4756b15e77da2a7c8606b9cd9969871031ec2449df867b62162169177.

This was one seed, one training epoch, CPU-only, with 64 support graphs,
256 discovery graphs, 256 validation graphs, and 256 retention graphs per gate.
The official scaffold validation and test partitions each contained 4,113
graphs. The OGB dataset loaded and the GCN/GAT experiment completed.

| Model | Official test ROC-AUC, baseline | Official test ROC-AUC, RID | RID commit |
|---|---:|---:|---:|
| GCN | 0.675451 | 0.675451 | No |
| GAT | 0.453108 | 0.453108 | No |

RID abstained for both architectures, so the paired difference was exactly
zero. These scores are not useful estimates of model quality: one epoch and
one seed are severely underpowered. They are recorded only to show the code
path ran against the real dataset.

**Test-set exposure warning:** this smoke workflow evaluated and exposed the
official OGB test metrics. Do not treat this official test split as an
untouched confirmatory test in future work. Any future confirmatory claim must
use a fresh independent dataset or a newly pre-registered external test source
that has not been used for development decisions.
