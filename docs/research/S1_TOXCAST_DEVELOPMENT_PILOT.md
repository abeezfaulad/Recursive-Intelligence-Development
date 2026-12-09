# S1 ToxCast development-only few-shot GNN pilot

**Status:** implementation added; real-data smoke validation pending. This is a development pilot only. It does not open confirmatory query labels or establish an S1 pass.

## Data boundary

The runner consumes the pinned ToxCast CSV, the preflight manifest, and the provisional task-family map. It verifies the dataset SHA-256 and task-map SHA-256 against the manifest.

- Encoder training: training-scaffold compounds; only meta-training assay labels are used by the optimizer.
- Few-shot support: exact ten compound IDs from the preflight manifest for each development task; five positives and five negatives from ten distinct training scaffold groups.
- Hyperparameter discovery: discovery-scaffold compounds, development task labels only.
- Development validation: validation-scaffold compounds, development task labels only.
- Confirmatory task labels and confirmatory compound labels are not selected or parsed by the development loader. No confirmatory query dataset is returned.

The loader reads metadata first, then accesses only the permitted task columns and row partitions. It checks the source hash, task-family map hash, RDKit invalid-SMILES exclusions, scaffold-role map, and exact support IDs.

## Learner arms

Each arm receives the same meta-training compounds, task columns, support examples, seeds, and optimizer schedule:

1. Plain GINE.
2. Fixed RID relational GINE.
3. Fixed non-relational quadratic-feature control.
4. Learned RID relational GINE: an eight-channel trainable relation projection with pairwise relation interactions.
5. Learned low-rank non-relational adapter control: a rank-four conventional adapter plus the same number of quadratic head features.

The primary capacity-matching check compares learned RID with the learned adapter control. It requires equal total parameter counts and equal head-input feature counts; the runner reports failure if either does not match.

## Readout and endpoint

For each development task, the runner fits a fresh logistic readout from the frozen ten-example support set. The logistic regularization value is selected from the predeclared C grid using discovery query class-balanced log loss only. The selected value is evaluated on the disjoint validation scaffold groups.

The primary development endpoint is equal-task mean class-balanced query log loss. Within each class, scaffold groups receive equal weight. The runner reports per-task metrics and family-cluster bootstrap intervals over the provisional task-family groups. These intervals are descriptive only until the family map is independently reviewed.

## Important limits

- The task-family map is provisional name normalization, not an EPA-curated ontology.
- The 95 provisional confirmatory groups are not proven independent statistical units.
- The pilot uses development query labels for model and baseline selection; this is allowed only because those tasks/compounds are in the development partition.
- The pilot cannot be used to claim confirmatory transfer or general RID superiority.
- A separate frozen confirmatory runner, cluster-aware power analysis, public preregistration, and one-time confirmatory execution are still required.
