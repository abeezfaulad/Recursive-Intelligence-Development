# GOOD-PCBA RID experiment: historical design contract and remaining gates

> **Archived status:** GOOD-PCBA is retired from the active RID runtime. Dataset-specific adapters and entry points are intentionally absent; see `tests/test_release_workflow_safety.py`. This document preserves historical design constraints only and is not an executable current integration guide.

## Purpose

This document distinguishes software integration from a scientific test of whether RID structural selection improves few-shot transfer on molecular property prediction. A successful smoke test is not a transfer result.

## Data boundaries

- Use the pinned GOOD-PCBA scaffold/covariate split.
- Fit categorical atom and bond vocabularies from training graphs only.
- Keep discovery and validation scaffold groups disjoint.
- Do not load or score the official OOD test partition during candidate generation, adaptation, discovery, validation, or tuning.
- Open the official OOD test only after the protocol, candidate family, adaptation budget, seeds, and analysis are frozen.

## Statistical estimands

For each independent task/episode, estimate future-task gain as the no-change future loss minus candidate future loss. Estimate retention damage separately as candidate old-task loss minus no-change old-task loss.

These are different populations and their observation vectors are not naturally paired with one another. RID therefore computes a separate standard error or bounded confidence radius for each vector. CandidateEvaluation reports both observations (future-gain count; retained for API compatibility) and retention_observations (retention-damage count). The acceptance rule combines the future-gain lower bound and retention-damage upper bound, with Bonferroni allocation across candidates and the two claims.

Pairing remains appropriate when comparing two policies on the same held-out query task: compute one RID-minus-control query-loss difference per independent episode/cluster, then use the cluster-aware paired bootstrap. Do not pair an unrelated future example with an unrelated retention example merely because their arrays happen to have the same length.

## Molecular graph invariants

The PyG adapter now rejects edits that break the bidirected-edge representation: every directed edge must have an equal reverse edge with identical bond attributes. It also fails closed when additional edge-aligned metadata would become misaligned.

This is a representation-integrity check only. It is not a chemical validity check. It does not enforce atom valence, aromaticity, formal charge, ring constraints, sanitization, or synthesizability. A structurally executable candidate must not be described as chemically valid without an independent chemistry-aware validator (for example, reconstruction and sanitization with a verified atom/bond feature mapping).

## Candidate semantics warning

The current JSON intervention format names concrete local node indices and bond feature values. Applying one such payload across multiple molecules is only valid if the same operation has a well-defined interpretation for every graph in the partition. Node index 0 in one molecule is not intrinsically the same atom or structural role as node index 0 in another.

Therefore, the default batch transform is currently an adapter demonstration, not a defensible general-purpose molecular intervention proposal system. A confirmatory GOOD-PCBA experiment must use a graph-local proposal/transform callback, or define a chemically meaningful invariant transformation family, and must record a per-graph proposal/validation audit. Invalid molecules must be rejected before learner adaptation. The no-change control must always be available.

## Required experiment before any superiority claim

1. Specify a chemically meaningful, graph-local intervention family and validate every changed graph with a chemistry-aware validator.
2. Freeze a finite candidate family and all proposal parameters without using discovery/validation/test labels outside their designated roles.
3. Use identical initialization, support examples, optimizer, adaptation steps, and compute budgets across no-change, random, greedy, and RID.
4. Use independent scaffold/task clusters for discovery, validation, and final query evaluation. Ensure support/query and retention/query leakage is excluded at the source-molecule/cluster level.
5. Run a preregistered multi-seed study. Report candidate coverage, abstention, invalid-candidate rate, intervention costs, retention damage, query loss, and cluster-aware paired intervals.
6. Compare RID against no-change, random, and greedy policies. Include an unmodified standard GNN baseline and report all failures and exclusions.
7. Treat the official OOD test as a final one-time evaluation after all decisions are frozen.

## Current status

- Categorical bond-aware GINE: historical implementation; its dataset-specific runtime module has been retired.
- Separate future/retention sample sizes: implemented in the generic episode/engine contracts and covered by tests.
- Bidirected molecular edge invariant: historical adapter behavior; no current GOOD-PCBA runtime adapter is shipped.
- Chemistry-aware validation: not implemented.
- Graph-local candidate proposal family: not implemented.
- Full matched multi-policy episode study: not run.
- Confirmatory multi-seed OOD evaluation: not run.
- RID superiority: not established.
