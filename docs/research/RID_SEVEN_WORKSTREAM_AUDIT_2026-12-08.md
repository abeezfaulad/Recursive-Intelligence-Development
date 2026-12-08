# RID seven-workstream implementation audit

**Date:** 2026-12-08  
**Scope:** follow-up to the seven engineering/research actions proposed after the structural-transfer simulation.

This is an implementation audit, not a claim that RID is complete or scientifically validated.

## 1. Recheck structural bridge PR and CI

- PR #78 remains open and mergeable.
- Code head `61c9bede` passed all seven workflows, including the compact square-free polynomial baseline and direct differentiable RID latent-relationship features/gates inside GINE.
- The corrected OGB holdout code revision `cb2e7ee3` also passed all seven workflows. Later changes through the current PR head only clarified the holdout guarantee and updated research documentation/changelog. PR #78 remains open and mergeable.

## 2. Connect structural features to a trainable model

Implemented in `rid.structural_model.RIDStructuralModel`:
- applies `RIDStructure.transform` to raw feature rows;
- delegates fit, predict, probability prediction, evaluation, and model-state operations to a supplied model factory;
- imports the optional neural factory lazily if no factory is supplied;
- checks interaction-feature growth before constructing the model.

The interface is backend-neutral and is compatible with the RID MLP model factory. PR #76 has since been merged into main; this updated branch includes that engine and its conditional integration test now exercises the concrete backend when the optional dependencies are installed. Separately, GOOD-PCBA GINE directly applies the differentiable RID feature map to pooled latent channels.

## 3. Add a usable relationship proposal mechanism

Implemented `propose_relationship_additions()`:
- deterministically enumerates missing directed node pairs;
- preserves relationship type and weight in each proposal;
- uses stable intervention IDs;
- fails closed when the caller's candidate-pool budget is exceeded.

It is exhaustive candidate enumeration, not semantic inference. It does not claim to know which relationships are true.

## 4. Strengthen baseline comparisons

Implemented in the structural-transfer simulation:
- a tuned square-free polynomial-interaction ridge baseline using all feature subsets through degree 1–4;
- a tuned RBF kernel-ridge baseline;
- 16 hyperparameter configurations per baseline;
- tuning uses discovery episodes only; final metrics use separate validation episodes.

The older fixed-penalty polynomial crossing remains as a comparator. The latest 20-seed artifact is recorded in the simulation results report: exact FLIS 0.0830, fixed sparse crossing 0.1371, tuned square-free polynomial 0.6394, and tuned RBF kernel 1.0404. The repository also has a categorical GOOD-PCBA GINE adapter, but a matched end-to-end RID-versus-GNN real-data result has not yet been run.

## 5. Measure retention

The main branch already includes:
- separate future-gain and old-task retention-damage samples;
- fixed-reference cumulative retention accounting;
- a GOOD-PCBA five-arm study runner with future and retention validation;
- scaffold-aware query/retention aggregation and non-inferiority analysis.

These are implemented safeguards and evaluation interfaces. No confirmatory result currently demonstrates that RID improves future-task performance while preserving old-task performance.

## 6. Profile exact versus approximate FLIS

Added `rid-flis-scaling`:
- profiles exact coalition counts from (k=1) through a caller-selected maximum (hard-capped at 16);
- reports (2^k) coalition evaluations and machine-dependent runtime;
- compares exact singleton/pair/triple dividends with the second-order Hessian approximation;
- checks the observed error against a valid analytic third-derivative bound for the constructed cubic objective;
- runs in CI and uploads CSV/JSON artifacts.

This verifies the implementation and conditional approximation certificate on a known objective. It does not certify third-derivative bounds for arbitrary neural models. The structural-transfer mechanism simulation itself still has four candidate relationships; larger-(k) scaling is measured by the separate exact-FLIS profile.

## 7. Prepare the real-data experiment

The repository already contains the GOOD-PCBA loader, categorical GINE adapter, matched episode callbacks, five-arm FLIS study runner, scaffold identity checks, retention samples, and preregistration draft.

A direct differentiable RID relationship map is now integrated into the GOOD-PCBA GINE model: pooled hidden channels are augmented with the same weighted endpoint-product and pair-interaction features as core RID. A fixed superset of latent relationships can start with zero gates; a bounded candidate generator activates selected gates on fresh model copies. Relationship indices, weights, and gates are persistent buffers. Matched discovery, validation, query, retention, and exact-FLIS callbacks can use these interventions while leaving molecular graphs and assay labels unchanged. These are latent-channel relationships, not chemical bonds, and do not establish human-interpretable semantics. The older graph-edit adapter still does not establish chemical validity or assay-label preservation. The confirmatory experiment still requires a frozen candidate pool, episode population, protocol, manifests, and independent review before opening any official query/test source. Do not access or report the official OOD test.

## Decision

The seven workstreams are partially implemented as above. The remaining hard blockers are:
1. complete the fresh CI run and verify the conditional `RIDStructuralModel` integration test against the merged neural backend;
2. run a matched GNN comparison under the same frozen episode protocol;
3. freeze and independently review the new label-preserving GINE state-intervention protocol, then execute the preregistered study;
4. complete the independent mathematical/originality review.

RID remains experimental research software. No result in this audit establishes superiority over PyTorch, TensorFlow, GNNs, kernels, or other learning systems.


The first ten-intervention CI profile completed successfully: exact coalition
counts reached 1,024 at (k=10), the synthetic objective's observed
approximation error remained 0.002, and all requested errors were below their
analytic bounds. The largest reported bound was 4.0035, so the certificate is
valid but very conservative at larger (k).


## Latest CI verification and protocol correction (2026-12-08)

The latest branch head at the time of this audit was
`61c9bede3fb0b77738a44079766ac4bfca34bbd57cab5c64ac54968d0c3b37b6`.
All seven GitHub Actions workflows completed successfully:
- RID Benchmark and Tests;
- RID Python compatibility;
- RID Optional GCN-GAT Lab;
- RID OGB MolHIV Real-Data Experiment;
- RID GOOD-PCBA CPU Smoke Test;
- RID Package Build;
- RID GOOD-PCBA Adapter Tests.

The revised 20-seed synthetic structural-transfer artifact is now recorded
in `STRUCTURAL_TRANSFER_SIMULATION_RESULTS_2026-12-07.md`. Exact FLIS mean
validation MSE is 0.0830; fixed degree-four crossing is 0.1371; the revised
tuned square-free polynomial and RBF baselines are 0.6394 and 1.0404,
respectively. The poorer tuned-baseline results are reported as observed,
not interpreted as evidence of general inferiority; the fixed sparse crossing
is the strongest non-RID comparator.

### Official OGB test-split quarantine and correction

Inspection of the OGB MolHIV CI artifact exposed a protocol defect in the
previous runner: after the RID selection decision, it also loaded and
evaluated the official OGB test split. Although those values were not used
for candidate selection, this violated the project's stricter holdout rule.
The old OGB artifact and its official-test metrics are therefore quarantined:
they must not be cited, used for decisions, or treated as scientific evidence.

The runner has now been corrected to never index, predict on, evaluate, or report
examples from the official test partition. It reports official validation development metrics
only, and a regression test inspects the runner to prevent reintroduction of
official-test access. The corrected runner passed its OGB validation-only workflow on the corrected code revision. The full seven-workflow suite also passed on that revision. Official test data remain reserved for a future separately approved,
frozen confirmatory protocol; no test result is reported here.

This correction is a material improvement to the experiment's integrity and
is explicitly recorded rather than silently discarding the earlier issue.


### Corrected OGB smoke artifact

The corrected OGB run (one seed, one epoch, CPU; support 64, discovery 256,
validation 256, retention 256 per gate) completed successfully and contains
no official-test predictions or metrics. On its official-validation
development metric, neither GCN nor GAT committed an intervention:
- GCN validation ROC-AUC: baseline 0.6287, RID 0.6287;
- GAT validation ROC-AUC: baseline 0.5266, RID 0.5266;
- RID commit rate: 0/1 for each architecture.

This is a pipeline smoke test, not a useful estimate of generalization. It
shows that this very small pilot did not find an intervention that passed the
current gates; it does not show an improvement. The official test partition
was not indexed or evaluated in the corrected runner.


## Preliminary originality review

A first prior-art audit now separates established Möbius/Harsanyi and Shapley interaction mathematics, polynomial/factorization-machine features, neural interaction detection, graph structure learning, and GNN methods from the still-unproven RID-specific hypothesis of retention-constrained, interaction-guided few-shot structural updates. See [RID preliminary originality audit](RID_PRELIMINARY_ORIGINALITY_AUDIT_2026-12-08.md). It explicitly avoids claiming a new primitive or general framework superiority.


## Latest extension after the corrected seven-workflow pass

The branch now additionally includes:
- a configurable GINE structural-feature width cap (default 4,096) checked before allocating the task head;
- a regression test for the feature-width cap;
- a mathematical note deriving the exact feature dimension, differentiability/gradient, and a local Lipschitz bound on bounded hidden-state domains;
- a preliminary originality audit with prior-art references and explicit limits on novelty claims;
- a regression test proving that equal-share Möbius-dividend allocation matches the direct permutation definition of the Shapley value.

The current PR head is `1c30e0e55de09079fc84dc23c3cab595a574c37c7be23096ec3577aa3b177918`.
A fresh ten-check CI run has been triggered for this head and was queued/in progress at the time of writing. The corrected holdout implementation itself passed the previous seven-workflow suite; the newly added feature-width guard, tests, and theory note need the fresh run to finish before merge.


The subsequent branch head also adds a strict relationship-weight match check
before applying a GINE gate intervention, with a mismatch regression test,
and a conditional test that exercises the structural wrapper's default RID
backend-registry factory. PR #76 has since been merged, so the concrete backend
is now present on this branch. A fresh CI run is required to verify these
latest changes and confirm the integration test executes rather than skips.
The originality audit was expanded to cover baseline-relative safe policy
improvement literature.
