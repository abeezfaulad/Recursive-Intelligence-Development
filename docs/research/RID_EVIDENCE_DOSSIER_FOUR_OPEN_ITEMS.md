# RID evidence dossier: four open research claims

**Status:** evidence-building dossier, not a claim that all four questions are experimentally closed.
**Code base:** `research/rid-mathematical-foundation-v2`
**Scope:** the actual GOOD-PCBA bond-aware two-layer GINE and RID's ReLU reference MLP, FLIS state-intervention evaluator, and scaffold-clustered benchmark pipeline.

## Executive evidence table

| Open item | Evidence found or created | Strength now | Remaining gap |
|---|---|---|---|
| 1. GINE/MLP stability | Derived and implemented a layerwise certificate; tested against actual GINE logits on toy graphs and 256 real GOOD-PCBA discovery molecules across 225 scaffold groups | 256/256 observed drifts covered; zero coverage violations | **Not informative:** 0/256 bounds beat the pairwise triangle bound; median bound/drift ratio 2.43e13. Tighter certificate required; no global training-trajectory guarantee |
| 2. Neural Hessian certification | Published SmoothHess method; implemented Gaussian-smoothed Hessian estimator from gradients; quadratic and ReLU calibration tests | Working estimator + numerical calibration tests; lightweight CI passed | Preregister smoothing scale and MC budget for RID models; compare against exact coalition dividends on held-out interventions |
| 3. Real-task FLIS estimation | Existing GOOD-PCBA archive hash and scaffold splits; added bounded cluster-level Hoeffding interval, clipped-BCE metric, and range/alignment tests | Executable finite-sample inference and bounded metric; lightweight CI passed | Run on pinned real archive; justify independent scaffold sampling; freeze clipping bound and candidate family before outcomes |
| 4. Independent mathematical review | External published results used for adversarial comparison; proof-obligation checklist below | Literature triangulation, not independent peer review | A mathematically qualified person outside the RID authoring process must review the proofs and implementation |

---

## 1. Stability evidence for the actual GINE architecture

### 1.1 What the literature supports

Gama, Bruna and Ribeiro prove stability of graph neural networks under relative perturbations of graph shift operators, with integral-Lipschitz filters as a key condition. Their result concerns graph-convolution filters and graph-shift perturbations; it is not a ready-made certificate for this repository's bond-aware GINE with LayerNorm and multiplicative RID relationship features.

Arghal, Lei and Saeedi Bidokhti distinguish graph-signal stability from graph-structure stability and develop probabilistic Lipschitz constraints for GNNs. This supports treating input-feature perturbations and topology perturbations as distinct cases.

Gany et al. (2026 preprint) give a deterministic edge-addition/deletion stability theorem for GIN and show that a bound can be vacuous unless it beats a perturbation-independent representation-diameter bound. Their theorem assumes fixed features/parameters, no dropout or normalization layer, and a standard GIN MLP. The repository's GINE adds bond embeddings, LayerNorm, and RID product features, so direct theorem transfer would be invalid.

### 1.2 Repository-specific GINE certificate (derived here)

The GOOD-PCBA model has two layers. For a fixed common node set, identical atom categories, identical attributes on common directed edges, and two edge sets differing only by additions/deletions, write the message input at layer \(\ell\) as

\[
m_i^{(\ell)}=(1+\epsilon_\ell)h_i^{(\ell)}
 +\sum_{j\in N(i)}\big(h_j^{(\ell)}+e_{ji}^{(\ell)}\big).
\]

Let:

- \(D\) be the maximum in-degree across both compared graphs;
- \(s\) be the maximum per-node number of incident directed edges in the symmetric difference;
- \(d_\ell=\max_i\|h_i^{(\ell)}-\widehat h_i^{(\ell)}\|_2\);
- \(B_\ell\) be a valid upper bound on \(\|h_j^{(\ell)}+e_{ji}^{(\ell)}\|_2\) for every relevant edge in either graph;
- \(L_\ell=\|W_{\ell,2}\|_2\|W_{\ell,1}\|_2\), the MLP's Lipschitz upper bound for its two linear layers with intervening ReLU;
- \(c_\ell=\|\gamma_\ell\|_\infty/\sqrt{\varepsilon_{LN,\ell}}\), a conservative LayerNorm Lipschitz bound for fixed affine scale \(\gamma\), positive LayerNorm epsilon, and its learned shift;
- \(a_\ell=|1+\epsilon_\ell|\).

ReLU is 1-Lipschitz. For each node, common-neighbor messages contribute at most \(D d_\ell\); the self term contributes at most \(a_\ell d_\ell\); changed edges contribute at most \(sB_\ell\). Therefore

\[
\boxed{d_{\ell+1}\le
c_\ell L_\ell\big[(a_\ell+D)d_\ell+sB_\ell\big].}
\]

With identical node features, \(d_0=0\). Applying this recurrence twice yields an explicit bound for the two GINE message-passing layers.

The required \(B_\ell\) terms can be certified rather than guessed. LayerNorm output has the conservative bound

\[
\|\operatorname{LN}(z)\|_2
\le \sqrt{h}\|\gamma\|_\infty+\|\beta\|_2,
\]

because the normalized vector has squared norm at most the feature width \(h\). ReLU cannot increase this norm. The edge contribution bound is obtained by taking the maximum norm of the actual bond embeddings after the GINE edge projection over the categories present in the two compared graphs. The input bound \(B_0\) is obtained from the actual atom and bond embedding rows.

Global mean pooling is non-expansive under the per-node bound, so the pooled vector difference is at most \(d_2\). The RID structural feature map then adds products. If pooled coordinates satisfy \(|p_j|,|\widehat p_j|\le H\), and relation \(k\) has fixed multiplier \(c_k=w_kg_k\), then

\[
|r_k-\widehat r_k|
=|c_k(p_ap_b-\widehat p_a\widehat p_b)|
\le 2|c_k|H d_2,
\qquad |r_k|\le |c_k|H^2.
\]

For pairwise interaction feature \(q_{kl}=r_kr_l\), use

\[
|q_{kl}-\widehat q_{kl}|
\le |r_k|\,|r_l-\widehat r_l|
 +|\widehat r_l|\,|r_k-\widehat r_k|.
\]

Concatenating these coordinate bounds gives \(\|\phi(p)-\phi(\widehat p)\|_2\le C_{RID}d_2\). The final linear head therefore obeys

\[
\boxed{\|f(G)-f(\widehat G)\|_2
\le \|W_{head}\|_2 C_{RID}d_2.}
\]

This is a conservative, computable **inference-time topology perturbation certificate** for the exact GINE architecture, provided the stated matching, bounded-degree, fixed-parameter and fixed-evaluation-mode conditions hold. It is not a guarantee about SGD training trajectories, support-set adaptation, different node sets, different atom categories, or arbitrary feature changes. If any common edge changes its bond attributes, that difference must be added to the edge-message perturbation term.

**Real-scaffold audit now added:** `goodpcba_gine_certificate_audit.py` trains a small fixed-budget GINE only on a seeded training subset, then evaluates a deterministic one-bond deletion on discovery molecules drawn from GOOD's OOD-validation scaffold groups. It records per-molecule/scaffold observed logit drift, the certified upper bound, the bound-to-observed ratio, and comparison with the pairwise triangle bound. This is a topology stress test only: the deletion is not claimed to be chemically valid, and no assay labels are used in the certificate comparison. The workflow is configured to download the pinned archive, verify its hash, partition discovery/validation scaffold groups, keep the official OOD-test member sealed, and upload the JSON audit. The result must be inspected before any informativeness claim.

### 1.3 MLP boundary

The reference `RIDModel` uses ReLU. Its input-output map is piecewise affine, so the classical Hessian is zero almost everywhere and undefined on activation boundaries. This does not imply its parameter-update map is contractive. A valid MLP stability claim must instead bound the actual update map (or use a verified smooth surrogate), with parameter norms, batch/optimizer state, learning rate, and invariant region explicitly controlled. The existing few-shot recurrence remains conditional until those quantities are certified.

---

## 2. Evidence for a valid neural interaction/Hessian method

A direct Hessian of a ReLU network is not a useful ordinary pointwise object for this purpose: within each activation region the network is affine in its input, so its classical input Hessian is zero; at activation boundaries it is not classically defined. Assigning zero at the kink does not recover the missing distributional contribution.

Torop et al., *SmoothHess: ReLU Network Feature Interactions via Stein's Lemma*, NeurIPS 2023, specifically address this issue. They estimate the Hessian of a Gaussian-smoothed network using gradient evaluations and Stein's identity, provide a non-asymptotic sample-complexity bound, and validate on benchmark and real-world spirometry data.

For \(Z\sim\mathcal N(0,I)\), define the smoothed function

\[
f_\sigma(x)=\mathbb E[f(x+\sigma Z)].
\]

Its Hessian is a well-defined smoothed interaction estimand. One Stein representation is

\[
\nabla^2 f_\sigma(x)
=\frac1\sigma\mathbb E[\nabla f(x+\sigma Z)Z^\top],
\]

with the symmetric Hessian recovered in expectation. This is not the raw ReLU Hessian; it measures interactions after Gaussian smoothing at scale \(\sigma\). RID must name \(\sigma\) as part of the estimand and must not present the result as the unsmoothed derivative.

**Proposed validation:**

1. Freeze \(\sigma\), Monte Carlo sample count, random seeds, and the relation-feature coordinate system before examining held-out outcomes.
2. Estimate off-diagonal smoothed Hessian entries using only gradient calls.
3. Use independent Monte Carlo batches to form uncertainty intervals; increase sample count until a predeclared precision criterion is met.
4. Compare rankings and signs against exact coalition/Möbius FLIS on the same small intervention sets.
5. Test sensitivity across a predeclared grid of smoothing scales; report instability rather than selecting the best-looking scale.
6. Include a known polynomial interaction and a no-interaction null as calibration cases.

The existing exact `compute_state_flis` implementation is the non-derivative reference. The Hessian method should be treated as a computational approximation to a separately defined smoothed interaction quantity, not a replacement for exact coalition dividends without a measured error comparison.

---

## 3. Real-task FLIS estimation: a valid finite-sample path

### 3.1 Existing real-data safeguards in this repository

The GOOD-PCBA pipeline already contains:
- a pinned dataset archive SHA-256 and selected processed-file hashes;
- scaffold-group disjointness checks for train, OOD validation, and OOD test;
- a group-disjoint discovery/validation partition of OOD validation scaffolds;
- a loader and preflight that deliberately do not extract, inspect, load, or score the official OOD test member;
- paired no-change/candidate adaptation from the same initial model and matched random seeds;
- per-graph future gains and retention damages reduced to scaffold-cluster means;
- cluster bootstrap inference, which resamples whole scaffold clusters rather than individual graphs.

This is substantial leakage-control infrastructure, but it does not itself prove the task-level FLIS estimator is unbiased or has finite-sample coverage.

### 3.2 New bounded cluster inference

Added `bounded_cluster_hoeffding` to `paired_inference.py`. It accepts paired differences already justified to lie in \([-B,B]\), averages within scaffold clusters, and computes an equal-cluster-weighted, two-sided Hoeffding interval. For \(m\) independent clusters and a family of \(M\) predeclared candidate comparisons, Bonferroni gives

\[
\widehat\mu=\frac1m\sum_{j=1}^m\bar D_j,
\qquad
r=B\sqrt{\frac{2\log(2M/\delta)}{m}},
\]

and simultaneous intervals \([\widehat\mu-r,\widehat\mu+r]\), clipped to the known outcome range. This is distribution-free conditional on independent clusters and the declared bound. It does not turn correlated scaffolds into independent observations, and it may be conservative.

For GOOD-PCBA binary labels, one possible bounded estimand is **clipped-logit BCE**. The new `clipped_bce_per_graph_losses` function implements it and omits graphs with no observed labels, matching the scaffold-ID helper's alignment. If each evaluated logit is clipped to \([-C,C]\), then each binary BCE term is at most \(\log(1+e^C)\). A graph's mean over its observed assay labels is in \([0,\log(1+e^C)]\), and a paired candidate-minus-control graph-loss difference lies in

\[
[-B,B],\qquad B=\log(1+e^C).
\]

This changes the estimand: it is the loss of the clipped-logit predictor. It must be stated and frozen before validation. The official un-clipped loss may still be reported descriptively, but must not be passed to this Hoeffding helper unless a valid bound is independently proved.

### 3.3 Protocol that creates valid real-task evidence

- Use scaffold groups as independent units; do not treat graphs or individual assay labels as independent replicates.
- Train/tune only on the training split. Use discovery scaffolds to choose candidates. Use the disjoint validation scaffolds once for confirmatory comparisons. Preserve official OOD test unopened until the protocol is finalized and validation is complete.
- Freeze logit clip \(C\), the candidate family size \(M\), confidence level, minimum number of independent scaffolds, adaptation budget, and primary outcome before confirmatory evaluation.
- For every candidate, compute within-scaffold paired mean query-loss difference against no-change, then apply the simultaneous cluster-level Hoeffding interval. If the interval overlaps zero, call the result inconclusive; do not pick a winner from the same confirmatory set.
- Report old-task retention damage as a separate co-primary/guardrail outcome with multiplicity correction.
- Keep the existing cluster bootstrap as a sensitivity analysis, not a substitute for a predeclared finite-sample bound.
- Publish all scaffold-level outcomes, missing-label counts, candidate failures, hashes, seeds, and the complete candidate family.

A real-data run is still needed. The new helper and its tests establish that RID has an executable finite-sample inference method; they do not create experimental evidence until the pinned dataset is actually run.

---

## 4. Independent mathematical review

### 4.1 External literature triangulation

The following published or publicly available work supplies independent mathematical results against which RID's claims should be checked:

1. Gama, Bruna & Ribeiro (2019/2020), *Stability of Graph Neural Networks to Relative Perturbations*, arXiv:1910.09655. Establishes graph-shift stability for integral-Lipschitz graph filters; not the same architecture as RID's GINE.
2. Arghal, Lei & Saeedi Bidokhti (2022), *Robust Graph Neural Networks via Probabilistic Lipschitz Constraints*, L4DC / PMLR 168. Distinguishes signal and graph-structure perturbations and develops probabilistic Lipschitz constraints.
3. Gany et al. (2026 preprint), *On the Informativeness of Structural Stability Bounds for GNNs: GINs versus GATs*, arXiv:2611.25603. Particularly relevant warning: a mathematically valid stability bound can still be uninformative if looser than a trivial output-diameter bound.
4. Torop et al. (2023), *SmoothHess: ReLU Network Feature Interactions via Stein's Lemma*, NeurIPS 36. Directly relevant to second-order interaction estimation for ReLU networks.

These are independent sources, not independent reviews of RID. Their assumptions and scope differ; citations must not be described as endorsements or validation of RID.

### 4.2 Required external reviewer checklist

A reviewer not involved in deriving the results should be asked to independently:

- verify the finite-step transfer recurrence and all constants, including the gradient-step scaling;
- verify the ridge-adapter slope/intercept/prediction perturbation proof against the exact implementation objective;
- verify the order-r Boolean-corner FTC identity and weighted remainder bound;
- verify the GINE layerwise recurrence, LayerNorm Lipschitz constant, bond-edge perturbation term, and multiplicative RID-feature propagation;
- audit the finite-family FLIS regret proof, task/cluster independence assumptions, and bounded-loss Hoeffding implementation;
- inspect whether any benchmark protocol uses discovery data during confirmatory selection;
- identify counterexamples, missing assumptions, or vacuous constants;
- provide a signed report with theorem-by-theorem verdicts: correct, correct with changes, or incorrect.

**Status:** not independently reviewed yet. An author cannot make this item complete by reviewing their own work or by citing papers. The repository should remain explicit about this limitation until an external review is obtained.

---

## References

- Gama, F., Bruna, J., Ribeiro, A. (2019). *Stability of Graph Neural Networks to Relative Perturbations*. https://arxiv.org/abs/1910.09655
- Arghal, R., Lei, E., Saeedi Bidokhti, S. (2022). *Robust Graph Neural Networks via Probabilistic Lipschitz Constraints*. https://proceedings.mlr.press/v168/arghal22a.html
- Gany, A., Landrier, P., Cautis, B., Lakshmanan, L. V. S., Maniu, S. (2026). *On the Informativeness of Structural Stability Bounds for GNNs: GINs versus GATs*. https://arxiv.org/abs/2611.25603
- Torop, M. et al. (2023). *SmoothHess: ReLU Network Feature Interactions via Stein's Lemma*. NeurIPS 36. https://papers.nips.cc/paper_files/paper/2023/hash/9ef5e965720193681fc8d16372ac4717-Abstract-Conference.html

## Evidence boundary

This dossier creates a model-specific mathematical route, an executable bounded cluster-inference primitive, and a literature-grounded Hessian alternative. It does **not** claim that the GINE certificate has already been evaluated on the pinned real dataset, that SmoothHess has already been implemented in RID, that real-task FLIS has passed, or that independent review has occurred.


## Current CI evidence (2026-12-09)

- Lightweight theorem/inference workflow on the current branch head: **36 passed, 28 skipped**. Skips are optional PyTorch/PyG tests not installed in that job.
- Dedicated CPU PyTorch/PyG workflow on the current branch head: **30 passed** for `tests/test_goodpcba_gine_state_intervention.py` and `tests/test_goodpcba_gnn.py`, on both push and pull-request events.
- The GINE test suite includes a paired-graph check that compares the computed structural-stability upper bound with the actual logit drift of the implemented GINE model.
- These are deterministic toy-graph/software checks. They are not a real GOOD-PCBA confirmatory FLIS experiment and do not substitute for external mathematical review.


## 5. Reproducibility and current execution boundary

The evidence branch now includes:
- `goodpcba_gine_certificate_audit.py`: deterministic one-bond topology stress test on real discovery molecules, with a fixed training budget and fixed RID probe structure;
- `goodpcba-gine-certificate-audit.yml`: CI workflow using the pinned archive and discovery-only evaluation;
- a preflight correction that no longer extracts or inspects the official OOD-test processed member;
- tests ensuring the OOD-test member is excluded and perturbation construction is deterministic.

The real-scaffold audit is exploratory and does not constitute the frozen five-arm transfer experiment. The five-arm experiment remains blocked by the absence of a validated graph-local candidate semantics/chemistry-validity path (or an explicitly label-preserving internal-state intervention), as stated in `GOODPCBA_EXPERIMENT_DESIGN.md` and `GOODPCBA_EXECUTABLE_STUDY.md`. Do not reinterpret the topology stress test as evidence of FLIS transfer or molecular validity.

## 6. Primary literature and comparison set

1. Gama, Bruna & Ribeiro, **Stability Properties of Graph Neural Networks**, IEEE Transactions on Signal Processing (2020), DOI: [10.1109/TSP.2020.3026980](https://doi.org/10.1109/TSP.2020.3026980); preprint [arXiv:1905.04497](https://arxiv.org/abs/1905.04497). Relative graph-shift perturbations and integral-Lipschitz graph filters; not a direct proof for this GINE implementation.
2. Arghal, Lei & Saeedi Bidokhti, **Robust GNNs via Probabilistic Lipschitz Constraints**, PMLR 168 (2022), [Proceedings](https://proceedings.mlr.press/v168/arghal22a.html). Distinguishes graph-structure and graph-signal stability.
3. Wang, Jia, Cao & Gong, **Certified Robustness of Graph Neural Networks against Adversarial Structural Perturbation**, KDD 2021, DOI: [10.1145/3447548.3467295](https://doi.org/10.1145/3447548.3467295). Randomized-smoothing certificates; different method and estimand.
4. Torop et al., **SmoothHess: ReLU Network Feature Interactions via Stein's Lemma**, NeurIPS 2023, [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9ef5e965720193681fc8d16372ac4717-Abstract-Conference.html), [arXiv:2311.00858](https://arxiv.org/abs/2311.00858). Gaussian-smoothed Hessian interactions for piecewise-linear ReLU networks.
5. Gany et al., **On the Informativeness of Structural Stability Bounds for GNNs: GINs versus GATs**, [arXiv:2611.25603](https://arxiv.org/abs/2611.25603), 2026 preprint. Directly motivates comparison against a perturbation-independent output-diameter/triangle bound; treat as a preprint, not peer-reviewed evidence.

These references are comparators, not endorsements of RID novelty. The reviewer must identify any closer prior art and challenge the scope of every claimed distinction.


### 1.4 Real-scaffold audit result

The pinned GOOD-PCBA discovery-only audit completed successfully: [workflow run 48227627775](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48227627775). See [the full report](GOODPCBA_GINE_CERTIFICATE_AUDIT_REPORT.md).

- 256 graph perturbation pairs across 225 discovery scaffold groups; 5,000 training molecules, one epoch, seed 2026.
- The official OOD-test archive member was not extracted or inspected.
- The certificate covered all observed logit drifts (0/256 violations).
- Median observed logit drift was 0.00743; median certified bound was 1.7352e11.
- Median bound-to-observed ratio was 2.43e13.
- **0 of 256 certificates were tighter than the pairwise triangle bound.**

Conclusion: the current bound is a valid-looking conservative upper bound under its assumptions, but empirically vacuous at this scale. The main suspected looseness is the global LayerNorm Lipschitz factor, amplified through repeated message passing and RID product interactions. This is a negative result, not a reason to claim stability is useful. A tighter proof is needed before using the certificate as practical evidence.

## 7. External review packet

The complete mathematical foundation, implementation/evidence dossier, and reviewer instructions are indexed by `RID_EXTERNAL_AI_REVIEW_PROTOCOL.md`. It contains five independent reviewer roles, role-specific prompts, a required report format, severity rules, and a synthesis process. AI agreement is not proof or independent peer review.
