# GOOD-PCBA real-scaffold GINE certificate audit

**Run:** [GitHub Actions run 48227627775](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48227627775)  
**Artifact:** `rid-goodpcba-real-scaffold-gine-certificate` (artifact ID `16248134957`)  
**Code commit:** `543fefb07665b6ac9f42710c978e1163cc0fcbf99e7e8ac397c20db1922651bf`  
**Dataset snapshot:** `29cf40c24604cefaf95f9bd8eb055608ad09da86`  
**Archive SHA-256:** `fea58cf7450da618768bb739c381acd2d059aa49285257deecaa739800b0e234`

## Executive result

<badge>Exploratory audit only</badge>

The GINE certificate upper-bounded the observed logit drift in all 256 tested graph pairs, but it was **not informative** on this sample. Its upper bound was substantially larger than both the observed drift and the pairwise triangle bound. It was never tighter than that elementary comparison.

This is a useful negative result: the current global LayerNorm/spectral-norm certificate is mathematically conservative but empirically vacuous at the tested model scale. We must not claim that the current certificate is a practically useful robustness guarantee.

## Protocol

- Pinned GOOD-PCBA scaffold/covariate archive; archive SHA-256 verified.
- Only the processed training and OOD-validation members were extracted and inspected.
- The official OOD-test processed member was not extracted, inspected, loaded, scored, or used.
- GOOD's OOD-validation partition contained 9,796 scaffold groups and 44,019 molecules.
- A deterministic seed-2026 partition assigned 4,898 scaffold groups (21,796 molecules) to discovery and 4,898 groups (22,223 molecules) to validation.
- Training/validation scaffold group counts were 83,440 and 9,796, respectively, with no overlap.
- A small GINE model was trained on a seeded subset of 5,000 training molecules for one epoch (batch size 64).
- The audit evaluated 256 molecules sampled from discovery, representing 225 distinct scaffold groups.
- For each eligible molecule, one bidirected bond pair was deterministically deleted. The edit preserved the node set, atom categories, and attributes of common directed edges.
- A fixed four-relationship RID probe structure was used; it was not learned or tuned.
- The audit compared the model's actual logit L2 drift with the computed certificate and with the pairwise triangle bound \(\|f(G)\|_2+\|f(G')\|_2\).

## Results

| Quantity | Result |
|---|---:|
| Discovery graph pairs | 256 |
| Distinct scaffold groups represented | 225 |
| Certificate coverage violations | 0 |
| Median observed logit drift (L2) | 0.00743 |
| 90th percentile observed drift | 0.01942 |
| Maximum observed drift | 0.05460 |
| Median certified upper bound | 1.7352 × 10^11 |
| 90th percentile certified upper bound | 2.1337 × 10^11 |
| Median certificate / observed-drift ratio | 2.4279 × 10^13 |
| 90th percentile certificate / observed-drift ratio | 4.2811 × 10^13 |
| Median pairwise triangle bound | 57.5529 |
| Certificates tighter than triangle bound | 0 / 256 |

The complete per-graph records, scaffold IDs, deleted edge pairs, layer constants, bounds, and observed drifts are in the workflow artifact.

## Interpretation

1. **Coverage:** all sampled observed drifts were below the computed upper bound. This is consistent with the certificate's intended direction, but does not by itself prove the derivation for all inputs.
2. **Tightness:** the median certified bound was about 13 orders of magnitude above the observed drift.
3. **Baseline comparison:** every certificate was larger than the simple pairwise triangle bound. By the explicit informativeness criterion used here, the certificate adds no useful numerical restriction on this sample.
4. **Likely source of looseness:** the global LayerNorm Lipschitz constants were approximately 321.6 and 347.4. Repeated multiplication through two layers, followed by conservative product-feature bounds for the four RID relationships and their six pairwise interactions, expands the bound dramatically.
5. **Scope:** the edge deletion is a topology stress test, not a chemically validated molecular transformation. The model budget is deliberately small. No assay labels were used in the certificate comparison, and no future-task transfer, FLIS selection benefit, molecular validity, or RID superiority was tested.

## Required next mathematical work

Do not simply increase the sample count or tune the fixed RID structure to improve the displayed ratios. Develop a new, independently justified tighter certificate, then test it on a fresh preregistered set of scaffold groups.

Candidate directions:
- derive a segment-wise LayerNorm Jacobian bound using a certified lower bound on feature variance along the interpolation path, rather than the global \(\|\gamma\|_\infty/\sqrt{\epsilon}\) constant;
- use certified interval propagation or tighter per-layer reachable-set bounds for the GINE messages;
- bound the RID product-feature map jointly using correlations/ranges of the pooled coordinates rather than multiplying independent worst-case coordinate bounds;
- compare against the perturbation-independent output-diameter bound as an explicit non-vacuity gate;
- preserve a formal guarantee and do not replace it with empirical Jacobian estimates unless the claim is changed to an empirical sensitivity diagnostic.

## Relation to the frozen GOOD-PCBA transfer experiment

This audit is **not** the five-arm confirmatory transfer experiment. The latter remains blocked: the current candidate adapter does not provide a validated graph-local chemical transformation or a justified label-preserving internal-state intervention. Editing a molecule while retaining its original assay label is not automatically valid, even if the resulting graph is syntactically valid. The experiment design document lists the required gates. No confirmatory query/test outcomes were accessed.
