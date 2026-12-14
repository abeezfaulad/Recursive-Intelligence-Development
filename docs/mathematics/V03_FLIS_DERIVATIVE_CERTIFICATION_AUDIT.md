# V-03 — FLIS Third-Derivative Bound: Model-Specific Certification Audit

**Date:** 14 December 2026  
**Implementation baseline:** `main` at `a74984f3a1b16809673859466a2969855b3eda36fcabbf6e59bf3617c0d079a8`  
**Status:** generic conditional FLIS bound implemented; one narrow affine-logistic certificate implemented; target structural/GINE pipeline certificate not established.

## 1. The mathematical obligation

The second-order FLIS interval is valid only when the scalar relaxed loss (L(x)) is (C^3) on a neighbourhood of the intervention cube and a valid uniform bound

[
sup_{xin[0,1]^d}|D^3L(x)|_{mathrm{op}}le M_3
]

is available. Matching the relaxed loss to every discrete Boolean-corner coalition loss is a separate requirement. A baseline Hessian, a finite set of sampled derivatives, or a large empirical grid maximum does not establish this uniform bound.

## 2. Current implementation

### 2.1 Generic approximation path

`src/rid/core/flis_approx.py`:
- validates finite gradients/Hessians and their dimensions/symmetry;
- accepts caller-supplied global (M_3) and optional coordinatewise third-partial bounds;
- computes global and face-local Taylor remainder bounds with outward-rounded arithmetic;
- propagates caller-supplied gradient/Hessian estimation-error bounds;
- explicitly documents that arithmetic validation cannot certify the truth of derivative bounds.

Tests in `tests/test_flis_approx.py` exercise analytic polynomial examples, local/global fallback, invalid inputs, derivative-estimation uncertainty, and outward-rounding edge cases. These validate formula implementation on selected cases; they do not establish a model-specific (M_3).

### 2.2 Narrow certified helper

`binary_logistic_affine_third_derivative_bound` provides an outward-rounded bound for mean binary cross-entropy with affine logits. It does not certify:
- multiclass softmax loss;
- nonlinear encoders;
- learned graph propagation;
- ReLU networks across activation boundaries;
- the structure-dependent ridge-adaptation/query-loss composition;
- a different intervention relaxation or loss.

The helper's name and contract must remain narrow. It must not be reused as a generic GINE or neural-loss certificate.

### 2.3 Existing theoretical route

`docs/mathematics/FINITE_SAMPLE_AND_SEQUENTIAL_GUARANTEES.md`, §6, derives an implicit-function route for a strongly convex ridge adaptation objective and an adapted query loss. This is a valid proof programme conditional on uniform bounds for the required derivatives of the feature map, adaptation objective, inverse Hessian, and query loss. The document itself states that numerical constants have not been instantiated for the actual encoder/loss.

The same supplement explicitly warns that the current ReLU-based GINE route is generally only piecewise smooth. At activation-boundary crossings the third derivative is not defined. The route is valid only if the entire intervention cube stays within a fixed activation region with a certified margin, or if a suitably smooth activation is used and the adaptation objective is re-analysed. Categorical graph edits also need a declared continuous relaxation whose Boolean corners reproduce the discrete coalition losses.

## 3. Model-to-theorem correspondence

| Pipeline | Smoothness / bound status | Conclusion |
|---|---|---|
| Exact discrete coalition table | No continuous relaxation needed | Exact finite-set FLIS remains available; no (M_3) required. |
| Generic derivative approximation API | Caller supplies (M_3)/partial bounds | Conditional interval only; truth of bounds is caller obligation. |
| Affine-logit binary logistic loss | Narrow analytic bound implemented | Certified only for the documented affine-logit loss family and its declared design matrix. |
| Handcrafted structural ridge adapter | Fixed-width graph-count/weight feature map and closed-form ridge fit; no intervention-cube relaxation or end-to-end derivative certificate currently emitted | No model-specific (M_3) certificate. |
| ReLU-based GINE pipeline | Piecewise smooth; third derivative fails at activation-boundary crossings | No global (C^3) theorem over the cube without a certified fixed activation region or model change. |
| Smooth nonlinear encoder + ridge adaptation | Theoretical implicit-function route exists | Numerical uniform constants and corner matching still required. |

## 4. Safe scientific disposition

1. Keep exact finite-set FLIS as the default valid method for discrete candidate sets.
2. Label derivative-based FLIS intervals **conditional** unless the caller provides a justified model-specific certificate.
3. Never infer a uniform derivative bound from baseline derivatives or finite grid sampling.
4. For a ReLU model, either prove a margin that keeps every intervention point in one activation region, or use a smooth architecture and re-derive the relevant bounds. Do not assume the ReLU third derivative exists at boundaries.
5. For categorical interventions, define a mathematically meaningful relaxation and verify that all Boolean corners reproduce the exact coalition-loss table.
6. For the ridge route, instantiate and verify every uniform derivative constant in §6 of the supplement over the full cube; a proof template without numerical constants is not a certificate.

## 5. Required closure evidence

V-03 can close only for a named, frozen pipeline and loss when the repository contains:
- exact model, preprocessing, adaptation, and query-loss specification;
- explicit intervention relaxation and Boolean-corner matching tests;
- proof that the loss is (C^3) on a neighbourhood of the entire cube;
- derivation of every uniform derivative/operator constant used by the chain rule or implicit-function argument;
- conservative numerical evaluation of those constants with justified rounding/error control;
- independent adversarial review and tests against analytic special cases;
- a runtime result that refuses to issue a certified interval when any premise is absent.

This can be a per-model certificate. It need not be a universal certificate for all RID architectures.

## 6. Disposition

**V-03 remains open.** The generic FLIS arithmetic is implemented and tested, and a narrow affine-logistic certificate exists. Neither certifies the target nonlinear encoder/adaptation pipeline. Exact discrete FLIS remains mathematically available and does not depend on this derivative certificate. No derivative-based claim of certified interaction intervals is approved for the target GINE route.
