# M4 Ridge Stability — Implementation Correspondence and V-01 Remediation

**Date:** 14 December 2026  
**Mathematical source:** `docs/mathematics/M1_M6_FORMAL_SPECIFICATION.md`, M4 §§4.1–4.7  
**Implementation baseline:** `main` at `a74984f3a1b16809673859466a2969855b3eda36fcabbf6e59bf3617c0d079a8`  
**Status:** conditional theorem retained; implementation certificate and exact-head CI are present; V-01 remains open pending independent numerical review and confirmation of the certificate's stated scope.

## 1. Findings

The ridge stability results in M4 are valid under their stated assumptions. The current implementation is a closed-form ridge adapter, not the gradient-descent procedure in §§4.1–4.4. The minimizer result in §4.5 is the relevant theorem for the current adapter, subject to an exact objective normalization and explicit centering for its unregularized intercept.

No clipping, normalization, or hidden feature transformation is introduced by this remediation. Such changes would alter the evaluated method.

## 2. Exact objective correspondence

The implementation in `src/rid/adapt.py` minimizes

$$
sum_{i=1}^{s}(y_i-langle w,x_iangle-b)^2+
+\texttt{alpha}\|w\|_2^2,
$$

where the intercept (b) is unregularized. When fitting with an intercept, it centers the support features and targets, solves for (w), then recovers (b).

After centering, divide the implemented objective by (2s):

$$
\frac{1}{2s}\|\widetilde Z w-\widetilde y\|_2^2+
\frac{\texttt{alpha}}{2s}\|w\|_2^2.
$$

This matches the M4 objective

$$
F(w)=\frac{1}{2s}\|Zw-y\|_2^2+
\frac{\lambda}{2}\|w\|_2^2
$$

under the correspondence

$$
\boxed{\lambda=\texttt{alpha}/s>0.}
$$

The theorem's (Z) and (y) must therefore be the centered support design matrix and centered target vector when `fit_intercept=True`. With `fit_intercept=False`, use the uncentered inputs. This mapping must be stated whenever the M4 theorem is invoked for this adapter.

## 3. Mapping to the minimizer-stability result

For a fixed support batch and two candidate structures, let (Z_c,Z_d) be the actual feature matrices emitted by `StructuralRidgeAdapter._model_inputs`, after applying the same centering convention, and let (y) be the common centered support target vector.

The minimizer result in M4 §4.5 requires:

$$
\|Z_c\|_2,\|Z_d\|_2\le B,\qquad
\|Z_c-Z_d\|_2\le\delta_Z,\qquad
\|y\|_2\le Y,
$$

and a bound (\|w_d^*\|_2\le W). With (s) support rows and (\lambda=\texttt{alpha}/s), define

$$
\varepsilon_g=\frac{\delta_Z}{s}(2BW+Y).
$$

Then the conditional theorem gives

$$
\|w_c^*-w_d^*\|_2\le
\frac{\varepsilon_g}{\lambda}.
$$

The relevant implementation path is:
- `src/rid/benchmarks/structural_ridge_adapter.py`: graph materialization, fixed-vocabulary graph features, sample/graph feature products, support-only fitting.
- `src/rid/adapt.py`: finite-input validation, centering, primal/dual closed-form ridge solution, finite coefficient and prediction checks.
- `tests/test_structural_ridge_adapter.py`: same support IDs, unchanged base graph, candidate-dependent inputs/model state, disjoint support/evaluation IDs, query callback ordering.
- `tests/test_adapt.py`: solver branches, invalid inputs, failed-refit safety, support-only task fitting.

## 4. Initial audit snapshot (historical; superseded by the implementation addenda below)

The table and initial disposition in §§4–6 record the pre-certificate audit state. They are retained for audit history and must not be read as the current implementation state.

## 4A. What was and was not checked in the initial audit

| Premise | Current status |
|---|---|
| Same support examples and labels for paired candidates | Adapter interface accepts one shared support batch; tests verify shared support IDs in the fixture. The caller must preserve this protocol in real experiments. |
| Finite values and compatible feature dimensions | Runtime-enforced by batch and ridge input validation. |
| Positive ridge regularization | Runtime-enforced; theorem parameter is `alpha / support_count` under the centered objective. |
| (\|Z_c\|_2,\|Z_d\|_2le B) | Not computed or enforced. |
| (\|Z_c-Z_d\|_2le\delta_Z) | Not computed or enforced. |
| (\|y\|_2le Y) | Not computed or enforced. |
| (|w_d^*|_2le W) | Coefficients exist after fitting, but no theorem-linked bound record is emitted or checked. |
| Numerical correctness of computed norm bounds | No outward-rounded/certified norm calculation exists. |
| Query-set separation | The adapter checks support/evaluation ID disjointness; this cannot prove IDs correspond to distinct underlying examples or that query data were never previously exposed. |

A finite-value check is not a norm bound. A hash is not a norm bound. A test on small fixtures is not a universal bound.

## 5. Safe closure strategy

Do not impose arbitrary clipping or silently reject large-but-valid examples. The next implementation increment should add an **opt-in diagnostic/certificate record** for a paired comparison, containing:

1. support count (s), `alpha`, and derived (\lambda=\texttt{alpha}/s);
2. centering convention and deterministic identities for the paired support batch;
3. conservative upper bounds for (\|Z_c\|_2,\|Z_d\|_2,\|Z_c-Z_d\|_2,\|y\|_2,|w_d^*|_2);
4. the resulting theorem bound and observed coefficient distance;
5. an explicit certification status that fails closed if any bound is missing, non-finite, numerically uncertified, or inconsistent.

The Frobenius norm is a valid upper bound on the spectral norm, so it may be used as a conservative route. However, ordinary floating-point evaluation is not automatically a formally outward-rounded upper bound. The implementation must either provide conservative rounding/error analysis or label the result a diagnostic estimate rather than a certificate.

Add adversarial tests for: large feature scales, near-overflow values, cancellation under centering, zero/near-zero support variation, mismatched support IDs/targets, and agreement between the computed bound and independently calculated small-matrix reference cases.

## 6. Disposition

**V-01 is not closed.** The mathematical-to-code parameter mapping is now explicit, and the relevant minimizer theorem is identified. The adapter does not yet establish the required feature, difference, target, and minimizer norm bounds. The correct scientific status remains: *conditional theorem; no implementation-level certificate for arbitrary adapter inputs.*

No runtime behavior was changed by this document. No experimental superiority or general transfer guarantee is claimed.


---

## V-01 implementation addendum — certificate path

The earlier disposition above is historical and is superseded as to implementation availability.

`src/rid/core/ridge_certificate.py` now implements an opt-in certificate for the M4 §4.5 minimizer bound. It accepts the paired, already-centered matrices and common centered labels. It computes Frobenius norm upper bounds with Decimal directed rounding and derives the reference minimizer bound using strong convexity:
$$
\|w_d^*\|_2 \le \frac{\|Z_d\|_F\,\|y\|_2}{s\lambda}.
$$
It then computes an upper bound for the coefficient distance using the M4 perturbation expression. Bounds are returned as decimal strings to avoid a final binary-float conversion rounding a bound downward.

`StructuralRidgeAdapter.certify_stability_pair` constructs the two matrices from the same support batch and applies the same per-candidate feature centering and shared target centering as the ridge fit path.

**Precise scope:** this certifies the exact finite floating-point matrices supplied to the Decimal calculation. It does not certify graph-feature semantics, data provenance, external support identity, or the ideal-real error of the preceding feature-generation and centering operations. The result is not a theorem for arbitrary learned encoders or general GNNs.

Tests added:
- `tests/test_ridge_certificate.py`
- `tests/test_structural_ridge_adapter.py::test_adapter_emits_stability_certificate_for_one_shared_support_batch`

**Status:** implementation present and exact-head CI passed on 14 December 2026. V-01 remains open pending independent numerical review of the outward-rounding argument, exact-rational residual bridge, and adapter correspondence.


## 8. Floating-point solver residual certificate

The minimizer perturbation bound alone concerns exact minimizers of the two centered ridge objectives. The adapter returns floating-point Cholesky solutions, so its implementation certificate now adds a residual-based bridge.

For each computed coefficient vector (widehat w), the certificate evaluates
$$

abla F(widehat w)=Z^T(Zwidehat w-y)/s+lambdawidehat w
$$
as an exact rational expression over the exact rational values represented by the binary-float inputs. It obtains an upward-rounded Decimal bound (R) on the gradient norm and applies strong convexity:
$$
|widehat w-w^*|_2le R/lambda.
$$
The adapter adds the continuous and reference solver-error bounds to the exact-minimizer perturbation bound, using upward Decimal arithmetic. Thus its final `coefficient_distance_upper` is a bound on the distance between the two computed coefficient vectors, subject to the stated exact-input and solver correspondence.

The certificate does **not** bound the recovered intercept or errors in upstream graph feature construction relative to an ideal-real model. The M4 coefficient theorem does not itself establish those quantities.
