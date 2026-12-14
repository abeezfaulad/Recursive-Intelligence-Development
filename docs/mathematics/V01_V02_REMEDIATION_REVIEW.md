# RID Mathematical Foundations — V-01 / V-02 Remediation Review

**Date:** 14 December 2026  
**Branch:** `research/foundations-validation-2026-12-14`  
**Reviewed source baseline:** `main` at `a74984f3a1b16809673859466a2969855b3eda36fcabbf6e59bf3617c0d079a8`  
**Review type:** source inspection and contract reconciliation. No local test suite or CI run is claimed by this document.

## Executive disposition

| Gap | Result | Disposition |
|---|---|---|
| V-01 — Ridge stability assumptions | Objective/parameter correspondence is now explicit in `M4_RIDGE_IMPLEMENTATION_CORRESPONDENCE.md`; runtime does not certify the theorem's required norm bounds. | **Open — not safe to certify** |
| V-02 — Retention increments and joint uncertainty | A durable sequential alpha-spending route exists and is wired into sequential commits. The ordinary retention ledger still accepts caller-supplied scalar bounds and cannot verify that they are consecutive increments under one unchanged estimand. | **Partially addressed — conditional route only** |

The gaps are not closed merely by having tests for selected examples. The scientific assumptions that remain caller obligations are listed below.

## V-01 — Ridge stability

### Verified implementation correspondence

- `src/rid/adapt.py` minimizes the sum-of-squared-errors objective plus `alpha * ||w||^2), with an unregularized intercept.
- With `fit_intercept=True`, the adapter centers support features and targets before solving.
- Relative to the M4 objective normalized by `1/(2s)`, the parameter correspondence is `lambda = alpha / s`, where `s` is the support count.
- `src/rid/benchmarks/structural_ridge_adapter.py` uses a fixed-width structural feature map and fits a fresh ridge estimator on the shared support batch.
- `tests/test_structural_ridge_adapter.py` checks same support IDs, candidate-dependent inputs, base-graph immutability, support/evaluation ID disjointness, and query-callback ordering.
- `tests/test_adapt.py` covers solver branches and invalid-input/refit behavior.

### Missing theorem premises

The M4 minimizer-stability bound needs justified bounds on both feature operator norms, their difference, the centered target norm, and the reference minimizer norm. Current finite-input and dimension checks do not establish any of these. The adapter also does not emit a theorem-linked certificate.

A Frobenius norm can upper-bound the spectral norm in exact arithmetic, but ordinary floating-point summation is not by itself a formally outward-rounded certificate. Adding a diagnostic estimate and calling it a certificate would be incorrect. No clipping or hidden normalization is introduced because that would change the method being analyzed.

### Required closure work

1. Freeze the exact adapter, centering convention, support batch, and comparison pair.
2. Derive conservative upper bounds for the centered feature matrices, their difference, targets, and reference minimizer.
3. Provide a justified floating-point error/rounding argument or use a validated numerical method.
4. Add adversarial tests for scale, overflow, centering cancellation, near-degenerate support, mismatched support, and reference agreement.
5. Make the certificate fail closed when any premise is missing or uncertified.

**Decision:** V-01 remains open. The proof-to-code parameter mapping is clarified, but no implementation-level stability certificate exists for arbitrary adapter inputs.

## V-02 — Retention increments and joint uncertainty

### Verified mathematical contract

For a fixed old-task estimand (J_O) and consecutive committed states (S_{t-1},S_t), define
[
r_t = J_O(S_t)-J_O(S_{t-1}).
]
Then the finite telescoping identity
[
J_O(S_T)-J_O(S_0)=sum_{t=1}^{T}r_t
]
is exact. It applies to the sum of valid upper bounds on these *consecutive* increments, not to repeated comparisons against the original baseline.

### Verified implementation path

- `src/rid/core/retention.py` stores a caller-supplied `damage_upper_bound`, fixed `reference_id`, budget, candidate IDs, and committed versions; it checks cumulative arithmetic and rejects budget overruns.
- `src/rid/core/sequential.py` implements an alpha-spending schedule `delta_t = 6 alpha / (pi^2 t^2)`, split between the future-gain and retention-damage claims.
- `src/rid/engine.py::evaluate_and_apply_sequential` reserves sampling-unit IDs before opening validation, durably records the round alpha, checks returned IDs against the reserved manifest, computes the sequential damage UCB, and commits state plus sequential evidence atomically.
- The sequential engine rejects unsupported per-task retention rather than silently applying aggregate evidence to task-wise claims.
- `tests/test_sequential_commit_protocol.py` covers durable alpha reservation before validation, immutable familywise alpha, unique source/unit consumption, callback/configuration fingerprinting, and atomic commit/abstention behavior.
- `tests/test_sequential_inference.py` and `tests/test_sequential_empirical_bernstein.py` cover the bound calculations and invalid-input cases.

### What this closes and what it does not

The sequential API provides a mathematically appropriate joint error-allocation mechanism across repeated rounds, conditional on fresh independent bounded sampling units and a frozen candidate/evaluator protocol. Its durable reservation and atomic commit implementation materially strengthens the evidence chain.

However:
- Unit IDs and source IDs cannot prove actual independence, freshness, or that a holdout was never exposed.
- A `reference_id` is an identifier, not proof that the underlying task population, data version, preprocessing, episode design, adaptation procedure, and metric remained fixed.
- The current scalar ledger cannot determine whether a measured damage value is the candidate-minus-immediate-predecessor contrast or candidate-minus-original-baseline.
- The sequential API's statistical guarantee is conditional on caller-declared valid outcome ranges and sampling units.
- Ordinary repeated one-shot commits do not inherit time-uniform coverage merely because the ledger sums their values.

### Required operating rule

For a cumulative statistical retention claim, use the sequential commit route with:
1. a frozen retention estimand and documented protocol;
2. paired measurements of the candidate against its immediate predecessor;
3. fresh independent sampling units (or correctly pre-aggregated independent clusters);
4. valid bounded outcomes and the durable alpha-spending path;
5. a fixed retention reference identifier and cumulative budget.

Do not interpret the ordinary scalar ledger alone as a confidence certificate.

**Decision:** V-02 is partially addressed by the existing sequential path, but remains open for general certification until the estimand/provenance and consecutive-increment contract are bound to each committed record and independently validated.

## Combined conclusion

No theorem has been weakened and no scientific claim has been upgraded beyond its evidence. V-01 requires a genuine numerical certificate, not a diagnostic norm. V-02 has a usable conditional sequential route, but caller obligations and the gap between identifiers and scientific provenance remain explicit.

**Sequencing gate:** Do not begin V-03 or V-04 until V-01 and V-02 have completed the required numerical/statistical review and are either closed with evidence or explicitly dispositioned as non-certified limitations. The next pair remains V-03/V-04 only after that gate is satisfied.


---

## Post-remediation implementation update

The following code changes supersede the earlier "open" implementation findings above. They do not supersede the mathematical caveats.

### V-01 — certificate implemented; validation pending

- Added `src/rid/core/ridge_certificate.py`.
- The certificate consumes the actual paired, centered floating-point design matrices and common centered target vector.
- It uses Frobenius upper bounds for spectral norms and Decimal arithmetic with directed rounding. The regularization denominator is rounded downward; positive norm/bound calculations are rounded upward.
- It derives
  `||w_reference*|| <= ||Z_reference||_F ||y||_2 / (s lambda)`
  from strong convexity, so the caller does not supply an arbitrary minimizer bound.
- Added `StructuralRidgeAdapter.certify_stability_pair`, which builds both feature matrices from the same `RegressionBatch` and applies the same per-candidate centering convention as the fitted ridge adapter.
- Added `tests/test_ridge_certificate.py` and an adapter integration test.

**Scope limit:** the certificate is for the exact materialized/centered float matrices it receives. It does not certify that graph features are semantically correct, that floating-point centering equals an ideal real-valued encoder, or that external support provenance is honest. The theorem remains conditional on the common-support protocol. CI and independent numerical review are required before V-01 is closed.

### V-02 — predecessor-linked ledger and sequential-only cumulative claims

- Upgraded `src/rid/core/retention.py` to ledger schema v3.
- Each entry now records the fixed estimand digest, predecessor and committed versions, predecessor and committed operational-state digests, and sample-manifest digest.
- The state digest excludes the ledger itself to avoid a self-referential hash. Consecutive entries must form a contiguous version and state-digest chain.
- `RIDFramework._commit` now rejects one-shot commits whenever a cumulative retention budget is configured. Cumulative claims must use `evaluate_and_apply_sequential`.
- The sequential API requires a frozen SHA-256 estimand digest. The validation callback must attest the immediately preceding version, the same estimand digest, and the `candidate_minus_immediate_predecessor` increment basis.
- The sequential alpha-spending bound remains conditional on independent, fresh, bounded sampling units and a frozen evaluation protocol.

**Scope limit:** digests and callback attestations are tamper-evident protocol metadata, not proof that observations truly measure the claimed contrast. They cannot prove statistical independence, holdout freshness, or the truth of the declared estimand. Clustered/dependent sampling remains a separate V-04 issue. Legacy schema-v1 ledgers are rejected rather than silently interpreted as schema v3.

### Current disposition

| Gap | Implementation status | Scientific status |
|---|---|---|
| V-01 | Certificate path implemented; CI and independent numerical review pending | Conditional M4 theorem; no universal graph-encoder guarantee |
| V-02 | Sequential-only cumulative route and predecessor-linked ledger implemented; CI pending | Conditional on caller-attested increment semantics, estimand stability, and valid sampling assumptions |

No gap is marked closed in this addendum until the full test matrix passes and independent review resolves any findings.


### CI evidence — tested code commit

The implementation/test commit `e10cc4fe0dae683d206c0702f94bb2bf4acee019503695cde7bb31549731dd29` completed these GitHub Actions workflows successfully:

| Workflow | Result | Relevant evidence |
|---|---|---|
| RID Python compatibility | PASS | Core test suite on Python 3.10, 3.11, 3.12, and 3.13 |
| RID Package Build | PASS | Ruff correctness checks, full test suite, source/wheel builds, metadata checks, isolated wheel install, GNN-extra install |
| RID Benchmark and Tests | PASS | Automated tests, synthetic benchmark, few-shot structural transfer simulation, exact/approximate FLIS scaling audit |
| RID Optional GCN-GAT Lab | PASS | Optional graph tests and synthetic GCN/GAT lab |
 
The latest branch commit after this tested commit changes only the sequential-retention API docstring; no executable logic changed after the tested code commit.

**Review gate remains:** CI is green, but no independent mathematical/numerical reviewer has yet reviewed the certificate and retention evidence contract. Therefore V-01 and V-02 are implementation- and CI-validated, not independently certified. The PR remains draft and `main` remains unchanged.


## Paired-loss enforcement addendum

The sequential cumulative-retention callback now requires:
- `retention_predecessor_losses`: loss for the immediately preceding committed state on each reserved old-task unit;
- `retention_candidate_losses`: loss for the proposed candidate on those same units;
- `retention_pair_unit_ids`: IDs exactly matching the reserved `old_task_unit_ids`, in the same order;
- `retention_predecessor_version` and the frozen `retention_estimand_digest`.

The engine computes each observed increment as
`candidate_loss - predecessor_loss`; it no longer relies on a caller-supplied increment vector. If a legacy `old_task_damages` vector is also supplied, it must exactly match the computed differences. Missing pairs, misaligned IDs, or conflicting values cause abstention before commit.

This closes the implementation ambiguity between candidate-minus-immediate-predecessor and candidate-minus-original-baseline at the API boundary. It still cannot prove that the callback actually evaluated both declared states, used the same underlying episode/support/query data, or supplied fresh independent units. Those remain evaluator/provenance obligations and require independent data-pipeline audit.


### V-02 ledger arithmetic hardening

Retention ledger schema v3 now recomputes cumulative increments with exact float-to-Decimal inputs and upward-directed Decimal addition, then converts the total to a float that is never below the Decimal sum. The remaining-budget field is converted downward so it cannot overstate the available budget. Validation requires the recorded cumulative upper bound to equal the deterministic recomputation. This prevents ordinary floating-point summation from rounding the cumulative upper bound downward.


### V-01 solver-error bridge

The first certificate bounded the distance between exact ridge minimizers, but the adapter returns floating-point Cholesky solutions. Treating those as the exact minimizers would leave an implementation gap.

The certificate now also:
- fits the same centered primal/dual ridge systems used by the adapter;
- evaluates each computed coefficient vector's gradient residual exactly as a rational expression over the represented binary-float matrix, target, coefficient, and regularization inputs;
- converts the exact rational residual norm to a Decimal upper bound;
- uses `||w_hat-w*|| <= ||grad F(w_hat)||/lambda`, from (lambda)-strong convexity, to bound each solver's coefficient error;
- adds both solver-error bounds to the exact-minimizer perturbation bound with upward Decimal rounding.

The adapter's reported `coefficient_distance_upper` now bounds the distance between its two computed coefficient vectors, not merely the exact minimizers. The certificate still does not bound the fitted intercept or certify the ideal-real feature-generation/centering pipeline; those remain outside the M4 coefficient theorem's scope.


---

## Second remediation pass — numerical adversarial findings

**Review date:** 14 December 2026  
**Review type:** internal adversarial source review and implementation correction. This is not an independent third-party review.

### V-01 — target-vector norm rounding defect corrected

The second pass found that `_upper_vector_norm` still called `Decimal.sqrt()` directly. Python Decimal square root is correctly rounded using half-even rounding, regardless of the active context rounding mode. The result could therefore be below the true norm even though the surrounding context requested upward rounding.

The helper now uses the same verified `_sqrt_upper` routine as the matrix Frobenius norm. A regression test checks that the returned vector-norm square is never below the exact squared norm for a non-square-root rational case.

The residual certificate's strong-convexity bridge remains:
`||w_hat-w*|| <= ||grad F(w_hat)|| / lambda`,
with the gradient evaluated exactly over rational representations of the supplied binary64 values. The scope remains coefficient-only, for the exact materialized and centered matrices. Intercept error and ideal-real feature-generation/centering error are not certified.

### V-02 — sequential numerical and pairing defects corrected

The previous sequential Hoeffding implementation used ordinary binary64 arithmetic for alpha spending, sample means, logarithms, square roots, and final bounds. That was not a conservative numerical implementation of a mathematical confidence bound.

Protocol v2 now:
- uses the exactly summable rational schedule `alpha_t = alpha / (t * (t + 1))`;
- splits each round allocation equally across the two one-sided claims;
- computes represented-float sample means through exact rational arithmetic;
- uses directed Decimal arithmetic and outward float conversion for confidence bounds;
- persists a new SQLite sequential protocol version and refuses to mix legacy and v2 spending schedules;
- computes paired candidate-minus-predecessor loss differences as exact rationals over represented binary64 losses, then converts them upward before the damage UCB;
- labels empirical-Bernstein estimates exploratory and excludes them from commit authorization.

Regression tests cover the revised alpha allocation, outward confidence-bound direction, protocol version, and paired-loss difference enclosure.

### Remaining assumptions and review gate

These changes do not prove that a caller's sample units are independent, fresh, representative, or cluster-correct; nor do they prove that the evaluator callback honestly evaluates the declared states and estimand. Those remain explicit scientific assumptions requiring data-pipeline evidence or a trusted evaluation boundary.

| Gap | Implementation disposition | Scientific disposition |
|---|---|---|
| V-01 | Numerical certificate path corrected, including target-vector norm rounding; exact-head CI passed on `b4a06c020d478f9500a6baf3945da4c7d316f147a3866465527d54dd75777cc3` | Conditional coefficient theorem; intercept and ideal-real preprocessing remain outside scope |
| V-02 | Aggregate sequential path uses outward-rounded Hoeffding assurance and exact-rational paired predecessor losses; exact-head CI passed on `b4a06c020d478f9500a6baf3945da4c7d316f147a3866465527d54dd75777cc3` | Conditional on fresh independent bounded sampling and truthful fixed-estimand evaluation |

**No independent review is claimed.** Exact-head CI is green, but the connected repository identity cannot serve as an independent reviewer of its own changes. Keep PR #215 draft until a genuinely independent reviewer examines the numerical certificate and sampling contract.


### Verification follow-up

The latest source correction binds the normalized sequential gain tuple after validation. This followed a Ruff F821 finding on the first post-remediation CI run; the failure was fixed in the branch head. The final exact-head run passed all four configured workflows, including the full package test suite and the Python 3.10–3.13 compatibility matrix.


The latest regression pass removed two over-strong test expectations while retaining the exact-rational enclosure and legacy-protocol isolation checks. Exact-head CI is required to validate this final test adjustment.
