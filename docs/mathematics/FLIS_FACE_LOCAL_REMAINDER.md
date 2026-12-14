# Face-local Taylor remainder certificates for FLIS

**Scope.** This note derives deterministic error bounds for the second-order Taylor approximation implemented in `rid.core.flis_approx`. It is conditional on the stated uniform derivative bounds. It does not estimate those bounds, prove that a learned model satisfies them, or establish predictive utility.

## 1. Setup and sign convention

**Finite-table matching requirement.** Let L_measured(C) denote the measured
loss for every coalition C in the finite FLIS table. Any continuous extension
L used for derivatives and Taylor remainders must satisfy

\[
L(1_C)=L_{\\mathrm{measured}}(C)
\\qquad\\text{for every coalition }C\\subseteq[d].
\]

The extension is not uniquely determined by these Boolean corner values.
Derivative estimates and uniform derivative certificates apply to the
particular extension selected by the caller, not automatically to every
extension consistent with the table. Matching only the baseline or a subset
of coalition corners is insufficient: in that case the derivative-based
approximation is not tied to the complete finite FLIS loss table. The API
does not infer the extension or verify all measured corner values; this
matching condition remains a caller obligation.


Let (L:[0,1]^d\to\mathbb R) be three times continuously differentiable. For a subset (S\subseteq[d]), let (1_S\in\{0,1\}^d) be its indicator vector and define the loss-improvement game

\[
v(S)=L(0)-L(1_S).
\]

For a nonempty (B\subseteq[d]), its Möbius/finite-difference interaction is

\[
I_B=\sum_{S\subseteq B}(-1)^{|B|-|S|}v(S).
\]

Since the constant (L(0)) cancels for nonempty (B), (I_B) is the negative of the corresponding mixed finite difference of (L). The second-order Taylor polynomial at zero gives

\[
\widehat I_{\{i\}}=-\partial_iL(0)-\tfrac12\partial_{ii}L(0),\qquad
\widehat I_{\{i,j\}}=-\partial_{ij}L(0),
\]

and zero for interactions of order at least three.

All bounds below are absolute deterministic truncation bounds, not confidence intervals.

## 2. Singleton

For (B=\{i\}), one-dimensional Taylor's theorem with integral remainder gives

\[
L(e_i)-L(0)=\partial_iL(0)+\tfrac12\partial_{ii}L(0)
+\tfrac12\int_0^1(1-t)^2\partial_{iii}L(te_i)\,dt.
\]

Therefore, if

\[
\sup_{t\in[0,1]}|\partial_{iii}L(te_i)|\le M_{iii},
\]

then

\[
|I_{\{i\}}-\widehat I_{\{i\}}|
\le \tfrac12 M_{iii}\int_0^1(1-t)^2dt
=\frac{M_{iii}}6.
\]

The supremum is required over the entire intervention segment, not merely at the baseline.

## 3. Pair

For distinct (i,j), the two-dimensional fundamental theorem of calculus gives

\[
L(e_i+e_j)-L(e_i)-L(e_j)+L(0)
=\int_0^1\!\int_0^1
\partial_{ij}L(se_i+te_j)\,ds\,dt.
\]

Consequently,

\[
I_{\{i,j\}}-\widehat I_{\{i,j\}}
=-\int_0^1\!\int_0^1
\left[\partial_{ij}L(se_i+te_j)-\partial_{ij}L(0)\right]ds\,dt.
\]

Applying the one-dimensional fundamental theorem along the two coordinate directions and the triangle inequality,

\[
|\partial_{ij}L(se_i+te_j)-\partial_{ij}L(0)|
\le M_{iij}s+M_{ijj}t,
\]

provided

\[
\sup_{(s,t)\in[0,1]^2}|\partial_{iij}L(se_i+te_j)|\le M_{iij},
\quad
\sup_{(s,t)\in[0,1]^2}|\partial_{ijj}L(se_i+te_j)|\le M_{ijj}.
\]

Integrating yields

\[
|I_{\{i,j\}}-\widehat I_{\{i,j\}}|
\le \int_0^1\!\int_0^1(M_{iij}s+M_{ijj}t)ds\,dt
=\frac{M_{iij}+M_{ijj}}2.
\]

Both coordinatewise suprema must hold on the full two-dimensional face.

## 4. Triple

For distinct (i,j,k), repeated application of the fundamental theorem of calculus yields

\[
I_{\{i,j,k\}}
=-\int_{[0,1]^3}\partial_{ijk}L(se_i+te_j+ue_k)\,ds\,dt\,du.
\]

The quadratic Taylor polynomial has zero third-order Möbius interaction. Thus, if

\[
\sup_{(s,t,u)\in[0,1]^3}
|\partial_{ijk}L(se_i+te_j+ue_k)|\le M_{ijk},
\]

then

\[
|I_{\{i,j,k\}}-0|\le M_{ijk}.
\]

The bound is over the complete three-dimensional intervention face.

## 5. Earlier global Taylor fallback

The original global Taylor argument remains a valid but looser alternative. Suppose the third Fréchet derivative has a uniform operator-norm bound

\[
\sup_{x\in[0,1]^d}\|D^3L(x)\|_{\mathrm{op}}\le M_3,
\]

where the norm is the trilinear operator norm induced by the Euclidean norm. For a Boolean corner (1_S), the second-order Taylor remainder satisfies

\[
|R(1_S)|\le \frac{M_3}{6}\|1_S\|_2^3
=\frac{M_3}{6}|S|^{3/2}.
\]

For an interaction indexed by (B), with (k=|B|), the Möbius alternating sum contains one such remainder for every nonempty (S\subseteq B). Hence

\[
|I_B-\widehat I_B|
\le \frac{M_3}{6}
\sum_{m=1}^{k}\binom{k}{m}m^{3/2}.
\]

This bound is valid for every (k), but can be loose. The implementation retains this formula for singleton and pair interactions and as a comparison fallback for higher orders. For orders (k\ge3), it also computes the direct-FTC certificate below and selects the tighter valid global bound.


## 6. Direct FTC bound for every higher-order interaction

Let (B\subseteq[d]) have size (k\ge3), and choose three distinct coordinates (i,j,\ell\in B). Write the loss finite difference as

\[
\Delta_B L(0)=\Delta_{B\setminus\{i,j,\ell\}}
\left[\Delta_i\Delta_j\Delta_\ell L\right](0).
\]

For every fixed Boolean setting of the remaining coordinates, three applications of the fundamental theorem of calculus give

\[
\Delta_i\Delta_j\Delta_\ell L(x)
=\int_{[0,1]^3}
\partial_{ij\ell}L(x+s e_i+t e_j+u e_\ell)\,ds\,dt\,du.
\]

If the trilinear operator norm satisfies

\[
\sup_{x\in[0,1]^d}\|D^3L(x)\|_{\mathrm{op}}\le M_3,
\]

then (|\partial_{ij\ell}L(x)|\le M_3) because the coordinate vectors are unit Euclidean vectors. Each remaining Boolean finite-difference operator maps a bounded function to one whose sup norm is at most twice the original sup norm. Applying the (k-3) remaining operators therefore yields

\[
|I_B-\widehat I_B|=|I_B|
\le 2^{k-3}M_3.
\]

The volume of the triple integral is one. This argument requires the derivative bound on the complete target face; the full cube is a valid stronger domain. It does not require a fourth or higher derivative.

### Required four-coordinate domain counterexample

For (L(x)=x_1x_2x_3x_4),

\[
\partial_{123}L=x_4.
\]

This derivative is zero on the smaller three-coordinate face (x_4=0) but has supremum one on the complete four-coordinate face. A certificate on the three-coordinate face cannot be reused for the four-way interaction. The direct global bound avoids that invalid extrapolation by requiring (M_3) on the full target face.

The code's existing coordinatewise_third_derivative_bounds input remains a face-local input for singleton, pair, and triple interactions only. Orders four and above do not consume those entries.



## 7. Typed full-target-face coordinate-partial certificates

A third-derivative coordinate-partial certificate can be useful for a higher-order target coalition without claiming a global operator-norm bound, but its domain must cover the **complete target face**.

For a target set (B) with (k=|B|\ge3), let (i,j,\ell) be three distinct members of (B). Suppose a record establishes

\[
\sup_{x\in[0,1]^D,\;x_{D^c}=0}
|\partial_{ij\ell}L(x)|\le M_{ij\ell,D},
\qquad B\subseteq D.
\]

Here the face coordinates (D) are free in ([0,1]); all coordinates outside (D) are fixed at zero. Since every point used by the FTC integral and the remaining Boolean finite differences for (B) lies on the declared (D)-face, the same operator argument gives

\[
|I_B-\widehat I_B|\le 2^{k-3}M_{ij\ell,D}.
\]

The library record therefore includes:
- the three distinct derivative coordinates;
- the complete face coordinates over which the supremum is claimed;
- the norm contract ("absolute_coordinate_partial");
- the non-negative bound;
- proof method and provenance;
- a caller-provided verification state ("caller_asserted" or "independently_reviewed").

A record can be used for target (B) only if its face contains all of (B) and its derivative coordinates are contained in (B). A record on a strict subface is not applicable. A record on a larger face is applicable because the target face is a subset obtained by fixing the additional coordinates to zero.

The verification-state field is provenance metadata, not an authenticated review. The runtime validates the record's structure, domain inclusion, and resulting arithmetic; it cannot validate the truth of the supremum or whether an external review was actually independent. A sampled maximum must not be submitted as a certified supremum.



## 8. Local-only certification mode

The approximation API accepts (third_derivative_bound=None) only when every requested interaction is covered by a local certificate. Singleton and pair interactions use the existing coordinatewise partial records. A triple may use the exact triple-face partial record or a typed full-face record. An interaction of order four or higher requires a typed full-face record whose declared face contains the entire target coalition and whose derivative triple lies inside it.

The check is performed independently for every requested subset. If even one requested interaction is uncovered, the function raises (ValueError) and returns no partially certified result. It does not sample, infer, or substitute a global bound. When a global (M_3) is supplied, local and global options continue to be compared and the tightest available bound is retained.

Local-only mode removes the requirement for a global operator-norm certificate, but it does not weaken the validity requirement for the local derivative supremum claims. The caller must still justify each local bound over its complete declared face. The structural audit recomputes the selected formulas and confirms that no global method was recorded when (M_3) is absent; it cannot validate the truth of any derivative supremum.


## 9. Assumptions and failure modes

1. (L\in C^3) on a neighborhood of the full intervention cube/faces used by the certificate. Differentiability only at (0) is insufficient.
2. Every supplied (M_{iii},M_{iij},M_{ijj},M_{ijk}) is a valid supremum over its entire specified face. A sampled maximum or pointwise derivative is not a certificate.
3. The global (M_3) must bound the trilinear operator norm uniformly on the full cube. The code accepts this value from the caller and cannot verify it.
4. The local and global certificates are deterministic approximation bounds. They are not statistical uncertainty intervals, do not cover data sampling error, and do not establish that the FLIS-selected action improves future-task performance.
5. For nonsmooth models (including ReLU networks at activation boundaries), classical (C^3) assumptions may fail. A smoothed objective or a different nonsmooth analysis is required; a pointwise Hessian does not automatically satisfy these hypotheses.

## 10. Implementation correspondence

- `M_iii/6`: singleton local certificate.
- `(M_iij + M_ijj)/2`: pair local certificate.
- `M_ijk`: triple local certificate.
- `M3/6 * sum_{m=1}^k binom(k,m) m^(3/2)`: earlier global Taylor fallback.
- `2^(k-3) * M3`: direct-FTC global certificate for every interaction order k >= 3.
- `bound_methods` records which certificate was used for each requested interaction.

The constructed-cubic scaling benchmark checks containment when the derivative suprema are analytically known for that synthetic objective. It is not a validation of caller-supplied bounds for arbitrary real or learned losses.


## 11. Model-specific uniform bound for affine-logit binary logistic loss

A general global third-derivative bound is still a caller responsibility, but one useful loss family now has an explicit global certificate. Let
\[
L(x)=\frac1m\sum_{r=1}^{m}
\left[\operatorname{softplus}(b_r+a_r^\top x)
-y_r(b_r+a_r^\top x)\right],
\quad y_r\in[0,1].
\]
Here \(x\in\mathbb R^d\) is the intervention vector and row \(a_r\in\mathbb R^d\) is the affine logit coefficient vector for observation \(r\). Write \(p_r(x)=\sigma(b_r+a_r^\top x)\). Differentiating three times gives
\[
D^3L(x)=\frac1m\sum_{r=1}^{m}
p_r(x)(1-p_r(x))(1-2p_r(x))\,
a_r\otimes a_r\otimes a_r.
\]

The scalar function \(g(p)=p(1-p)(1-2p)\) on \([0,1]\) has
\[
\sup_{p\in[0,1]}|g(p)|=\frac1{6\sqrt3}<\frac1{10}.
\]
For any unit Euclidean vectors \(u,v,w\),
\[
\begin{aligned}
|D^3L(x)[u,v,w]|
&\le\frac1{10m}\sum_{r=1}^{m}
|a_r^\top u|\,|a_r^\top v|\,|a_r^\top w|\\
&\le\frac1{10m}\sum_{r=1}^{m}\|a_r\|_2^3\\
&\le\frac1{10m}\sum_{r=1}^{m}\|a_r\|_1^3.
\end{aligned}
\]
Thus the design-derived quantity
\[
M_3(A)=\frac1{10m}\sum_{r=1}^{m}\|a_r\|_1^3
\]
is a valid trilinear operator-norm upper bound for every \(x\in\mathbb R^d\), not merely the baseline or the unit intervention cube. This is the bound computed by binary_logistic_affine_third_derivative_bound(A). The implementation evaluates the non-negative bound from the exact binary64 input values using upward Decimal rounding and an upward binary64 conversion.

This provides a source-derived global \(M_3\) instead of a guessed scalar for the stated objective family. It does **not** certify:
- non-affine intervention logits or hidden neural-network transformations;
- multiclass softmax or objectives different from mean binary cross-entropy;
- the baseline gradient/Hessian supplied to the approximation routine or their numerical estimation errors.

For this objective, the baseline derivatives have the analytic forms
\[
\nabla L(0)=\frac1m A^\top(p-y),\qquad
\nabla^2L(0)=\frac1m A^\top W A,
\quad W=\operatorname{diag}(p_r(0)(1-p_r(0))).
\]
The current approximation API does not yet derive or numerically certify those arrays from the raw dataset; callers must provide them and justify any omitted derivative-estimation error bounds. Consequently, this section closes the third-derivative-bound subproblem for affine-logit binary logistic loss only. It does not close general F-13, and the derivation and implementation still require independent mathematical review.


## 12. Explicit separation of error components

For every requested interaction, the result object exposes:

- truncation_error_bounds: the selected FLIS Taylor remainder certificate;
- derivative_estimation_error_bounds: propagation of the supplied gradient/Hessian error radii;
- measurement_error_bounds: caller-supplied deterministic measurement radii;
- distribution_shift_allowances: caller-supplied deterministic allowances, conditional on the shift bound being justified;
- floating_point_enclosure_bounds: an upper bound on the additional enclosure caused by computing the interaction estimate and composing the deterministic components in binary64;
- sampling_uncertainty_bounds: a separate statistical radius with an explicit confidence level, method, and provenance.

The compatibility field absolute_error_bounds and the ordinary interval() are deterministic. They aggregate truncation, derivative-estimation, measurement, distribution-shift, and floating-point components. They intentionally exclude statistical sampling uncertainty. The separately named sampling_interval() adds the declared sampling radius to that deterministic interval and exposes the declared confidence level and method on the result object. Its coverage is conditional on the external sampling procedure and evidence being valid; the library does not create or certify that coverage.

The floating-point enclosure is computed from exact rational representations of the binary64 inputs and the exact discrepancy between the stored second-order interaction estimate and its real-valued expression over those inputs. The deterministic component sum is then rounded upward. Internal truncation and derivative-component calculations already use outward-rounded component values; their conservative slack remains inside their respective component. The interval endpoints are also rounded outward. Error in how gradient/Hessian estimates were obtained belongs in the supplied derivative-estimation bounds, not in the floating-point enclosure.

Measurement and distribution-shift maps default to zero only when the caller supplies no additional allowance. Non-zero values are assumptions that must be justified. Sampling radii cannot be supplied without a confidence level, method, and provenance. No output field should be described as a confidence interval unless the sampling procedure actually supports the stated coverage.


## 13. Regularity contract: classical C3, smoothing, and nonsmooth objectives

The ordinary FLIS approximation path remains conditional on the classical assumptions already stated above: a declared continuous extension matching all Boolean coalition corners, and valid uniform third-derivative bounds on the relevant complete faces. The API does not infer regularity from a model class. In particular, supplying an almost-everywhere or sampled derivative maximum for a ReLU network does not turn a nonsmooth objective into a C3 objective.

The optional \`FLISRegularityCertificate\` makes an alternative regularity argument explicit. It records the complete face, proof method, provenance, and caller-provided verification state. These fields are structural metadata: RID validates the metadata and arithmetic, but does not authenticate a proof, an independent reviewer, or a claimed uniform bound.

### Certified smoothing

Let \(L\) be the original objective and \(\widetilde L\) the smooth objective used to supply the baseline gradient, Hessian, and any C3 derivative certificates. Suppose a proof establishes

\[
\sup_{x\in[0,1]^D}|L(x)-\widetilde L(x)|\le\varepsilon
\]

on a declared face whose free-coordinate set \(D\) contains the requested coalition \(B\). The finite-set interaction is a signed sum over the \(2^{|B|}\) Boolean corners. Applying the triangle inequality to the corner-wise objective mismatch gives

\[
|I_B(L)-I_B(\widetilde L)|
\le 2^{|B|}\varepsilon.
\]

The API therefore adds \(2^k\varepsilon\), \(k=|B|\), as a separate regularity-approximation component. The Taylor truncation component is still computed for \(\widetilde L\) from its own derivative certificates. The resulting deterministic interval covers the original objective only if both the smoothing-gap claim and the smooth-objective derivative certificates are valid on their declared domains. Smoothing changes the objective; the mismatch term must not be omitted.

### Direct nonsmooth routes

Two direct routes are available for caller-supplied proofs about the original objective:

1. \`activation_region_partition\`: supplies a distinct remainder bound for every requested interaction, over a face containing that interaction, and requires a non-empty boundary-handling declaration. A partition argument must account for all activation regions, shared region boundaries, kink intersections, and any boundary contributions needed by its theorem.
2. \`nonsmooth_theorem\`: supplies a distinct per-interaction bound established by a theorem applicable to the declared objective and complete face.

For either route, the supplied number bounds \(|I_B(L)-\widehat I_2(B)|\) directly for that requested \(B\). The complete requested-subset map is required; a missing or extra interaction fails closed. These direct nonsmooth routes cannot be combined with a classical C3 global/local derivative certificate in the same call. Their numerical bound is stored in the regularity-approximation component, not mislabelled as a Taylor C3 truncation certificate.

### ReLU-square kink counterexample

Consider

\[
L(x)=\max(0,x-\tfrac12)^2,\qquad x\in[0,1].
\]

At \(x=0\), the gradient and Hessian are both zero, so the second-order improvement estimate is zero. But \(L(0)=0\) and \(L(1)=1/4\), giving exact baseline-minus-coalition improvement \(-1/4\). The third derivative is zero away from the kink and undefined at the kink. Thus an almost-everywhere derivative value or sampled maximum \(M_3=0\) fails to bound the true interaction error. The regression uses a caller-declared direct nonsmooth remainder of \(1/4\); it tests the API's contract and interval containment, not a general ReLU-network certification algorithm.

### Limits

RID does not currently derive activation partitions, prove nonsmooth remainder theorems, choose a smoothing scheme, or generate a valid uniform smoothing-gap bound for arbitrary neural/GNN models. Those are external proof obligations. A \`verification_state="independently_reviewed"\` value is caller-provided metadata and is not a signature or evidence that independent review occurred. The classical C3 route remains the default unless an explicit regularity certificate is supplied.
