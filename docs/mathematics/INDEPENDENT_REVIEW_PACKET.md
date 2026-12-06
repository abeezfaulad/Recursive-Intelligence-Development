# RID independent mathematical review packet

**Status:** prepared for external review; not independently reviewed.

This packet separates established mathematical identities, conditional lemmas,
implementation checks, and research hypotheses. The reviewer should challenge
the statements rather than assume that code tests validate the mathematics.
An AI-assisted internal review is recorded in
[INTERNAL_PROOF_REVIEW_2026-12-06.md](INTERNAL_PROOF_REVIEW_2026-12-06.md);
that document is not an independent external review.

## A. Exact finite-set FLIS

Let (N) be a finite intervention set and let (V(C)=L(\varnothing)-L(C))
for every coalition (C\subseteq N). The interaction coefficient is

\[
\Delta(B)=\sum_{C\subseteq B}(-1)^{|B|-|C|}V(C).
\]

Möbius inversion gives
(V(A)=\sum_{\varnothing\ne B\subseteq A}\Delta(B)).
This is the standard Möbius transform on the Boolean lattice; it is not
claimed as a new mathematical identity.

**Review questions**
- Are all coalition losses generated under comparable evaluation conditions?
- Does the implementation reject incomplete or inconsistent coalition inputs?
- Are interaction signs and order-variance semantics documented correctly?
- What uncertainty procedure is needed when coalition losses are estimated?

## B. Second-order FLIS approximation

For a (C^3) loss (L:[0,1]^n\to\mathbb R), let
(g=\nabla L(0)), (H=\nabla^2L(0)), and assume

\[
\sup_{x\in[0,1]^n}\|D^3L(x)\|_{op}\le M_3.
\]

For this derivative approximation to approximate the exact finite-set FLIS
values, the continuous relaxation must additionally satisfy the corner
consistency condition \(L(1_C)=L(C)\) for every coalition. This is a modelling
assumption, not a consequence of differentiability.

The quadratic Taylor polynomial yields singleton estimate
(-g_i-H_{ii}/2), pair estimate (-H_{ij}), and zero for interactions of
order at least three. For a coalition (B) of size (k), the implemented
bound is

\[
|\Delta(B)-\widehat\Delta_2(B)|
\le \frac{M_3}{6}\sum_{m=1}^k {k\choose m}m^{3/2}.
\]

**Review questions**
- Is the operator norm definition for the trilinear third derivative explicit?
- Does the multivariate Taylor remainder apply on every line segment from
  (0) to each Boolean corner?
- Is the Möbius remainder sum bounded with the stated multiplicities?
- Are floating-point and derivative-estimation errors kept separate from
  deterministic Taylor truncation error?
- Can the caller actually certify (M_3) for the model and full cube?
- Does the supplied continuous relaxation match every exact Boolean-corner coalition loss?

The implementation does not estimate derivatives or certify (M_3).
A user-supplied number without a valid proof does not make the interval
certified.

## C. Few-step ridge adaptation stability

For (g\in\{c,d\}), define

\[
F_g(w)=\frac{1}{2s}\|Z_gw-y\|_2^2+
\frac{\lambda}{2}\|w\|_2^2,\quad \lambda>0.
\]

Assume shared support labels and initialization, bounded support feature
operator norms (\|Z_g\|_2\le B), mismatch
(\|Z_c-Z_d\|_2\le\delta_Z), label norm (\|y\|_2\le Y), and all
iterates bounded by (W). Then

\[
\|\nabla F_c(w)-\nabla F_d(w)\|_2
\le \varepsilon_g
=\frac{\delta_Z}{s}(2BW+Y).
\]

With (L_*=B^2/s+\lambda), a finite-step bound follows from the recurrence

\[
d_{k+1}\le(1+\alpha L_*)d_k+\alpha\varepsilon_g.
\]

For (d_0=0),

\[
d_K\le\frac{\varepsilon_g}{L_*}
((1+\alpha L_*)^K-1).
\]

Because both objectives are quadratics with Hessian eigenvalues in
([\lambda,L_*]), for (0<\alpha<2/L_*), the update map has contraction
factor (q=\max(|1-\alpha\lambda|,|1-\alpha L_*|)<1), yielding

\[
d_K\le\frac{\alpha\varepsilon_g(1-q^K)}{1-q}.
\]

**Review questions**
- Are the support matrices normalized consistently with the (1/s) loss?
- Are all iterates in the stated radius (W), including the point used in
  the gradient mismatch lemma?
- Is (L_*) a valid upper eigenvalue bound for both Hessians?
- Are the step-size restrictions stated for the correct contraction result?
- What changes if initialization or support labels differ?
- Can the theorem be generalized beyond ridge readouts without overstating
  its scope?

This theorem is a conditional stability result for strongly convex quadratic
adaptation, not a deep-GNN theorem or a population generalization guarantee.

## D. Finite-query MSE bridge

For query design matrices (Q_c,Q_d\in\mathbb R^{m\times p}), common
evaluation labels (y), and residuals (r_g=Q_gw_g-y),

\[
\|Q_cw_c-Q_dw_d\|_2
\le\|Q_c\|_2\|w_c-w_d\|_2+
\|Q_c-Q_d\|_2\|w_d\|_2.
\]

Using the difference-of-squares identity,

\[
|\mathrm{MSE}_c-\mathrm{MSE}_d|
\le\frac{\|r_c\|_2+\|r_d\|_2}{m}
\|Q_cw_c-Q_dw_d\|_2.
\]

Combining the two inequalities gives the implemented finite-query bound.

**Review questions**
- Are query labels evaluation-only and excluded from all selection/adaptation?
- Are the residual norms measured after the model is frozen?
- Are query representation norms and mismatches reported?
- Is the result kept distinct from population or future-task generalization?

## E. Counterexamples and failure modes to check

1. **Large query amplification:** choose (Q_c=Q_d=M I), (w_c=0),
   (w_d=\epsilon e_1). Parameter distance is (\epsilon), while
   prediction distance is (M\epsilon). Without a query-feature bound,
   parameter closeness alone gives no useful query-loss guarantee.
2. **Different support labels:** if systems receive different (y_c,y_d),
   the gradient mismatch contains an additional label-difference term.
   The shared-label assumption cannot be silently dropped.
3. **No ridge regularization:** at (\lambda=0), strong convexity may fail;
   the contractive refinement does not follow from the current proof.
4. **Excessive step size:** if (\alpha\ge2/L_*), the stated strict
   contraction factor need not be below one.
5. **Non-smooth/deep model:** ReLU activation boundaries, optimizer state,
   stochastic batches, and nonconvex losses are outside the current ridge
   proof unless separately analyzed.
6. **Uncertified third derivative:** a guessed (M_3) invalidates the
   deterministic FLIS approximation guarantee.
7. **Cumulative retention baseline mismatch:** if \(J(S_0)=1.0\),
   \(J(S_1)=1.2\), and \(J(S_2)=0.9\), consecutive increments are
   \(+0.2\) and \(-0.3\), which sum to the final change \(-0.1\).
   Comparisons against \(S_0\) are \(+0.2\) and \(-0.1\); summing those
   gives \(+0.1\), which is not the final change. The ledger must receive
   consecutive increments on one fixed old-task evaluation distribution.

## F. Statistical gate and sequential coverage

The implementation estimates each mean using the sample standard deviation
and a normal critical value. This is approximate, not an exact finite-sample
interval. If observations are i.i.d. Gaussian with unknown variance, an exact
marginal interval uses Student's t with n-1 degrees of freedom; other sampling
designs require a justified alternative.

The discovery-stage Bonferroni adjustment is per call and assumes a candidate
batch fixed independently of discovery observations for batchwise discovery
coverage. The validated path now applies a two-claim Bonferroni adjustment to
the selected candidate's validation pass. Neither protects repeated adaptive
rounds. A reused validation set needs explicit sequential error control or
fresh independent validation data under a predeclared design.

The cumulative retention ledger's reference identifier must name a fixed
old-task evaluation distribution/dataset and metric protocol. Each stored
bound must cover the consecutive difference between the proposed state and
its active parent state. Comparing every state only to the original state and
summing those cumulative differences is invalid. The API cannot verify this
measurement protocol.

## G. Implementation alignment

Relevant implementation and tests:
- `src/rid/core/flis.py`
- `src/rid/core/flis_approx.py`
- `src/rid/benchmarks/gnn_fewshot.py`
- `tests/test_flis.py`
- `tests/test_flis_approx.py`
- `tests/test_gnn_fewshot.py`

The finite-query inequality is implemented as
`query_mse_stability_bound`. Numerical tests check selected instances; they
do not replace proof review.

## H. Novelty and literature audit

The following are established mathematical tools, not claimed as RID inventions:
- Möbius inversion on finite partially ordered sets;
- multivariate Taylor theorem with a bounded third derivative;
- perturbation bounds for gradients;
- contraction of gradient descent on strongly convex quadratics;
- operator-norm bounds and difference-of-squares inequalities.

The possible research contribution is the integrated, evidence-governed
architecture and its demonstrated ability (if future experiments support it)
to select structural changes that improve few-shot future-task utility while
preserving prior capabilities. That empirical claim remains unproven.

An independent reviewer should conduct a literature search and compare RID's
actual algorithms—not only names or module labels—with existing continual
learning, meta-learning, graph structure learning, causal/counterfactual
reasoning, and automated scientific discovery systems.

## I. Review record

- Reviewer: **pending**
- Affiliation/independence statement: **pending**
- Date and version reviewed: **pending**
- Mathematical corrections requested: **pending**
- Novelty assessment and references: **pending**
- Signed review artifact: **pending**

Do not mark M4 independently complete until an independent reviewer supplies
a written assessment and any requested corrections are resolved.


## I. Preliminary literature overlap map (non-exhaustive)

A preliminary web literature scan was conducted on 2026-12-06. This is
orientation for an independent novelty audit, not a systematic review and
not evidence that RID is novel.

| RID element | Existing related work | Consequence for novelty claims |
|---|---|---|
| Finite-set higher-order interactions | Möbius transforms, Shapley interaction indices, Shapley-Taylor and related interaction indices are established cooperative-game / explainability tools. The shapiq interaction-index documentation gives the Boolean-lattice Möbius formula and places it alongside established interaction indices. | FLIS's finite Möbius transform is not new by itself. A contribution would need to come from a distinct definition, use, guarantee, or validated integration—not renaming the transform. |
| Continual structural learning and retention | Continual-learning reviews already study sequential adaptation, transfer, and catastrophic forgetting. DyGRAIN addresses incremental learning on dynamic graphs, including changing receptive fields and forgetting. | Lifelong structural change and retention are established problem areas. RID must compare its actual update policy against these methods. |
| Continual knowledge-graph evolution | PS-CKGE studies pattern shifts in continual knowledge-graph embedding and evaluates adaptation and forgetting under graph-pattern changes. | Knowledge-structure evolution under pattern shift is not an untouched problem. |
| Knowledge graph construction/refinement/evolution | A broad ACM survey covers knowledge-graph construction, refinement, and evolution across hundreds of methods. | The module names and broad knowledge-evolution framing are not evidence of originality. |
| Integrated future-task decision policy | The scan did not establish whether RID's exact combination of intervention-coalition FLIS, few-shot future-task evaluation, explicit retention accounting, and validated commit gates is novel. | This remains a focused research question for a database-level search, method-by-method comparison, and independent review. |

### Selected references

1. Qinwen Yang, Liyuan Wang, Joerg Wicker, and Gillian Dobbie.
   "Continual learning: A systematic literature review." *Neural Networks*
   195 (2026), Article 108226. DOI:
   https://doi.org/10.1016/j.neunet.2025.108226
2. Seoyoon Kim, Seongjun Yun, and Jaewoo Kang. "DyGRAIN: An Incremental
   Learning Framework for Dynamic Graphs." *IJCAI 2022*, pp. 3157–3163.
   https://doi.org/10.24963/ijcai.2022/438
3. Tianzhe Zhao et al. "Rethinking Continual Knowledge Graph Embedding:
   Benchmarks and Analysis." *SIGIR 2025*, pp. 138–147.
   https://doi.org/10.1145/3726302.3730073
4. "A Comprehensive Survey on Automatic Knowledge Graph Construction."
   *ACM Computing Surveys* (2023), Article 94.
   https://doi.org/10.1145/3618295
5. shapiq documentation, "A Tour of the Interaction Indices" (accessed
   2026-12-06), which describes the Möbius transform and established
   Shapley/Banzhaf interaction indices:
   https://shapiq.readthedocs.io/en/latest/auto_examples/exact_computation/plot_interaction_indices.html

### Preliminary conclusion

RID currently combines established mathematical tools and established
research problems in a particular software architecture. The exact
contribution has **not** been established. The most defensible candidate
research question is whether an intervention-level FLIS signal, combined
with a predeclared future-task/retention evaluation protocol, can select
structural updates that outperform matched continual-graph-learning and
no-change baselines on untouched future tasks at comparable compute cost.

A valid novelty claim requires:
- a systematic search across scholarly databases and cited-by networks;
- a comparison table of actual equations, algorithms, assumptions, and
  evaluation protocols from the closest methods;
- a precise statement of the delta beyond each closest method;
- independent reviewer assessment;
- confirmatory experiments that test the claimed delta.

**Status:** preliminary scan only; no novelty conclusion authorized.
