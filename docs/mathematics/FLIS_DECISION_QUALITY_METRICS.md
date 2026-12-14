# FLIS decision-quality metrics

## Purpose

Average interaction error alone is insufficient for evaluating an approximation
used to choose candidate interventions. A small mean error can still reverse
the highest-ranked candidate and select a measurably worse intervention.

The helper in
\`rid.benchmarks.flis_decision_quality.audit_flis_decision_quality\`
compares estimated candidate scores with an exact reference on the same
candidate set. Scores are interpreted as utilities to maximize. The helper
does not establish that the score is a valid proxy for future-task transfer,
retention, or causal effect.

## Required metrics

For exact scores \(s_i\) and estimated scores \(\widehat{s}_i\), report:

- Mean and maximum absolute error:
  \[
  \operatorname{MAE}=\frac1n\sum_i|s_i-\widehat{s}_i|,
  \qquad
  E_{\max}=\max_i|s_i-\widehat{s}_i|.
  \]
- Mean and maximum relative error, using a declared positive denominator
  floor to avoid division by zero.
- Spearman rank correlation with average ranks for tied scores. It is
  undefined (reported as \`None\`) when there is only one candidate or either
  score vector is constant.
- Top-candidate agreement, with ties resolved by the first candidate in the
  exact-score mapping's insertion order.
- Candidate-selection regret:
  \[
  R=s_{i^*}-s_{\widehat{i}},
  \quad
  i^*=\arg\max_i s_i,\quad
  \widehat{i}=\arg\max_i\widehat{s}_i.
  \]
  This is non-negative under the declared maximize convention.
- Interval coverage when intervals are supplied:
  \[
  C=\frac1n\sum_i\mathbf{1}\{s_i\in[\ell_i,u_i]\}.
  \]
- Useful coverage, which additionally requires the interval width to be no
  greater than a caller-declared threshold \(\tau\):
  \[
  C_{\mathrm{useful}}=
  \frac1n\sum_i
  \mathbf{1}\{s_i\in[\ell_i,u_i]\ \land\ u_i-\ell_i\le\tau\}.
  \]
  The width threshold is a study-design choice and must be fixed before
  confirmatory results are inspected.
- Estimated-to-exact evaluation-call ratio when both counts are supplied.
  This is a call-count comparison on the caller's accounting basis, not a
  wall-clock or total-compute-cost claim.

The API rejects mismatched candidate sets, non-finite values, malformed
intervals, and incomplete evaluation-count pairs. It resolves ties
deterministically so repeated benchmark runs do not silently depend on
unordered iteration.

## Example

~~~python
from rid.benchmarks.flis_decision_quality import audit_flis_decision_quality

metrics = audit_flis_decision_quality(
    exact_scores={"A": 1.00, "B": 0.98, "C": 0.50},
    estimated_scores={"A": 0.99, "B": 1.00, "C": 0.49},
)
assert not metrics.top_candidate_agreement
assert metrics.selection_regret == 0.02
~~~

The example has a small mean absolute error, but the estimated ranking chooses
B while the exact reference prefers A. The regret exposes the decision impact
that MAE alone hides.

## Current benchmark integration and limits

The exact low-order benchmark reports ranking correlation, top-candidate
agreement, selection regret, and the low-order-to-full-exact coalition-call
ratio alongside numerical agreement. Since the low-order reference is itself
exact through its declared interaction order, that benchmark should produce
identical rankings and zero selection regret. It is a consistency check, not
evidence that P2 estimates rank real model interventions correctly.

For future P2/P3 studies, compute these diagnostics on a preregistered set of
candidate interventions and report them separately by objective, model class,
and smooth/nonsmooth treatment. Deterministic derivative certificates and
statistical sampling intervals must remain distinct; an interval is only as
valid as its mathematical or statistical construction.
