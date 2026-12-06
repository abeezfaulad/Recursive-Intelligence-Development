# FLIS: Future Learning Interaction Signature

## Purpose

FLIS analyzes how combinations of structural interventions interact under a
chosen scalar evaluation loss. It separates individual improvement, higher-order
interaction, and sensitivity to intervention order.

It does not by itself prove generalization to unknown future tasks. That requires
a defensible task-sampling protocol and uncertainty analysis around measured losses.

## Definitions

Let N be a finite set of interventions. For every coalition C subseteq N, let
L(C) be the measured evaluation loss after applying C, with L(emptyset) the
baseline loss.

Define baseline-relative improvement:

~~~math
V(C) = L(\\varnothing) - L(C).
~~~

For each nonempty coalition B, define its Möbius interaction:

~~~math
\\Delta(B) = \\sum_{C \\subseteq B} (-1)^{|B|-|C|} V(C).
~~~

Positive values indicate synergy beyond lower-order terms; negative values
indicate antagonism. Zero means no interaction at that order for the measured
values. These are finite-set identities, not claims of mathematical novelty.

Möbius inversion reconstructs every coalition improvement:

~~~math
V(A) = \\sum_{\\varnothing \\ne B \\subseteq A} \\Delta(B).
~~~

## Order sensitivity

If each permutation pi of N has measured final loss L_pi, define:

~~~math
O(N) = \\operatorname{Var}_{\\pi \\sim \\mathrm{Uniform}(\\Pi(N))}[L_\\pi].
~~~

The implementation uses population variance over the complete set of supplied
permutations. Zero means all measured orders have identical final loss; it does
not imply identical intermediate trajectories.

## Computational cost

- Coalition interactions require all 2^n coalition losses for n interventions.
- Exact order sensitivity requires all n! intervention orders.
- The implementation is exact and does not silently approximate or sample.

For larger n, use a separately documented approximation procedure with sampling
assumptions, confidence intervals, and truncation-error bounds.

## Python API

~~~python
from rid.core import compute_flis

losses = {
    frozenset(): 10.0,
    frozenset({"A"}): 8.0,
    frozenset({"B"}): 8.0,
    frozenset({"A", "B"}): 5.0,
}
result = compute_flis(losses, ["A", "B"])
print(result.interactions[frozenset({"A", "B"})])  # 1.0
~~~

The example means the two interventions together improve loss by 5, while
their separate improvements sum to 4; the pairwise interaction is +1.

## Assumptions and limitations

1. Coalition losses must use a comparable protocol: same task split, data,
   metric, and evaluation conditions.
2. The scalar loss must have a consistent interpretation across coalitions.
3. The current API requires complete coalition data and does not estimate uncertainty.
4. Results describe the supplied evaluation distribution; future-task transfer
   needs held-out tasks and distribution-shift testing.
5. The API does not decide whether an intervention should be accepted. Retention,
   cost, uncertainty, governance, and rollback gates belong to later components.
