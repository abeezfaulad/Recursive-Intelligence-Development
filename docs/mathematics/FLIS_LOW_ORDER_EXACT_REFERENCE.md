# Exact low-order FLIS reference

## Purpose

The full exact FLIS routine requires a loss for every coalition and therefore
\(2^d\) coalition evaluations for \(d\) interventions. Many approximation
studies only request singleton, pair, and triple interactions. Those exact
low-order dividends do not require measuring every higher-order coalition.

\`compute_low_order_flis\` computes exact Möbius dividends through a declared
maximum order of one, two, or three. It accepts either a partial mapping of
the required coalition losses or a callable evaluator. With the callable
interface, each distinct required coalition corner is evaluated exactly once
and reused by every dividend that depends on it.

This is an exact low-order reference, not a complete FLIS decomposition when
the intervention count exceeds the requested order. It does not estimate,
bound, or reconstruct omitted higher-order interactions.

## Definition

Let the improvement game be

\[
V(C)=L(\varnothing)-L(C).
\]

For each nonempty coalition \(B\), its Möbius dividend is

\[
I(B)=\sum_{C\subseteq B}(-1)^{|B|-|C|}V(C).
\]

For a requested maximum order \(q\le3\), the routine computes this expression
for every \(B\) with \(1\le|B|\le q\), using only the coalition corners

\[
\mathcal C_q=\{C\subseteq N:|C|\le q\}.
\]

It does not require any corner whose coalition size exceeds \(q\).

## Evaluation and arithmetic cost

The number of distinct coalition evaluations is exactly

\[
N(d,q)=\sum_{r=0}^{q}\binom dr.
\]

For triples (\(q=3\)) this is

\[
1+d+\binom d2+\binom d3,
\]

which is \(O(d^3)\), rather than \(2^d\). The routine caches the empty, singleton,
pair, and triple losses once. It then reuses those values across all requested
dividends. Direct alternating-sum arithmetic costs

\[
\sum_{r=1}^{q}2^r\binom dr,
\]

which is also \(O(d^3)\) for fixed \(q=3\). Returned corner and interaction
mappings use \(O(d^3)\) memory.

For example, with 20 interventions the triple-order reference requires
1,351 distinct coalition losses (including the empty coalition), compared
with 1,048,576 for full exact FLIS.

## API

~~~python
from rid.core.flis import compute_low_order_flis

result = compute_low_order_flis(
    loss_for_coalition,  # callable receiving a frozenset of intervention IDs
    interventions,
    max_order=3,
)

# Exact singleton, pair, and triple dividends:
triple_dividend = result.interactions[frozenset({"A", "B", "C"})]

# Number of distinct measured/evaluated coalition corners:
assert result.coalition_evaluations == 1 + d + d * (d - 1) // 2 + d * (d - 1) * (d - 2) // 6
~~~

A partial mapping may be supplied instead of a callable. It must contain all
coalition losses through the requested order. A full \(2^d\) loss mapping is
also accepted; higher-order entries are validated but not copied into the
low-order result.

\`reconstructed_improvement(C)\` is available only when \(|C|\le q\), because
the complete interaction expansion for a larger coalition may include omitted
higher-order dividends. The result deliberately raises instead of silently
returning a truncated value as exact.

The Python reference retains the existing 20-intervention cap. No change to
Rust or TypeScript conformance is implied.

## Benchmark interpretation

\`python -m rid.benchmarks.flis_low_order\` compares this reference with
\`compute_flis\` on the same deterministic synthetic objective. It reports
exact coalition counts, wall-clock timings, and the maximum discrepancy in
the shared low-order dividends. It also checks rank correlation, top-candidate
agreement, selection regret, and the estimated-to-exact coalition call ratio
for the shared low-order candidate set. These decision metrics are a
correctness comparison because both paths are exact through the requested
order; they do not validate an approximation's model-level decision quality.

The coalition counts are algorithmic facts. Wall-clock timings depend on the
machine and objective evaluator. The synthetic benchmark does not establish a
model-level speedup, the usefulness of approximate FLIS, a transfer benefit,
or a uniform derivative certificate.
