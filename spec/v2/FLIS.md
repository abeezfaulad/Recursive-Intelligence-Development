# RID spec v2: finite-set FLIS contract

## Inputs

- `interventions`: an ordered list of unique, non-empty string identifiers.
- `coalition_losses`: exactly one finite real-valued loss for every subset of the intervention set, including the empty subset.
- The coalition key is set-valued: member order is ignored. Duplicate members inside one coalition are invalid.
- Unknown intervention identifiers, duplicate coalition keys, missing subsets, NaN, and infinities are invalid.

## Definitions

For intervention universe (N), loss (L(S)), and baseline (L(\varnothing)), define improvement:

[
F(S)=L(\varnothing)-L(S).
]

For every non-empty coalition (A\subseteq N), define the Möbius interaction dividend:

[
\Delta(A)=\sum_{B\subseteq A}(-1)^{|A|-|B|}F(B).
]

The reconstruction identity is:

[
F(S)=\sum_{A\subseteq S}\Delta(A),
]

where the empty-set dividend is (F(\varnothing)=0). Shapley allocation is:

[
\phi_i=\sum_{A\ni i}\frac{\Delta(A)}{|A|}.
]

Thus (\sum_i\phi_i=F(N)), up to floating-point rounding.

## Algorithm and limits

Given the complete coalition table, implementations should use the in-place subset Möbius transform in (O(n2^n)) arithmetic and (O(2^n)) memory. Coalition measurement itself is external and generally requires (2^n) evaluations. The initial Rust and TypeScript prototypes reject more than 20 interventions by default; this is a defensive operational limit, not a mathematical limit. The Python reference currently has its own operational behavior, so cross-language conformance is defined on the shared supported domain (0–20 interventions) until a versioned cap policy is adopted consistently.

## Ordering and numeric semantics

- Preserve the caller's intervention order in the top-level result and Shapley-value list.
- Canonicalize coalition identifiers lexicographically for serialization and equality.
- Output coalition rows in deterministic bit-mask order induced by the caller's intervention order, with members lexicographically sorted inside each row.
- Reject non-finite inputs and non-finite arithmetic outputs.
- Floating-point values are compared with a documented tolerance in conformance tests; identifiers, row counts, and coalition membership are compared exactly.
- Randomness is not used by this operation.

## Scope boundary

FLIS is a deterministic decomposition of supplied coalition measurements. It does not estimate losses, establish causal interaction, train a model, prove few-shot transfer, or certify a safety/retention bound. Those are separate procedures with separate assumptions.
