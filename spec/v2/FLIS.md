# RID spec v2.0: exact finite-set FLIS

## 1. Scope

This contract defines one deterministic operation over caller-supplied measurements. It does not estimate losses, evaluate interventions, infer causality, train a model, estimate uncertainty, or establish few-shot transfer.

## 2. Request

A request has four logical fields:

- spec_version: exactly "2.0".
- operation: exactly "compute_flis".
- interventions: an ordered list of 0–20 unique identifiers.
- coalition_losses: exactly one finite binary64 loss for every subset of the intervention universe, including the empty subset.

For this portable profile, identifiers are non-empty, well-formed Unicode scalar strings. A whitespace-only identifier is invalid. Equality is exact code-point equality: implementations must not silently trim, case-fold, or Unicode-normalize identifiers. The 20-intervention cap is an operational limit for the shared portable profile, not a mathematical limit. Python's existing research API may accept a broader input domain; fixture conformance is assessed on the shared profile.

A whitespace-only identifier is a string consisting entirely of characters in the Unicode 15.1 White_Space set: U+0009–U+000D, U+0020, U+0085, U+00A0, U+1680, U+2000–U+200A, U+2028–U+2029, U+202F, U+205F, and U+3000. Implementations must use this exact set, not runtime-specific whitespace predicates (such as Python str.isspace, Rust char::is_whitespace, or JavaScript String.trim), whose memberships differ.

A coalition is a set. The order of members in a supplied coalition row is ignored, but duplicate members are invalid. Unknown identifiers, duplicate coalition keys (including keys whose member order differs), missing subsets, non-finite losses, and non-finite arithmetic results are invalid.

The input JSON shape is specified in schema/flis-request.schema.json. JSON Schema validation is necessary but not sufficient: completeness of the power set and duplicate set-valued coalition keys require semantic validation.

## 3. Mathematical operation

Let \(N\) be the finite intervention universe, \(L(S)\) the supplied loss for coalition \(S\subseteq N\), and \(L(\varnothing)\) the baseline loss. Define improvement

\[
F(S)=L(\varnothing)-L(S),\qquad F(\varnothing)=0.
\]

For each non-empty coalition \(A\subseteq N\), the Möbius interaction dividend is

\[
\Delta(A)=\sum_{B\subseteq A}(-1)^{|A|-|B|}F(B).
\]

The reconstruction identity is

\[
F(S)=\sum_{A\subseteq S}\Delta(A).
\]

The Shapley allocation is

\[
\phi_i=\sum_{\substack{A\subseteq N\\i\in A}}\frac{\Delta(A)}{|A|}.
\]

Consequently, \(\sum_{i\in N}\phi_i=F(N)\), subject to floating-point rounding. For \(N=\varnothing\), the result contains the empty-coalition improvement only, no interaction rows, and no Shapley rows.

## 4. Required algorithmic behavior

Implementations must use the in-place subset Möbius transform, or an algebraically equivalent method, in \(O(n2^n)\) arithmetic and \(O(2^n)\) working memory after the complete table has been supplied. Supplying or measuring the table itself involves \(2^n\) coalition values.

For deterministic output:

1. Preserve the input intervention order in the top-level intervention list and Shapley-value list.
2. Assign bit i to interventions[i].
3. Emit improvement rows in ascending integer bit-mask order from 0 through 2^n−1. Emit interaction rows in the same order, omitting mask zero.
4. Sort member identifiers inside each output coalition by Unicode scalar value (equivalent to UTF-8 byte lexicographic order for well-formed strings).
5. Treat input coalition row order and member order as semantically irrelevant.
6. For the Möbius transform, process intervention bits in ascending index order and masks in ascending integer order. For each Shapley value, add its dividend shares in ascending interaction-mask order.

Implementations must reject non-finite inputs and non-finite results. Randomness is not used by this operation. No implementation may claim bit-identical floating-point output across languages unless it separately demonstrates that claim on the supported toolchains.

## 5. Result records

The portable result contains:

- interventions: caller-ordered identifiers.
- baseline_loss: L(empty).
- improvements: one row for every coalition, including the empty set.
- interactions: one Möbius dividend row for each non-empty coalition.
- shapley_values: one allocation row for each intervention, in caller order.

The result JSON envelope is specified in schema/flis-result.schema.json. In-memory APIs may use idiomatic field naming and types; a wire adapter is responsible for the canonical snake_case JSON envelope.

## 6. Numeric comparison

All portable-profile arithmetic uses IEEE-754 binary64 values. Inputs must be finite. The order of operations is fixed above, but platform/compiler details can still prevent bit-for-bit identity. Compare each computed scalar x to its fixture value y using

\[
|x-y|\leq \varepsilon_{\rm abs}
+\varepsilon_{\rm rel}\max(|x|,|y|).
\]

Unless an individual fixture overrides them, both tolerances are \(10^{-12}\). Identifiers, intervention order, coalition membership, output row order, and row counts must match exactly. See NUMERIC_SEMANTICS.md.

## 7. Error categories

A wire adapter should expose these stable categories irrespective of the language's idiomatic exception mechanism:

| Code | Meaning |
|---|---|
| INVALID_ARGUMENT | Wrong record shape or wrong field type |
| EMPTY_OR_INVALID_IDENTIFIER | Empty, whitespace-only, or malformed identifier |
| DUPLICATE_INTERVENTION | Repeated intervention identifier |
| UNKNOWN_INTERVENTION | Coalition member not present in the universe |
| DUPLICATE_COALITION | Duplicate member or duplicate set-valued coalition key |
| INCOMPLETE_COALITION_TABLE | At least one subset is missing |
| NONFINITE_INPUT | A coalition loss is NaN or infinite |
| NONFINITE_RESULT | Finite inputs overflow during arithmetic |
| LIMIT_EXCEEDED | More than 20 interventions in the portable profile |

The current Python, Rust, and TypeScript direct APIs do not yet expose one identical structured error envelope. This table is the target for future wire adapters; do not claim error-API parity until those adapters are tested.
