# RIDPy mathematical and behavioral claim register

**Status:** Initial inventory template; every entry requires source-level verification and independent review  
**Gate:** RAF-1  
**Rule:** This register records claim scope; it does not certify a claim.

## 1. Required record schema

Every release-critical claim must have:

| Field | Required content |
|---|---|
| Claim ID | Stable identifier, e.g. MATH-FLIS-001 |
| Claim type | Identity, theorem, conditional bound, numerical certificate, statistical guarantee, API/behavioral contract, or empirical result |
| Exact statement | Formula or behavioral guarantee, including quantifiers |
| Assumptions | All mathematical, data, runtime, distributional, and caller assumptions |
| Domain | Model class, objective, input range, backend, and operating envelope |
| Proof/derivation | Exact source document and proof location |
| Implementation | Code path and public API that emits or relies on the claim |
| Numerical analysis | Rounding, error propagation, overflow/underflow, tolerance direction, outward rounding, and precision assumptions where applicable |
| Tests | Exact test paths, test IDs, commands, and counterexamples |
| Non-claims | Explicitly unsupported models, objectives, data, or deployment conclusions |
| Evidence identity | Candidate SHA, artifact digest, environment, date |
| Independent reviewer | Identity, relevant expertise, conflicts, review scope, findings |
| Status | UNREVIEWED, PROVEN-WITHIN-SCOPE, CONDITIONAL, UNSUPPORTED, WITHDRAWN |

A numerical test cannot replace a proof. A proof cannot establish that the implementation correctly evaluates the theorem's assumptions. Both proof validity and implementation correspondence must be reviewed.

## 2. Initial inventory to reconcile

| Claim ID | Claim family | Current safe interpretation | Initial status | Required review |
|---|---|---|---|---|
| MATH-FLIS-001 | Finite-set/Möbius interaction identities | Exact identities only under their stated finite-set definitions and conventions | UNREVIEWED | Verify definitions, indexing, normalization, and implementation parity |
| MATH-FLIS-002 | Face-local Taylor remainder | Conditional on the stated smoothness/domain and a valid uniform derivative bound over the complete segment/face | UNREVIEWED | Verify domain coverage, derivative bound source, and numerical implementation |
| MATH-FLIS-003 | General global third-derivative/F-13 bound | No universal guarantee is established | UNSUPPORTED | Keep general claim absent or explicitly unsupported; retain known counterexamples |
| MATH-FLIS-004 | Restricted affine-logit binary logistic subcase | Narrow candidate theorem only; do not generalize to nonlinear logits, arbitrary neural networks, multiclass softmax, ReLU, or unsupported objectives | UNREVIEWED | Independent mathematical proof review and implementation/numerical audit |
| MATH-RET-001 | One-shot per-task retention | Software behavior is scoped to the one-shot evaluator/store path and its tested contracts | UNREVIEWED | Verify raw-observation recomputation, task identity, budgets, and commit enforcement |
| MATH-RET-002 | Sequential SQLite per-task retention | Unsupported; issue #176 remains open and the mode must fail closed | UNSUPPORTED | Reclassify only after issue #176 implementation and complete independent test review |
| MATH-SEQ-001 | Sequential confidence/alpha guarantees | Conditional on frozen protocol, valid caller-declared ranges, sampling assumptions, reservation identity, and supported mode | UNREVIEWED | Verify assumptions, allocation, implementation, and statistical review |
| API-CONTRACT-* | Public behavioral guarantees | Only exact documented behavior of each API and backend | UNREVIEWED | Enumerate public guarantees and link code/tests |

This table is a conservative starting inventory, not a complete list. Audit public documentation, docstrings, exported APIs, and implementation to discover all claims. Do not infer proof validity from this table.

## 3. Mathematical review checklist

For each formal claim:

- Check definitions and notation for consistency.
- Check every quantifier, domain, and boundary condition.
- Check proof steps, constants, and inequality directions.
- Check whether assumptions are sufficient and actually satisfied by the supported runtime inputs.
- Check whether a bound is local, face-local, global, conditional, empirical, or probabilistic.
- Check whether a narrow model/objective result is accidentally generalized in API names, docstrings, examples, or marketing text.
- Check floating-point evaluation and whether computed upper/lower bounds remain conservative after rounding.
- Construct or run counterexamples within the advertised domain.
- Verify tests are independent enough not to duplicate the implementation's own assumptions.
- Obtain a qualified independent reviewer; record unresolved objections.

## 4. Release rule

A release-critical mathematical claim cannot be marked PROVEN-WITHIN-SCOPE until proof/contract review, implementation correspondence, applicable numerical analysis, counterexample testing, and independent review are complete. Unsupported claims must be removed or narrowed from the public release surface. General FLIS F-13 remains unsupported until separately proved and reviewed.
