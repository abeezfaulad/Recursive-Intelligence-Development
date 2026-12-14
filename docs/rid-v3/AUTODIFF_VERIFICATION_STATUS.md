# RID v3 Autodiff Verification Status

**Status:** Expanded automated evidence; independent review and Phase 0 acceptance remain open.  
**Implementation:** Research-only first-order CPU float64 reverse-mode prototype.  
**Scope:** The statements below describe the prototype and tests, not a stable public API.

## 1. Supported differentiable operations

The current prototype records VJPs for:

- Equal-shape elementwise add, subtract, multiply, and divide.
- Elementwise negation.
- Sum and mean, either over all elements or one axis, with optional keepdims.
- Equal-length rank-one vector dot product.
- Rank-two matrix multiplication.
- Tensor copy (identity on values with independent copied storage).

Broadcasting, views, mutation, comparisons, nonlinear elementary functions, convolution, sparse tensors, complex values, forward-mode AD, and higher-order AD are not supported by this prototype.

## 2. Mathematical obligations

For each primitive, the local VJP must be the adjoint of its differential under the Euclidean/Frobenius inner product. For a composition, reverse propagation must apply the chain rule in reverse order. When multiple graph paths reach the same node, their cotangents must be summed before that node's VJP is evaluated.

The normative formulas, domain restrictions, and graph lifecycle requirements are in AUTODIFF_MATHEMATICAL_CONTRACT.md.

## 3. Automated evidence currently present

The test suite includes:

1. Hand-derived scalar and tensor fixtures for every supported differentiable operation.
2. Directional adjoint-identity checks for the primitive VJPs.
3. Axis-reduction checks spanning positive and negative axes, both keepdims settings, and sum/mean.
4. Empty-axis sum behavior and rejection of mean over a non-empty collection of empty reduction groups.
5. Empty and degenerate matrix multiplication cases.
6. Rectangular matrix multiplication forward and VJP comparisons against independent scalar-loop and exact-rational references.
7. A fixed-seed composed-graph finite-difference check.
8. **64 deterministic topology-randomized scalar DAGs** compared with an independent forward dual-number oracle. Generated graphs include shared subgraphs, repeated parent references, constants, and fan-in.
9. Deep iterative traversal, diamond graphs, retained/released graphs, repeated backward, gradient accumulation/reset, and non-scalar seed validation.
10. Failure-injection tests for VJP errors, malformed VJP results, and gradient-allocation failure, checking that gradients are not partially published.
11. Division-VJP tests for avoidable intermediate overflow/underflow and selected non-finite IEEE-754 cases.
12. Reduction-VJP tests for subnormal and large upstream cotangents, plus an explicit regression documenting that the current sequential forward mean can overflow for `[1e308, 1e308]` before division.
12. Engine ownership, budget reservation, workspace release, concurrency stress, and isolated-package import checks on their respective stacked branches.

The randomized dual-number test independently propagates a value and a vector of first derivatives through a generated scalar DAG. Each generated graph now includes trainable/trainable multiplication and division edges, alongside mixed trainable/constant operations, shared subgraphs, repeated parent references, and fan-in. It does not call RID's backward implementation to compute its expected derivatives.

## 4. First-order boundary

The current contract is deliberately first-order:

- A backward seed must not itself require gradients.
- VJP workspaces are numeric buffers, not differentiable graph nodes.
- Gradient tensors are terminal results and do not carry a derivative graph.
- The engine does not provide create_graph, Jacobian construction, forward-mode JVP, Hessian-vector products, or second derivatives.
- Requests that imply higher-order differentiation must fail explicitly rather than silently return detached or incomplete results.

Higher-order support requires a separate design and gate: differentiable VJP formulas, second-derivative analytic fixtures, graph-retention semantics for derivative graphs, numerical checks, and resource accounting.

## 5. What the current tests do not establish

Passing automated tests does not prove all derivatives correct for every representable float64 input or every possible graph. Remaining evidence gaps include:

- Broader generated graph topologies and tensor shapes beyond the bounded deterministic suite.
- Systematic subnormal, overflow, cancellation, NaN, and infinity testing for every primitive's VJP.
- Improved forward reduction stability: the current sequential float64 mean has a documented intermediate-overflow case (`mean([1e308, 1e308])` returns infinity despite a finite exact mean).
- Independent property-based references across every reduction and matrix shape combination.
- Formal proof of graph traversal and registry concurrency behavior across all supported Python implementations.
- Independent mathematical, code, memory-accounting, and package-boundary review.
- A reviewed decision on whether the present scope and evidence are sufficient to close Phase 0.

Finite differences are diagnostic evidence only; exact rational references apply only to selected fixtures. Neither substitutes for derivation and independent review.

## 6. Acceptance status

The autodiff workstream is **not independently accepted**. CI success and the added oracle tests are necessary evidence, but Phase 0 cannot pass until independent reviewers examine the implementation and test assumptions, memory and dependency audits are complete, and all findings are resolved or explicitly accepted with documented rationale.
