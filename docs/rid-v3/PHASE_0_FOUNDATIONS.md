# RID v3 Phase 0 — Numerical, Tensor, and Differentiation Foundations

**Status:** Implemented prototype specification; formal review and release gates remain open  
**Depends on:** RID v3 Master Architecture  
**Implementation status:** Initial CPU tensor, reference operations, and first-order reverse-mode prototypes exist; not a stable API  
**Scope:** Requirements and decisions for L0–L1; no premature API freeze

## 1. Objective

Define the mathematical and engineering contracts that must precede implementation of RID's numerical engine, tensor system, CPU kernels, and automatic differentiation engine.

The first deliverable is not a fast tensor library. It is a small, independently testable computational core with explicit semantics, a transparent reference path, and reliable correctness evidence. The current prototype's numeric contract is in [NUMERICAL_SEMANTICS.md](NUMERICAL_SEMANTICS.md), and its initial security boundaries are in [THREAT_MODEL.md](THREAT_MODEL.md).

## 2. Scope boundaries

In scope:
- scalar numeric semantics and dtype policy;
- tensor metadata and logical indexing;
- storage ownership and view semantics;
- core operations and CPU reference kernels;
- operation contracts for differentiation;
- forward- and reverse-mode differentiation requirements;
- numerical and gradient verification.

Out of scope for the first prototype:
- GPU kernels;
- distributed execution;
- mixed-precision training;
- graph compilation/fusion;
- sparse and quantized tensor systems;
- a complete transformer;
- claims of performance superiority.

## 3. Mathematical tensor model

A dense tensor is modelled as a typed, finite, indexed object.

For rank (r\), shape (s=(s_0,\ldots,s_{r-1})\), and dtype (d\), its logical index set is:

```text
I(s) = { i in Z^r | 0 <= i_k < s_k for each k }
```

A tensor value is a mapping:

```text
T : I(s) -> D_d
```

where (D_d\) is the representable value domain for dtype (d\). Rank-zero tensors have one logical element. Empty dimensions have an empty logical index set. The implementation must define and test these cases rather than relying on accidental host-language behavior.

A storage-backed tensor descriptor minimally records:
- dtype;
- shape;
- strides;
- storage offset;
- storage identity/owner;
- device/backend;
- mutability and alias/version metadata.

For a valid index (i\), the storage position is:

```text
offset(T, i) = storage_offset + sum(i_k * stride_k)
```

Bounds and storage-span validation must be performed before exposing a view. Negative strides, overlapping views, and zero-stride broadcast views require explicit policy decisions; they must not be accepted accidentally.

## 4. Shape and operation semantics

The specification must define:
- rank and dimension conventions;
- scalar and empty tensor behavior;
- reshape legality and copy-versus-view behavior;
- transpose and permutation semantics;
- indexing and slicing behavior;
- broadcasting compatibility;
- reduction axes and keep-dimension behavior;
- matrix multiplication rank promotion and batch broadcasting;
- dtype promotion and explicit conversion;
- division by zero, NaN, infinity, overflow, and underflow behavior.

For elementwise broadcasting, dimensions are aligned from the right. Two aligned dimensions are compatible when they are equal or one is 1. The output dimension is the compatible maximum. Any exception must raise a documented shape error before writing output.

Reduction semantics must specify accumulation dtype and empty-reduction behavior. Matrix multiplication must state supported ranks and accumulation precision.

## 5. Storage, ownership, and mutation

The implementation must choose and document:
- who owns allocated storage;
- how views retain storage lifetime;
- whether ordinary operations are functional or may mutate;
- which operations are explicitly in-place;
- how aliasing is detected;
- how concurrent reads/writes are handled;
- whether overlapping writes are prohibited;
- how storage version counters detect mutation.

Default public operations should be functionally safe: they must not unexpectedly mutate inputs. In-place operations must be visibly named and constrained. Autograd must detect mutations that invalidate saved values and raise a clear error rather than silently calculate incorrect gradients.

Memory safety and correct lifetime management take priority over zero-copy convenience.

## 6. Initial dtype policy

Do not begin with every hardware dtype. Select a minimal initial set after prototype comparison, likely:
- boolean;
- signed integer type(s);
- 32-bit floating point;
- 64-bit floating point.

The final initial set, promotion table, conversion behavior, and reduction accumulation rules must be documented before public API stabilization. Half precision, bfloat16, complex, quantized, and sparse types are deferred until separately justified.

## 7. Numerical kernel contracts

Start with a transparent CPU reference implementation for:
- creation and fill;
- elementwise add, subtract, multiply, divide;
- unary negation and selected elementary functions;
- sum and mean;
- reshape, transpose, slicing, and broadcasting;
- vector dot product;
- matrix multiplication.

Each operation must define:
1. accepted input ranks and dtypes;
2. output shape and dtype;
3. aliasing and mutation behavior;
4. error conditions;
5. numerical tolerance expectations;
6. differentiability and derivative rule, or explicit non-differentiability.

Optimized implementations must be compared against the reference implementation on deterministic edge cases and randomized inputs.

## 8. Automatic differentiation contract

### 8.1 Function model

For a differentiable function (f: \mathbb{R}^n \to \mathbb{R}^m\), its derivative at (x\) is the Jacobian:

```text
J_f(x) in R^(m x n)
```

Forward mode propagates a tangent direction (v\):

```text
Df(x)[v] = J_f(x) v
```

Reverse mode propagates an output cotangent (u\):

```text
J_f(x)^T u
```

For scalar loss (L\), reverse mode returns the gradient:

```text
grad_x L = J_L(x)^T * 1
```

The engine must document whether it exposes full Jacobians, Jacobian-vector products, vector-Jacobian products, or only selected interfaces in each release.

### 8.2 Operation rules

Each differentiable primitive must have:
- a forward definition;
- shape and dtype rules;
- a mathematically derived derivative rule;
- saved-value requirements;
- behavior at non-differentiable points;
- tests for scalar and tensor-valued inputs.

For a composition (y=f(g(x))\), derivative propagation must obey the chain rule. Tests must cover compositions, not only isolated primitive functions.

### 8.3 Graph lifecycle

Specify:
- graph node representation;
- parent/edge ordering;
- saved tensor ownership;
- leaf tensor behavior;
- gradient accumulation;
- zeroing gradients;
- graph freeing after backward;
- graph retention and repeated backward;
- exception cleanup;
- cycle prevention;
- mutation/version checks.

Avoid implicit graph retention that can cause unbounded memory growth.

### 8.4 Gradient accumulation

For independent contributions (L_1,\ldots,L_k\) to a parameter (p\), accumulation must satisfy:

```text
grad(p) = sum_j grad_p(L_j)
```

The API must distinguish accumulation from replacement and make gradient reset explicit.

### 8.5 Higher-order derivatives

Higher-order differentiation is a separately gated capability. It must not be advertised until the differentiation rules themselves are differentiable and tests cover second derivatives, graph retention, and numerical stability.

## 9. Verification strategy

### Tensor correctness
- exhaustive tests for small shapes;
- randomized shape and stride tests;
- broadcast compatibility and incompatibility;
- scalar and empty dimensions;
- non-contiguous views;
- aliasing and mutation tests;
- invalid storage-span tests.

### Numerical correctness
- high-precision or independently derived reference values where practical;
- absolute and relative error reporting;
- large/small magnitude cases;
- cancellation, overflow, underflow, NaN, and infinity behavior;
- deterministic random seeds and recorded tolerances.

### Automatic differentiation
- analytic functions with known gradients;
- chain-rule compositions;
- vector-Jacobian and Jacobian-vector checks;
- finite-difference comparisons on smooth functions;
- gradient accumulation and reset;
- mutation detection;
- graph release and repeated-backward semantics;
- second-order tests only when supported.

Finite differences are sensitive to step size and floating-point error. A passing finite-difference check is evidence for selected cases, not a proof that every derivative rule is correct.

## 10. Prototype and decision gates

### Gate A — Semantics
Deliver a reviewed specification for dtype, shape, strides, views, broadcasting, reductions, matrix multiplication, mutation, and errors.

### Gate B — Reference tensor
Implement a minimal transparent CPU tensor with tests for all declared semantics. Do not optimize prematurely.

### Gate C — Kernel correctness
Implement core operations and compare each with independent references. Record numerical error and performance baselines.

### Gate D — Autograd
Implement a small differentiable operation set, reverse mode first if the prototype supports it cleanly, then forward mode. Validate all primitive and composed gradients.

### Gate E — Foundation review
Review correctness, memory safety, API clarity, test coverage, and dependency independence before beginning the neural-network module system.

No gate is passed by assertion alone. The evidence and known limitations must be recorded.

## 11. Dependency and tool policy

Runtime imports must not depend on NumPy, PyTorch, TensorFlow, JAX, or external autograd packages. Development tests may use an independent reference library only when:
- it is confined to development dependencies;
- the test remains optional or has a documented alternative;
- production code does not import it;
- test results are clearly distinguished from native implementation results.

A dependency audit must inspect imports, package metadata, optional extras, and transitive dependencies.

## 12. Open decisions requiring experiments

1. Whether and when profiling justifies replacing the provisional `array.array('d')` reference storage with a native storage/kernel layer.
2. Contiguous allocation strategy and allocator interface.
3. Negative-stride and overlapping-view support.
4. Exact initial dtype set and promotion table.
5. Mutation/version-counter design.
6. Graph node representation and saved-value policy.
7. Reverse-mode and forward-mode public API boundaries.
8. Whether native kernels begin in Rust or remain Python until profiling demonstrates a bottleneck.

These decisions must be settled through small prototypes and written decision records, not intuition alone.

### Current storage, tensor, numerical, and autodiff prototypes

The current research branch now contains:
- a CPU contiguous owning float64 tensor with immutable shape/stride/rank/gradient metadata;
- weak-key descriptor-to-storage ownership, bounded iterable consumption, a 64-dimension rank ceiling, and a 256 MiB per-tensor allocation ceiling;
- independent copy semantics and storage lifetime tests;
- equal-shape add/subtract/multiply/divide, negation, all-element and single-axis sum/mean, vector dot, and rank-two matrix multiplication;
- deterministic left-to-right binary64 accumulation, explicit zero-divisor errors, and empty reduction rules;
- first-order RID-owned reverse-mode differentiation for the implemented operations and identity copy;
- hand-derived and deterministic randomized numerical tests, exact-rational reference fixtures, analytic gradient fixtures, and finite-difference checks.

Normative operation and rounding behavior is recorded in [NUMERICAL_SEMANTICS.md](NUMERICAL_SEMANTICS.md). The tensor contract remains limited to owning contiguous CPU float64 tensors: broadcasting, views, mutation, additional dtypes, forward-mode AD, higher-order AD, and optimized kernels remain deferred.

Run from the repository root:

```bash
python -m pytest -q tests/rid_v3
```

The isolated v3 workflow also runs the tests. Do not mark these prototypes validated until the exact-head CI results are green and failures are reviewed.


## 13. Exit criteria

Phase 0 exit checklist (do not infer completion from code presence):

| Gate | Evidence required | Current status |
|---|---|---|
| Architecture and V2 boundary | Master architecture, dependency/source audits, separate V2/V3 release boundary | Documented; source audit remains explicitly non-exhaustive |
| Numerical semantics | Float64 conversion, rounding, accumulation, overflow/non-finite, division, reduction and error contracts | Specified in NUMERICAL_SEMANTICS.md; pending independent review |
| Tensor ownership | Descriptor invariants, bounded allocations/iterables, copy, weak lifetime behavior | Prototype tests passed on commit `20a9b01`; 76 v3 tests passed |
| CPU reference operations | Independent hand fixtures, exact-rational comparisons, deterministic randomized cases | Prototype tests passed on commit `20a9b01`; 76 v3 tests passed |
| Reverse-mode AD | Analytic chain-rule tests, graph lifecycle/accumulation tests, finite differences | Prototype tests passed on commit `20a9b01`; 76 v3 tests passed |
| Dependency isolation | Static AST checks and subprocess runtime import blocking for prohibited frameworks | Tests added; clean packaging/transitive audit still pending |
| Threat model | Explicit assets, boundaries, threats, mitigations, residual risks | Initial threat model added; independent security review pending |
| Storage/performance evidence | Reproducible storage comparison and documented limitations | Storage comparison workflow passed on commit `20a9b01`; broader hardware coverage remains pending |
| Review and CI | Exact-head mandatory checks green, code/spec review, no unresolved critical defects | Core Python 3.10–3.13, package build, benchmark/tests, storage comparison, and optional GNN smoke passed on commit `20a9b01`; legacy V2 PyTorch backend check was still running at last observation; independent review pending |

**Phase 0 is not yet complete.** The prototype correctness and storage workflows have passed, but the architecture/source audit is still non-exhaustive, the V3-only package and its transitive runtime closure do not yet exist, and independent code/spec/security review is outstanding. Close Phase 0 only after the remaining source/dependency audit, clean-environment checks, and independent review are complete. The V2 PyTorch workflow is a compatibility check for the legacy V2 path, not a V3 dependency. No neural-network or transformer work should start before those gates close.


### Package boundary audit update

A preliminary V2 source/manifest inventory is documented in [V3_PACKAGE_BOUNDARY.md](V3_PACKAGE_BOUNDARY.md). It confirms the root manifest is RIDPy 2.0.0 with `rfc8785` as its required dependency and optional NumPy/PyTorch/GNN extras. V3's prototype import guard now also rejects imports from the legacy `rid` namespace, scikit-learn, and PyTorch Geometric. This narrows accidental cross-version coupling but is not an exhaustive dynamic-import or transitive-dependency audit. Phase 0 remains open.


### Autodiff contract expansion

Added the first-order mathematical contract in [AUTODIFF_MATHEMATICAL_CONTRACT.md](AUTODIFF_MATHEMATICAL_CONTRACT.md), including the VJP adjoint identity and operation-level derivative formulas. Added directional adjoint-identity checks across all currently implemented primitive families. The gradient registry now commits by replacement-reference swap after all VJPs and replacement allocations complete. Exact-head CI and independent review remain required; Phase 0 remains open.


## Implementation status boundary

Phase 0 is currently a research prototype stage. A passing prototype test suite demonstrates only the specified operations and invariants exercised by those tests; it does not establish a complete tensor runtime, general numerical stability, production memory isolation, or scientific validation of RID's broader recursive-development claims. Follow-on work must preserve the ownership, numerical, and resource-budget gates defined in the architecture and roadmap.
