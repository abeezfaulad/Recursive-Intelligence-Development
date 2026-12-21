# RID v3 autodiff and training runtime expansion

**Status:** implementation specification; none of the capabilities in this document are claimed as implemented.
**Target branch:** `rid-v3/autodiff-runtime-expansion`
**Base:** qualified RID v3 core continuation at `9025c861`

This work extends the qualified first-order CPU tensor core. It must not rewrite or weaken the existing first-order behavior, memory ownership rules, serialization contract, or Python 3.10–3.14 qualification.

## Goals

1. Higher-order reverse-mode differentiation, beginning with second derivatives and then third derivatives.
2. A supported custom-derivative API with validated forward- and reverse-mode rules.
3. A small, coherent native neural-network and training API that exercises autodiff end to end.

## Non-goals and hard constraints

- No mandatory or optional runtime dependency on PyTorch, TensorFlow, NumPy, JAX, SciPy, or external autodiff libraries.
- No changes to RIDPy V2, its namespace, or its optional PyTorch integration.
- No coupling to SIGIL or Echo.
- No accelerator/backend claims in this phase; CPU only.
- Do not claim arbitrary higher-order support until every differentiable primitive in the advertised subset has higher-order rules and passes grad-grad/grad-grad-grad tests.
- Preserve the existing first-order API and behavior. Any deliberate breaking change requires explicit version/API review.
- Do not merge, publish, or release as part of this implementation branch.

## Current architectural limitation

The current graph stores each node's VJP as a callable from a packed `_Float64Workspace` to packed workspaces. The backward traversal materializes gradient tensors only after the numeric traversal is complete. Gradient seeds are rejected when `requires_grad=True`. This is intentionally first-order: the VJP computation itself is not represented as a differentiable Tensor graph, so its derivative cannot be recorded.

Simply allowing a gradient seed to require gradients is not sufficient. Higher-order differentiation requires differentiable VJP evaluation and graph lifetime semantics that preserve the derivative graph without leaking or prematurely freeing the primal graph.

## Architecture direction

### A. Separate numeric first-order and differentiable derivative execution

Keep the current optimized packed-workspace path for ordinary first-order backward calls. Add a differentiable VJP path that evaluates local derivative formulas using Tensor operations and records their graph. The API must make the mode explicit, for example:

```python
y = f(x)
grad_x = grad(y, x, create_graph=True)
hessian_vector = jvp(grad_x, (x,), (v,))
```

The final public API names and return shapes must be fixed before implementation. A scalar-only convenience `grad` API should validate scalar outputs and explicit seeds; a general VJP API should support non-scalar outputs with shape-matched seeds.

A differentiable VJP rule must receive Tensor-valued upstream gradients and return one Tensor or `None` per parent. It must be validated for parent count, shape, dtype, engine, and differentiability. The ordinary packed VJP remains available for the fast first-order route.

### B. Graph and lifetime model

- Represent derivative execution mode and graph ownership explicitly; do not infer lifetime from Python reference counts.
- Distinguish freeing the primal graph from freeing a graph created by differentiating that graph.
- Define `retain_graph`, `create_graph`, and `retain_grad` semantics independently and test their combinations.
- Ensure exception paths release all packed workspaces and do not partially publish gradients.
- Keep graph registry operations synchronized; avoid lock-order inversions between engine locks and graph locks.
- Repeated backward calls must either be supported with documented accumulation semantics or fail deterministically without partial state changes.

### C. Custom derivative API

Provide a public custom operation mechanism, preferably a decorator/factory with an explicit forward callable and derivative rules. A candidate shape is:

```python
@custom_op(vjp=my_vjp, jvp=my_jvp, name="my_operation")
def my_operation(x, y):
    ...
```

This is a design sketch, not a committed signature. The final API must specify:
- argument and output Tensor validation;
- same-engine and dtype constraints;
- shape validation for each derivative result;
- behavior when only one of JVP/VJP is supplied;
- whether higher-order custom rules are supported and how they are declared;
- exception cleanup and workspace ownership;
- deterministic error messages and graph semantics;
- registration/thread-safety and whether rules are immutable after construction.

Custom rules must not be allowed to return aliased internal scratch buffers or mutate input tensors. Higher-order support must be opt-in until the custom rule itself is differentiable and tested.

### D. Neural-network/training layer

Build on Tensor operations rather than introducing a separate numerical runtime. The initial supported subset should be intentionally small:

- `Parameter`: owns a leaf Tensor and exposes explicit gradient clearing.
- `Module`: deterministic parameter/module traversal and train/eval state.
- `Linear`: weight and optional bias, with deterministic initialization.
- Activations: begin with differentiable `ReLU` and `Tanh` (only if the required primitive ops and derivatives exist); add more only with tests.
- Loss: mean-squared error first; classification losses only after stable log-sum-exp primitives exist.
- Optimizers: SGD first; Adam only after state, dtype, and numerical contracts are specified.
- Training utility: explicit zero-grad, forward, scalar-loss validation, backward, and optimizer-step sequence.
- Inference utility: no-grad execution context only after graph recording can be safely disabled without changing tensor semantics.

No hidden global random seed or global model registry. Initializers must accept an explicit deterministic seed or generator abstraction, with reproducibility tests. Optimizer updates must be atomic with respect to validation failures and must not mutate tensors that are not registered parameters.

## Implementation phases and acceptance gates

### Phase 1 — higher-order foundation

- Introduce differentiable local VJP contracts while preserving packed VJP execution.
- Implement scalar `grad(..., create_graph=True)` or an equivalently explicit API.
- Implement second derivatives for a deliberately selected primitive subset: add, subtract, multiply, divide, exp, log, sqrt, sum/mean, reshape, transpose/permute, and matrix multiplication, subject to mathematical domain restrictions.
- Add finite-difference checks, analytic polynomial/exponential references, symmetry checks for scalar Hessians where applicable, and JVP-of-gradient checks.
- Verify first-order tests remain unchanged and memory accounting returns to baseline on success and injected failure.

**Gate:** second derivatives are correct for every advertised primitive and fail clearly for unsupported rules. No claim of third-order support yet.

### Phase 2 — third-order differentiation

- Extend differentiable derivative rules recursively.
- Add third-derivative analytic references and directional derivative checks.
- Validate nested `create_graph` behavior, retained graph combinations, repeated differentiation, and cleanup after exceptions.

**Gate:** third derivatives pass for the explicitly advertised subset on Python 3.10–3.14.

### Phase 3 — custom derivative API

- Finalize public API and contract.
- Implement custom VJP and JVP registration with strict shape/engine/dtype checks.
- Add custom-rule gradcheck and grad-gradcheck utilities or equivalent test helpers.
- Test malformed rules, aliasing, exceptions, concurrency, and custom higher-order opt-in behavior.

**Gate:** API contract and tests agree; unsupported custom higher-order rules fail deterministically.

### Phase 4 — neural-network and training integration

- Implement Parameter, Module, Linear, selected activations, MSE loss, and SGD.
- Add deterministic initialization and parameter enumeration.
- Add an end-to-end small regression training test with loss reduction and gradient checks.
- Add optimizer atomicity, zero-grad, train/eval, and inference tests.
- Add a minimal example that trains without external numerical dependencies.

**Gate:** end-to-end training is reproducible, numerically validated, and passes the full package matrix.

## Required verification

For each phase:
- Run focused unit tests and the complete prototype suite.
- Run source parity and runtime dependency/import audits.
- Build wheel and sdist; audit both artifacts and SBOM/license inventory.
- Install artifacts into clean environments and run the complete qualification suite.
- Run Python 3.10, 3.11, 3.12, 3.13, and 3.14 matrix.
- Verify temporary/pending reservations and graph registries return to baseline after success and injected failures.
- Record exact commit, workflow run, test count, and known limitations. Never infer a pass from an earlier code head.

## Completion definition

The three requested areas are complete only when all phase gates pass:

- Higher-order differentiation: second and third derivatives work for the documented primitive subset, with explicit unsupported-operation behavior.
- Custom derivative API: public, documented, validated, and covered for first- and supported higher-order use.
- Neural-network training integration: native parameters/modules/layers/loss/optimizer can train a small model end to end with reproducible results.

Until then, the package remains a first-order tensor/autodiff core plus whichever individual phases have actually passed.