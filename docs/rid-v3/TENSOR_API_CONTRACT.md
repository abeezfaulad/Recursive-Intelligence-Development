# RID v3 tensor API contract (research package)

**Status:** current research-stage package API; not a stable public API. Distribution: `rid-v3-core==0.1.0`; import namespace: `rid_v3`.

This document records the behavior implemented by the RID v3 CPU tensor core and its curated `rid_v3` package facade. The separately buildable `rid-v3-core` distribution is research-stage and has no compatibility guarantee across released versions. The prototype namespace remains the source/reference implementation; the installable package is separate from RIDPy V2 (`ridpy`, import namespace `rid`).

## 1. Supported imports

The preferred imports are from the package facade:

```python
from rid_v3 import (
    DType, AllocationCategory, MemoryBudget, Reservation,
    Tensor, TensorEngine,
    add, subtract, multiply, divide, negate,
    exp, log, sqrt, sum, mean, dot, matmul, batched_matmul,
    reshape, flatten, permute, transpose, squeeze, unsqueeze,
    broadcast_to, slice_tensor, gather,
    permute_view, slice_view, broadcast_to_view,
    jvp, serialize_tensor, deserialize_tensor,
    SerializationError, UnsupportedFormatError,
)
```

`matmul` is the rank-two operator from `ops`; `batched_matmul` is the
rank-generalized vector/batched operator from `linalg`. The module-level
implementation imports remain available for internal and explicit use:

```python
from rid_v3.linalg import matmul as batched_matmul
from rid_v3.autograd import jvp
from rid_v3.serialization import serialize_tensor, deserialize_tensor
```

The two matrix multiplication functions intentionally have different shape
contracts; see sections 4 and 6.

`AllocationCategory`, `MemoryBudget`, and `Reservation` are advanced resource
management types. They are exported so that the existing
`TensorEngine.memory_budget` property has a complete public contract. The
property is read-only and always returns the engine's one shared budget; its
configuration cannot be replaced or resized after engine construction.

## 2. Construction and basic inspection

### Owning tensor construction

```python
values = [1.0, 2.0, 3.0, 4.0]
tensor = Tensor.from_flat(values, (2, 2), dtype=DType.FLOAT32)

engine = TensorEngine(memory_limit_bytes=16 * 1024 * 1024)
managed = engine.tensor(values, (2, 2), dtype=DType.FLOAT32)
```

`Tensor.from_flat(values, shape, *, requires_grad=False, engine=None,
dtype=DType.FLOAT64)` copies values into new owning storage. `TensorEngine.tensor`
uses the same construction rules but attaches the tensor to that engine's
shared managed-memory budget. Input iterables must yield exactly the shape's
element count; too few or too many values are rejected.

A rank-zero shape `()` represents a scalar and contains one element. Shapes
may contain zero-sized dimensions. Dimensions must be non-negative integers;
booleans are not accepted as dimensions.

### Dtypes and conversion

The supported dtypes are:

| DType | Scalar type | Storage width |
|---|---|---:|
| `BOOL` | Python `bool` only | 1 byte |
| `INT32` | Python `int`, excluding `bool` | 4 bytes |
| `INT64` | Python `int`, excluding `bool` | 8 bytes |
| `FLOAT32` | Python `int` or `float`, excluding `bool` | 4 bytes |
| `FLOAT64` | Python `int` or `float`, excluding `bool` | 8 bytes |

Integer writes are range checked and raise `OverflowError`; they do not wrap.
Float32 inputs and outputs are rounded to binary32 storage. Float64 uses
Python's binary64 representation. Strings and implicit bool-to-number
conversions are rejected.

### Read-only tensor properties and accessors

The implemented inspection surface is:

| Member | Contract |
|---|---|
| `shape` | Immutable tuple of logical dimensions |
| `strides` | Immutable tuple of element strides |
| `rank` | Number of dimensions |
| `numel` | Number of logical elements |
| `dtype` | One of the five `DType` values |
| `device` | Always `"cpu"` in this research implementation |
| `requires_grad` | Whether this tensor participates in differentiation |
| `engine` | Owning `TensorEngine`, or `None` for unmanaged tensors |
| `grad` | Accumulated gradient tensor, or `None` |
| `storage_offset` | Offset into the retained allocation, in elements |
| `is_contiguous` | Whether logical row-major traversal is contiguous |
| `at(*indices)` | Read one element using exactly one integer index per axis |
| `item()` | Read a rank-zero scalar; non-scalars raise `ValueError` |
| `to_flat_list()` | Detached Python list in logical row-major order |
| `copy()` | New independent owning tensor with the same values and dtype |
| `backward(...)` | Run reverse-mode differentiation |
| `zero_grad()` | Clear this tensor's accumulated gradient |

Tensor metadata is immutable. The package core does not implement in-place
element assignment or arithmetic operator overloads such as `+` and `*`.
`Tensor.__getitem__` is supported and returns a read-only basic-indexing view;
use `at()` to obtain a Python scalar.

## 3. Engine and memory accounting

`TensorEngine(memory_limit_bytes)` owns an aggregate budget shared by tensors
created through that engine and by the engine-managed autodiff/temporary
workspaces. All operands to a multi-tensor operation must use the same engine
object; mixing different engines raises `ValueError`. Two unmanaged tensors
(with `engine is None`) may be combined.

`engine.memory_snapshot()` returns a synchronized dictionary containing:

- `persistent`: bytes held by owning tensor payloads
- `autodiff`: bytes held by retained gradient tensors
- `temporary`: bytes held by live scratch workspaces
- `pending`: bytes reserved but not yet committed
- `total`, `limit`, and `available`
- `peak_reserved_bytes`: high-water mark of the budget's logical payload accounting

This is logical accounting for RID-managed payloads. It is not a process RSS
limit and does not include Python object headers, allocator arenas, unrelated
objects, or memory outside the engine. A single tensor is also subject to the
current implementation's 256 MiB per-tensor payload ceiling and rank-64 ceiling.

### Advanced reservation API

`engine.memory_budget.reserve(size_bytes)` atomically admits a non-negative
integer number of bytes and returns a `Reservation` in `"pending"` state. A
pending reservation may be committed exactly once to one of
`AllocationCategory.PERSISTENT`, `AUTODIFF`, or `TEMPORARY`; `commit()` returns
the same token. A pending token released explicitly or leaving a context
manager is rolled back. A committed token's `release()` is idempotent and
returns its bytes to the category. Failed admission raises `MemoryError`
without changing accounting. Reservation, commit, rollback, release, and
snapshot operations are synchronized and safe to use concurrently.

This API accounts only for logical RID-managed payload bytes. It does not
reserve Python object overhead or provide an operating-system memory limit.
Use `memory_snapshot()` for observations and use reservations only for
engine-owned allocation/workspace lifetimes; callers must release any
manually committed token when its payload is no longer live.

## 3A. CPU kernel backend dispatch

The scalar `rid-cpu-reference` backend is the default and only bundled
backend. Its contract is deterministic CPU execution over RID tensor dtypes
and logical strided views. The internal extension interface is available from
`rid_v3.kernels`:

- `register_backend(name, backend)` registers an implementation of the
  `KernelBackend` protocol. The backend must report `KernelCapabilities`
  with `device="cpu"` and implement binary, unary, reduction, contraction,
  dot, and rank-two matrix multiplication kernels.
- `select_backend(name)` selects a registered backend in the current
  execution context and returns the previously selected name.
- `use_backend(name)` is a context manager for scoped selection. Nested
  contexts and exception exits restore the prior backend.
- `available_backends()` returns registered names; `get_backend()` returns
  the current CPU backend.

When built with the optional RID-owned C extension, `enable_native_backend()`
registers a `native` CPU backend. It accelerates float32/float64 dot products
and rank-two matmul; other dtypes and operations delegate to the reference
backend. The extension is optional at build time, is not a runtime dependency,
and may be absent when no compiler is available. The reference backend remains
the default. Staging logical values for strided views means native execution
does not yet promise zero-copy view kernels.

The registry is synchronized and selection uses context-local state, so
independent threads/tasks do not share temporary backend choices. No optional
numerical runtime is imported by the core. No native SIMD, accelerator, or
bundled vectorized backend is claimed at this stage.

## 4. Elementwise and reduction operations

All binary elementwise operations use right-aligned shape broadcasting:

| Function | Behavior | Output dtype |
|---|---|---|
| `add(a, b)` | Elementwise addition | Promoted dtype |
| `subtract(a, b)` | Elementwise subtraction | Promoted dtype |
| `multiply(a, b)` | Elementwise multiplication | Promoted dtype |
| `divide(a, b)` | Elementwise true division; zero divisors raise `ZeroDivisionError` | Promoted dtype; discrete/discrete division is float64 |
| `negate(x)` | Elementwise negation | Input dtype, except bool becomes int64 |
| `exp(x)` | Elementwise exponential | Float32/float64 preserved; discrete input becomes float64 |
| `log(x)` | Natural logarithm; zero or negative input raises `ValueError` | Float32/float64 preserved; discrete input becomes float64 |
| `sqrt(x)` | Square root; negative input raises `ValueError` | Float32/float64 preserved; discrete input becomes float64 |

Dtype promotion rules are specified in
[`DTYPE_CONTRACT.md`](DTYPE_CONTRACT.md). Integer results are checked when
materialized and raise `OverflowError` if they do not fit their selected
integer dtype.

### Reductions

```python
total = sum(tensor)                         # all elements, scalar result
row_totals = sum(tensor, axis=1)            # reduce one axis
row_means = mean(tensor, axis=1, keepdims=True)
```

`sum(tensor, axis=None, *, keepdims=False)` and
`mean(tensor, axis=None, *, keepdims=False)` accept an integer axis or
`None` for all dimensions. Negative axes are supported. `keepdims` must be a
bool. Sum uses the dtype-specific accumulation contract; mean returns
float64. Empty sum reductions return the additive identity. Mean of an empty
reduction group raises `ValueError`.

### Dot and rank-two matmul

`dot(left, right)` accepts two rank-one tensors with equal lengths and returns
a scalar tensor.

`ops.matmul(left, right)` accepts **only two rank-two tensors**. It computes
a conventional matrix product and checks matching inner dimensions. Use
`batched_matmul` from the package facade for vectors or batched operands.

## 5. Shape transformations, indexing, and views

The implementation distinguishes copying operations from zero-copy aliases:

| Function | Storage behavior |
|---|---|
| `reshape(x, shape)` | Independent owning copy; element count must remain equal |
| `flatten(x, start_dim=0, end_dim=-1)` | Independent owning copy |
| `permute(x, dims)` | Independent owning copy |
| `transpose(x, dim0=0, dim1=1)` | Independent owning copy |
| `squeeze(x, axis=None)` | Independent owning copy |
| `unsqueeze(x, axis)` | Independent owning copy |
| `broadcast_to(x, shape)` | Materialized owning copy |
| `slice_tensor(x, key)` | Materialized owning copy |
| `gather(x, indices, axis=0)` | Materialized owning copy |
| `permute_view(x, dims)` | Read-only alias retaining the same allocation |
| `slice_view(x, key)` | Read-only alias; supports signed strides |
| `broadcast_to_view(x, shape)` | Read-only alias; expanded axes use zero strides |
| `x[key]` | Same read-only basic slice-view behavior as `slice_view` |

The basic slice syntax accepts integers, slices, and at most one ellipsis.
New-axis indexing (`None`) and advanced indexing are not implemented; use
`unsqueeze` for a new dimension and `gather` for integer-index gathering.
Views keep the owner allocation alive and cannot be mutated through the
Tensor API. Negative-stride views are supported where the requested reachable
storage span is valid.

Repeated indices in `gather` accumulate their contributions during
reverse-mode differentiation.

## 6. Batched matrix multiplication

Use the distinct facade name for the generalized operator:

```python
from rid_v3 import batched_matmul

result = batched_matmul(left, right)
```

Its implementation remains `rid_v3.linalg.matmul`.

This operator accepts rank-one and higher operands, but rejects rank-zero
scalars. It applies vector/matrix rank promotion and right-aligned batch
broadcasting:

| Left shape | Right shape | Output shape |
|---|---|---|
| `(K,)` | `(K,)` | `()` |
| `(K,)` | `(..., K, N)` | `(..., N)` |
| `(..., M, K)` | `(K,)` | `(..., M)` |
| `(..., M, K)` | `(..., K, N)` | `broadcast(...), M, N` |

The contraction dimensions must match. Reads honor non-contiguous and
negative-stride views. Zero-sized batch, row, column, and contraction
dimensions are supported. Accumulation and output dtype follow the dtype
contract.

## 7. Autograd

Gradients are defined only for float32 and float64 primals. Bool and integer
tensors cannot be created with `requires_grad=True`. Gradient workspaces and
published gradient tensors use float64, including when the primal is float32.
The default packed backward path remains optimized for first-order gradients. Scalar grad(create_graph=True) supports a fail-closed subset: elementwise arithmetic and supported transcendental operations, reductions, dot products, rank-two and batched matrix multiplication, and supported reshape, permutation, slicing, gather, and broadcast transforms. Custom operations support graph-building reverse mode only with `differentiable_vjp`, and graph-building forward mode only with `differentiable_jvp`. The current graph-building JVP subset includes custom operations that supply that callback and binary add/subtract/multiply/divide composition. Other operations remain unsupported in `create_graph=True` JVP mode until they register a differentiable rule.

For reverse mode:

```python
x = Tensor.from_flat([2.0, 3.0], (2,), requires_grad=True)
loss = sum(multiply(x, x))
loss.backward()
gradient = x.grad
```

A scalar output may call `backward()` without a seed. A non-scalar output
requires an explicit gradient Tensor with matching shape and engine. Gradient
seeds cannot themselves require gradients. Repeated backward calls accumulate
gradients; pass `retain_graph=True` when the same operation graph must be
used for another backward pass. By default the graph is freed after backward.
`zero_grad()` clears only the selected tensor's stored gradient.

Forward mode is available through the facade export `jvp(output, primals, tangents, *, create_graph=False)`. Primals and tangents must be non-empty tuples of equal length. Each tangent must match its primal's shape and engine. With the default `create_graph=False`, tangents must be detached and the packed analytic JVP path is used. With `create_graph=True`, tangent tensors may require gradients and the result is a Tensor expression graph. Graph-building JVP rules cover binary arithmetic, negation, exp/log/sqrt, sum/mean, dot, rank-two and batched matmul, reshape/flatten/permute/transpose/squeeze/unsqueeze, basic slicing, gather, materialized/strided broadcast operations, ReLU and Tanh. Composed Softmax/LogSoftmax, LayerNorm, Embedding, masked/causal MultiHeadSelfAttention, TransformerEncoderLayer and TransformerEncoder paths are supported where all traversed Tensor operations provide differentiable rules. Primals must be graph leaves and ancestors of the requested output. JVP requires a recorded graph whose state has not been freed. Unsupported operations fail closed when `create_graph=True`.

## 8. Native transformer building blocks

The research package includes CPU reference modules in `rid_v3.transformer`:

- `Softmax`: numerically shifted normalization over the final dimension.
- `LogSoftmax`: stable log-probability normalization over the final dimension.
- `LayerNorm`: trainable scale and bias over the final feature dimension.
- `Embedding`: lookup from integer token-ID tensors.
- `MultiHeadSelfAttention`: self-attention for `(batch, sequence, model_dim)`
  inputs, with broadcastable boolean attention masks, key-padding masks, and
  causal masking (`True` means an attention position is allowed; key-padding
  mask `True` means the key is padding and is hidden). Every query row must
  retain at least one visible key.
- `PositionalEncoding`: deterministic sinusoidal encodings with an explicit
  maximum sequence length and start-position offset.
- `Dropout`: seeded inverted dropout that becomes an identity in evaluation mode.
- `TransformerEncoderLayer`: post-normalized attention and feed-forward block.
- `TransformerEncoder`: deterministic stack of encoder layers.

These modules use RID-owned Tensor operations and trainable Parameters. The CPU
reference implementation includes boolean and causal attention masking, seeded
dropout, and positional encoding, but does not include fused attention kernels,
distributed training, or accelerator execution. Graph-preserving JVP is
composition-based for the documented smooth and piecewise-smooth paths; ReLU
is nondifferentiable at zero, and masked attention treats its boolean mask as a
fixed, non-differentiable selection. This is a functional research baseline,
not a production transformer runtime.

## 9. Serialization

`serialize_tensor(tensor)` produces a RIDT v2 byte stream.
`deserialize_tensor(data, *, engine=None)` accepts bytes, bytearray, or a
contiguous memoryview and returns an owning tensor, optionally managed by the
provided engine.

Serialization stores dtype-tagged fixed-width payloads and logical row-major
values. It does not preserve strides, storage offsets, device, autograd graph,
or accumulated gradients. The decoder accepts legacy RIDT v1 float64 streams.
Invalid headers, dtypes, shape/payload lengths, non-canonical bool bytes,
oversized inputs, and trailing bytes are rejected with serialization errors.

## 10. Deliberately unsupported or not yet stable

- Version `0.1.0` is research-stage only; no stable compatibility guarantee is assigned to this API.
- CPU only; no GPU device or native SIMD/vectorized backend is claimed.
- No in-place tensor mutation, operator overloads, advanced indexing, or
  new-axis indexing.
- Higher-order graph-building differentiation is a documented subset, not a universal guarantee. In particular, unsupported indexing paths, and custom operations without a differentiable VJP remain first-order-only.
- `matmul` is rank-two only; generalized vector/batch matmul is exported as
  `batched_matmul` and implemented in `linalg.py`.
- Timing and memory observations are environment-dependent. The CI benchmark
  is not a substitute for measurements on a target developer machine.

Before calling this a stable public API, RID v3 still needs an approved compatibility and deprecation policy, broader API documentation and compatibility tests, and reconciliation with the separately reported local package-bootstrap branch. Cross-version CI evidence does not by itself establish mathematical correctness or stable compatibility. Update this document alongside every approved API change.


## Trainable parameter-space JVP qualification (Phase 25)

A module's `Parameter.tensor` leaves can be supplied directly as the `primals` tuple to `jvp(..., create_graph=True)`. The directional derivative then propagates through the existing Tensor composition for Linear weight/bias, LayerNorm scale/shift, Embedding table entries, multi-head attention projections, and TransformerEncoder parameters. Parameter-direction tests compare analytic graph JVP against central finite differences, including an end-to-end encoder stack. Mixed-mode coverage includes reverse-over-forward and forward-over-reverse where the traversed operations have explicit graph-building rules.

Training-mode dropout is differentiated conditional on its fixed realized inverted-dropout mask; the stochastic sampling operation is not differentiated. Attention masks and key-padding masks are boolean, fixed selections and receive no gradient. Repeated higher-order encoder steps check finite derivatives and graph isolation after local references are released. These tests do not imply differentiability with respect to token IDs, boolean masks, random draws, or universal support for arbitrary operations.


## Differentiable optimizer and unrolled training contract (Phase 26)

`SGD.differentiable_step(loss)` and `Adam.differentiable_step(loss)` accept a scalar RID Tensor loss and perform graph-preserving updates. Gradients are obtained through RID's `grad(..., create_graph=True, retain_graph=True)`; the parameter update and (for Adam) moment recurrences are built with RID Tensor operations. This supports higher-order derivatives through finite unrolled training windows when all operations on the path have explicit differentiable VJP rules.

The existing `step()` APIs remain eager numeric updates with validate-before-publish behavior. An optimizer instance rejects mixing eager and differentiable update modes because their state representations and graph semantics differ. `detach_graph()` creates fresh trainable parameter leaves at current values and detaches Adam graph moments at their current values, truncating derivative history intentionally. Unrolled graph memory grows with retained steps until callers truncate or release the graph; no universal bounded-memory claim is made. All functionality uses the native RID tensor/autograd runtime and introduces no mandatory third-party numerical dependency.
