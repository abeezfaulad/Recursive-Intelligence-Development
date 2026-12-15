# RID v3 tensor API contract (prototype)

**Status:** candidate package-level research API; not a stable public API.

This document records the behavior implemented by the current RID v3 CPU tensor
prototype and the candidate package facade introduced in companion PR #254.
The facade exposes a curated import surface, but neither this prototype nor its
imports carry a compatibility guarantee across released versions. This
contract describes the combined state intended after the facade PR is
integrated; the documentation branch is still based directly on the dtype
foundation and does not itself contain the facade commit. RID v3 is research
code and is separate from the RIDPy package API.

## 1. Supported imports

The proposed preferred imports are from the package facade:

```python
from prototypes.rid_v3 import (
    DType, Tensor, TensorEngine,
    add, subtract, multiply, divide, negate,
    exp, log, sqrt, sum, mean, dot, matmul, batched_matmul,
    reshape, flatten, permute, transpose, squeeze, unsqueeze,
    broadcast_to, slice_tensor, gather,
    permute_view, slice_view, broadcast_to_view,
    jvp, serialize_tensor, deserialize_tensor,
)
```

`matmul` is the rank-two operator from `ops`; `batched_matmul` is the
rank-generalized vector/batched operator from `linalg`. The module-level
implementation imports remain available for internal and explicit use:

```python
from prototypes.rid_v3.linalg import matmul as batched_matmul
from prototypes.rid_v3.autograd import jvp
from prototypes.rid_v3.serialization import serialize_tensor, deserialize_tensor
```

The two matrix multiplication functions intentionally have different shape
contracts; see sections 4 and 6.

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
| `device` | Always `"cpu"` in this prototype |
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

Tensor metadata is immutable. The prototype does not implement in-place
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
prototype's 256 MiB payload ceiling and rank-64 ceiling.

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
`prototypes.rid_v3.linalg.matmul` for vectors or batched operands.

## 5. Shape transformations, indexing, and views

The prototype distinguishes copying operations from zero-copy aliases:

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
from prototypes.rid_v3 import batched_matmul

result = batched_matmul(left, right)
```

Its implementation remains `prototypes.rid_v3.linalg.matmul`.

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
The implemented differentiation is first order; higher-order differentiation
is unsupported.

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

Forward mode is available through the facade export `jvp(output, primals,
tangents)` (implemented in `prototypes.rid_v3.autograd`). Primals and tangents
must be non-empty tuples of
equal length. Each tangent must match its primal's shape and engine and must
not require gradients. The primals must be graph leaves and ancestors of the
requested output. JVP requires a recorded graph whose state has not been
freed. Only operations with implemented JVP rules are supported.

## 8. Serialization

`serialize_tensor(tensor)` produces a RIDT v2 byte stream.
`deserialize_tensor(data, *, engine=None)` accepts bytes, bytearray, or a
contiguous memoryview and returns an owning tensor, optionally managed by the
provided engine.

Serialization stores dtype-tagged fixed-width payloads and logical row-major
values. It does not preserve strides, storage offsets, device, autograd graph,
or accumulated gradients. The decoder accepts legacy RIDT v1 float64 streams.
Invalid headers, dtypes, shape/payload lengths, non-canonical bool bytes,
oversized inputs, and trailing bytes are rejected with serialization errors.

## 9. Deliberately unsupported or not yet stable

- The package facade is proposed in companion PR #254; it is not present in
  this documentation branch's dtype-foundation base until that PR is
  integrated.
- No compatibility guarantee or stable release version is assigned to this API.
- CPU only; no GPU device or native SIMD/vectorized backend is claimed.
- No in-place tensor mutation, operator overloads, advanced indexing, or
  new-axis indexing.
- No higher-order autodiff.
- `ops.matmul` is rank-two only; generalized vector/batch matmul is a separate
  function in `linalg.py`.
- Timing and memory observations are environment-dependent. The CI benchmark
  is not a substitute for measurements on a target developer machine.

Before calling this a stable public API, RID v3 still needs an accepted
package-export surface, compatibility and deprecation policy, independently
reviewed semantic contract, cross-version import verification, and final
documentation/API tests. This document should be updated alongside any
approved API changes.
