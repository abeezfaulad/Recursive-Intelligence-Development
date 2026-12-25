# RID v3 optional CUDA backend

The CPU tensor engine remains the default and has no accelerator dependency. RID v3 also includes native encoder and decoder transformer reference components; neither stack currently dispatches automatically to this CUDA adapter.

`rid_v3.backends.cuda.CudaBackend` is an optional, standard-library-only CUDA Driver API adapter. It loads the NVIDIA driver dynamically at runtime and exposes two explicit contiguous float64 kernels: elementwise addition and multiplication. No NumPy, PyTorch, TensorFlow, CuPy, or other ML runtime is imported or required.

## Scope

- Runtime requirement: NVIDIA GPU, installed NVIDIA driver, and a driver capable of JIT-compiling the embedded PTX target.
- The module can be imported on CPU-only systems. Constructing the backend raises `CudaUnavailableError` if the driver library is absent.
- Calls currently copy input vectors to device memory and results back to host memory. This is a correctness-oriented accelerator primitive, not a zero-copy tensor storage implementation.
- A backend instance is thread-affine: create, use, and close it on the same thread because CUDA driver contexts are current-thread state. It is not a cross-thread execution handle.
- The existing TensorEngine and general RID operators do not yet dispatch automatically to CUDA. Do not describe this as full GPU acceleration or claim a speedup.
- Device qualification must run on a real CUDA runner; CPU CI can validate import behavior, input validation, and clean optional-dependency isolation only.

## Example

```python
from rid_v3.backends.cuda import CudaBackend

with CudaBackend() as gpu:
    result = gpu.add([1.0, 2.0], [3.0, 4.0])
    assert result == [4.0, 6.0]
```

Future integration work must add device-backed tensor storage, explicit device placement, synchronization/lifetime rules, dispatch for a documented operator subset, numerical parity tests, and hardware performance qualification before the backend can be considered generally usable.
