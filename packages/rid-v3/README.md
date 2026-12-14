# RID V3 Core — research distribution candidate

This directory builds a **separate, experimental Python distribution** named
`rid-v3-core`, importing as `rid_v3`. It does not modify the root RIDPy V2
manifest, package namespace, extras, or release configuration.

## Scope

The package currently contains a dense owning CPU float64 tensor prototype,
selected arithmetic/reduction/dot/matmul operations, and first-order reverse-mode
autodiff. It is not a complete RID V3 runtime, production library, validated
scientific result, or stable public API.

The runtime dependency set is intentionally empty and uses only the Python
standard library. The build backend is setuptools; its pinned build requirement
is separate from runtime dependencies. No optional runtime extras are declared.

## Build locally

From this directory:

```bash
python -m pip install build==1.2.2.post1
python -m build --wheel --sdist
python tools/audit_dependencies.py
python tools/verify_artifacts.py dist
python tools/build_sbom.py dist
```

## Isolation

Install the wheel into a new virtual environment with `--no-deps`. Verify
that `rid_v3` imports and that the installed distribution contains only the
intended package modules and distribution metadata. It must not import or
install the V2 `rid` namespace or NumPy, PyTorch, TensorFlow, JAX, SciPy,
scikit-learn, Keras, or external autodiff frameworks.

## Memory and numerical limitations

The tensor allocation ceiling bounds one tensor's packed payload; it is not
an aggregate process memory limit. Intermediate Python lists, autograd graph
objects, allocator overhead, and interpreter memory are outside that ceiling.
Float64 operations follow Python's binary64 behavior; this prototype does not
provide arbitrary-precision arithmetic or a formal error bound.

The package is a distribution experiment for Phase 0. Do not publish it or
describe it as a complete RID V3 runtime without the remaining review gates.
