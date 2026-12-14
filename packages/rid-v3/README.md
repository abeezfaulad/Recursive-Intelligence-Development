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
standard library. No optional or development dependencies are declared by the
distribution. The build backend is setuptools; the CI build frontend and its
supporting tooling are separately pinned in `tools/build-requirements.txt`.
The CI records its complete build environment with `pip freeze --all`, and
includes those versions as build-scope-only SBOM components. They are not
runtime dependencies.

## Build locally

From this directory, use Python 3.11 or later for the audit tooling:

```bash
python -m pip install -r tools/build-requirements.txt
python -m pip freeze --all > build-dependencies.txt
python -m build --no-isolation
python tools/audit_dependencies.py
python tools/verify_artifacts.py dist
python tools/build_sbom.py dist
python tools/verify_sbom.py dist
```

## Isolation and supply-chain checks

CI installs the wheel with `--no-deps` in a fresh virtual environment,
checks exact wheel and sdist file allowlists, verifies empty runtime metadata,
and installs import guards for direct and `importlib`-based loads of V2 and
external numerical/ML runtimes. The CycloneDX SBOM contains hashes for the
actual wheel, sdist, and every wheel package member; a separate verifier
recomputes those hashes and checks the frozen build-environment inventory.

Static AST and metadata analysis plus runtime import guards provide
reproducible evidence for this distribution. They are not a proof against
arbitrary Python code execution or deliberate reflective bypasses.

## Memory and numerical limitations

The tensor allocation ceiling bounds one tensor's packed payload; it is not
an aggregate process memory limit. Intermediate Python lists, autograd graph
objects, allocator overhead, and interpreter memory are outside that ceiling.
Float64 operations follow Python's binary64 behavior; this prototype does not
provide arbitrary-precision arithmetic or a formal error bound.

The package is a distribution experiment for Phase 0. Do not publish it or
describe it as a complete RID V3 runtime without the remaining review gates.
