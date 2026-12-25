# Contributing to RID

Thank you for considering a contribution. RID is a research programme as well as a software repository; correctness, provenance, reproducibility, and honest scope descriptions matter more than the size of a change.

## Before changing code

- Search existing issues, pull requests, and documentation for related work.
- For substantial changes, open an issue describing the problem and intended approach before investing in a large implementation.
- Do not upload secrets, private datasets, copyrighted material without permission, or personal information.
- Do not claim a research result, performance improvement, security property, or compatibility guarantee without evidence.

## Project boundaries

- **RID Architecture** is the research identity; **RIDPy** is its Python implementation.
- RIDPy V2 uses distribution `ridpy` and import namespace `rid`.
- RID v3 is an isolated experimental package under `packages/rid-v3-core`, distribution `rid-v3-core`, import namespace `rid_v3`.
- Keep V3 changes isolated. Do not alter V2 package metadata, required dependencies, manifests, or release workflows as part of V3 work.
- V3's required runtime dependency set is empty. Do not add mandatory NumPy, PyTorch, TensorFlow, JAX, or external autodiff dependencies.
- Preserve legacy research and prototype material unless a separately justified migration explicitly authorizes its removal.

## Engineering expectations

- Keep changes focused and explain the user-visible or correctness impact.
- Add regression tests for bug fixes and tests for new public behaviour.
- Validate input types, shapes, finite numeric values, failure paths, and state rollback where relevant.
- Prefer deterministic tests with fixed seeds and bounded runtime.
- Keep optional hardware tests skippable when hardware is unavailable; never convert a skipped hardware test into a hardware-pass claim.
- Keep docs, examples, package manifests, source-parity inventories, and release evidence aligned with actual implementation.
- Do not weaken tests or loosen assertions merely to make CI green. If a tolerance changes, justify it numerically.
- Do not commit generated build artifacts, local environments, credentials, or unrelated formatting churn.

## Local checks

For the V3 package:

```bash
cd packages/rid-v3-core
python -m pip install --disable-pip-version-check -r tools/requirements.txt
PYTHONPATH=src python -m pytest -q tests
python tools/check_source_parity.py
python tools/audit_dependencies.py
python -m build
python tools/audit_artifacts.py dist
python tools/build_sbom.py dist
python tools/verify_sbom.py dist
```

For repository-wide checks, use the workflows relevant to the files changed. Report the exact command, Python version, commit SHA, and result. A partial run is not a full qualification.

## Pull requests

Include:

- What changed and why.
- Relevant issue or phase reference.
- Tests and checks actually run, with versions and results.
- Compatibility, dependency, data, security, or performance implications.
- Known limitations and follow-up work.

Do not describe a PR as release-ready merely because one workflow passed. Exact-head CI and the documented release gates must be complete. No contribution instruction authorizes merging, tagging, publishing, or releasing.

## Security

Never disclose suspected vulnerabilities in public issues or pull requests. Follow [SECURITY.md](SECURITY.md). There is no paid bug-bounty promise or guaranteed response SLA.
