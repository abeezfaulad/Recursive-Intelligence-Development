# RID v3 Package Independence Audit

**Audit result:** The isolated RID v3 distribution passes its current automated independence checks. The repository-wide V2 source/transitive-dependency audit remains incomplete and must not be conflated with the V3 distribution result.

## 1. V3 distribution boundary

The separate distribution candidate is named rid-v3-core and imports as rid_v3. Its package manifest declares no runtime dependencies and no optional runtime extras. Python 3.10–3.13 is the tested support range. The setuptools build backend is pinned; the build frontend and build tools are pinned separately.

The root ridpy V2 manifest, namespace, extras, and release workflow are not modified by the V3 package.

## 2. Automated checks

The dedicated RID V3 Distribution Isolation workflow:

1. Installs pinned build tooling and records the build environment.
2. Runs regression tests for the static import auditor.
3. Checks source parity between the integrated prototype and packaged modules.
4. Scans package runtime source and dependency metadata for prohibited or undeclared imports.
5. Builds the wheel and source distribution.
6. Verifies exact wheel/sdist file allowlists and empty runtime dependency metadata.
7. Generates a CycloneDX SBOM and verifies hashes against the actual wheel, sdist, and wheel members.
8. Installs the wheel with no dependencies in a fresh virtual environment.
9. Blocks imports of V2 and prohibited numerical/ML frameworks through direct-import and importlib guards.
10. Exercises tensor creation, operations, backward, failure cleanup, and engine-budget behavior from the installed package.

The earlier PR #222 run is historical evidence only. The final independently reviewed PR #244 candidate at exact head `55030a7de1e715c2b1887a639b88317948c9e4a5696e628d5b45f26d73820320` passed distribution-isolation run [49357475898](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49357475898) on Python 3.10–3.13. The subsequent SQLite closeout candidate at exact head `8e72dc848ab71d7f6da10a2a2d0b6382692703f34191181f174e42e4a3a5e71b` also passed distribution-isolation run [49369794520](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49369794520) on Python 3.10–3.13.

## 3. What this proves—and what it does not

The evidence supports this bounded conclusion: the exact reviewed V3 wheel/sdist candidate has no declared runtime dependencies, its packaged files match the allowlist, its packaged implementation matches the prototype under documented import rewrites, and its tested runtime paths operate while prohibited frameworks and the legacy V2 namespace are blocked.

The static auditor and runtime guards are not a proof against arbitrary Python code execution, deliberate reflective bypasses, compromised build infrastructure, or every possible transitive behavior on every platform. The SBOM and artifact checks provide traceable build evidence, not a security certification.

## 4. V2 audit remains separate

The root V2 package retains its own base dependency and optional extras. The active V2 source import inventory and declared-extra mapping are now recorded in `V2_DEPENDENCY_AUDIT.md`. A 103-distribution lock captures the union of declared extras for Linux x86_64 / CPython 3.11.18. This is a bounded resolved closure, not a portable all-platform/hash lock; independent package/supply-chain review remains outstanding.

Therefore:

- V3 distribution independence: automated gate passed for PR #244 reviewed candidate `55030a7…` (run 49357475898) and SQLite closeout candidate `8e72dc8…` (run 49369794520).
- V2 active-source import inventory and declared-extra mapping: complete for the audited source snapshot.
- V2 resolved dependency closure: complete for the recorded Linux x86_64 / CPython 3.11.18 audit environment; cross-platform/all-supported-Python lock coverage remains partial.
- Stable V3 publication or release: not authorized.

## 5. Acceptance

The V3 package-independence implementation gate has strong automated evidence. Independent package/supply-chain review is still required before acceptance. Phase 0 remains open with a CONDITIONAL PASS from the final independent AI technical review of PR #244 head `55030a7…`. The SQLite closeout changes and all six exact-head workflows passed on `8e72dc8…`; focused independent re-review remains pending. This is not a release authorization or human specialist sign-off.
