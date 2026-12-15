# RID repository stability and validation status

**Audit snapshot:** 2026-12-08  
**Audited branch:** `main` at release commit `6b3e169dcb3a778f4e1dda1406272ed20704c578d968431bb353467a4b02d283`  
**Inventory:** 182 tracked paths in the repository tree. This document records the repository-wide status triage and the evidence checked for this snapshot; it is not a claim that every line has received an independent security or scientific review.

## 1. What “stable” means in RID

RID has two separate maturity questions:

1. **Software/API stability:** whether a documented interface is intended to remain compatible and has passed its release checks.
2. **Research validity:** whether the mathematical and empirical claims have been independently established.

RIDPy 1.0.0 is a stable software/API release of an experimental research framework. It is not a validated scientific theory, a production autonomous intelligence system, or evidence that RID outperforms established AI systems.

## 2. Stable supported software surface

The v1 compatibility contract is defined in [API_COMPATIBILITY.md](architecture/API_COMPATIBILITY.md).

- The supported Python surface is exactly the export list in `rid.api.__all__`, re-exported by the top-level `rid` namespace.
- The documented CLI commands in the compatibility policy are the supported command-line surface.
- Python 3.10–3.13 are the declared/tested compatibility range.
- The core import is intended not to require PyTorch, PyTorch Geometric, or OGB.
- Versioned release metadata is aligned at 1.0.0 across `pyproject.toml`, `rid.__version__`, and `CITATION.cff`.

The exact `v1.0.0` tag workflow [47892466404](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47892466404) completed successfully. It ran the test suite, version checks, wheel and source-distribution build, Twine validation, clean installation of the built wheel, combined `[gnn,ogb]` extra installation and import checks, advertised CLI help checks, GitHub Release creation, and the PyPI Trusted Publishing upload job. The GitHub Release contains the wheel and source distribution.

A separate clean installation from the public PyPI index should still be recorded. The successful Trusted Publishing job is evidence that the upload action completed; it is not a substitute for a client-side post-publication installation test.

## 3. Explicitly experimental interfaces

The following are not covered by the 1.x compatibility guarantee unless they are explicitly listed in `rid.api.__all__`:

- Specialist module internals and implementation details.
- GCN/GAT, OGB, GOOD-PCBA, and other benchmark adapters.
- Protocol-specific experiment runners, result schemas, and research-only helper functions.
- The internal persistent-store schema and serialized state representation.

Users should back up persisted state before upgrading. The persistence schema is not a cross-major-version interchange format, and automatic migration of arbitrary historical databases is not promised.

## 4. Research claims that remain unvalidated

The following must remain labelled conditional, experimental, or incomplete:

- The few-shot stability theorem is a conditional result for regularized linear-readout adaptation; it does not prove generalization, deep-GNN stability, or RID utility.
- The FLIS Hessian approximation's deterministic remainder bound depends on a caller-supplied uniform derivative bound; the implementation does not independently certify that bound.
- Synthetic and one-epoch graph workflows are execution/protocol checks, not confirmatory performance results.
- GOOD-PCBA has been retired from active RID research and V2 release validation because source-specific terms remain unresolved. No further dataset access or experiment is permitted through the V2 branch; the former confirmatory plan is superseded, not merely incomplete.
- No demonstrated practical advantage over matched baselines has been established.
- Independent mathematical review, comprehensive novelty review, external security/reliability review, full five-module validation, and production database operations review remain open.

The negative synthetic benchmark result and the abstention/no-benefit smoke outcomes must remain visible. They must not be rewritten as evidence of success.

## 5. Open repository work and operational gaps

- PR [#67](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/67) contains a preliminary GOOD-PCBA licensing audit and remains open. Do not redistribute or bundle dataset archives, extracted graphs, or dataset-derived tensors until the source terms and attribution are resolved.
- PR [#68](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/68) is a historical GOOD-PCBA protocol draft only. It does not authorize dataset access or experiments and is superseded by the retirement decision until source-specific rights are independently established.
- PR [#74](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/74) carries documentation corrections for version-free installation and release-status consistency. It also changes the public-PyPI clean-install workflow to use normal stable resolution without `--pre`, asserts RIDPy >=1.0.0, and updates the workflow trigger so the check runs after merge. It adds a release-workflow guard that refuses to publish when the Git tag does not match the version in `pyproject.toml`.
- The GitHub branch metadata endpoint now returns `protected=false`, `protection.enabled=false`, and required-status-check enforcement off for `main`; the repository Rulesets API returns an empty list. A repository administrator must configure required reviews/checks, force-push restrictions, and bypass policy.
- The Rule Book remains intentionally deferred until its owner supplies its contents. Do not invent or populate it.

## 6. Release installation

Normal installation is version-free:

```bash
pip install ridpy
```

The historical v1.0.0 package included optional graph-learning and OGB paths. RIDPy V2 source has removed the GOOD-PCBA and OGB dataset adapters, loaders, preflight routines, dataset-specific tests, and OGB workflow because source-specific rights are not cleared. Do not download, run, or redistribute either dataset through the V2 branch. The V2 candidate retains the optional `[gnn]` research extra only; this does not authorize a dataset use.

On Arch Linux, use a virtual environment if the system Python enforces externally managed environments.

## 8. RIDPy V2 remediation branch (2026-12-10)

The separate draft PR [#135](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/135) carries the following V2-only changes:

- Alpha package metadata `2.0.0a1` is aligned across Python package, import namespace, and citation metadata; it is not published.
- Automatic research GitHub Release and TestPyPI publication paths were converted to read-only validation/build-only workflows.
- GOOD-PCBA/OGB runtime adapters and data-specific tests have been removed from the V2 source/test trees. Historical implementation source remains in Git history only; no dataset entrypoints are packaged.
- Python, Rust, and TypeScript expose the finite-set FLIS v2 JCS wire envelope and common error codes; the five modules are not ported across languages.
- All workflow action references are pinned to full 40-character commit SHAs; release-safety tests enforce this invariant.
- A read-only SBOM/vulnerability-audit workflow was added. Its final reports and any vulnerability findings must be reviewed before calling the supply-chain gate passed.

The PR remains draft and unmerged. F-13 is partially closed only for affine-logit binary logistic loss; the general derivative-bound problem remains open. S1–S6 are not passed. Main is confirmed unprotected (`protected=false`, protection enabled false, required checks off). Full independent security and mathematical review remain outstanding.

## 7. Audit boundary

The current CI evidence establishes that the tested code and packaging workflows passed on the release commit. It does not establish absence of all bugs, security vulnerabilities, license issues, numerical edge cases, or scientific flaws. Further source-level review should prioritize the public API and state-mutation paths, statistical decision gates, PostgreSQL persistence and rollback, dataset ingestion/licensing boundaries, and workflow permissions.

Update this status only when a new commit, reproducible test, release artifact, proof review, experiment, or independent audit changes the evidence.
