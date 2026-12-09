# RID Release Checklist

## RIDPy 2.0.0a1 experimental prerelease candidate

**Status: candidate only; not published.** This prerelease packages the experimental research-v2 implementation while preserving the distinction between software integration and scientific validation.

- [ ] Exact package/import/citation versions aligned at `2.0.0a1`.
- [ ] Python 3.10–3.13 tests, package build, Twine metadata, and exact-wheel clean installation pass on the candidate commit.
- [ ] Optional GNN/OGB extras and advertised CLI entry points install and run from the exact wheel.
- [ ] Rust workspace and TypeScript shared-fixture tests pass; both remain finite-set FLIS kernel prototypes, not five-module ports.
- [ ] Release artifact contents, dependency inventory, licenses, and checksums reviewed.
- [ ] Experimental scope, negative synthetic results, and S1–S6 NOT PASSED status are visible in release notes.
- [ ] Release owner reviews the exact candidate commit before tagging `v2.0.0a1`.

No validated-research or production claim is authorized by this prerelease.

---

# RID Release Checklist

For the current V2 scope and release decision, see [RID V2 release-readiness audit](docs/release/RID_V2_RELEASE_READINESS.md). This is a separate V2 plan; it does not change the published RIDPy 1.0.0 release status below.

## RIDPy 1.0.0 software release

**Status: released as experimental research software.** The `v1.0.0` tag and GitHub Release exist. The tag-triggered workflow completed successfully, including package tests, version alignment, wheel/sdist build, Twine validation, exact-wheel clean installation, combined optional-extra installation/CLI checks, GitHub Release creation, and PyPI Trusted Publishing upload.

### Completed software-release evidence

- [x] Freeze and document the supported public API and compatibility policy.
- [x] Align `pyproject.toml`, `rid.__version__`, and `CITATION.cff` at `1.0.0`.
- [x] Run the release workflow's tests, package build, optional GNN/OGB extra installation, and advertised CLI smoke checks on the exact tagged commit.
- [x] Build wheel and source distribution and pass `twine check`.
- [x] Create GitHub Release `v1.0.0` with `ridpy-1.0.0-py3-none-any.whl` and `ridpy-1.0.0.tar.gz` attached.
- [x] Complete the tag-triggered PyPI Trusted Publishing job successfully.
- [ ] Record an independent clean installation from the public PyPI index and verify `import rid` plus the installed version. The successful upload job is evidence of the upload action, not a substitute for this post-publication client check.

### Scientific and production limitations — still open

- [ ] Complete the confirmatory GOOD-PCBA multi-seed study with matched baselines and a frozen, untouched test source.
- [ ] Complete an independent mathematical review and a comprehensive originality/literature audit.
- [ ] Validate all five modules independently and end-to-end on real task episodes.
- [ ] Complete external security, licensing, production database reliability, backup/restore, and operations reviews.
- [ ] Establish a demonstrated, practically meaningful future-task improvement with uncertainty and retention evidence.

RIDPy 1.0.0 must therefore be described as a **stable software/API release of an experimental research framework**, not as a validated theory, production autonomous intelligence system, or proven superior AI architecture.
## Historical alpha candidate archive: RIDPy 0.3.2a1

This section is retained as a historical record of the unpublished 0.3.2a1 alpha candidate. At the time of that candidate, 0.3.1a1 was the previously published version. These historical checks do not describe the current 1.0.0 release.

## 0.3.2a1 alpha verification history

The intended release is the alpha candidate `ridpy==0.3.2a1`. The previous published version is `0.3.1a1`. Candidate metadata is aligned on `main`; no `v0.3.2a1` tag exists and this candidate has not been published.

### Verified on current main

- [x] Tag-triggered build, GitHub Release, and PyPI Trusted Publishing workflow exists.
- [x] Package, import, and citation version metadata are aligned at `0.3.2a1`.
- [x] PRs #69 (study infrastructure) and #70 (release runbook) are merged.
- [x] Push-triggered package build, benchmark/tests, and GOOD-PCBA adapter workflows passed on current main commit `802a53bad13b6c74a9d78e2ff453990e6b441645344e393bc2c84ea3ee12c83d` (runs [package](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47877989109), [tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47877988679), and [GOOD-PCBA adapter](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47877988489)).
- [x] Downloaded and inspected the exact main-commit artifact from [package workflow run 47877989109](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47877989109), built from commit `802a53bad13b6c74a9d78e2ff453990e6b441645344e393bc2c84ea3ee12c83d`. Wheel: `ridpy-0.3.2a1-py3-none-any.whl` (116,847 bytes; SHA-256 `e7e7015a16d82f53408036b799b8a156a095e98e7098b517a489ac8c316dbcf6`). Sdist: `ridpy-0.3.2a1.tar.gz` (252,185 bytes; SHA-256 `637461a7d1eed69756d51a8d4030791cd399a3c80c1eeb927e34f9cf0bfb84fb`). Artifact ZIP SHA-256: `9468aeeb13a8f8b9dc1753340f09ac2c2646e51f907ccf343faf3eae07eff840`. Inspected wheel metadata and both archive member lists; no dataset archive, graph tensor, credential, or environment file was found. The sdist includes research documentation only.
- [x] Installed the built wheel in a clean Python 3.13 virtual environment with `--no-deps`; `import rid`, installed version metadata, and `RIDFramework`/`RIDPipeline` exports passed.

### Still required before tagging

- [ ] Complete independent review of scientific claims and security-sensitive code.
- [ ] Review PR #67 (preliminary GOOD-PCBA licensing audit) and PR #68 (prospective experiment preregistration); both remain open drafts. Their merge is not required to claim a software release is research-complete, but their research gates must remain visible and unresolved until reviewed.
- [x] Main-branch package workflow installed the exact wheel built from commit `802a53b` in a clean environment, ran core import and CLI help checks, installed the wheel with combined `[gnn,ogb]` extras in a clean CPU environment, imported `torch`, `torch_geometric`, `sklearn`, and `ogb`, and ran optional CLI help checks. See successful package workflow run [47877989109](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47877989109), especially its isolated-wheel and extras-install steps.
- [x] `twine check dist/*` passed in the same package workflow run [47877989109](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47877989109).
- [x] Archived exact artifact SHA-256 checksums, artifact ID `16086805226`, workflow run ID `47877989109`, and main commit `802a53bad13b6c74a9d78e2ff453990e6b441645344e393bc2c84ea3ee12c83d` in this checklist.
- [ ] Owner approval before creating and pushing tag `v0.3.2a1`. Pushing the tag triggers GitHub Release and PyPI publication.

See [the 0.3.2a1 release runbook](docs/RELEASE_0_3_2A1.md) for commands, dataset exclusions, and post-publication checks.

### Historical 0.3.2a1 release boundary

This alpha candidate was not RID v1.0.0 and was not a claim that the mathematical theory or benchmark validation was complete. The GOOD-PCBA confirmatory experiment has not been run; RID's internal relationship state is not yet wired into the GOOD-PCBA GNN forward pass. Do not claim performance superiority or completed transfer guarantees.

GOOD-PCBA source-specific licensing and attribution remain unresolved. Do not redistribute or bundle the dataset archive, extracted graphs, or dataset-derived tensors. The RID Apache-2.0 license applies to RID code, not third-party datasets.

### Historical 0.3.2a1 post-publication checklist

- [ ] Verify GitHub Release contains the exact wheel and sdist.
- [ ] Verify PyPI reports `ridpy==0.3.2a1`.
- [ ] Install from public PyPI in a clean environment and run core import and CLI checks.
- [ ] Verify optional extras from the published distribution.
- [ ] Archive release artifacts, checksums, CI runs, commit SHA, and known limitations.
