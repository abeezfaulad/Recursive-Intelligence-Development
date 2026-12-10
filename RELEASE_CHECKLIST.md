# RID Release Checklist

For the current V2 scope and release decision, see [RID V2 release-readiness audit](docs/release/RID_V2_RELEASE_READINESS.md). This is a separate V2 plan; it does not change the published RIDPy 1.0.0 release status below.

## RIDPy V2 stable-release gate — current status (2026-12-10)

**NOT YET PUBLISHED.** The public PyPI package remains `ridpy==1.0.0`. The default branch still has the unpublished `2.0.0a1` candidate. Release-preparation PR #144 aligns metadata at `2.0.0` and adds the guarded publisher; it is not yet merged or tagged.

- **Integration:** PR #125, PR #135, PR #139, and PR #143 are merged into `main`. PR #143 added the source-verified dataset-retirement corrections, structural adapter audit, and deterministic backend-independent graph-to-ridge learner integration. Its exact-head Python 3.10–3.13 compatibility, package build, benchmark/tests, PyTorch backend, and optional GCN/GAT checks passed. Post-merge main CI and the SBOM/Python/npm/Rust vulnerability audit also passed on merge commit `99cc9ecd8170d0357e6e27ac72202f2d51c87fe846b9ab67df3c1092364dea28`.
- **Release candidate:** PR #144 on branch `release/ridpy-v2.0.0-preparation` aligns `pyproject.toml`, `rid.__version__`, and `CITATION.cff` at `2.0.0`; it adds release notes, a V1-to-V2 migration guide, and a publication runbook. Code/workflow exact-head CI passed on commit `8aa9be2397eb6d6f4ced5f577eb97c438b83bb3a0a8a026f112fb59831ce5f95` (Python 3.10–3.13, package/build, benchmark/tests including PyTorch, optional GCN/GAT; runs [Python](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48475344797), [package](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48475344833), [benchmark](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48475344840), [GCN/GAT](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48475344841)). The subsequent checklist update is documentation-only. Independent review remains outstanding.
- **Publication safety:** `.github/workflows/release.yml` remains manual, read-only, and non-publishing. The release-preparation branch adds one manual-only PyPI Trusted Publishing workflow, pinned to immutable action commits. It requires protected `main`, an active tag ruleset blocking updates/deletion, an annotated `v2.0.0` tag reachable from `main`, the `pypi` environment, and `RID_PROTECTION_AUDIT_TOKEN`. It cannot publish until these conditions are configured and a human approves the environment.
- **Administrator setup:** configure required PR reviews and strict checks on `main`, administrator enforcement, no force-push/deletion, a tag ruleset for `refs/tags/v*`, the read-only `RID_PROTECTION_AUDIT_TOKEN` Actions secret, and a `pypi` environment with required reviewers. Configure PyPI Trusted Publishing for owner `abeezfaulad`, repository `Recursive-Intelligence-Development`, workflow `pypi-publish.yml`, environment `pypi`.
- **Dataset boundary:** GOOD-PCBA remains retired; 128 PubChem assay source terms remain unresolved. OGB MolHIV is not an approved confirmatory source. Neither dataset may be downloaded, executed, packaged, or redistributed.
- **Scientific evidence:** S1–S6 remain NOT PASSED. Synthetic results and historical dataset smoke runs do not prove real-data transfer or superiority.
- **Numerical proof:** general FLIS F-13 remains open outside the affine-logit binary-logistic third-derivative-bound subcase.
- **Cross-language scope:** Rust and TypeScript remain finite-set FLIS kernel prototypes, not full five-module implementations.
- **Independent review:** independent mathematical and security review remain open. Supply-chain scans are not a penetration test or a full production audit.
- **Authorization:** no `v2.0.0` tag, GitHub Release, or PyPI upload has been performed. The owner must explicitly authorize the final manual publisher run.

Follow [the V2 publication runbook](docs/release/V2_PUBLISH_RUNBOOK.md). Do not create the stable tag or trigger the publisher until all administrative settings, exact-tag validation, and owner approval are complete.

## RIDPy 1.0.0 software release

**Historical V1 status: released as experimental research software.** The `v1.0.0` tag and GitHub Release exist. The tag-triggered workflow completed successfully, including package tests, version alignment, wheel/sdist build, Twine validation, exact-wheel clean installation, combined optional-extra installation/CLI checks, GitHub Release creation, and PyPI Trusted Publishing upload.

### Completed software-release evidence

- [x] Freeze and document the supported public API and compatibility policy.
- [x] Align `pyproject.toml`, `rid.__version__`, and `CITATION.cff` at `1.0.0`.
- [x] Run the release workflow's tests, package build, optional GNN/OGB extra installation, and advertised CLI smoke checks on the exact tagged commit.
- [x] Build wheel and source distribution and pass `twine check`.
- [x] Create GitHub Release `v1.0.0` with `ridpy-1.0.0-py3-none-any.whl` and `ridpy-1.0.0.tar.gz` attached.
- [x] Complete the tag-triggered PyPI Trusted Publishing job successfully.
- [ ] Record an independent clean installation from the public PyPI index and verify `import rid` plus the installed version. The successful upload job is evidence of the upload action, not a substitute for this post-publication client check.

### Scientific and production limitations — still open

- [x] Retire GOOD-PCBA from active research and validation because source-specific licensing/attribution terms remain unresolved. Do not run the old confirmatory plan. A future confirmatory study requires a separately reviewed, rights-cleared, untouched dataset.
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


## Historical integration-branch checkpoint — superseded 2026-12-10

- Remediation PR #135 was merged into `audit/rid-five-module-integration-2026-12-09` at `cd5ddf495f505923800775af66b63545553546ce67dbc9c2fb905c77671a7a61`. This advanced parent PR #125 only; it did not merge into `main`.
- The principal integration branch has since advanced with CI fixes and documentation reconciliation. The Python 3.10 `tomllib` failure on an older commit was fixed with a `tomli` fallback and the conditional development dependency; the exact-head Python 3.10 job passed.
- On integration commit `af9b1a562e1ff9574c4f6b4959d4fc45d9e485ba08e5ec0c758530fdba7b31a`, all six push workflows subsequently completed successfully: Python compatibility, multi-language FLIS, remediation conformance, package build, benchmark/tests (including PyTorch backend), and optional GCN/GAT. The matching pull-request checks also completed successfully.
- Documentation changes to the LKR transaction contract, v1-versus-V2 compatibility boundary, and remediation merge state have been committed to the integration branch. A fresh Actions wave was queued for those exact changes. Always use the newest Actions run associated with the current PR head; never substitute a green run from an earlier SHA.
- Parent PR #125 and remediation PR #135 are merged. PR #128 was closed without merging; its release-safety intent was replaced by the merged non-publishing validation workflow and the separate guarded publisher prepared in PR #144. `main` does not contain the V2 publisher until PR #144 is merged.
- No branch-protection mutation, merge into `main`, stable tag, GitHub Release, TestPyPI upload, or PyPI publication was performed.


### Inspected exact-head artifacts (commit `af9b1a5...`)

**Unpublished package candidate — build artifact inspected**

- Package workflow: [run 48395150483](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48395150483); artifact `ridpy-package-build` (ID `16328549557`, archive SHA-256 `66244f39db34af9ee87ae6d156cd2024ea67fd90bec9e36d8b9f3113dba92d37`).
- Wheel: `ridpy-2.0.0a1-py3-none-any.whl`, 141,690 bytes, SHA-256 `47b8707b1dd4ebe020d28b2252c33add3251bc01bcc8fe5977c4a35c8441c1f8`.
- Source distribution: `ridpy-2.0.0a1.tar.gz`, 394,040 bytes, SHA-256 `b1fdeac0fdcaf66fd73f31357375c3ad6325f74a4eab10591f87ea754ed203a6`.
- Inspected wheel metadata: name/version `ridpy==2.0.0a1`, Python `>=3.10`, exact `rfc8785==0.1.4`; extras are `dev`, `structural`, `gnn`, `nn`, and `torch`. No `ogb` extra exists.
- The wheel has 63 members, includes FLIS v2 and LKR, and contains no GOOD-PCBA/OGB adapter modules. The sdist contains historical research documentation only for those retired dataset names; no dataset adapter modules or data archives were found. CI passed isolated wheel installation and clean CPU installation with GNN extras.

**Supply-chain audit — reports inspected**

- Audit workflow: [run 48395150172](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48395150172); artifact `rid-v2-supply-chain-audit` (ID `16331845199`, archive SHA-256 `45649082ae12139b063277c3e11af2a89324df99c729ccd75387b1f43349871f`).
- Python: pip-audit exit code 0; CycloneDX SBOM has 103 components and zero vulnerability records.
- TypeScript/npm: npm audit exit code 0; zero info/low/moderate/high/critical findings; SBOM has one direct component.
- Rust: cargo audit exit code 0; 14 locked dependencies and zero known advisories.
- This is a clean scan of the recorded CPython 3.11/Linux, npm, and Rust dependency snapshots. It is not a full cross-platform/all-Python-version lock, penetration test, or guarantee against unknown/future vulnerabilities.

**Benchmark artifacts — interpretation retained**

- Benchmark workflow: [run 48395150147](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48395150147). The structural-transfer artifact is a 20-seed synthetic mechanism-isolation experiment: exact FLIS mean validation MSE 0.08303 and planted-pair selection 100%, versus no-change MSE 1.40400. This supports recovery only under the constructed generator; it is not real-world transfer evidence.
- The 20-seed policy benchmark retains negative results: conservative RID often abstains; FLIS has negative mean net utility in most tested synthetic scenarios; no-change is better in stationary/noisy scenarios, while gradient-proxy/random policies can outperform in some shifts. Do not summarize this as a universal RID gain.
- The latest 10-intervention FLIS scaling artifact checks 1,024 exact coalitions and 175 requested low-order interactions. Maximum observed error is 0.002; the constructed face-local bound is 0.002 and the global fallback is 0.1492033. These are analytically certified for the synthetic polynomial only, not arbitrary neural models.
