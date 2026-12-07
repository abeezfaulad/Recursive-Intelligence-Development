# Historical RID 0.3.2a1 release runbook (superseded)

> This is an archived runbook for the unpublished 0.3.2a1 alpha candidate. It is not the current release procedure. RIDPy 1.0.0 has since been tagged and released as experimental research software. Use the current [release checklist](../RELEASE_CHECKLIST.md), [packaging guide](architecture/PACKAGING.md), and [stability status](STABILITY_STATUS.md) instead. Do not follow the old version/tag instructions below for a new release.

## Candidate identity

- Distribution: `ridpy`
- Import namespace: `rid`
- Candidate version: `0.3.2a1`
- Git tag: `v0.3.2a1`
- Release channel: alpha / pre-release
- Previous published RID version: `0.3.1a1`
- License: Apache-2.0

The version is already aligned in `pyproject.toml`, `src/rid/__init__.py`, and
`CITATION.cff` on the current main branch. Do not bump it merely to publish
this candidate. If any release-blocking code change lands after candidate
verification, reassess whether to keep this version or prepare a new alpha.

## Scope of this release

This is a software alpha release of the RID research framework and its
reproducibility/benchmark utilities. It is not a claim that RID is a
production autonomous intelligence system, a completed mathematical theory,
or superior to established AI systems.

GOOD-PCBA support is research infrastructure. The GOOD-PCBA archive, extracted
graphs/tensors, assay data, and other external benchmark datasets must not be
included in the source distribution, wheel, Git tag, or GitHub Release assets.
The dataset-specific licensing and attribution review is separate from the
Apache-2.0 license of RID's own code. Do not redistribute the benchmark data
until its upstream source terms are independently resolved.

## Required gates before tagging

- [ ] Review and merge the open research changes intended for this release:
  - PR #67: GOOD-PCBA source/licensing audit (documentation; not a legal opinion).
  - PR #68: prospective GOOD-PCBA experiment preregistration.
  - PR #69: executable five-arm GOOD-PCBA study infrastructure.
- [ ] Confirm each merged change is present on `main`; do not rely on a PR head
  SHA or a previously built artifact.
- [ ] Re-run and pass all required main-branch workflows on the exact release
  commit, including core tests, package build, optional GNN/OGB extras,
  GOOD-PCBA adapter tests, and benchmark/smoke workflows.
- [ ] Verify `pyproject.toml`, `rid.__version__`, and `CITATION.cff` all say
  `0.3.2a1`.
- [ ] Review `CHANGELOG.md`, README, public API, optional dependencies,
  console scripts, license files, and release notes for consistency.
- [ ] Inspect the built wheel and source distribution. Confirm no datasets,
  secrets, credentials, local paths, private run outputs, or unintended files
  are packaged.
- [ ] Install the built wheel in a clean Python 3.10+ environment and verify
  core imports and documented CLI commands.
- [ ] Install the same wheel with `[gnn]` and `[ogb]` extras in a clean
  supported CPU environment; verify imports and CLI help.
- [ ] Run `twine check dist/*` and archive wheel/sdist SHA-256 checksums.
- [ ] Confirm the GitHub Actions `pypi` environment and Trusted Publisher are
  still configured for this repository and `release.yml`.
- [ ] Obtain the package owner's explicit approval before creating/pushing the
  release tag. Pushing `v0.3.2a1` automatically starts the workflow that
  creates the GitHub Release and publishes to PyPI.

## Release execution

After every gate above is complete and the owner explicitly approves:

```bash
git checkout main
git pull --ff-only
git status --short
# Confirm the exact release commit and aligned version metadata.
git tag -a v0.3.2a1 -m "RID 0.3.2a1"
git push origin v0.3.2a1
```

The tag-triggered `.github/workflows/release.yml` runs tests, checks version
alignment, builds wheel and source distributions, validates metadata, tests a
clean core wheel installation, uploads the artifacts, creates a GitHub
pre-release, and publishes to PyPI through Trusted Publishing. Monitor all
jobs. Do not create a second tag or manually re-upload artifacts to recover a
failed workflow; diagnose the failed job and prepare a corrected release
candidate/tag according to the repository's release policy.

## After publication

- [ ] Verify the GitHub Release points to the intended commit and contains the
  wheel and source distribution.
- [ ] Verify PyPI shows `ridpy==0.3.2a1` and inspect its uploaded files.
- [ ] In a fresh environment, install `ridpy==0.3.2a1`, then verify
  `import rid`, `rid.__version__`, and documented core commands.
- [ ] Install and smoke-check `ridpy[gnn]` and `ridpy[ogb]`.
- [ ] Archive the release commit SHA, workflow run URL, artifact hashes,
  package metadata, and post-release test results.
- [ ] Update `RELEASE_CHECKLIST.md` and the changelog with actual outcomes.

## Research claims that remain out of scope

A successful software release does not complete RID's mathematics or prove
transfer superiority. The GOOD-PCBA 10-seed × 3-budget experiment has not been
run as a confirmatory study; candidate semantics and the RID-state-to-GNN
integration remain research tasks. The official OOD query/test partition must
remain untouched until the preregistered discovery and validation gates are
satisfied. Report negative, null, and inconclusive outcomes as well as positive
ones.
