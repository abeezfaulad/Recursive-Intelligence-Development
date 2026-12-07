# RID Release Checklist

## Current candidate: RID 0.3.2a1

The current intended release is the alpha candidate `ridpy==0.3.2a1`.
The previous published RID version is `0.3.1a1`. Version metadata is already
aligned on `main`; the candidate has not been tagged or published.

- [x] Confirm the tag-triggered build/GitHub Release/PyPI Trusted Publishing workflow exists.
- [x] Confirm current main has the release candidate version in package, import, and citation metadata.
- [x] Confirm the latest PR #69 head commit passed all six CI workflows (commit `119dba4e`; this is PR-head CI, not main-branch release verification).
- [ ] Review and merge intended changes in PRs #67, #68, and #69.
- [ ] Re-run all required CI on the exact final main commit after those merges.
- [ ] Inspect final wheel and sdist and verify optional `[gnn]` and `[ogb]` installs.
- [ ] Owner approval before creating tag `v0.3.2a1`; pushing this tag triggers automatic GitHub Release and PyPI publication.

See [the 0.3.2a1 release runbook](docs/RELEASE_0_3_2A1.md) for exact gates,
commands, dataset exclusions, and post-publication verification.


## Before a release
- [x] Review and merge the release-preparation pull request after required CI checks passed.
- [x] Confirm the PyPI distribution name `ridpy` and publish through the configured owner-controlled Trusted Publisher.
- [x] Configure PyPI Trusted Publishing for owner `abeezfaulad`, repository `Recursive-Intelligence-Development`, workflow `release.yml`, environment `pypi` (user confirmed).
- [ ] Optionally configure a separate TestPyPI Trusted Publisher for workflow `test-pypi.yml` and GitHub environment `testpypi`.
- [x] Configure the GitHub Actions environment named `pypi`.
- [x] Review package contents, licence, dependency extras, changelog, citation metadata, and README links.
- [x] Run core tests and package build; inspect both wheel and source distribution (main-branch CI passed; release artifact build runs again on tag).
- [x] Run and archive the OGB MolHIV one-seed/one-epoch pipeline smoke test; it is not confirmatory performance evidence.
- [ ] Obtain an independent review of scientific claims and security-sensitive code.

## Create a release
1. Update `version` in `pyproject.toml` and `rid.__version__` together.
2. Update `CHANGELOG.md` and `CITATION.cff`.
3. Merge the reviewed changes to `main`.
4. Create and push an annotated Git tag matching the version, e.g. `v0.3.1a1`.
5. The release workflow builds sdist/wheel, verifies them, creates a GitHub Release, and publishes to the `ridpy` PyPI project through Trusted Publishing after the `pypi` environment approval.

## After a release
- [x] Verify the GitHub Release contains source and wheel distributions.
- [x] PyPI Trusted Publishing job completed successfully for `ridpy==0.3.1a1`.
- [x] Run the [clean public PyPI installation workflow](.github/workflows/pypi-clean-install.yml): `ridpy==0.3.1a1` installed in an isolated Python 3.11 virtual environment; core import and `rid-benchmark --help` passed.
- [x] Verify public PyPI `ridpy[ogb]` extra in an isolated Python 3.11 CPU environment (workflow run 47642681350).
- [ ] Rebuild the release candidate from current `main` and verify the wheel installs cleanly with `ridpy[gnn]` and `ridpy[ogb]`. The published 0.3.1a1 GNN extra lacks `scikit-learn`; the 0.3.2a1 metadata includes it, and PR #64 adds the few-shot adaptation helpers after the initial candidate-preparation PR. PR #64's six CI workflows passed, but a fresh release artifact and isolated-extra check are still required.
- [x] Verify the published core CLI (`rid-benchmark --help`); optional-extra CLI checks remain pending.
- [ ] Archive release artifacts, checksums, CI run, and commit SHA.
- [ ] Record known limitations and any post-release fixes.

## Current release boundary
The previous `relavect 0.3.0a1` release is historical and remains unchanged.
RID `0.3.1a1` is the currently published PyPI release. The `0.3.2a1` alpha
candidate was merged by PR #30, but has not been tagged or published. PR #64
subsequently added model-agnostic GOOD-PCBA few-shot adaptation utilities to
`main`; therefore the release wheel must be rebuilt and its optional extras
retested from the current commit rather than reusing an earlier candidate
artifact. `0.3.2a1` is an alpha research release, not RID v1.0.0. Do not publish
until all CI and optional-extra checks pass and the owner approves.
