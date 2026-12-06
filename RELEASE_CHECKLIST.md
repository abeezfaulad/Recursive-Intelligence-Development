# RELAVECT Release Checklist

## Before a release
- [ ] Review and merge the release-preparation pull request only after required CI checks pass.
- [ ] Confirm package name `relavect` is available on PyPI or choose an available name before publishing.
- [ ] Confirm the project owner controls the PyPI project and configure Trusted Publishing.
- [ ] Optionally configure a separate TestPyPI Trusted Publisher for workflow `test-pypi.yml` and GitHub environment `testpypi`; run the staging workflow before the production release.
- [ ] Configure a GitHub Actions environment named `pypi`; require manual approval.
- [ ] In PyPI Trusted Publishers, register owner `abeezfaulad`, repository `relavect`, workflow `release.yml`, environment `pypi`.
- [ ] Review the package contents, licence, dependency extras, changelog, citation metadata, and README links.
- [ ] Run core tests and package build; inspect both wheel and source distribution.
- [ ] Run the OGB MolHIV workflow and archive results before making any real-data performance claim.
- [ ] Obtain an independent review of scientific claims and security-sensitive code.

## Create a release
1. Update `version` in `pyproject.toml` and `relavect.__version__` together.
2. Update `CHANGELOG.md` and `CITATION.cff`.
3. Merge the reviewed changes to `main`.
4. Create and push an annotated Git tag matching the version, e.g. `v0.3.0a1`.
5. The release workflow builds sdist/wheel, verifies them, creates a GitHub Release, and publishes to PyPI through Trusted Publishing after the `pypi` environment approval.

## After a release
- [ ] Verify the GitHub Release contains source and wheel distributions.
- [ ] Verify the PyPI project page and install from a clean environment.
- [ ] Verify `pip install relavect` and `pip install "relavect[gnn]"` (and `relavect[ogb]` where relevant).
- [ ] Test the documented CLI commands.
- [ ] Archive release artifacts, checksums, CI run, and commit SHA.
- [ ] Record known limitations and any post-release fixes.

## Current release boundary
The 0.3.0a1 version is a pre-release candidate. This repository workflow is prepared but publishing is not complete until the owner configures PyPI Trusted Publishing and pushes a reviewed version tag. Do not publish until the package-name availability check is complete.


The legacy `rid` import namespace and `rid-*` console commands must continue to pass compatibility tests.
