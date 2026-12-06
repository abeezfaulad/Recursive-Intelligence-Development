# RID Release Checklist

## Before a release
- [ ] Review and merge the release-preparation pull request only after required CI checks pass.
- [ ] Confirm the PyPI distribution name `ridpy` is available and controlled by the project owner.
- [x] Configure PyPI Trusted Publishing for owner `abeezfaulad`, repository `Recursive-Intelligence-Development`, workflow `release.yml`, environment `pypi` (user confirmed).
- [ ] Optionally configure a separate TestPyPI Trusted Publisher for workflow `test-pypi.yml` and GitHub environment `testpypi`.
- [ ] Configure a GitHub Actions environment named `pypi`; require manual approval if desired.
- [x] Review package contents, licence, dependency extras, changelog, citation metadata, and README links.
- [x] Run core tests and package build; inspect both wheel and source distribution (main-branch CI passed; release artifact build runs again on tag).
- [ ] Run the OGB MolHIV workflow and archive results before making any real-data performance claim.
- [ ] Obtain an independent review of scientific claims and security-sensitive code.

## Create a release
1. Update `version` in `pyproject.toml` and `rid.__version__` together.
2. Update `CHANGELOG.md` and `CITATION.cff`.
3. Merge the reviewed changes to `main`.
4. Create and push an annotated Git tag matching the version, e.g. `v0.3.1a1`.
5. The release workflow builds sdist/wheel, verifies them, creates a GitHub Release, and publishes to the `ridpy` PyPI project through Trusted Publishing after the `pypi` environment approval.

## After a release
- [ ] Verify the GitHub Release contains source and wheel distributions.
- [ ] Verify the PyPI project page and install from a clean environment.
- [ ] Verify `pip install ridpy`, `pip install "ridpy[gnn]"`, and `pip install "ridpy[ogb]"` where relevant.
- [ ] Test the documented CLI commands.
- [ ] Archive release artifacts, checksums, CI run, and commit SHA.
- [ ] Record known limitations and any post-release fixes.

## Current release boundary
The previous `relavect 0.3.0a1` release is historical and remains unchanged. RID `0.3.1a1` has not been published. Do not publish until Trusted Publishing configuration, CI checks, and release review are complete.
