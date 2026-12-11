# RIDPy 2.0.0 protected publication runbook

This runbook prepares a manual PyPI upload. It does not authorize publication. Do not create the `v2.0.0` tag or run the publisher until every precondition below is verified and the owner explicitly approves the upload.

## 1. GitHub repository protections

In the repository's Settings:

1. Protect `main` with pull requests required, at least one approving review, strict required status checks, administrator enforcement, and no force-push or branch deletion.
2. Create an active tag ruleset matching `refs/tags/v*` that blocks tag updates and deletion, with **no bypass actors**. The publisher rejects rulesets that grant a bypass.
3. Create the Actions secret `RID_PROTECTION_AUDIT_TOKEN` using a fine-grained token with read-only repository administration access. The release workflow uses it only to read branch protection and rulesets.
4. After the exact release commit has passed review and exact-head CI, set the Actions secret `RIDPY_V2_RELEASE_SHA` to that exact 64-character commit SHA. The publisher refuses to proceed unless the annotated `v2.0.0` tag resolves to exactly this SHA; do not set it before the release commit is selected and audited.
5. Create the `pypi` GitHub Actions environment and require a human reviewer for deployments.

The publisher workflow fails closed if branch protection or the release-tag ruleset is absent, or if the `v2.0.0` tag does not point to the exact SHA in `RIDPY_V2_RELEASE_SHA`.

## 2. PyPI Trusted Publishing

In the PyPI `ridpy` project publishing settings, add a Trusted Publisher with:

- Owner: `abeezfaulad`
- Repository: `Recursive-Intelligence-Development`
- Workflow filename: `pypi-publish.yml`
- Environment: `pypi`

Do not add a long-lived PyPI API token to GitHub secrets. The workflow uses GitHub OIDC through the pinned PyPA publisher action.

## 3. Stable release checks

Before tagging:

- Merge the V2 integration and release-preparation PRs.
- Confirm `pyproject.toml`, `rid.__version__`, and `CITATION.cff` all report `2.0.0`.
- Confirm the exact `main` commit has passing required CI.
- Review the release notes, migration guide, SBOM, dependency audit, and limitations.
- Ensure the commit is reachable from protected `main`.

## 4. Create and validate the tag

Only after the above conditions are met, create an annotated tag `v2.0.0` at the exact approved `main` commit. The tag ruleset must prevent updates and deletion.

Run the manual **RID stable release validation (non-publishing)** workflow with `release_tag=v2.0.0`. It builds and validates distributions but does not upload them.

## 5. Publish

Run **Publish RIDPy 2.0.0 to PyPI (manual, protected)** from the `main` branch with `release_tag=v2.0.0`. The build job checks protections, tag ancestry, tests, version alignment, wheel/sdist metadata, and clean wheel installation. The separate `pypi` environment requires human approval before the OIDC upload job can run.

Do not rerun after a successful upload: PyPI versions are immutable. If the upload fails, inspect the logs and verify whether any files were accepted before retrying.

## 6. Post-publication verification

In a clean environment:

```bash
python -m pip install --no-cache-dir "ridpy==2.0.0"
python -c "import rid; assert rid.__version__ == '2.0.0'; print(rid.__version__)"
rid-benchmark --help
rid-freeze-protocol --help
rid-record-run --help
```

Verify the PyPI release files and provenance attestations, record SHA-256 checksums, and create the GitHub Release `v2.0.0` with the exact wheel and source distribution attached.

## 7. Scientific claims

Publishing the software does not pass S1–S6, close general FLIS F-13, or establish superiority. Continue to describe RIDPy 2.0.0 as an experimental research framework unless separate independent evidence supports stronger claims.
