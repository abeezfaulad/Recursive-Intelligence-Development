# RID Release Checklist

## Current candidate: RID 0.3.2a1

The intended release is the alpha candidate `ridpy==0.3.2a1`. The previous published version is `0.3.1a1`. Candidate metadata is aligned on `main`; no `v0.3.2a1` tag exists and this candidate has not been published.

### Verified on current main

- [x] Tag-triggered build, GitHub Release, and PyPI Trusted Publishing workflow exists.
- [x] Package, import, and citation version metadata are aligned at `0.3.2a1`.
- [x] PRs #69 (study infrastructure) and #70 (release runbook) are merged.
- [x] Push-triggered package build, benchmark/tests, and GOOD-PCBA adapter workflows passed on main commit `d43dc7a73651c093ef429e5cb85b90f0512ce95fa011e2023069b4f54acb3dd7`.
- [x] Downloaded the main-commit package artifact and inspected wheel/sdist member lists and wheel metadata. The wheel is `ridpy-0.3.2a1-py3-none-any.whl`; the sdist is `ridpy-0.3.2a1.tar.gz`. No dataset archive, graph tensor, or obvious secret/environment file was found in either artifact. The sdist includes dataset-assessment documentation only.
- [x] Installed the built wheel in a clean Python 3.13 virtual environment with `--no-deps`; `import rid`, installed version metadata, and `RIDFramework`/`RIDPipeline` exports passed.

### Still required before tagging

- [ ] Complete independent review of scientific claims and security-sensitive code.
- [ ] Review PR #67 (preliminary GOOD-PCBA licensing audit) and PR #68 (prospective experiment preregistration); both remain open drafts. Their merge is not required to claim a software release is research-complete, but their research gates must remain visible and unresolved until reviewed.
- [ ] Verify clean isolated installation of the candidate wheel with both `[gnn]` and `[ogb]` extras, including relevant imports/CLI smoke tests. Main CI passing does not replace this release-artifact check.
- [ ] Run `twine check` on the exact wheel and sdist.
- [ ] Archive artifact SHA-256 checksums, workflow run IDs, and exact main commit.
- [ ] Owner approval before creating and pushing tag `v0.3.2a1`. Pushing the tag triggers GitHub Release and PyPI publication.

See [the 0.3.2a1 release runbook](docs/RELEASE_0_3_2A1.md) for commands, dataset exclusions, and post-publication checks.

## Release boundary

This is an alpha software release, not RID v1.0.0 and not a claim that the mathematical theory or benchmark validation is complete. The GOOD-PCBA confirmatory experiment has not been run; RID's internal relationship state is not yet wired into the GOOD-PCBA GNN forward pass. Do not claim performance superiority or completed transfer guarantees.

GOOD-PCBA source-specific licensing and attribution remain unresolved. Do not redistribute or bundle the dataset archive, extracted graphs, or dataset-derived tensors. The RID Apache-2.0 license applies to RID code, not third-party datasets.

## After publication

- [ ] Verify GitHub Release contains the exact wheel and sdist.
- [ ] Verify PyPI reports `ridpy==0.3.2a1`.
- [ ] Install from public PyPI in a clean environment and run core import and CLI checks.
- [ ] Verify optional extras from the published distribution.
- [ ] Archive release artifacts, checksums, CI runs, commit SHA, and known limitations.
