# RID Research v2 release checklist

## Release identity
- [x] Preserve RIDPy 1.0.0 as the existing software release.
- [x] Separate the RID Research v2 candidate from the existing v1 tag.
- [x] Document current mathematical claims and assumptions.
- [x] Document the corrected synthetic benchmark and limitations.
- [x] Document the multi-language conformance strategy.
- [ ] Finish observable-only neural training comparison.
- [ ] Add matched-safety baselines and retention-budget violation reporting.
- [ ] Complete risk/coverage calibration on development data.
- [ ] Freeze a preregistered final protocol and untouched test set.
- [ ] Re-run final confirmatory benchmark and archive raw outputs.
- [ ] Complete independent mathematical and experimental review.
- [ ] Verify Python v2 versioning, wheel/sdist, clean installation, metadata, and release workflow.
- [ ] Verify Rust crate tests, docs, license, and crates.io dry-run/package inspection.
- [ ] Verify TypeScript tests, declarations, build, license, and npm package inspection.
- [ ] Publish release notes, artifact hashes, source commit, and reproducibility instructions.
- [ ] Create the v2 tag only after all gates pass.

## Publication gates
A software package can be released with explicitly experimental status if its software tests pass. Scientific claims require separate evidence gates. Passing CI does not validate theorem assumptions or establish empirical superiority.

## Suggested package naming
- Python: ridpy (existing distribution name)
- Rust: rid-core (verify crates.io name availability before publishing)
- TypeScript: @rid-ai/core (verify npm organization and package availability before publishing)

Names are proposals, not availability checks or publication confirmations.

## Wiki publication
These pages are the version-controlled wiki source under docs/wiki. They can be copied into the repository GitHub Wiki or published as a documentation site after maintainer review.
