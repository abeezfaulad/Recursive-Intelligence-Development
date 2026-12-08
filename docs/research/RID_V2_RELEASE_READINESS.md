# RID research v2 release readiness

**Status: release candidate / not yet publishable as a validated result.**  
**Scope:** corrected synthetic-v2 policy simulator, adaptive FLIS, and the optional neural proposal scorer.  
**Important versioning distinction:** “research v2” names this benchmark/protocol generation. It does not by itself mean the Python distribution should be versioned as `2.0.0`. The repository already has a separately versioned software release line; keep research-protocol and package-semver labels distinct.

## What is included

The v2 work is a staged research addition:

1. Conditional few-shot transfer and FLIS selection results (PR #89).
2. Corrected synthetic policy benchmark with matched target-task discovery, validation, and query distributions (PR #91).
3. Observable-cost adaptive FLIS and an optional DeepSets-style neural proposal scorer (PR #92).

The v2 simulator keeps the earlier benchmark outputs as historical artifacts. Runs made before the observable-cost correction must not be pooled with corrected runs.

## Evidence available at candidate preparation

The full synthetic policy run completed 100 seeds per scenario (4,900 policy evaluations). The separate neural run completed 100 training seeds, 40 validation seeds, and 100 held-out test seeds over 100 epochs. A smaller neural smoke run also completed. The detailed source outputs and run artifacts remain the source of truth; this note summarizes rather than replaces them.

Key findings from the neural test summary:

- On the stable/noisy families, the RID neural/adaptive/conservative policies mostly abstained (zero or near-zero coverage), giving zero utility. This is consistent with a conservative gate, but it is not evidence of useful adaptation.
- On major shift, the neural interaction policy had about 9% coverage and mean utility about +0.079; adaptive FLIS had about 11% coverage and mean utility about +0.094. Greedy and risk-adjusted-single had higher reported mean utility (about +0.744 and +0.765 respectively) at full coverage in this simulator. The RID policies did not win this scenario.
- On partial shift, the neural/adaptive policy had about 1% coverage and mean utility about +0.0059; risk-adjusted-single and greedy were about +0.299 and +0.283 at full coverage. FLIS had about +0.042 at 32% coverage and a conditional harmful-admission rate about 21.9%.
- Zero observed harmful admissions among a small number of accepted interventions is not proof of zero risk. Conditional false-admission rates are descriptive finite-run metrics, not calibrated population type-I error rates.
- The current summary does not report the retention-budget violation rate as a distinct metric. This must be added before making a retention-safety claim.

The current neural scorer is trained using simulator-derived targets on separate training episodes (including query means and latent damage/cost). This is a form of privileged synthetic supervision. Test episodes remain held out, but the setup does not yet establish that the model can be trained from only operationally observable outcomes. This limitation must remain explicit until an observable-only training arm is implemented and compared.

## Required before a public v2 release

### Software / repository gates

- [x] Assemble the stacked changes against `main` in dependency order; the integration PR is mergeable with no reported conflicts.
- [x] Run the complete candidate test suite on the combined PR head across Python 3.10, 3.11, 3.12, and 3.13; benchmark and PyTorch jobs passed.
- [x] Package build, wheel metadata checks, isolated wheel install, and GNN/OGB optional-extra install passed. Formatting/lint checks remain to be added or verified.
- [x] Rust workspace tests, TypeScript conformance tests, and npm package dry-run passed on the candidate head. These are initial kernel-level conformance checks, not full RID package parity.
- [ ] Run the synthetic-v2 and neural smoke benchmarks from the built wheel, not only from the source checkout.
- [ ] Archive exact commands, configuration, seeds, environment, commit SHA, and output hashes.
- [ ] Verify no generated benchmark output, private data, or restricted dataset content is accidentally included in the source distribution.
- [ ] Update changelog and release notes with exact scope and limitations.

### Research / benchmark gates

- [ ] Add actual retention-budget violation rate, admission count, and uncertainty intervals to the report.
- [ ] Add matched-safety versions of greedy and risk-adjusted-single so comparisons do not conflate proposal ranking with safety-gate differences.
- [ ] Add paired per-seed utility differences against no-change and risk-adjusted-single, with confidence intervals and predeclared multiplicity handling.
- [ ] Add validation sample-size sensitivity runs (at least 80, 250, 500, and 1,000 observations) without tuning on the final test seeds.
- [ ] Separate proposal ranking quality from the independent admission gate.
- [ ] Add an observable-only neural supervision arm and retain the privileged-supervision arm as an explicitly labelled upper-bound/reference condition.
- [ ] Calibrate the neural uncertainty output on a dedicated calibration partition; do not treat its current predicted standard deviation as a confidence interval.
- [ ] Report risk–coverage curves and uncertainty for the admitted subset. Do not claim zero risk from a small accepted sample.
- [ ] Preserve the current baseline results unchanged; use fresh seeds for any tuned/confirmatory comparison.

### Publication / claim gates

- [ ] Keep the release described as an exploratory synthetic research prototype unless real-data confirmatory evidence is completed.
- [ ] Do not claim superiority over PyTorch, TensorFlow, GNNs, Transformers, or general AI systems.
- [ ] Keep conditional theorems labelled as conditional; they do not certify the current neural/GNN implementation.
- [ ] Obtain independent mathematical review before describing the theorems as independently verified.
- [ ] Include negative and null results in the public report.

## Recommended release label

Use a release title such as **RID Research v2 — corrected synthetic benchmark and adaptive FLIS (experimental)**. Keep the Python package version on its own semantic-versioning track. If the software API is backward-compatible, a minor release may be more appropriate than a major release; make that decision only after the final API diff is reviewed.

## Release decision

At this stage, the evidence supports publishing a transparent **experimental research release candidate** after software CI and package checks pass. It does not support calling RID a validated learning architecture or claiming a measured general advantage. The benchmark gaps above are blockers for stronger scientific claims, not reasons to hide the current results.


## Candidate CI record

Candidate head `f89bc76f8f762dcfced9d6f4cf3aa9b7cd378f5e8d90fdf9fd3f8f51c24ac811` passed all eight associated GitHub Actions workflows: multi-language core, Python compatibility, optional GCN/GAT lab, OGB MolHIV workflow, package build, GOOD-PCBA CPU smoke, benchmark/tests, and GOOD-PCBA adapter tests. The PR is still a draft and has not been merged or published. This CI result validates the candidate software workflows only; it does not close the scientific research gates above.
