# RID external multi-AI review protocol

**Purpose:** obtain independent adversarial reviews of RID's mathematical foundation, GINE certificate, FLIS estimator, implementation, and novelty claims. This protocol does not treat AI agreement as proof or as peer review.

**Review target:** the exact immutable commit SHA recorded in the review manifest. Do not review a moving branch.

## 1. Recommended review panel

Use five separate sessions, preferably across at least three unrelated model families/providers. Assign one role per session:

1. **Proof auditor (analysis):** reconstruct each proof from assumptions; check every inequality, constant, quantifier, measurability/integrability condition, and probability statement.
2. **Adversarial mathematician (counterexamples):** try to falsify theorems, especially the few-shot recurrence, FLIS regret, interaction-class risk bound, derivative remainder, ridge adapter bound, and GINE edge certificate.
3. **GNN implementation reviewer (code):** inspect the actual GOOD-PCBA GINE forward pass, PyG GINEConv semantics, categorical edge embeddings, LayerNorm, pooling, RID feature products, and numerical certificate. Independently derive a bound and search for missed paths.
4. **Experimental/statistical auditor (protocol):** inspect the GOOD-PCBA data split, scaffold grouping, test-set isolation, task/cluster sampling, clipped BCE estimand, candidate selection, adaptation fairness, multiplicity, and whether the experiment is executable and scientifically valid.
5. **Originality/literature reviewer (prior art):** search for mathematically and algorithmically close work. Separate established results, engineering integration, and potentially novel RID contributions. Demand evidence for every novelty claim.

A sixth reviewer can act as a **synthesis chair** only after the five first-round reports are frozen. Do not show first-round reviewers one another's reports.

## 2. Freeze and blind the review

Before sending the packet:
- Record the full Git commit SHA, PR URL, review date, and exact list of files.
- Give every reviewer identical source files and the same instructions for the shared scope.
- Keep the five first-round sessions isolated. Do not reveal another reviewer's conclusions, scores, or preferred outcome.
- Ask each reviewer to work from the equations and source, not from the executive summary alone.
- Require exact file paths, line numbers, equation numbers, and counterexamples.
- Ask reviewers to state when they cannot inspect a dependency, reproduce a result, or verify a citation.
- Do not ask the reviewer to "prove RID works" or to make a positive recommendation. Ask whether each stated claim follows.

Different model brands do not guarantee independent reasoning. Prefer distinct model families and providers, and treat all AI reports as fallible automated audits.

## 3. Common packet

Send every reviewer:
- `docs/research/RID_MATHEMATICAL_FOUNDATION_V2.md`
- `docs/research/RID_FEWSHOT_TRANSFER_GUARANTEE.md`
- `docs/research/RID_INTERACTION_IMPROVEMENT_THEOREM.md`
- `docs/research/RID_EVIDENCE_DOSSIER_FOUR_OPEN_ITEMS.md`
- `docs/research/GOODPCBA_EXPERIMENT_DESIGN.md`
- `docs/research/GOODPCBA_EXECUTABLE_STUDY.md`
- `docs/research/GOODPCBA_PAIRED_EPISODE_CALLBACKS.md`
- `src/rid/benchmarks/gnn_lab/goodpcba_gnn.py`
- `src/rid/benchmarks/gnn_lab/goodpcba_gine_certificate_audit.py`
- `src/rid/benchmarks/gnn_lab/goodpcba_preflight.py`
- `src/rid/benchmarks/gnn_lab/goodpcba_loader.py`
- `src/rid/benchmarks/paired_inference.py`
- `src/rid/core/smooth_hessian.py`
- the relevant test files and CI workflow files.

The synthesis chair should also receive the pinned dataset hash, CI run IDs, and audit artifact only after first-round reports are complete.

## 4. Shared prompt (prepend to every role prompt)

> You are an independent adversarial reviewer of a research proposal and implementation called RID. Do not assume the authors' claims are correct. Re-derive the results from the supplied source. Your task is to find errors, missing assumptions, unsupported inferences, leakage risks, implementation mismatches, and prior art.
>
> Do not reward novelty language. Label each statement as (A) established mathematics/literature, (B) a correct derivation under explicit assumptions, (C) an implemented and tested engineering contribution, (D) an empirical finding, or (E) an unverified hypothesis. Do not merge these categories.
>
> For every issue, cite an exact file path and line/equation. State severity: critical (invalidates a theorem or primary experiment), major (requires material correction), moderate (limits scope/reproducibility), or minor (clarity/style). Give a concrete correction or counterexample. If no issue is found, explain what you checked and what you did not check. Never invent a source, test result, or execution.
>
> Return the requested structured report. Be willing to conclude that a claim is unsupported or that the research is not ready. Do not see other reviewers' reports.

## 5. Role-specific prompts

### Reviewer 1 — mathematical proof auditor

> Audit every theorem and corollary in RID_MATHEMATICAL_FOUNDATION_V2.md and its companion theorem documents. Reconstruct the proof line by line. Check:
> 1. Few-shot transfer recurrence and query-risk decomposition, including uniformity over tasks, support sets and invariant regions.
> 2. Strong-convexity/smoothness contraction factor and admissible step-size range.
> 3. Ridge adapter slope/intercept perturbation constants and query squared-loss bound.
> 4. FLIS finite-family argmax regret, Hoeffding radius, independent sampling unit and adaptive selection correction.
> 5. Interaction-feature finite-class excess-risk bound, coefficient-grid approximation error, bounded loss, ERM factor constants and selection/fitting sample separation.
> 6. Repeated-FTC/Möbius derivative identity and the higher-order remainder, including smoothness and full-face derivative bounds.
> 7. GINE edge-perturbation recurrence, LayerNorm Lipschitz constant, embedding bounds, mean-pooling step, multiplicative RID feature bounds and final head operator norm.
>
> For every proof, list each assumption needed but not stated. Re-derive constants independently. Identify any theorem whose statement is stronger than its proof. Give a corrected theorem if possible.

### Reviewer 2 — adversarial mathematician

> Try to break RID's theory. Construct explicit low-dimensional counterexamples for:
> - close graph representations but different support objectives or task distributions;
> - noncontractive or unstable neural adaptation;
> - higher-order interaction with zero pairwise effects;
> - FLIS ranking reversal under estimation noise or unmodelled higher-order dividends;
> - derivative-at-origin approximations that fail without full-domain derivative bounds;
> - parameter-coordinate mismatch;
> - GINE certificate under edge-attribute changes, duplicate edges, changed node features, multiple graphs, dropout, or normalization differences.
>
> Also search for hidden circularity: assumptions that already encode the desired conclusion, bounds depending on held-out outcomes, or candidate selection that reuses validation/test data. Distinguish counterexamples to an unrestricted claim from counterexamples already excluded by explicit assumptions.

### Reviewer 3 — GNN implementation and certificate

> Inspect the source, not just the mathematical description. Verify the exact PyG GINEConv version/API semantics and model forward pass. Independently derive the edge-addition/deletion bound. Check the use of edge projection, self-loop/self-term, degree convention, changed incoming-edge count, LayerNorm Jacobian and affine scale, ReLU, pooling, RID multiplicative features, pairwise products, and final head. Check that code preconditions enforce every assumption. Inspect numerical tests for adversarial cases and test whether the bound covers observed logit drift.
>
> For the real-scaffold audit, assess whether the perturbation is chemically valid (it is explicitly only a topology stress test), whether it is representative, whether the fixed RID probe structure is meaningful, whether model training and data partitions are clean, and whether the bound is tighter than the pairwise triangle bound. Do not call the certificate useful merely because it upper-bounds observed drift.

### Reviewer 4 — experimental/statistical auditor

> Audit GOOD-PCBA as an experiment, not as a software demo. Verify the pinned archive hash, train/discovery/validation scaffold group separation, that the official OOD test is not extracted or inspected, and that no query labels influence candidate selection. Examine the actual candidate semantics: a molecule graph edit can invalidate its original assay label even when chemically sanitizable; the experiment must use a label-preserving internal-state intervention, an independently justified representation-only transformation, or re-derived labels.
>
> Check the five arms (no-change, random, greedy, exact FLIS, first-order FLIS ablation), identical initial model/support/optimizer/compute budgets, discovery and fresh validation gates, abstention accounting, cluster-level independent units, clipped-logit BCE bound, multiplicity, confidence intervals, and power. Decide whether the five-arm study is currently runnable and scientifically frozen. State every blocker; do not lower the bar to make it pass.

### Reviewer 5 — originality and literature audit

> Search the literature independently, including recent preprints. Compare RID's exact definitions, objectives, FLIS/Möbius/Shapley quantities, higher-order interaction representation, gradient/Hessian approximation, graph stability certificate, and few-shot transfer theorem with prior art in cooperative game theory, feature interaction attribution, meta-learning/stability, GNN robustness/stability, graph edit perturbations, and higher-order derivatives.
>
> Produce a claim-by-claim table: RID claim; closest prior work; what is identical; what differs; whether the difference is mathematical, algorithmic, implementation-only, or merely a new combination; confidence and evidence. Explicitly search for the same or equivalent formula under different names. Do not infer novelty from a different acronym. If the evidence is insufficient, label the claim "novelty not established".

## 6. Required report format

Every reviewer returns:

1. **Overall verdict:** reject / major revision / minor revision / conditionally sound within stated assumptions.
2. **Scope inspected:** exact files, equations, code paths, and sources checked.
3. **Critical findings:** issue, location, why it is wrong, counterexample or derivation, required fix.
4. **Major and moderate findings:** same fields.
5. **Theorem audit table:** theorem, assumptions checked, proof status, constant status, limitations.
6. **Implementation audit:** code path, matching mathematical object, missing checks, tests run/not run.
7. **Experimental audit:** split integrity, estimand, sampling unit, leakage, multiplicity, protocol status.
8. **Novelty audit:** claim-by-claim prior-art comparison (for reviewer 5).
9. **Unverified items:** anything the reviewer could not independently establish.
10. **Reproducibility:** commands/environment and exact commit reviewed.
11. **Confidence:** 0–100, with explanation. Confidence is not a probability that RID is correct.

## 7. Synthesis and decision rules

After all five reports are frozen:
- Merge findings into one issue ledger; do not average scores.
- Treat any independently identified critical flaw as open until resolved by a proof, code fix, or explicit claim narrowing.
- For disputed mathematical claims, ask a human mathematician to adjudicate the derivation, not another AI vote.
- For implementation findings, add a regression test reproducing each confirmed bug.
- For statistical findings, revise and freeze the protocol before any new confirmatory run.
- For novelty, require primary-source citations and a precise delta; AI consensus alone cannot establish priority.
- Record disagreements and minority reports; do not hide them.
- Re-run all affected tests and experiments on a new commit. Never reuse an exposed confirmatory holdout to settle a dispute.

### Issue severity

| Severity | Meaning | Release consequence |
|---|---|---|
| Critical | Invalidates a theorem's stated result, certificate, or primary experiment | Block claims and release |
| Major | Material missing assumption, leakage risk, or code/theory mismatch | Block affected claim |
| Moderate | Limits generality, informativeness, or reproducibility | Narrow claim or fix before publication |
| Minor | Presentation, naming, or non-substantive clarity | Track and fix |

## 8. AI review limitations

Multiple AI reviews are useful for finding mistakes and broadening literature search, but:
- they can share training-data blind spots and correlated reasoning;
- they may hallucinate citations or incorrectly certify proofs;
- they do not provide formal verification or peer review;
- model agreement is not a substitute for running code or checking source papers;
- final adjudication of core proofs and publication claims should include a qualified human reviewer.

**Recommended outcome:** AI red-team first, human mathematical/statistical review second, then freeze v2 claims and prepare publication.
