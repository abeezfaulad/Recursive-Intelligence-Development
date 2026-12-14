# RID recovered mathematical compendium — follow-up register

**Status:** Integrated research backlog; not a claim that the listed work is complete  
**Source:** *RID Mathematical Foundations — Recovered Research Compendium* (14 December 2026), Parts I–III  
**Repository baseline inspected:** `main` at `a74984f3a1b16809673859466a2969855b3eda36fcabbf6e59bf3617c0d079a8`; V3 architecture branch at `afa19393bb71fa2a3e52c9906346e7500b5e5f206eca6fe6a4f0f11b694a9218`  
**Purpose:** Carry every still-relevant, source-supported follow-up into an actionable backlog without duplicating work already present in the repository or confusing V2 research obligations with V3 engine milestones.

> **Source completeness:** The recovered PDF explicitly says it is not a verified reproduction of the approximately 90 original chat notes. This register incorporates the actionable work recoverable from its 46 pages. It does not claim to reconstruct missing notes.

---

## 1. How to use this register

The compendium contains three different kinds of follow-up, which must remain distinct:

1. **V2 mathematical/software carry-forward:** FLIS definition, approximation, certificates, exact arithmetic, and cross-language conformance.
2. **RID scientific research:** falsification, matched baselines, unseen-task transfer, retention, useful coverage, and replication.
3. **M1–M6 theory closure:** assumptions and theorems that still need model-specific instantiation, calibration, independent review, or implementation verification.

The V3 native engine is a fourth, separate engineering programme. Its tensor/autodiff/kernel work remains governed by the [RID v3 development roadmap](../rid-v3/DEVELOPMENT_ROADMAP.md). A green V3 tensor test suite does not close a V2 FLIS proof obligation or a scientific milestone.

### Status vocabulary

- **Implemented in repository:** code/docs/tests exist for the stated scope. This is not independent review or scientific validation.
- **Partial:** a restricted case is implemented or documented; the general requirement remains open.
- **Open:** no sufficient implementation/evidence was found in the inspected repository snapshot.
- **Gated/deferred:** retain as a requirement, but do not start until its predecessor is satisfied.
- **Historical / superseded:** the PDF records an earlier status that later repository work has changed. Do not re-open it as a fresh task unless a new audit finds a defect.

### Non-negotiable research rules

- Exact finite-set FLIS remains the reference method. Approximate FLIS is optional and must earn its place through error, ranking, decision, and cost evidence.
- A sampled derivative maximum is a diagnostic, not a uniform supremum certificate.
- Keep deterministic Taylor truncation, derivative-estimation error, sampling uncertainty, distribution shift, and floating-point error conceptually separate.
- A certificate is conditional on its stated mathematical domain and assumptions; code accepting a number does not prove that number is a valid supremum.
- Interaction allocation is not causal identification. A measured coalition effect is not a causal mechanism without a valid identification design.
- Keep negative and inconclusive results. Do not claim novelty, universal transfer, convergence, autonomous self-improvement, or superiority without evidence.
- Do not expand backends, languages, datasets, or modules merely to make the project look more complete. Each expansion needs a research or engineering justification.

---

## 2. Reconciliation: work already present and not to be duplicated

The following recommendations appeared as unfinished in the recovered PDF but are already addressed in the inspected repository snapshot:

| PDF follow-up | Current repository evidence | Disposition |
|---|---|---|
| Reject repeated members in raw Python coalition keys | `src/rid/core/flis.py` compares raw member count with the normalized set and rejects duplicates | **Implemented in repository** |
| Reject non-finite exact-FLIS arithmetic results | Python exact FLIS validates losses, improvements, Möbius results, order variance, and Shapley accumulation; Rust and TypeScript also reject non-finite results | **Implemented in repository** |
| Align the exact Python/Rust/TypeScript operational cap | Python, Rust, and TypeScript exact FLIS paths declare a 20-intervention limit | **Implemented in repository** |
| Align Shapley allocation output for exact finite-set FLIS | Python exposes `FLISResult.shapley_values`; Rust and TypeScript return Shapley allocations | **Implemented in repository** |
| Make corner-matching requirement explicit | `docs/mathematics/flis.md` requires the continuous relaxation to reproduce every Boolean coalition corner | **Implemented in documentation** |
| Propagate baseline gradient/Hessian estimation error | `flis_approx.py` accepts gradient and Hessian error bounds and includes them in returned absolute error bounds | **Implemented, with output-separation work still open** |
| Add conservative floating-point widening | FLIS approximation uses outward-step helpers and interval endpoint widening; the affine-logit logistic (M_3) helper uses upward Decimal rounding | **Partial; not an independently reviewed machine-interval proof** |
| Add face-local singleton/pair/triple bounds | `FLIS_FACE_LOCAL_REMAINDER.md` and `flis_approx.py` implement the conditional constants for complete one-, two-, and three-coordinate faces | **Implemented for orders 1–3** |
| Integrate fresh-validation alpha spending into a durable commit path | `RIDFramework.evaluate_and_apply_sequential` and `DURABLE_SEQUENTIAL_VALIDATION_PROTOCOL.md` implement durable local round/source/unit reservation, alpha allocation, and atomic SQLite commit | **Implemented for the documented local SQLite/Hoeffding path; scientific assumptions remain caller obligations** |

The source PDF predates some of these changes. Later repository evidence supersedes those historical “not yet implemented” statements. The implementation does not close independent review, model-specific validity, or scientific outcomes.

---

## 3. Track A — FLIS mathematics, certificates, and implementation

These items carry forward the Part I mathematical audit and the FLIS implementation concerns in Part II.

| ID | Follow-up | Required work and acceptance evidence | Priority / status |
|---|---|---|---|
| FLIS-01 | **Implement the direct higher-order FTC fallback** | Added the direct bound (2^{k-3}M_3) for orders (k\ge3), selects the tighter valid global certificate, retains the older Taylor-sum metric for historical comparison, and tests the full-face four-way domain counterexample. Implementation PR: [#227](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/227). | **CI passed on PR head; independent mathematical review pending** |
| FLIS-02 | **Add full-target-face third-partial certificates** | Added typed full-face coordinate-partial certificates; the declared free-coordinate face must contain the entire target coalition and the derivative triple must lie within that coalition. Strict subfaces are rejected for larger targets. Implementation and domain tests: [#228](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/228). | **CI passed; independent mathematical review pending** |
| FLIS-03 | **Add local-only certification mode** | Added explicit third_derivative_bound=None mode. Every requested subset must be covered by its applicable face-local or typed full-face certificate; a single uncovered subset raises an error without returning a partial result. PR: [#229](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/229). | **CI passed on exact head; independent review pending** |
| FLIS-04 | **Introduce typed, domain-labelled certificate records** | Added public FullFaceThirdDerivativeCertificate with derivative multi-index, complete face coordinates, absolute-coordinate-partial norm, bound value, proof method, provenance, and caller-provided verification state. The verification-state field is metadata, not authenticated review; sampled maxima are not accepted as verified certificates. PR: [#228](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/228). | **CI passed; independent mathematical review pending** |
| FLIS-05 | **Separate error components in result objects** | Added distinct truncation, derivative-estimation, measurement, sampling, distribution-shift, and floating-point enclosure fields; `absolute_error_bounds` / `interval()` remain deterministic for compatibility and exclude sampling uncertainty; `sampling_interval()` adds the caller-supplied statistical radius with explicit confidence/method/provenance. Implementation PR: [#230](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/230). | **CI passed on exact head; independent mathematical review pending** |
| FLIS-06 | **Specify nonsmooth and ReLU treatment at the API boundary** | PR [#231](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/231) adds typed regularity routes for certified smoothing, activation-region partitioning with explicit boundary handling, and caller-supplied nonsmooth theorems. Its verification metadata is still caller-asserted, not independent proof; pointwise/autodiff samples and almost-everywhere derivatives are not uniform certificates. | **Implementation CI passed on exact head; independent mathematical review and model-specific route evidence remain open** |
| FLIS-07 | **Certify useful (M_3) values for concrete learned objectives** | Develop and independently check a model-specific procedure for the actual smooth encoder/adaptation/query-loss pipeline. Candidate routes from the audit: analytic model-specific derivation; layerwise spectral/operator-norm propagation with certified preactivation ranges; interval automatic differentiation with outward rounding and adaptive subdivision; or a justified activation-region partition. The implicit-function route is a candidate for a strongly convex adaptation subproblem, not a certificate for the current GINE pipeline. | **P1 — Open; affine-logit binary logistic is only a restricted case** |
| FLIS-08 | **Measure certificate tightness and construction cost** | Record derivative evaluation, Hessian/third-partial calculation, interval subdivision, certificate generation, model forward/backward passes, and coalition evaluations. A numerically smaller bound is not automatically useful if obtaining it costs more than the exact low-order reference. | **P1 — Open** |
| FLIS-09 | **Benchmark exact low-order FLIS as a separate reference** | Added `compute_low_order_flis` and `LowOrderFLISResult` for exact dividends through order 1–3, using each required coalition corner once; the callback and mapping paths are parity-tested against full exact FLIS. The d=20, q=3 call count is 1,351 versus 1,048,576 for the full evaluator. A benchmark compares exact counts, timing, and shared low-order dividend agreement. PR [#233](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/233). This does not compute omitted higher-order dividends or close the comparative P2/P3 benchmark. | **Implementation CI passed on exact head; independent review and comparative P2/P3 benchmark remain** |
| FLIS-10 | **Test approximation decision quality, not just average numerical error** | Added reusable metrics for absolute/relative error, Spearman correlation, top-candidate agreement, selection regret, interval coverage, useful coverage, and estimated-to-exact call ratio. Integrated rank/regret/call-count checks into the exact low-order benchmark. PR [#237](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/237). The low-order comparison is an exact-reference consistency check; it does not validate P2/P3 ranking on real models. | **Metrics implementation CI passed on exact head; P2/P3 model-level decision benchmark and independent review remain** |
| FLIS-11 | **Test smooth GNN and nonsmooth/ReLU cases separately** | Start with a declared smooth objective and a complete certificate domain. Run ReLU models as a separate nonsmooth study with a stated boundary treatment. Do not pool them under a generic (C^3) assertion. | **P1 — Gated by FLIS-07** |
| FLIS-12 | **Clarify intervention ordering and order sensitivity** | PR [#234](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/234) documents mapping-insertion-order execution, adds a non-commuting scale/shift regression showing order-reversed outcomes, tests reproducibility, and verifies that order variance rejects incomplete permutation sets and accepts only complete n! input. | **Implementation CI passed on exact head; independent review remains** |
| FLIS-13 | **Preserve exact FLIS and audit interaction-index semantics** | Keep raw Möbius/Harsanyi dividends distinct from Shapley allocation and Shapley–Taylor/Shapley interaction indices. Complete an equation- and axiom-level comparison before claiming equivalence or novelty. | **P1 — Open review obligation** |
| FLIS-14 | **Keep exact finite-set semantics and all-corners extension consistent** | The core FLIS guide, approximation module/function docstrings, face-local remainder note, and public API regression now state that the declared continuous extension must satisfy (L(1_C)=L_measured(C)) for every coalition; extension construction and verification remain caller obligations. PR [#238](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/238). | **All four CI workflow groups passed on exact head; broader integration-example audit and independent mathematical review remain** |
| FLIS-15 | **Do not treat (P_3)/higher Taylor order as an automatic upgrade** | Retain cubic Taylor/P3 and higher-order Taylor as experimental alternatives only. Implement only when a valid (M_4) (or higher) can be certified and benchmarked against exact low-order FLIS, direct FTC P2, and the costs of obtaining the derivatives/certificates. | **Gated/deferred** |
| FLIS-16 | **Complete independent proof and implementation review** | Ask an independent mathematician to examine the finite-difference signs, FTC domains, constants, quantifiers, interval enclosure, non-smooth cases, and correspondence between proofs and code. Reviewer must be independent of the derivation and implementation and invited to find counterexamples. | **P0 — Open** |

### Required safety example for higher-order domains

For (L(x)=x_1x_2x_3x_4), the four-way interaction is nonzero. The derivative (partial_{123}L=x_4) is zero on the old three-coordinate face (x_4=0), but has supremum one on the complete four-coordinate face. A certificate measured on the smaller face therefore cannot certify the four-way interaction. This example is a required regression, not an optional illustration.

---

## 4. Track B — Scientific falsification and validation

The compendium recommends one central question and one convincing experiment before expanding horizontally:

> Can higher-order interaction analysis over structural interventions identify changes that improve few-shot adaptation to unseen tasks while maintaining a statistically controlled level of previous-task performance degradation?

This is an empirical question. No software test, synthetic recovery result, conditional theorem, or successful package build answers it.

### B1. S1 confirmatory experiment — critical blocker

| ID | Follow-up | Required work and pass/fail evidence |
|---|---|---|
| EXP-01 | **Select a fresh, rights-cleared task population** | Retire the old GOOD-PCBA confirmatory path: repository records state that its source-specific licensing/attribution terms are unresolved. Do not reuse old task identities or the old holdout. Identify a new independent, lawfully usable task population or record that the study is infeasible. Do not substitute a recycled holdout or synthetic tasks for confirmatory evidence. |
| EXP-02 | **Freeze and independently review the protocol before test access** | Predeclare task/cluster sampling units, support/query separation, the primary estimand, primary baseline, intervention family, candidate-selection rule, budget, retention metric/margin, multiplicity, missing-data handling, exclusion rules, uncertainty method, and practical-effect threshold. An independent reviewer must approve the protocol before confirmatory labels are accessed. |
| EXP-03 | **Repair and validate the experiment runner** | Verify task identity isolation, query-label isolation, common initial state, identical support examples, adaptation steps, intervention execution, matched compute, abstention accounting, and immutable provenance. Include failure-injection and data-leakage tests. |
| EXP-04 | **Run exact FLIS against simple primary controls** | Compare exact FLIS, greedy selection, ordinary adaptation/fine-tuning, and no structural change under identical candidate pools, support/query episodes, adaptation budgets, and compute. Report the unconditional outcomes and abstention coverage. |
| EXP-05 | **Predefine the S1 decision** | Pass only on a reproducible, practically meaningful future-task query improvement with uncertainty supporting the predeclared criterion and no violation of the predeclared retention rule. Otherwise report the negative or inconclusive result without moving the goalposts. |

**Gate:** No confirmatory experiment starts until EXP-01 through EXP-03 are complete and independently reviewed. GOOD-PCBA is not the replacement source. ToxCast is not a shortcut around S1 and remains deferred until the S1 design has passed its gate.

### B2. Mechanism and baseline falsification

| ID | Follow-up | Required work |
|---|---|---|
| EXP-06 | **Factorial representation/selection ablation** | Separate the value of the base GNN, ordinary polynomial features, RID relationship features, FLIS selection, and the interaction between RID representation and FLIS. Include standard GNN; GNN + polynomial features; GNN + RID relationship features; and GNN + RID relationship features + exact FLIS. |
| EXP-07 | **Task-family falsification** | Use additive, pairwise, higher-order, noisy-interaction, irrelevant-candidate, and distribution-shifted task families. Establish whether RID succeeds only when the task generator is designed to match its interaction representation. |
| EXP-08 | **Selection-policy controls** | Include random, greedy, singleton/first-order, exact FLIS, and a Shapley–Taylor-compatible comparison where mathematically appropriate. Keep candidate eligibility and evaluation budgets identical. |
| EXP-09 | **Strong representation and graph baselines** | Match tuning/compute for polynomial models, factorization machines, RBF kernels, GINE, GCN, GAT, and established graph-structure-learning approaches such as discrete structure learning/IDGL. |
| EXP-10 | **Latent-representation invariance** | Apply prediction-preserving hidden-representation transformations (including appropriate rotations) and recompute relationship/intervention rankings. Determine whether rankings are stable or representation-coordinate dependent. Separate predictive usefulness from interpretability claims. |

### B3. Retention, coverage, and efficiency

| ID | Follow-up | Required work |
|---|---|---|
| EXP-11 | **Sequential retention comparison** | Evaluate old-task degradation after every accepted intervention, not only at the end. Compare with EWC, replay, and Learning without Forgetting under matched memory and compute budgets. Use one fixed old-task evaluation distribution and comparable consecutive risk increments. |
| EXP-12 | **Useful-coverage requirement** | Predeclare a minimum useful-coverage threshold. Report coverage, harmful-admission rate, retention violations, and utility together. Reject a policy that appears safe only because it abstains on nearly every candidate. |
| EXP-13 | **Efficiency Pareto curves** | Report quality versus resource use at matched hardware and compute: sample count, adaptation steps, model evaluations, FLOPs or defensible proxies, memory, runtime, and energy where available. Include certificate-construction cost. |
| EXP-14 | **Observable-only neural supervision** | Compare neural proposal/scorer training using only observable information with the privileged simulator-target arm described in the recovered results. Keep the privileged-target results explicitly labelled as such; they do not establish observable-only learning. |
| EXP-15 | **Independent replication and cross-domain validation** | Only after S1 and the mechanism/retention gates pass, replicate on an independently sourced domain with a separately reviewed protocol. Do not start a second dataset programme merely to add breadth. |

### Essential baseline families from the compendium

The baseline inventory must include, where applicable:

- Few-shot learning: MAML, ordinary fine-tuning, and ridge adaptation.
- Structural selection: random, greedy, and singleton selection.
- Interaction methods: exact FLIS, first-order-only analysis, and a mathematically compatible Shapley–Taylor comparison.
- Feature interactions: polynomial models, factorization machines, and RBF kernels.
- Graph learning: GINE, GCN, GAT, discrete graph structure learning, and IDGL.
- Continual learning: EWC, replay, and Learning without Forgetting.
- Modular learning: Progressive Neural Networks and PackNet.
- Decision controls: no change and risk-adjusted single-intervention selection.

The comparator set must be justified for the exact task and intervention domain. A name in this list is not a substitute for a tuned, reproducible implementation.

---

## 5. Track C — M1–M6 mathematical and deployment closure

The recovered theory is conditional. The remaining work is to show that its assumptions can be certified for the actual system and that the software enforces the required premises.

| ID | Theory area | Remaining obligation | Current disposition |
|---|---|---|---|
| TH-01 | **M1 — Foundations** | Define application-specific admissible schemas, intervention domains, task populations, evaluation units, and semantics; obtain independent review of the definitions/estimands. | **Partial — abstract definitions exist; application-specific and external review remain** |
| TH-02 | **M2 — FLIS approximation** | Produce a valid uniform (M_3) (or domain-labelled face suprema) for a concrete learned objective, with derivative-estimation and numerical errors treated separately. | **Partial — affine-logit binary logistic has a restricted analytic bound; arbitrary nonlinear GNNs, multiclass losses, ReLU boundaries, and baseline derivative errors remain open** |
| TH-03 | **M2 — Truncated FLIS** | Develop an implementable omitted-interaction tail certificate before using low-order dividends as a lower bound on total coalition value. | **Open — no tail certificate** |
| TH-04 | **M3 — Decision calibration** | Establish calibrated, valid uncertainty intervals/ranges on the actual sampling units and target population. Observed samples inside a range do not prove the population is bounded. | **Open — the engine can enforce declared ranges but cannot prove their truth** |
| TH-05 | **M3 — Sequential decisions** | Preserve the durable SQLite sequential path and verify its use in any repeated adaptive commit deployment. Confirm genuinely independent cluster IDs, fresh source identity, evaluator/configuration identity, and range validity. | **Partial — local SQLite/Hoeffding path exists; scientific independence/freshness/population premises remain caller obligations; one-shot APIs do not inherit the sequential guarantee** |
| TH-06 | **M3 — Distribution drift** | Provide a defensible total-variation or other distribution discrepancy bound for the declared reference population, or abstain from claiming drift-adjusted guarantees. | **Open — theorem is conditional; no validated TV estimator/certificate** |
| TH-07 | **M4 — Learned/nonconvex transfer** | Extend the fixed-weight/ridge results to the actual trainable encoder/adaptation procedure. Derive a graph-to-gradient discrepancy bound over the full trajectory region, include stochastic minibatch mismatch, and add a population task-sampling result. | **Open — current conditional ridge and fixed-weight GNN results are narrower** |
| TH-08 | **M5 — Retention and convergence** | Maintain consecutive per-update risk increments against one fixed old-task evaluation protocol. Prove a true monotone potential over reachable states before claiming convergence or finite termination. | **Partial — telescoping identity and retention/versioning mechanisms exist; a verified potential for current evolution does not** |
| TH-09 | **M5 — Rollback boundary** | Test backup/restore and rollback for local state; design transactional or compensating mechanisms for external model weights, files, services, and other side effects. | **Partial — software-state rollback exists; external effects are not universally rolled back** |
| TH-10 | **M6 — Pipeline assume-guarantee** | Map each theorem premise to a concrete deployment check, trusted evidence source, and fail-closed behavior. Test the composed path, not only isolated module functions. | **Open — formal conditional composition exists; not every premise is independently verified by the deployed API** |
| TH-11 | **M1–M6 — Independent review** | Obtain two independent reviews: (1) mathematician for definitions, proofs, derivative/certificate domains, and statistical validity; (2) ML researcher for algorithm, baselines, experimental design, and prior art. Invite counterexamples. | **P0 — Open** |

---

## 6. Track D — Originality, publication, and claim discipline

| ID | Follow-up | Required evidence |
|---|---|---|
| ORIG-01 | **Systematic prior-art audit** | Compare the exact end-to-end algorithm, definitions, assumptions, and guarantees against Harsanyi/Möbius interaction decompositions, Shapley interaction and Shapley–Taylor indices, feature interaction methods, factorization machines, graph structure learning/rewiring, meta-learning, continual graph learning, safe policy improvement, and adaptive data analysis. A list of citations alone is insufficient. |
| ORIG-02 | **Separate novelty categories** | Assess conceptual, mathematical, algorithmic, architectural, engineering, and empirical contributions independently. Established mathematics must not be relabelled as RID-invented mathematics. |
| ORIG-03 | **Publication gate** | A software paper, conditional mathematics paper, and empirical learning-method paper have different evidence requirements. The empirical method paper remains blocked on S1–S3 evidence, strong matched baselines, ablations, independent review, and reproduction. |
| ORIG-04 | **Preserve negative findings** | Report the conservative coverage/utility trade-off and all negative or inconclusive results. Do not hide abstention-heavy results or infer a learning benefit from admission safety alone. |

### Claims not authorized by the recovered evidence

Do not claim that RID has invented Möbius inversion or Shapley interaction mathematics; that FLIS is causal attribution; that structural similarity guarantees transfer; that the current engine is guaranteed to converge or autonomously self-improve; that RID universally beats general-purpose AI; or that synthetic interaction recovery proves real-world future-task gains.

---

## 7. Execution order and dependency gates

The register is not a flat checklist. Execute in this order:

1. **Close immediate FLIS correctness gaps:** FLIS-01 through FLIS-05, with special care for full-face certificate domains and strict error separation. Preserve existing APIs until a reviewed compatibility decision exists.
2. **Establish certificate usefulness:** FLIS-07 through FLIS-11. Do not build a general neural certificate verifier before a specific model family and non-vacuous target have been selected.
3. **Prepare S1 before touching confirmatory data:** EXP-01 through EXP-05 and TH-11. A fresh lawful source and independent protocol review are mandatory.
4. **Test the mechanism and retention:** EXP-06 through EXP-14, with negative-result criteria and coverage thresholds frozen in advance.
5. **Close theory/deployment assumptions:** TH-02 through TH-10 with proof, implementation, and independent review evidence.
6. **Cross-domain replication and publication:** EXP-15 and ORIG-01 through ORIG-04 only after the earlier gates justify proceeding.

If a gate fails, stop or narrow the claim. Do not proceed to the next stage simply because the next engineering task is available.

---

## 8. Relationship to RID V3

The recovered PDF primarily audits the RID V2.1 research design and FLIS path. Its open FLIS items must not be silently treated as unfinished V3 tensor-engine code.

V3 continues on its own dependency-ordered path:

- Complete the native numerical, tensor, memory, kernel, and autodiff foundations before NN/transformer work.
- Keep external numerical/ML libraries out of the V3 core runtime.
- Use RID-owned tensors/autodiff for future native model work.
- Revisit FLIS/structural research integration only when the relevant mathematical and empirical interfaces are precise.
- Do not start another language port or a broad neural/backend expansion to compensate for an unvalidated research hypothesis. RID v4 multilingual packages remain a later programme after V3 foundation gates.

The V3 roadmap remains authoritative for V3 engineering sequencing. This register is authoritative for the recovered compendium's mathematical, FLIS, and scientific follow-ups. The PDF's suggestion to extend Rust/TypeScript to the full five-module contract is carried forward as a V4 multilingual-package objective, not an immediate V3 task.

---

## 9. Source traceability

The register is derived from the recovered 46-page PDF:

- **Part I, pages 3–15:** FLIS proof audit, direct higher-order FTC bound, higher-order domain caveat, derivative-supremum routes, numerical-safety findings, recommended P0/P1/P2 actions, and independent-review status.
- **Part II, pages 16–33:** originality boundaries, five proposed mathematical obligations, implementation needs, baselines, falsification tests, redesign decisions, ranked research priorities, and independent review recommendations.
- **Part III, pages 35–46:** M1–M6 definitions and conditional theory, sequential validation, retention/potential limits, five-module contract, synthetic evidence, and the seven-item research roadmap.

The source PDF's Part III records the sequential helper as not yet integrated. The later repository document `docs/mathematics/DURABLE_SEQUENTIAL_VALIDATION_PROTOCOL.md` supersedes that historical status for the local SQLite/Hoeffding path. The source PDF's GOOD-PCBA recommendation is also superseded by the later repository decision to retire that confirmatory path because its source-specific licensing/attribution terms remain unresolved.

**Review state:** this is an integration register derived from the recovered source and current repository inspection. It is not independent mathematical review, an external literature review, a new theorem, or evidence that the scientific hypothesis has passed.
