# S2 FLIS-selected RID structural-update pilot — 2026-12-08

**Workflow:** [48130995785](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48130995785)  
**Artifact:** #16199671812 (`rid-s2-s6-exploratory-results`)  
**Source commit:** `2538906d93012a9207795809f01a0664bef99fb3217b6b9941abcabcafcc6b09`  
**Validation:** benchmark-and-test and PyTorch backend both completed successfully; test suite passed.  
**Status:** exploratory synthetic pilot; not confirmatory.

## Design

Thirty independently seeded task streams, six tasks per stream, 12 base features, 96 training rows and 256 fixed evaluation rows per task, 60 SGD updates per task, and batch size 48. The generator includes a shared planted interaction x0*x1 plus task-specific linear drift.

The actual RID arm uses four candidate typed relationship additions: (0,1), (2,3), (4,5), and (6,7). It measures all 16 subsets on a discovery/validation split of the first task, computes exact FLIS, chooses the coalition maximizing reconstructed interaction improvement minus a fixed 0.002-per-edge complexity penalty, applies the additions through `StructuralIntervention`/`RIDStructure`, and freezes the selected structure across the stream. A non-relational quadratic control adds the same number of features and standardizes them using training-only moments.

## Main outcomes

| Method | Mean forgetting | Final old-task risk | New-task acquisition risk |
|---|---:|---:|---:|
| Sequential fine-tuning | 1.11471 | 1.58262 | 0.47264 |
| RID FLIS structural update | 1.11470 | 1.24829 | 0.13784 |
| Matched non-relational control | 1.11802 | 1.59849 | 0.48583 |

Paired RID-minus-control task-stream differences (30 seeds; ordinary paired t intervals):

| Metric | Mean difference | 95% interval |
|---|---:|---:|
| Forgetting | −0.00332 | [−0.04351, +0.03688] |
| Final old-task risk | −0.35020 | [−0.38596, −0.31445] |
| New-task acquisition risk | −0.34799 | [−0.36112, −0.33486] |

Against sequential fine-tuning, RID structural update changed forgetting by −0.0000002 (95% paired interval [−0.03535, +0.03535]), while final old-task risk changed by −0.33433 [−0.36556, −0.30310] and acquisition risk by −0.33480 [−0.34670, −0.32290].

FLIS selected relationship (0,1) in 28/30 streams; it also selected (2,3) in two streams. Added feature counts were matched exactly between RID and the non-relational control (one feature in 28 streams, three features in two streams).

## Interpretation and decision

The structure helps the learner represent the deliberately planted shared interaction: acquisition risk and final old-task risk improve markedly relative to both fine-tuning and the matched non-relational feature control. **However, the forgetting metric does not improve.** The current arm therefore demonstrates a synthetic representation/acquisition benefit, not a knowledge-retention benefit. S2 is **NOT PASSED**.

The matched-control comparison is still limited: feature count is matched, and control moments are estimated on training data only, but runtime/FLOPs, optimization geometry, and inductive bias are not matched. Ordinary paired t intervals treat seed-level streams as independent; they are exploratory and do not substitute for a preregistered analysis.

## Next experiment

A retention-focused extension now adds two matched arms: RID structure plus relation-weighted replay, and the matched non-relational representation plus the same replay algorithm. Both use the same 80-example memory cap. This tests whether the structural representation contributes to retention when paired with replay. The structure is still selected once and frozen; online graph revision and independent real continual-learning datasets remain required before a scientific S2 claim.

No confirmatory task identities from S1 were used. No claim is made about real-world continual learning or superiority over general-purpose AI frameworks.


## Retention-focused relation-replay extension — run 48131417254

The follow-up run added two matched arms: RID FLIS structure plus relation-weighted replay, and the feature-count-matched non-relational control plus the same relation-weighted replay. Both used the same 80-example memory cap. Workflow [48131417254](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48131417254) completed successfully; benchmark-and-test and PyTorch backend both passed. Artifact #16198179392.

| Method | Mean forgetting | Final old-task risk | New-task acquisition risk |
|---|---:|---:|---:|
| RID FLIS structural update + relation-weighted replay | 1.11009 | 1.24439 | 0.13830 |
| Matched non-relational control + relation-weighted replay | 1.12974 | 1.60954 | 0.48489 |

Paired RID-replay minus matched-control-replay differences across 30 seeds:
- Forgetting: **−0.01965**, 95% interval **[−0.05904, +0.01975]** — crosses zero.
- Final old-task risk: **−0.36515**, 95% interval **[−0.39998, −0.33033]**.
- Acquisition risk: **−0.34659**, 95% interval **[−0.35927, −0.33390]**.

Comparing RID+replay directly with RID without replay shows essentially no additional retention benefit: forgetting delta **−0.00462** [−0.01173, +0.00249], final old-task risk delta **−0.00390** [−0.01050, +0.00270], and acquisition-risk delta **+0.00046** [−0.00188, +0.00280]. These are exploratory paired t intervals over independent generated streams.

**Decision remains S2 NOT PASSED.** The relational representation substantially improves the planted-signal prediction and final old-task risk relative to the matched non-relational control, but the forgetting confidence interval still includes zero. Adding relation-weighted replay does not materially improve on RID structure alone. The synthetic task family is designed to contain the exact planted interaction; it is not an independent natural continual-learning benchmark. Online structure revision, real data, and a preregistered retention margin remain required.


## RID-structure plus EWC extension — run 48132000262

The final synthetic retention pilot added diagonal EWC to both the RID structural representation and the matched non-relational representation. Workflow [48132000262](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48132000262) completed successfully; benchmark-and-test and PyTorch backend both passed. Artifact #16201260566.

| Method | Mean forgetting | Final old-task risk | New-task acquisition risk |
|---|---:|---:|---:|
| RID structure + diagonal EWC | 0.79435 | 0.99375 | 0.20832 |
| Matched non-relational + diagonal EWC | 0.78764 | 1.32364 | 0.54525 |

Paired RID-EWC minus matched-control-EWC differences over 30 streams:
- Forgetting: **+0.00671**, 95% interval **[−0.01796, +0.03138]** — no demonstrated retention advantage.
- Final old-task risk: **−0.32989**, 95% interval **[−0.34977, −0.31001]**.
- Acquisition risk: **−0.33692**, 95% interval **[−0.35059, −0.32326]**.

Within the RID representation, adding EWC versus no EWC reduced forgetting by **0.32036** [−0.41543, −0.22528], but increased acquisition risk by **0.07048** [+0.05674, +0.08422]. This reproduces the retention/acquisition tradeoff already observed with EWC. The RID representation substantially reduces the acquisition penalty relative to the matched non-relational EWC arm, but does not reduce forgetting relative to that control.

**Final S2 decision: NOT PASSED.** None of the tested RID structural variants has demonstrated a reliable forgetting reduction over its matched control. The structural representation improves task fit/final old-task risk on the planted synthetic interaction, and it mitigates EWC's acquisition penalty, but the primary retention claim is still unsupported. The complete S2 synthetic pilot suite is now implemented and executed; scientific S2 completion still requires a predeclared practical forgetting margin, independent real continual-learning datasets, online graph revisions, and compute/capacity-matched comparisons. The EWC coefficient was fixed rather than discovery-tuned, so these results are exploratory.


## Real-data domain-incremental pilot — first execution audited, comparison invalidated

The first 10-seed execution on scikit-learn's handwritten-digits dataset completed in workflow [#48133708058](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48133708058), artifact #16201192449. It used four 90-degree rotations as sequential domains and a stratified held-out image split. The code executed, but **the comparative result is not accepted**: the RID relation features were left on their raw product scale while the non-relational polynomial control was standardized to unit scale. This made the optimization conditions materially different and the control performed implausibly poorly. The apparent RID advantage must not be used as evidence.

The audit found all four candidate pixel edges selected in all ten pilot seeds. That selection stability is descriptive only; the edge set is small and preselected.

### Corrective implementation

The corrected runner now:
- standardizes RID-added relation and interaction features using only the first-domain training partition;
- applies those frozen statistics unchanged to later training domains and held-out query domains;
- standardizes the matched non-relational control from the same first-domain training partition;
- uses the same per-seed minibatch/replay random stream across compared methods;
- reports paired seed-level differences and 95% Student-t intervals for forgetting, final old-domain risk, and acquisition risk;
- writes standards-compliant JSON with unobserved upper-triangle risk cells represented as null.

Corrected workflow [#48134478411](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48134478411) is running the 10-seed, 8-epoch pilot. Its automated test suite passed before the benchmark step. No corrected real-data outcome is claimed until its artifact is audited.

**S2 remains NOT PASSED.** Even if this controlled real-data pilot is favorable, it is not a natural task-incremental benchmark: all four domains are rotations of the same handwritten-digit source dataset, and the structural dictionary is selected once on the first domain and frozen. Independent real continual-learning datasets, online structure revision, and a preregistered retention margin are still needed.


### Second real-data execution also invalidated after code-level audit

The next 10-seed execution, [workflow #48134478411](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48134478411), passed both CI jobs and produced artifact #16201960672. The audit still rejects its comparative results: although feature scaling was corrected, the non-relational channels were built from the first k raw pixel coordinates rather than from the endpoints of the selected RID relationships. Thus the control was not a properly matched ablation of the chosen relational channels. The large apparent performance gap is not accepted as RID evidence.

### Final control correction now in the runner

For each selected relationship (a,b), the non-relational control now creates one channel from the average of the endpoint squares, (x_a² + x_b²)/2, then adds all pairwise products among those k channels. RID creates k relation products and the same k(k−1)/2 pairwise interactions. Both families are standardized using first-domain training statistics only and applied unchanged to later domains and held-out queries. This yields equal augmented feature counts and a much more defensible feature-family control.

The corrected code is in the S2 branch; its next workflow run is pending. The two prior digits artifacts remain archived but are explicitly invalidated for comparative claims. No result from them contributes to an S2 pass decision.


## Corrected handwritten-digits results — 2026-12-09

The final feature-count-matched digits runner completed successfully in workflow [#48137151534](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48137151534), artifact #16201373480. Configuration: 10 split seeds, 8 epochs, four 90-degree rotation domains, support/query split by source image, FLIS structure selected on the first-domain training partition and frozen. The corrected control has exactly the same ten augmented features as RID (four endpoint-square channels plus six pairwise interactions; RID has four relation channels plus six interactions). Both are standardized from first-domain training data only, and methods share the per-seed training random stream.

Primary comparison, RID minus matched non-relational control (negative favors RID):
- Mean forgetting difference: **−0.00120**, paired 95% t interval **[−0.00620, +0.00381]**.
- Final old-domain query-risk difference: **+0.05458**, interval **[+0.04653, +0.06264]**.
- Acquisition-risk difference: **+0.04914**, interval **[+0.04366, +0.05461]**.

The forgetting estimate is close to zero and its interval is nowhere near the frozen −0.02 superiority threshold. RID also has worse final old-domain risk and worse acquisition risk against this matched control. **The handwritten-digits dataset fails the S2 decision rule.**

Additional findings:
- RID+EWC versus matched-control+EWC: forgetting difference **−0.00663** [−0.01107, −0.00219], but acquisition-risk difference **+0.05088** [+0.04547, +0.05630] and final old-domain risk difference **+0.05044** [+0.04279, +0.05810]. This does not meet the −0.02 forgetting margin and worsens acquisition.
- Uniform replay versus fine-tuning reduces forgetting by **−0.01940** [−0.02165, −0.01714], while increasing acquisition risk by **+0.01173** [+0.01077, +0.01269]. This is a replay baseline effect, not evidence for RID structure.
- FLIS selected all four candidate pixel relationships in all ten seeds. This is descriptive stability within this small predeclared candidate set, not proof of general relation discovery.

The digits dataset is still a controlled domain-transformation pilot, not a natural task-incremental benchmark. The second independent dataset, UCI HAR with official held-out subjects, is running in the same workflow after the digits artifact. S2 remains NOT PASSED pending that independent result; the digits outcome cannot be rescued by post hoc tuning.
