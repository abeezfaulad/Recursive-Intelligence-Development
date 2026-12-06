# RID preliminary originality and prior-art audit

**Date:** 2026-12-06  
**Scope:** targeted public-literature search; not a systematic review, patent
search, or independent novelty opinion.  
**Conclusion:** RID's current mathematics is primarily a composition of
established methods. A potentially distinctive contribution could lie in a
specific, validated structural-evolution policy and its measured future-task
benefit, but that contribution is not yet demonstrated.

## 1. Executive finding

RID should not currently be described as a new mathematical foundation,
a new interaction transform, a new continual-learning paradigm, or an
autonomous scientific-discovery system.

The present M1–M6 results rely on established mathematical tools:
Boolean-lattice Möbius inversion, Taylor's theorem, operator-norm
perturbation inequalities, strongly convex ridge stability, Bonferroni
bounds, Hoeffding's inequality, telescoping sums, and finite-state
potential arguments. Applying these tools to RID's definitions is useful
formalisation, but it does not make the underlying mathematics new.

The most plausible research hypothesis is narrower:

> A structural-evolution controller that scores combinations of candidate
> knowledge-structure interventions by their measured effect on few-shot
> future-task adaptation, and accepts changes only under predeclared
> retention, uncertainty, cost, and validation constraints, may improve
> future-task learning relative to strong matched controls.

This remains a hypothesis. The current real-data smoke tests do not test
that controller end to end.

## 2. Prior-art map

| RID element | Relevant prior art | Consequence for RID claims |
|---|---|---|
| Exact finite-set FLIS coefficients | Möbius transform and interaction transform of set functions; Shapley interaction indices | The finite-set alternating-sum transform and reconstruction identity are established. Do not claim a new transform. |
| Higher-order interaction attribution | Shapley-Taylor interaction index; Faithful Shapley interaction index (Faith-Shap) | Higher-order interaction attribution and polynomial interaction decompositions are established research areas. RID must specify what its intervention-level estimand does differently. |
| Gradient/Hessian FLIS approximation | Taylor polynomial and derivative-based approximation | The second-order expansion and third-derivative remainder are standard analysis. A valid model-specific uniform third-derivative certificate would be useful engineering/theory, not a new Taylor theorem. |
| Retention-aware structural change | Continual learning, catastrophic-forgetting mitigation, replay, regularisation, parameter isolation, graph continual learning | Preserving old tasks while learning new tasks is a mature research problem. RID needs matched comparisons with representative methods. |
| Graph structural evolution | Lifelong graph learning and continual learning on dynamic graphs, including PI-GNN | Structural/parameter changes for evolving graph tasks predate RID. RID's exact intervention-selection rule needs a direct algorithmic comparison. |
| Few-shot transfer stability | Strong-convexity and ridge-regression perturbation analysis | The current ridge-readout bounds are conditional applications of standard stability arguments, not deep-GNN or population generalisation theorems. |
| Scientific discovery modules | EXHYTE workflow survey; autonomous scientific discovery reviews; systems such as Robin | Exploration, hypothesis generation, testing, evidence feedback, and human oversight are existing system-level themes. Module names alone are not novelty. |
| Cumulative retention ledger | Telescoping risk increments and sequential statistical inference | The arithmetic identity is standard. The meaningful contribution would be validated measurement semantics and valid sequential bounds, neither fully enforced yet. |

## 3. Key references

### Interaction transforms and feature interactions

1. Dieter Denneberg and Michel Grabisch (1999), “Interaction transform of
   set functions over a finite set,” *Information Sciences* 121(1–2),
   149–170. DOI: https://doi.org/10.1016/S0020-0255(99)00099-7
2. Michel Grabisch, Jean-Luc Marichal, and Marc Roubens (2000),
   “Equivalent Representations of Set Functions.”
   https://ikojadin.perso.univ-pau.fr/kappalab/pub/GraMarRouMOR2000.pdf
3. Mukund Sundararajan, Kedar Dhamdhere, and Ashish Agarwal (2020),
   “The Shapley-Taylor Interaction Index,” ICML / PMLR 119, 9259–9268.
   https://proceedings.mlr.press/v119/sundararajan20a.html
4. Che-Ping Tsai, Chih-Kuan Yeh, and Pradeep Ravikumar (2023),
   “Faith-Shap: The Faithful Shapley Interaction Index,” *Journal of
   Machine Learning Research* 24(94), 1–42.
   https://jmlr.org/papers/v24/22-0202.html

### Continual and graph learning

5. Peiyan Zhang et al. (2023), “Continual Learning on Dynamic Graphs via
   Parameter Isolation,” SIGIR 2023, 601–611.
   DOI: https://doi.org/10.1145/3539618.3591652
6. Chen Wang et al. (2022), “Lifelong Graph Learning,” CVPR 2022.
   https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_Lifelong_Graph_Learning_CVPR_2022_paper.pdf
7. Shibhansh Dohare et al. (2024), “Loss of plasticity in deep continual
   learning,” *Nature* 632, 768–774.
   https://www.nature.com/articles/s41586-024-07711-7
8. Qinwen Yang et al. (2026), “Continual learning: A systematic literature
   review,” *Neural Networks* 195, article 108226.
   DOI: https://doi.org/10.1016/j.neunet.2025.108226

### Scientific discovery workflows

9. Md Musaddaqul Hasib et al. (2026), “Unifying AI-assisted scientific
   discovery around exploration, hypothesis generation, and testing,”
   *Patterns* 7(10), article 101660.
   DOI: https://doi.org/10.1016/j.patter.2026.101660
10. Stefan Kramer et al. (2026), “Automated Scientific Discovery: From
    Equation Discovery to Autonomous Discovery Systems,” *Machine Learning*
    115, article 109.
    DOI: https://doi.org/10.1007/s10994-025-06955-2
11. “A multi-agent system for automating scientific discovery,” *Nature*
    (2026), describing Robin.
    https://www.nature.com/articles/s41586-026-10652-y

## 4. What could still be distinctive

The strongest candidate is not any single module or equation. It is the
specific end-to-end decision problem:

1. Define structural interventions on a typed knowledge representation.
2. Measure each intervention and intervention coalition using future-task
   adaptation outcomes rather than only current training loss.
3. Attribute non-additive effects among interventions using a declared
   finite-set interaction signature.
4. Evaluate old-task damage and intervention cost on fixed protocols.
5. Require independent validation before commit.
6. Account for cumulative retention damage across consecutive model states.
7. Preserve versioned state, provenance, abstention, and rollback.

This combination may be useful, but an integration of known components is
not automatically novel. A credible contribution requires:
- a precise algorithm that differs from existing baselines in more than
  naming or software packaging;
- an explicit account of which component causes any observed gain;
- comparisons against no-change, ordinary adaptation, random, greedy,
  replay/regularisation, graph-continual-learning, and ablation controls;
- multiple independent seeds/tasks and a genuinely untouched confirmatory
  evaluation;
- a literature and code audit that tests the exact mechanism, not only
  high-level keywords.

## 5. Required next research decisions

1. Freeze the target problem: graph-level or node-level tasks, task episode
   construction, support/query split, and the primary future-task estimand.
2. Select representative baselines and equalise their data, compute, and
   tuning budgets.
3. Specify whether FLIS is used as a descriptive diagnostic, a candidate
   ranking signal, or part of the actual decision rule. These are different
   claims.
4. Decide how structural interventions are parameterised and executed. The
   current engine evaluates caller-supplied candidate metadata and does not
   execute arbitrary payloads.
5. Define the retention metric, fixed old-task reference, and valid
   per-update or sequential inference method.
6. Have an independent reviewer check the literature coverage and exact
   algorithmic comparisons.

## 6. Audit limitations and claim policy

This is a targeted search of selected papers and authoritative publication
pages. It does not exhaustively search every database, conference, thesis,
patent, software repository, or unpublished preprint. Absence from this list
is not evidence that a concept is new.

Until a systematic review and confirmatory evaluation are complete, use:

- “experimental structural-intelligence research framework”;
- “proposes a future-task-oriented structural-evolution policy”;
- “uses established finite-set interaction and stability tools.”

Do not use:

- “first-ever” or “world's first”;
- “new mathematical foundation”;
- “proven to outperform existing AI”;
- “novel FLIS transform”;
- “autonomous intelligence.”
