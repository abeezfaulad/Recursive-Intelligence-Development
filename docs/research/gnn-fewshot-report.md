# Few-shot GNN stability benchmark report

## Verified execution

- GitHub Actions run: [47612298591](https://github.com/abeezfaulad/recursive-intelligence-development/actions/runs/47612153441)
- Automated tests: **39 passed**.
- Synthetic policy benchmark: **840 evaluations** completed.
- Few-shot graph benchmark: **200 task runs** (100 seeds × 2 balanced teacher modes).
- Result artifact: `rid-benchmark-results`, artifact ID `15972215424`.

## Protocol

A one-layer message-passing model forms node representations as
\(Z=A_{norm}X\), then adapts an L2-regularized linear readout using gradient
descent on a small support-node set. Both graph representations receive the
same support examples, labels, initialization, and query-node split.

- Continuous representation: weighted, symmetrically normalized graph.
- Discrete representation: thresholded and symmetrically normalized graph.
- 40 nodes, 8 input features, 8 support nodes, 20 adaptation steps.
- Ridge coefficient 0.1, step size 0.05, edge threshold 0.55.
- 100 independent seeds for each of two task-generator modes.
- Teacher mode is balanced: 100 tasks generated from the continuous graph and
  100 tasks generated from the discrete graph.

This is a controlled one-layer message-passing experiment with a ridge readout.
It is not a deep GCN/GAT or foundation-model comparison.

## Stability theorem check

| Measure | Result |
|---|---:|
| Mean adapted parameter distance | 0.06277 |
| Mean finite-step theorem upper bound | 0.22424 |
| Finite-step bound violations | **0 / 200** |
| Contractive bound applicable | 200 / 200 |
| Contractive bound violations | **0 / 200** |

The numerical experiment did not find a violation under this benchmark's
assumptions and implementation. This is a consistency check, not a proof; the
mathematical proof and its assumptions are documented separately in
[the theorem audit](few-shot-transfer-theorem.md).

## Query performance: task-generator dependence

The paired difference is continuous query MSE minus discrete query MSE.
Negative values favor continuous propagation; positive values favor discrete
propagation.

| Teacher task mode | Continuous MSE | Discrete MSE | Paired difference | Approx. normal 95% CI |
|---|---:|---:|---:|---:|
| Continuous teacher (100 tasks) | 0.19254 | 0.19558 | -0.00304 | [-0.00546, -0.00063] |
| Discrete teacher (100 tasks) | 0.39799 | 0.37741 | +0.02058 | [+0.01503, +0.02614] |
| Balanced aggregate (200 tasks) | 0.29527 | 0.28650 | +0.00877 | [+0.00533, +0.01221] |

The result reverses by teacher mode: continuous propagation performs better when
the task generator uses the continuous graph; discrete propagation performs
better when the task generator uses the discrete graph. The aggregate favors
the discrete representation in this particular balanced generator. This is
evidence against claiming universal superiority for either representation.

The intervals are approximate normal intervals over independent seeds. They are
not distribution-free and should not be treated as final publication-grade
inference.

## Interpretation

1. The conditional parameter-stability bounds held on all 200 generated tasks.
2. The bounds are conservative in this setting: the mean finite-step bound
   (0.22424) is substantially larger than the mean observed parameter distance
   (0.06277).
3. Query performance depends on which representation generated the task.
   There is no universal winner in this experiment.
4. The experiment validates a narrow mathematical/software pipeline; it does
   not demonstrate that RID improves general few-shot learning.
5. The theorem is a standard perturbation/stability result for regularized
   linear adaptation. It is not claimed as a novel mathematical discovery.

## Limitations and next work

- One-layer message passing and a linear ridge readout only.
- Synthetic graphs and synthetic task generators only.
- No comparison against trained GCN, GAT, GraphSAGE, or non-graph baselines.
- The teacher modes are deliberately balanced and simplified.
- No real-world graph dataset or cross-dataset generalization.
- Normal confidence intervals are approximate.
- No claim of production readiness or overall RID superiority follows.

Next: add deeper GCN/GAT adapters, public graph datasets, multiple graph perturbation
families, non-graph baselines, and pre-registered independent test tasks. Keep
the theorem check separate from claims about task performance.
