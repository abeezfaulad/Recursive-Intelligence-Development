# RELAVECT Benchmark and Robustness Laboratory

## Status

The first executable synthetic benchmark harness is available at
`src/rid/benchmarks/synthetic.py`. It compares decision policies under
controlled, reproducible task distributions. It is **not** a benchmark of
production AI models and cannot establish that RELAVECT outperforms existing systems.

## Policies compared

- **No-change:** retain the current structure.
- **Random:** choose a random candidate intervention or pair.
- **Greedy:** choose the single intervention with the highest support-set mean gain.
- **Gradient proxy:** estimate a linear response gradient from support-task features
  and rewards, then choose the single intervention with the largest gradient norm.
  This is a transparent linear proxy, not autodiff through a neural model.
- **FLIS:** estimate pairwise interaction from joint and singleton support
  evaluations, then choose the best pair.
- **RELAVECT conservative proxy:** split support tasks into discovery and validation
  subsets; select one candidate on discovery data using estimated net utility,
  then validate that single preselected candidate on untouched validation data.
  This avoids repeated candidate testing on the validation subset.

The RELAVECT policy is explicitly a **proxy**. In this synthetic environment,
retention damage is known by construction; a real system must estimate it from
held-out old-task data and quantify its uncertainty. The gradient proxy is not
a neural-network gradient implementation.

## Scenario families

1. Gaussian task features.
2. Heavy-tailed Student-t-like features.
3. Skewed exponential features.
4. Correlated task features.
5. Higher observation noise.
6. Partial future-distribution shift.
7. Major future-distribution shift.

All policies in a given scenario/seed use the same generated world and
identical support and query task instances. Query tasks are generated separately
from support tasks and are not used to select the action.

## Metrics

- Mean future-task gain.
- Mean old-task damage (synthetic known retention cost).
- Net utility = future gain - retention weight × old-task damage - action cost.
- False-admission rate: fraction of runs where a policy changed structure but
  realized mean query gain was non-positive.
- Number of selected interventions and pair-selection rate.
- Across-seed standard error for future gain and net utility.

The report uses means and standard errors across independent seeds. For
publication-grade claims, add paired confidence intervals, task-level
cluster-aware uncertainty where tasks are dependent, pre-registered test seeds,
and multiple-comparison correction. Do not treat correlated task rows as
independent replicates.

## Run

From the repository root:

~~~bash
python -m pip install -e ".[dev]"
python -m rid.benchmarks.synthetic --seeds 20
pytest -q
~~~

Optional smaller smoke run:

~~~bash
python -m rid.benchmarks.synthetic --seeds 3 --support-tasks 30 --query-tasks 60
~~~

Outputs are written to `benchmark-results/`:

- `runs.csv`: one row per scenario, seed, and policy.
- `summary.csv`: aggregate policy metrics per scenario.
- `results.json`: machine-readable results and the exact run configuration.

## Interpretation and limitations

- This is a synthetic decision-policy benchmark, not a comparison against
  TensorFlow, PyTorch, other AI frameworks, or trained foundation models.
- The task generator is intentionally transparent and simplified.
- A support-selected policy can overfit support tasks; held-out query tasks
  expose some of that risk but do not represent every real deployment.
- Distribution-shift scenarios use feature mean shifts; they do not cover all
  forms of non-stationarity.
- Retention cost is known in the simulator, unlike real systems.
- The confidence bound is a simple normal-approximation lower bound. Heavy tails
  and dependence can invalidate its nominal coverage. The validation split
  reduces selection leakage but does not make the bound distribution-free.
  Treat the RELAVECT gate as an experimental policy, not a validated safety guarantee.
- The benchmark does not yet test discovery recall, calibration, runtime scaling,
  or full module autonomy.
- No performance result is asserted until the harness is run and outputs are
  reviewed. Failed runs and negative results must be retained and reported.


## Few-shot GNN stability benchmark

A second benchmark exercises a one-layer message-passing computation (`Z = A_norm @ X`) with a ridge-adapted linear readout. It compares weighted continuous graph propagation and thresholded discrete propagation on paired synthetic tasks and support/query node splits. The teacher task generator is balanced: half the tasks use the continuous graph and half use the discrete graph, so the benchmark does not assume in advance that either representation is always correct.

Run it with:

~~~bash
python -m rid.benchmarks.gnn_fewshot --seeds 100
~~~

It records graph/operator mismatch, support-feature mismatch, adapted parameter distance, the finite-step theorem bound, whether that bound holds per task, continuous/discrete query MSE, and paired query-MSE differences with approximate normal 95% intervals overall and by teacher type. This paired interval is descriptive; use robust inference and independent test generators for publication claims.

This is a one-layer message-passing model with a ridge readout—not a deep GCN/GAT comparison. It tests a narrow stability theorem and does not by itself show that RELAVECT improves future-task learning.


## Optional deep GCN/GAT few-shot laboratory

A separate optional package provides two-layer GCN and GAT graph classifiers
using PyTorch Geometric. It tests a bounded edge-thinning intervention through
the RELAVECT two-stage discovery/validation API. Support, discovery, validation,
retention-discovery, retention-validation, and final-query graphs are generated
from separate seed ranges. The final query set is not passed to the RELAVECT gate.

Install and run:

~~~bash
python -m pip install -e ".[gnn]"
python -m rid.benchmarks.gnn_lab.synthetic --seeds 3 --epochs 20
~~~

This is a synthetic software/protocol smoke harness. It does not evaluate
Cora, CiteSeer, PubMed, MUTAG, PROTEINS, NCI1, ogbn-arxiv, or any other real
dataset. See docs/research/gnn-gat-lab-protocol.md for the staged real-data
protocol and evidence requirements. The optional GitHub Actions workflow can
be started manually from the Actions tab.


## RID v3 engine-managed memory benchmark

A standard-library benchmark reports the high-water mark of logical payload
bytes reserved by a TensorEngine across three workloads: persistent tensor
storage, forward operations, and forward plus reverse-mode backward. Each
iteration uses a fresh engine, and the report includes the minimum, median, and
maximum peak reservation across iterations.

Run from the repository root:

~~~bash
python -m benchmarks.rid_v3_memory_budget --elements 100000 --iterations 5
~~~

The reported `peak_reserved_bytes` is the `MemoryBudget` high-water mark across
pending and committed logical payload reservations. It is not process RSS and
excludes Python object overhead, allocator metadata/capacity, graph traversal
containers, and caller-owned detached lists. Results are environment-specific;
retain the JSON output and compare workloads only under documented, matched
conditions. No performance or process-memory claim follows from this measurement.
