# GNN lab experiment workspace

The executable synthetic GCN/GAT few-shot harness lives in
src/rid/benchmarks/gnn_lab/.

Run from the repository root:

~~~bash
python -m pip install -e ".[gnn]"
python -m rid.benchmarks.gnn_lab.synthetic --seeds 3 --epochs 20 --output-dir experiments/gnn-lab/runs
~~~

Generated run files are intentionally not committed automatically. Archive
runs.json, summary.json, the git commit SHA, package versions, hardware,
and exact CLI configuration for each research run.

See docs/research/gnn-gat-lab-protocol.md before treating any result as evidence.
The default task generator is synthetic.


## Initial CI smoke snapshot (2 seeds, 3 epochs)

The first successful optional-workflow smoke run completed 2 GCN episodes and
2 GAT episodes on CPU. The RID gate abstained in all four episodes, so the
selected model remained the fixed baseline:

| Architecture | Baseline query accuracy | RID query accuracy | RID commit rate |
|---|---:|---:|---:|
| GCN | 0.8125 | 0.8125 | 0% |
| GAT | 0.9479 | 0.9479 | 0% |

This is a pipeline smoke result, not a useful performance estimate. With no
accepted structural changes, the zero paired difference is expected and does
not indicate that RID matches or beats the baselines. The small sample and
short training schedule are not suitable for scientific inference. The run
artifact is retained in GitHub Actions workflow run
https://github.com/abeezfaulad/recursive-intelligence-development/actions/runs/47613511761
.


## Real-data OGB MolHIV smoke report

The first real-data adapter run completed successfully on the official OGB
scaffold split (one seed, one epoch). RID abstained for both GCN and GAT; the
baseline and RID test scores were identical. The official OGB test split has
now been exposed to a development smoke run and is not an untouched
confirmatory test for future claims.

See [the full smoke report](ogb-molhiv-smoke-report.md) and the archived
[GitHub Actions run](https://github.com/abeezfaulad/recursive-intelligence-development/actions/runs/47614212983).
