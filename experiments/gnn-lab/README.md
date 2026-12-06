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
