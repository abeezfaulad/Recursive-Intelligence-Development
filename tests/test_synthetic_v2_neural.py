import pytest

torch = pytest.importorskip("torch")

from rid.benchmarks.synthetic_v2 import Config
from rid.benchmarks.synthetic_v2_neural import run_benchmark


def test_neural_benchmark_keeps_test_seeds_separate(tmp_path):
    cfg = Config(discovery_tasks=12, validation_tasks=12, query_tasks=16,
                 old_discovery_tasks=12, old_validation_tasks=12,
                 candidates=3, dimensions=2)
    result = run_benchmark(
        train_seeds=2, validation_seeds=2, test_seeds=2, epochs=2,
        hidden_dim=16, device="cpu", cfg=cfg, scenarios=("gaussian",),
        output_dir=tmp_path,
    )
    assert result["history"]
    assert (tmp_path / "runs.csv").exists()
    assert (tmp_path / "summary.json").exists()
    policies = {row["policy"] for row in result["rows"]}
    assert {"rid_interaction_net", "adaptive_flis", "greedy"} <= policies
    test_seeds = {row["seed"] for row in result["rows"]}
    assert test_seeds == {200000, 200001}
