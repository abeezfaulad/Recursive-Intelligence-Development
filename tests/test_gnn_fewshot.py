import numpy as np
import pytest
from rid.benchmarks.gnn_fewshot import make_graph, one_task, run_benchmark


def test_graph_operators_are_symmetric_and_finite():
    ac, ad = make_graph(12, 4, 0.55)
    assert np.all(np.isfinite(ac))
    assert np.all(np.isfinite(ad))
    assert np.allclose(ac, ac.T)
    assert np.allclose(ad, ad.T)


def test_few_shot_parameter_stability_bound_holds():
    result = one_task(5, n=24, features=5, support_size=6,
                      steps=10, alpha=0.02, ridge=0.2, threshold=0.55)
    assert result["parameter_distance"] <= result["finite_step_bound"] + 1e-8


def test_contracting_stability_bound_when_applicable():
    result = one_task(8, n=24, features=5, support_size=6,
                      steps=5, alpha=0.001, ridge=0.2, threshold=0.55)
    if result["contractive_bound_holds"] is not None:
        assert result["contractive_bound_holds"]


def test_benchmark_writes_reproducible_outputs(tmp_path):
    a = run_benchmark(seeds=4, n=20, features=4, support_size=5,
                      steps=5, alpha=0.001, output_dir=tmp_path / "a")
    b = run_benchmark(seeds=4, n=20, features=4, support_size=5,
                      steps=5, alpha=0.001, output_dir=tmp_path / "b")
    assert a == b
    assert (tmp_path / "a" / "runs.csv").exists()
    assert (tmp_path / "a" / "summary.json").exists()


def test_invalid_support_size_rejected(tmp_path):
    with pytest.raises(ValueError, match="invalid benchmark dimensions"):
        run_benchmark(seeds=2, n=10, support_size=10, output_dir=tmp_path)

def test_discrete_teacher_mode_is_supported():
    result = one_task(12, n=20, features=4, support_size=5,
                      steps=5, alpha=0.001, ridge=0.2,
                      threshold=0.55, teacher_mode="discrete")
    assert result["teacher_mode"] == "discrete"
    assert result["finite_step_bound_holds"]


def test_benchmark_balances_teacher_modes(tmp_path):
    result = run_benchmark(seeds=3, n=16, features=3, support_size=4,
                           steps=3, alpha=0.001, output_dir=tmp_path)
    assert result["tasks"] == 6
    assert result["teacher_modes"]["continuous"]["tasks"] == 3
    assert result["teacher_modes"]["discrete"]["tasks"] == 3


def test_query_mse_stability_bound_holds_for_random_finite_inputs():
    from rid.benchmarks.gnn_fewshot import query_mse_stability_bound

    rng = np.random.default_rng(123)
    xc = rng.normal(size=(17, 5))
    xd = xc + 0.03 * rng.normal(size=(17, 5))
    wc = rng.normal(size=5)
    wd = wc + 0.02 * rng.normal(size=5)
    y = rng.normal(size=17)
    result = query_mse_stability_bound(xc, xd, wc, wd, y)
    assert result["bound_holds"]
    assert result["observed_absolute_query_mse_difference"] <= result["query_mse_difference_upper_bound"] + 1e-10


def test_query_mse_stability_bound_rejects_invalid_shapes():
    from rid.benchmarks.gnn_fewshot import query_mse_stability_bound

    with pytest.raises(ValueError, match="identical 2D shapes"):
        query_mse_stability_bound(np.ones((2, 2)), np.ones((3, 2)),
                                  np.ones(2), np.ones(2), np.ones(2))
