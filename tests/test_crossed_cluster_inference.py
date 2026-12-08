import numpy as np
import pytest

from rid.benchmarks.crossed_cluster_inference import two_way_pigeonhole_bootstrap


def _balanced_crossed_rows(effect=-0.02):
    rows = []
    for task in range(6):
        for scaffold in range(20):
            rows.append({
                "task_id": task,
                "scaffold_id": scaffold,
                "difference": effect + 0.001 * (task - 2.5) + 0.0001 * (scaffold - 9.5),
            })
    return rows


def test_crossed_bootstrap_estimates_equal_task_equal_scaffold_effect():
    rows = _balanced_crossed_rows()
    result = two_way_pigeonhole_bootstrap(rows, n_resamples=500, seed=7)
    expected = np.mean([
        np.mean([row["difference"] for row in rows if row["task_id"] == task])
        for task in range(6)
    ])
    assert result["point_estimate"] == pytest.approx(expected)
    assert result["task_cluster_count"] == 6
    assert result["scaffold_cluster_count"] == 20
    assert result["observed_task_scaffold_cells"] == 120
    assert result["one_sided_upper_confidence_bound"] < 0.0


def test_crossed_bootstrap_is_reproducible():
    rows = _balanced_crossed_rows()
    first = two_way_pigeonhole_bootstrap(rows, n_resamples=300, seed=17)
    second = two_way_pigeonhole_bootstrap(rows, n_resamples=300, seed=17)
    assert first["point_estimate"] == second["point_estimate"]
    assert first["two_sided_percentile_interval"] == second["two_sided_percentile_interval"]


def test_crossed_bootstrap_rejects_duplicate_task_scaffold_cells():
    rows = _balanced_crossed_rows()
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        two_way_pigeonhole_bootstrap(rows, n_resamples=100)


def test_crossed_bootstrap_requires_multiple_task_and_scaffold_clusters():
    with pytest.raises(ValueError, match="two task clusters"):
        two_way_pigeonhole_bootstrap(
            [{"task_id": 1, "scaffold_id": 1, "difference": -0.1}],
            n_resamples=100,
        )


def test_crossed_bootstrap_rejects_non_finite_effects():
    rows = _balanced_crossed_rows()
    rows[0]["difference"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        two_way_pigeonhole_bootstrap(rows, n_resamples=100)
