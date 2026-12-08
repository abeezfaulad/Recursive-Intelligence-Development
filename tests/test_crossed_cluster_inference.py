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



def _balanced_class_crossed_rows(effect=-0.03):
    rows = []
    for task in range(6):
        for scaffold in range(30):
            for class_id, offset in (("positive", 0.0005), ("negative", -0.0005)):
                rows.append({
                    "task_id": task,
                    "scaffold_id": scaffold,
                    "class_id": class_id,
                    "difference": (
                        effect
                        + 0.001 * (task - 2.5)
                        + 0.0001 * (scaffold - 14.5)
                        + offset
                    ),
                })
    return rows


def test_class_balanced_crossed_bootstrap_uses_equal_task_class_and_scaffold_weights():
    from rid.benchmarks.crossed_cluster_inference import (
        two_way_class_balanced_pigeonhole_bootstrap,
    )

    rows = _balanced_class_crossed_rows()
    result = two_way_class_balanced_pigeonhole_bootstrap(
        rows, n_resamples=500, seed=19
    )
    assert result["point_estimate"] == pytest.approx(-0.03)
    assert result["task_cluster_count"] == 6
    assert result["scaffold_cluster_count"] == 30
    assert result["observed_task_scaffold_class_cells"] == 360
    assert result["one_sided_upper_confidence_bound"] < 0.0


def test_class_balanced_crossed_bootstrap_rejects_missing_class_for_task():
    from rid.benchmarks.crossed_cluster_inference import (
        two_way_class_balanced_pigeonhole_bootstrap,
    )

    rows = [
        row for row in _balanced_class_crossed_rows()
        if not (row["task_id"] == 0 and row["class_id"] == "negative")
    ]
    with pytest.raises(ValueError, match="both positive and negative"):
        two_way_class_balanced_pigeonhole_bootstrap(rows, n_resamples=100)


def test_class_balanced_crossed_bootstrap_rejects_duplicate_cells():
    from rid.benchmarks.crossed_cluster_inference import (
        two_way_class_balanced_pigeonhole_bootstrap,
    )

    rows = _balanced_class_crossed_rows()
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        two_way_class_balanced_pigeonhole_bootstrap(rows, n_resamples=100)


def test_two_way_cluster_robust_interval_reports_crossed_cluster_sensitivity():
    from rid.benchmarks.crossed_cluster_inference import (
        two_way_class_balanced_cluster_robust_interval,
    )

    rows = _balanced_class_crossed_rows(effect=-0.03)
    result = two_way_class_balanced_cluster_robust_interval(rows)
    assert result["point_estimate"] == pytest.approx(-0.03)
    assert result["task_cluster_count"] == 6
    assert result["scaffold_cluster_count"] == 30
    assert result["task_scaffold_intersection_count"] == 180
    assert result["t_interval"][0] <= result["point_estimate"] <= result["t_interval"][1]
    assert result["standard_error_two_way_cluster_robust"] >= 0


def test_two_way_cluster_robust_interval_handles_sparse_class_cells():
    from rid.benchmarks.crossed_cluster_inference import (
        two_way_class_balanced_cluster_robust_interval,
    )

    rows = [
        row for row in _balanced_class_crossed_rows()
        if not (
            row["task_id"] in (0, 1)
            and row["scaffold_id"] % 3 == 0
            and row["class_id"] == "positive"
        )
    ]
    result = two_way_class_balanced_cluster_robust_interval(rows)
    assert result["observed_task_scaffold_class_cells"] == len(rows)
    assert np.isfinite(result["standard_error_two_way_cluster_robust"])
    assert result["degrees_of_freedom"] == 5


def test_s1_inference_calibration_exercises_mcar_missingness_scenarios():
    from rid.benchmarks.s1_inference_calibration import calibrate

    result = calibrate(
        replicates=50, tasks=6, scaffolds=20,
        missingness=(0.1, 0.3), seed=23,
    )
    assert len(result["results"]) == 2
    assert all(row["valid_replicates"] == 50 for row in result["results"])
    assert all(0.0 <= row["empirical_coverage"] <= 1.0 for row in result["results"])
