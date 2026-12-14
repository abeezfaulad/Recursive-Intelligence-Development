"""Tests for the reproducible RID v3 managed-memory benchmark."""

import pytest

from benchmarks.rid_v3_memory_budget import run_benchmark


def test_memory_benchmark_reports_allocation_high_water_for_each_workload():
    result = run_benchmark(elements=32, iterations=2, memory_limit_mib=1)

    assert result["benchmark"] == "rid-v3-engine-managed-memory-high-water"
    assert result["configuration"]["elements"] == 32
    assert set(result["results"]) == {
        "persistent_storage",
        "forward_operations",
        "forward_and_backward",
    }

    for workload in result["results"].values():
        assert workload["peak_reserved_bytes_min"] > 0
        assert workload["peak_reserved_bytes_min"] <= workload["peak_reserved_bytes_median"]
        assert workload["peak_reserved_bytes_median"] <= workload["peak_reserved_bytes_max"]
        assert workload["final_temporary_bytes"] == 0
        assert workload["final_pending_bytes"] == 0
        assert workload["peak_reserved_bytes_max"] >= workload["final_total_reserved_bytes"]

    backward = result["results"]["forward_and_backward"]
    assert backward["final_autodiff_bytes"] > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"elements": 0},
        {"iterations": 0},
        {"memory_limit_mib": 0},
        {"elements": True},
        {"iterations": False},
        {"memory_limit_mib": True},
    ],
)
def test_memory_benchmark_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        run_benchmark(**kwargs)
