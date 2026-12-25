"""Tests for Phase 32 rolling-window serving SLO evaluation."""
from types import SimpleNamespace
import time

import pytest

from rid_v3.serving_slo import SLOMonitor, SLOPolicy


def trace(request_id, finished_at, *, latency=1.0, status="success"):
    return SimpleNamespace(
        request_id=request_id,
        finished_at=finished_at,
        queue_wait_ms=latency / 2,
        service_ms=latency / 2,
        status=status,
    )


def test_slo_monitor_reports_healthy_and_deduplicates_snapshots():
    now = time.monotonic()
    monitor = SLOMonitor(SLOPolicy(window_seconds=30, max_p95_latency_ms=10,
                                   max_error_rate=0.1, min_samples=2))
    snapshot = {"traces": (trace("a", now - 1), trace("b", now - 0.5))}
    result = monitor.observe(snapshot)
    assert result["status"] == "healthy"
    assert result["samples"] == 2
    assert result["newly_observed"] == 2
    again = monitor.observe(snapshot)
    assert again["samples"] == 2
    assert again["newly_observed"] == 0


def test_slo_monitor_flags_latency_and_error_budget_violations():
    now = time.monotonic()
    monitor = SLOMonitor(SLOPolicy(window_seconds=30, max_p95_latency_ms=5,
                                   max_error_rate=0.1, min_samples=2))
    result = monitor.observe({"traces": (
        trace("ok", now - 1, latency=2),
        trace("slow-fail", now - 0.5, latency=50, status="error"),
    )})
    assert result["status"] == "degraded"
    assert result["violations"] == ("p95_latency", "error_rate")
    assert result["error_budget_remaining"] == 0.0


def test_slo_monitor_expires_stale_samples_even_when_completion_order_is_unsorted():
    now = time.monotonic()
    monitor = SLOMonitor(SLOPolicy(window_seconds=2, min_samples=1))
    result = monitor.observe({"traces": (
        trace("newer", now - 0.2),
        trace("older", now - 5),
    )})
    assert result["samples"] == 1
    assert result["newly_observed"] == 2


def test_slo_monitor_reports_insufficient_data_and_validates_trace():
    monitor = SLOMonitor(SLOPolicy(min_samples=3))
    assert monitor.observe({"traces": (trace("one", time.monotonic()),)})["status"] == "insufficient_data"
    with pytest.raises(ValueError, match="invalid serving trace"):
        monitor.observe({"traces": (SimpleNamespace(request_id="bad"),)})


@pytest.mark.parametrize("kwargs", [
    {"window_seconds": 0},
    {"max_p95_latency_ms": float("nan")},
    {"max_error_rate": 1.1},
    {"min_throughput_per_second": -1},
    {"min_samples": 0},
])
def test_slo_policy_rejects_invalid_thresholds(kwargs):
    with pytest.raises(ValueError):
        SLOPolicy(**kwargs)
