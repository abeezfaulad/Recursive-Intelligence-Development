"""Deterministic admission-metric and SLO-ingestion hardening tests."""
from types import SimpleNamespace
import time

import pytest

from rid_v3.serving_reliability import ServingMetrics, ServingTrace
from rid_v3.serving_slo import SLOMonitor, SLOPolicy


def make_trace(request_id, finished_at, *, status="success"):
    return ServingTrace(
        request_id=request_id, model_name="m", model_version="1",
        submitted_at=finished_at - 1, started_at=finished_at - 0.5,
        finished_at=finished_at, queue_wait_ms=0.5, service_ms=0.5,
        status=status, error_type=None, batch_size=1,
    )


def test_fast_completion_before_admission_counter_update_keeps_valid_rate():
    metrics = ServingMetrics()
    metrics.begin(1)
    metrics.finish([make_trace("fast", 101.0)])
    # Simulate a worker completing before submit() records its counter.
    metrics.submit(0, submitted_at=100.0)
    snapshot = metrics.snapshot()
    assert snapshot["submitted"] == snapshot["completed"] == 1
    assert snapshot["throughput_requests_per_second"] == 1.0


def test_out_of_order_worker_finishes_keep_latest_completion_timestamp():
    metrics = ServingMetrics()
    metrics.submit(0, submitted_at=10.0)
    metrics.submit(0, submitted_at=11.0)
    metrics.begin(1)
    metrics.finish([make_trace("later", 13.0)])
    metrics.begin(1)
    metrics.finish([make_trace("earlier", 12.0)])
    snapshot = metrics.snapshot()
    assert snapshot["completed"] == 2
    assert snapshot["throughput_requests_per_second"] == pytest.approx(2 / 3)


def test_slo_snapshot_validation_is_atomic():
    monitor = SLOMonitor(SLOPolicy(min_samples=1))
    valid = make_trace("valid", time.monotonic())
    invalid = SimpleNamespace(request_id="bad")
    with pytest.raises(ValueError, match="invalid serving trace"):
        monitor.observe({"traces": (valid, invalid)})
    assert monitor.snapshot()["samples"] == 0


def test_slo_monitor_rejects_future_monotonic_timestamps():
    monitor = SLOMonitor(SLOPolicy(min_samples=1))
    future = make_trace("future", time.monotonic() + 60)
    with pytest.raises(ValueError, match="invalid serving trace"):
        monitor.observe({"traces": (future,)})
    assert monitor.snapshot()["samples"] == 0
