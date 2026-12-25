"""Deterministic reliability and observability tests for Phase 31."""
import threading
import pytest
from rid_v3 import TensorEngine
from rid_v3.model_lifecycle import ModelMetadata
from rid_v3.nn import Module
from rid_v3.serving import ModelRegistry, ServingError, TensorSchema
from rid_v3.serving_reliability import ReliableInferenceServer

class Identity(Module):
    def forward(self, inputs):
        return inputs

class AlwaysFails(Module):
    def forward(self, inputs):
        raise RuntimeError("injected deterministic failure")

def setup(model=None, **kwargs):
    engine = TensorEngine(1024 * 1024)
    registry = ModelRegistry()
    registry.register("test", model or Identity(), ModelMetadata("test", "1.0.0"),
                      engine, TensorSchema((2,), output_shape=(2,)))
    server = ReliableInferenceServer(registry, max_queue_size=8, max_batch_size=1,
                                     batch_window_ms=0, **kwargs)
    return engine, server

def test_structured_traces_metrics_and_health():
    engine, server = setup()
    try:
        assert server.readiness()["ready"]
        for i in range(4):
            assert server.predict("test", engine.tensor([i, 1], (2,))).to_flat_list() == [i, 1]
        metrics = server.metrics_snapshot()
        assert metrics["submitted"] == metrics["completed"] == 4
        assert metrics["failed"] == 0
        assert metrics["throughput_requests_per_second"] > 0
        assert metrics["batches"] >= 1
        assert metrics["batch_efficiency"] >= 1
        assert len(metrics["traces"]) == 4
        assert metrics["traces"][0].request_id.startswith("rid-request-")
        assert metrics["traces"][0].status == "success"
    finally:
        assert server.drain(timeout=2)

def test_backpressure_sheds_before_queue_capacity():
    engine = TensorEngine(1024 * 1024)
    registry = ModelRegistry()
    entered, release = threading.Event(), threading.Event()
    class Slow(Module):
        def forward(self, x):
            entered.set()
            release.wait(2)
            return x
    registry.register("slow", Slow(), ModelMetadata("slow", "1.0.0"), engine,
                      TensorSchema((2,), output_shape=(2,)))
    server = ReliableInferenceServer(registry, max_queue_size=2, max_queue_fraction=0.5,
                                     max_batch_size=1, batch_window_ms=0)
    try:
        first = server.submit("slow", engine.tensor([1, 2], (2,)))
        assert entered.wait(1)
        second = server.submit("slow", engine.tensor([3, 4], (2,)))
        with pytest.raises(ServingError, match="backpressure"):
            server.submit("slow", engine.tensor([5, 6], (2,)))
        assert server.metrics_snapshot()["shed"] == 1
        release.set()
        first.result(timeout=2)
        second.result(timeout=2)
    finally:
        release.set()
        server.close()

def test_failure_budget_opens_and_can_be_reset():
    engine, server = setup(AlwaysFails(), max_consecutive_failures=2)
    try:
        for _ in range(2):
            future = server.submit("test", engine.tensor([1, 2], (2,)))
            with pytest.raises(ServingError, match="inference failed"):
                future.result(timeout=2)
        assert server.health()["failure_budget_open"]
        assert not server.readiness()["ready"]
        with pytest.raises(ServingError, match="budget exhausted"):
            server.submit("test", engine.tensor([1, 2], (2,)))
        server.reset_failure_budget()
        assert server.readiness()["ready"]
    finally:
        server.close()

def test_managed_memory_pressure_sheds_and_drain_is_terminal():
    engine, server = setup(min_memory_available_fraction=0.99999)
    try:
        reservation = engine.memory_budget.reserve(64)
        reservation.commit(__import__("rid_v3.memory", fromlist=["AllocationCategory"]).AllocationCategory.PERSISTENT)
        with pytest.raises(ServingError, match="memory pressure"):
            server.submit("test", engine.tensor([1, 2], (2,)))
        reservation.release()
    finally:
        assert server.drain(timeout=2)
    assert not server.readiness()["ready"]

def test_worker_recovery_replaces_a_terminated_worker():
    engine, server = setup()
    try:
        worker = server._threads[0]
        server._queue.put_nowait(None)  # deterministic worker-exit fault injection
        worker.join(timeout=1)
        deadline = __import__("time").monotonic() + 1
        while server._threads[0] is worker or not server._threads[0].is_alive():
            if __import__("time").monotonic() >= deadline:
                raise AssertionError("worker supervisor did not replace the exited worker")
            __import__("time").sleep(0.001)
        assert not worker.is_alive()
        assert server.health()["workers_alive"] == 1
        assert server.predict("test", engine.tensor([7, 8], (2,))).to_flat_list() == [7, 8]
    finally:
        server.close()
