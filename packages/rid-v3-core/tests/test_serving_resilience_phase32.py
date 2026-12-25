"""Deterministic overload, worker-supervision and shutdown fault tests."""
import threading
import time

import pytest

from rid_v3 import TensorEngine
from rid_v3.model_lifecycle import ModelMetadata
from rid_v3.nn import Module
from rid_v3.serving import ModelRegistry, ServingError, TensorSchema
from rid_v3.serving_reliability import ReliableInferenceServer


class Identity(Module):
    def forward(self, inputs):
        return inputs


def make_server(model, *, queue_size=2, workers=1, **kwargs):
    engine = TensorEngine(4 * 1024 * 1024)
    registry = ModelRegistry()
    registry.register("test", model, ModelMetadata("test", "1.0.0"), engine,
                      TensorSchema((2,), output_shape=(2,)))
    server = ReliableInferenceServer(
        registry, max_queue_size=queue_size, max_batch_size=1,
        batch_window_ms=0, workers=workers, **kwargs,
    )
    return engine, server


def test_bounded_block_policy_waits_for_capacity_then_admits():
    entered, release = threading.Event(), threading.Event()
    class FirstRequestBlocks(Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
        def forward(self, inputs):
            self.calls += 1
            if self.calls == 1:
                entered.set()
                assert release.wait(2)
            return inputs

    engine, server = make_server(
        FirstRequestBlocks(), queue_size=2, max_queue_fraction=0.5,
        overload_policy="block", backpressure_timeout_ms=1000,
    )
    try:
        first = server.submit("test", engine.tensor([1, 2], (2,)))
        assert entered.wait(1)
        second = server.submit("test", engine.tensor([3, 4], (2,)))
        attempted, admitted = threading.Event(), []
        def submit_third():
            attempted.set()
            admitted.append(server.submit("test", engine.tensor([5, 6], (2,))))
        thread = threading.Thread(target=submit_third)
        thread.start()
        assert attempted.wait(1)
        time.sleep(0.02)
        assert thread.is_alive(), "backpressure should wait while the watermark is full"
        release.set()
        thread.join(1)
        assert not thread.is_alive()
        assert first.result(timeout=2).to_flat_list() == [1, 2]
        assert second.result(timeout=2).to_flat_list() == [3, 4]
        assert admitted[0].result(timeout=2).to_flat_list() == [5, 6]
        assert server.metrics_snapshot()["shed"] == 0
    finally:
        release.set()
        assert server.drain(timeout=2)


def test_block_policy_sheds_after_its_bounded_deadline():
    entered, release = threading.Event(), threading.Event()
    class Slow(Module):
        def forward(self, inputs):
            entered.set()
            release.wait(2)
            return inputs
    engine, server = make_server(
        Slow(), queue_size=2, max_queue_fraction=0.5,
        overload_policy="block", backpressure_timeout_ms=10,
    )
    try:
        first = server.submit("test", engine.tensor([1, 2], (2,)))
        assert entered.wait(1)
        second = server.submit("test", engine.tensor([3, 4], (2,)))
        with pytest.raises(ServingError, match="deadline expired"):
            server.submit("test", engine.tensor([5, 6], (2,)))
        assert server.metrics_snapshot()["shed"] == 1
        release.set()
        first.result(timeout=2)
        second.result(timeout=2)
    finally:
        release.set()
        assert server.drain(timeout=2)


def test_reject_policy_does_not_count_as_load_shedding():
    entered, release = threading.Event(), threading.Event()
    class Slow(Module):
        def forward(self, inputs):
            entered.set()
            release.wait(2)
            return inputs
    engine, server = make_server(
        Slow(), queue_size=2, max_queue_fraction=0.5,
        overload_policy="reject",
    )
    try:
        first = server.submit("test", engine.tensor([1, 2], (2,)))
        assert entered.wait(1)
        second = server.submit("test", engine.tensor([3, 4], (2,)))
        with pytest.raises(ServingError, match="rejected"):
            server.submit("test", engine.tensor([5, 6], (2,)))
        assert server.metrics_snapshot()["shed"] == 0
        release.set()
        first.result(timeout=2)
        second.result(timeout=2)
    finally:
        release.set()
        assert server.drain(timeout=2)


def test_worker_exit_is_automatically_recovered():
    engine, server = make_server(Identity())
    try:
        original = server._threads[0]
        server._queue.put_nowait(None)  # deterministic injected worker exit
        original.join(timeout=1)
        deadline = time.monotonic() + 1
        while server._threads[0] is original or not server._threads[0].is_alive():
            if time.monotonic() >= deadline:
                raise AssertionError("worker was not automatically recovered")
            time.sleep(0.001)
        assert not original.is_alive()
        assert server.health()["workers_alive"] == 1
        assert server.predict("test", engine.tensor([7, 8], (2,))).to_flat_list() == [7, 8]
    finally:
        assert server.drain(timeout=2)


def test_graceful_drain_deadline_then_completion():
    entered, release = threading.Event(), threading.Event()
    class Slow(Module):
        def forward(self, inputs):
            entered.set()
            release.wait(2)
            return inputs
    engine, server = make_server(Slow())
    first = server.submit("test", engine.tensor([1, 2], (2,)))
    assert entered.wait(1)
    second = server.submit("test", engine.tensor([3, 4], (2,)))
    try:
        assert server.drain(timeout=0.01) is False
        assert not first.done() and not second.done()
        release.set()
        assert first.result(timeout=2).to_flat_list() == [1, 2]
        assert second.result(timeout=2).to_flat_list() == [3, 4]
        assert server.drain(timeout=2) is True
        assert server.health()["closed"]
    finally:
        release.set()
        server.close()
