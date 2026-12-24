"""Phase 30 bounded and concurrent native inference serving tests."""
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from rid_v3 import TensorEngine
from rid_v3.model_lifecycle import ModelMetadata, create_inference_bundle, export_model
from rid_v3.nn import Linear, Module, Sequential
from rid_v3.serving import (
    InferenceServer, ModelRegistry, RequestValidationError, ServerClosedError,
    ServingError, TensorSchema,
)


def make_bundle(engine, version="1.0.0", scale=1.0):
    model = Sequential(Linear(2, 2, engine=engine, seed=5))
    layer = model.layers[0]
    layer.weight._tensor = engine.tensor([scale, 0.0, 0.0, scale], (2, 2), requires_grad=True)
    layer.bias._tensor = engine.tensor([0.0, 0.0], (2,), requires_grad=True)
    metadata = ModelMetadata("serving-test", version)
    return create_inference_bundle(export_model(model, metadata))


def setup_server(*, batching="dynamic", max_batch_size=4, workers=2, queue_size=32):
    engine = TensorEngine(32 * 1024 * 1024)
    registry = ModelRegistry()
    registry.register_bundle("demo", make_bundle(engine), engine,
                             TensorSchema((2,), output_shape=(2,)))
    server = InferenceServer(registry, max_queue_size=queue_size,
                             max_batch_size=max_batch_size, batching=batching,
                             batch_window_ms=5, workers=workers)
    return engine, registry, server


def test_request_response_contract_and_version_pin():
    engine, registry, server = setup_server()
    try:
        result = server.predict("demo", engine.tensor([3.0, 4.0], (2,)),
                                version="1.0.0", timeout_ms=1000)
        assert result.shape == (2,)
        assert result.to_flat_list() == [3.0, 4.0]
        assert registry.active_version("demo") == "1.0.0"
    finally:
        server.close()


def test_schema_rejects_shape_nonfinite_and_engine_mismatch():
    engine, _, server = setup_server()
    try:
        with pytest.raises(RequestValidationError, match="shape"):
            server.submit("demo", engine.tensor([1.0, 2.0, 3.0], (3,)))
        with pytest.raises(RequestValidationError, match="non-finite"):
            server.submit("demo", engine.tensor([float("nan"), 1.0], (2,)))
        with pytest.raises(RequestValidationError, match="TensorEngine"):
            server.submit("demo", TensorEngine(1024).tensor([1.0, 2.0], (2,)))
    finally:
        server.close()


def test_registry_hot_swap_is_atomic_and_explicit_versions_remain_pinned():
    engine, registry, server = setup_server()
    try:
        old = registry.resolve("demo")
        registry.register_bundle("demo", make_bundle(engine, "2.0.0", 2.0), engine,
                                 TensorSchema((2,), output_shape=(2,)), activate=False)
        assert registry.active_version("demo") == "1.0.0"
        registry.activate("demo", "2.0.0")
        x = engine.tensor([3.0, 4.0], (2,))
        assert server.predict("demo", x, version="1.0.0").to_flat_list() == [3.0, 4.0]
        assert server.predict("demo", x).to_flat_list() == [6.0, 8.0]
        assert registry.resolve("demo", "1.0.0") is old
        assert registry.versions("demo") == ("1.0.0", "2.0.0")
    finally:
        server.close()


def test_concurrent_clients_get_isolated_responses():
    engine, _, server = setup_server(workers=4, max_batch_size=8)
    try:
        def call(i):
            return server.predict("demo", engine.tensor([float(i), 1.0], (2,)),
                                  timeout_ms=3000).to_flat_list()
        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(call, range(24)))
        assert results == [[float(i), 1.0] for i in range(24)]
    finally:
        server.close()


@pytest.mark.parametrize("policy", ["static", "dynamic"])
def test_static_and_dynamic_batching(policy):
    engine, _, server = setup_server(batching=policy, max_batch_size=3)
    try:
        futures = [server.submit("demo", engine.tensor([float(i), 1.0], (2,)))
                   for i in range(3)]
        assert [future.result(timeout=2).to_flat_list() for future in futures] == [
            [float(i), 1.0] for i in range(3)
        ]
    finally:
        server.close()


def test_bounded_queue_rejects_overload_and_close_is_terminal():
    engine = TensorEngine(8 * 1024 * 1024)
    registry = ModelRegistry()
    entered, release = threading.Event(), threading.Event()

    class SlowIdentity(Module):
        def forward(self, inputs):
            entered.set()
            release.wait(2)
            return inputs

    registry.register("slow", SlowIdentity(), ModelMetadata("slow", "1.0.0"),
                      engine, TensorSchema((2,), output_shape=(2,)))
    server = InferenceServer(registry, max_queue_size=1, max_batch_size=1,
                             batch_window_ms=0, workers=1)
    x = engine.tensor([1.0, 2.0], (2,))
    try:
        first = server.submit("slow", x)
        assert entered.wait(1)
        assert not first.cancel()  # RUNNING work cannot be unsafely interrupted.
        second = server.submit("slow", x)
        with pytest.raises(ServingError, match="queue is full"):
            server.submit("slow", x)
        release.set()
        assert first.result(timeout=2).to_flat_list() == [1.0, 2.0]
        assert second.result(timeout=2).to_flat_list() == [1.0, 2.0]
    finally:
        release.set()
        server.close()
    with pytest.raises(ServerClosedError):
        server.submit("slow", x)


def test_timeout_validation_and_pre_cancelled_request():
    engine, _, server = setup_server()
    try:
        x = engine.tensor([5.0, 6.0], (2,))
        with pytest.raises(ValueError):
            server.submit("demo", x, timeout_ms=0)
        future = server.submit("demo", x)
        future.cancel()
        assert future.cancelled()
    finally:
        server.close()


class BatchSensitiveModule(Module):
    def forward(self, inputs):
        if inputs.shape[0] > 1:
            raise RuntimeError("batch-only failure")
        return inputs


def test_batch_failure_is_isolated_by_individual_retry():
    engine = TensorEngine(8 * 1024 * 1024)
    registry = ModelRegistry()
    registry.register("fault", BatchSensitiveModule(), ModelMetadata("fault", "1.0.0"),
                      engine, TensorSchema((2,), output_shape=(2,)))
    server = InferenceServer(registry, max_batch_size=3, batch_window_ms=20)
    try:
        futures = [server.submit("fault", engine.tensor([float(i), 1.0], (2,)))
                   for i in range(3)]
        assert [f.result(timeout=2).to_flat_list() for f in futures] == [
            [float(i), 1.0] for i in range(3)
        ]
    finally:
        server.close()


def test_unknown_model_and_duplicate_version_rejected():
    engine, registry, server = setup_server()
    try:
        with pytest.raises(LookupError):
            registry.resolve("missing")
        with pytest.raises(ValueError, match="already registered"):
            registry.register_bundle("demo", make_bundle(engine), engine,
                                     TensorSchema((2,), output_shape=(2,)))
    finally:
        server.close()


def test_nonblocking_close_can_be_joined_later():
    engine, _, server = setup_server(workers=2)
    server.close(wait=False)
    server.close(wait=True)
    assert all(not thread.is_alive() for thread in server._threads)
