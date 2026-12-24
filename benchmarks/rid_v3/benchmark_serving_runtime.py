"""Concurrent load and managed-memory benchmark for native RID serving."""
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from rid_v3 import TensorEngine
from rid_v3.model_lifecycle import ModelMetadata, create_inference_bundle, export_model
from rid_v3.nn import Linear, ReLU, Sequential
from rid_v3.serving import InferenceServer, ModelRegistry, TensorSchema


def main():
    engine = TensorEngine(128 * 1024 * 1024)
    model = Sequential(Linear(32, 64, engine=engine, seed=71), ReLU(),
                       Linear(64, 8, engine=engine, seed=72))
    bundle = create_inference_bundle(export_model(model, ModelMetadata("serving-bench", "1.0.0")))
    registry = ModelRegistry()
    registry.register_bundle("bench", bundle, engine, TensorSchema((32,), output_shape=(8,)))
    server = InferenceServer(registry, max_queue_size=512, max_batch_size=32,
                             batching="dynamic", batch_window_ms=2, workers=4)
    latencies = []
    latency_lock = __import__("threading").Lock()
    start = time.perf_counter()

    def request(i):
        values = [float((i + j) % 13) / 13 for j in range(32)]
        sample = engine.tensor(values, (32,))
        before = time.perf_counter()
        server.predict("bench", sample, timeout_ms=15000)
        elapsed = (time.perf_counter() - before) * 1000
        with latency_lock:
            latencies.append(elapsed)

    try:
        with ThreadPoolExecutor(max_workers=32) as pool:
            list(pool.map(request, range(256)))
    finally:
        elapsed = time.perf_counter() - start
        server.close()
    ordered = sorted(latencies)
    print(json.dumps({
        "requests": len(ordered), "workers": 4, "max_batch_size": 32,
        "queue_capacity": 512, "elapsed_ms": elapsed * 1000,
        "throughput_requests_per_second": len(ordered) / elapsed,
        "latency_ms_median": statistics.median(ordered),
        "latency_ms_p95": ordered[int((len(ordered) - 1) * 0.95)],
        "managed_memory": engine.memory_snapshot(),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
