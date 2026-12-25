"""Bounded serving observability soak benchmark."""
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from rid_v3 import TensorEngine
from rid_v3.model_lifecycle import ModelMetadata
from rid_v3.nn import Module
from rid_v3.serving import ModelRegistry, TensorSchema
from rid_v3.serving_reliability import ReliableInferenceServer

class Identity(Module):
    def forward(self, x):
        return x

def main():
    engine = TensorEngine(32 * 1024 * 1024)
    registry = ModelRegistry()
    registry.register("soak", Identity(), ModelMetadata("soak", "1.0.0"),
                      engine, TensorSchema((16,), output_shape=(16,)))
    server = ReliableInferenceServer(registry, max_queue_size=1024,
        max_batch_size=16, batch_window_ms=2, workers=4, trace_limit=4096)
    latencies = []
    lock = __import__("threading").Lock()
    started = time.perf_counter()
    def request(i):
        sample = engine.tensor([float(i % 7)] * 16, (16,))
        before = time.perf_counter()
        server.predict("soak", sample, timeout_ms=10000)
        with lock:
            latencies.append((time.perf_counter() - before) * 1000)
    try:
        with ThreadPoolExecutor(max_workers=32) as pool:
            list(pool.map(request, range(2048)))
    finally:
        elapsed = time.perf_counter() - started
        drained = server.drain(timeout=10)
    ordered = sorted(latencies)
    metrics = server.metrics_snapshot()
    print(json.dumps({
        "requests": len(ordered), "elapsed_seconds": elapsed,
        "throughput_per_second": len(ordered) / elapsed,
        "latency_median_ms": statistics.median(ordered),
        "latency_p95_ms": ordered[int((len(ordered)-1)*0.95)],
        "drained": drained, "metrics": {k:v for k,v in metrics.items() if k != "traces"},
        "trace_count": len(metrics["traces"]),
    }, sort_keys=True))

if __name__ == "__main__":
    main()
