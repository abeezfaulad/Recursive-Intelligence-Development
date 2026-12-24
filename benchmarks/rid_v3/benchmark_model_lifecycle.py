"""Reproducible native model export/load and batched inference benchmark."""
import json
import statistics
import time

from rid_v3 import TensorEngine
from rid_v3.model_lifecycle import ModelMetadata, export_model, load_model, predict_batches
from rid_v3.nn import Linear, ReLU, Sequential


def main():
    engine = TensorEngine(64 * 1024 * 1024)
    model = Sequential(Linear(32, 64, engine=engine, seed=31), ReLU(),
                       Linear(64, 8, engine=engine, seed=32))
    metadata = ModelMetadata("phase29-benchmark", "0.1.0")
    artifact = export_model(model, metadata)
    inputs = engine.tensor([float(i % 17) / 17 for i in range(4096 * 32)], (4096, 32))
    export_ms, load_ms, infer_ms = [], [], []
    for _ in range(7):
        start = time.perf_counter()
        encoded = export_model(model, metadata)
        export_ms.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        restored, _ = load_model(artifact, TensorEngine(64 * 1024 * 1024))
        load_ms.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        predict_batches(model, inputs, 256)
        infer_ms.append((time.perf_counter() - start) * 1000)
    print(json.dumps({
        "artifact_bytes": len(artifact),
        "export_ms_median": statistics.median(export_ms),
        "load_ms_median": statistics.median(load_ms),
        "inference_ms_median": statistics.median(infer_ms),
        "managed_memory_bytes": engine.memory_snapshot()["total"],
        "batch_size": 256, "samples": 4096, "repetitions": 7,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
