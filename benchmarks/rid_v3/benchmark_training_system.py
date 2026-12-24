"""Reproducible end-to-end native training throughput and checkpoint benchmark."""
from __future__ import annotations

import json
import random
import statistics
import time

from rid_v3 import TensorEngine
from rid_v3.nn import Linear, MSELoss
from rid_v3.optim import Adam
from rid_v3.training_system import (
    DataLoader, ExponentialLR, NativeTrainer, TensorDataset, save_checkpoint,
)


def main():
    rng = random.Random(20271224)
    samples, features, outputs = 256, 8, 4
    x_values = [rng.uniform(-1.0, 1.0) for _ in range(samples * features)]
    y_values = []
    for row in range(samples):
        x = x_values[row * features:(row + 1) * features]
        for out in range(outputs):
            y_values.append(sum(x[k] * (0.08 * (out + 1) * (k + 1)) for k in range(features)))

    engine = TensorEngine(64 * 1024 * 1024)
    dataset = TensorDataset(
        engine.tensor(x_values, (samples, features)),
        engine.tensor(y_values, (samples, outputs)),
    )
    loader = DataLoader(dataset, 32, shuffle=True, seed=2027)
    model = Linear(features, outputs, engine=engine, seed=17)
    loss_fn = MSELoss()
    optimizer = Adam(model.parameters(), learning_rate=0.01)
    scheduler = ExponentialLR(optimizer, gamma=0.99)
    trainer = NativeTrainer(model, optimizer, loss_fn, max_grad_norm=5.0)

    full_x, full_y = dataset.tensors
    initial_loss = float(loss_fn(model(full_x), full_y).item())
    epoch_seconds = []
    seen = 0
    for epoch in range(4):
        loader.set_epoch(epoch)
        start = time.perf_counter()
        for batch_x, batch_y in loader:
            trainer.train_batch(batch_x, batch_y)
            seen += batch_x.shape[0]
        epoch_seconds.append(time.perf_counter() - start)
        scheduler.step()
    final_loss = float(loss_fn(model(full_x), full_y).item())
    checkpoint = save_checkpoint(
        model, optimizer, scheduler=scheduler, sampler=loader.sampler,
        epoch=4, step=trainer.history.steps,
    )
    total_seconds = sum(epoch_seconds)
    result = {
        "benchmark": "rid-v3-native-training-system",
        "seed": 20271224,
        "samples": samples,
        "features": features,
        "outputs": outputs,
        "epochs": 4,
        "steps": trainer.history.steps,
        "samples_processed": seen,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduced": final_loss < initial_loss,
        "epoch_seconds": epoch_seconds,
        "median_epoch_seconds": statistics.median(epoch_seconds),
        "samples_per_second": seen / total_seconds if total_seconds else 0.0,
        "checkpoint_bytes": len(checkpoint),
        "managed_memory_bytes": engine.memory_snapshot()["total"],
        "runtime_dependencies": [],
    }
    if not result["loss_reduced"]:
        raise SystemExit("training benchmark failed to reduce loss")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
