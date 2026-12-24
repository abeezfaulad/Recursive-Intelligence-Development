"""Reproducible native fit/evaluation orchestration benchmark."""
from __future__ import annotations

import json
import random
import statistics
import time

from rid_v3 import TensorEngine
from rid_v3.nn import Linear, MSELoss
from rid_v3.optim import Adam
from rid_v3.training_system import DataLoader, TensorDataset, NativeTrainer
from rid_v3.training_orchestration import ExperimentConfig, NativeTrainingLoop


def main():
    rng = random.Random(280025)
    count, features, outputs = 192, 4, 2
    x_values = [rng.uniform(-1.0, 1.0) for _ in range(count * features)]
    y_values = []
    for row in range(count):
        row_values = x_values[row * features:(row + 1) * features]
        for out in range(outputs):
            y_values.append(sum(row_values[k] * (0.12 * (out + 1) * (k + 1))
                                for k in range(features)))
    engine = TensorEngine(64 * 1024 * 1024)
    dataset = TensorDataset(engine.tensor(x_values, (count, features)),
                            engine.tensor(y_values, (count, outputs)))
    train = DataLoader(dataset, 24, shuffle=True, seed=2800)
    validation = DataLoader(dataset, 48, shuffle=False)
    model = Linear(features, outputs, engine=engine, seed=28)
    trainer = NativeTrainer(model, Adam(model.parameters(), 0.01), MSELoss())
    epoch_durations = []
    epoch_start = [0.0]
    def timing_hook(event, run, epoch, logs):
        if event == "on_epoch_begin":
            epoch_start[0] = time.perf_counter()
        elif event == "on_epoch_end":
            epoch_durations.append(time.perf_counter() - epoch_start[0])
    loop = NativeTrainingLoop(trainer, ExperimentConfig(
        epochs=5, monitor="val_loss", restore_best_weights=True),
        callbacks=(timing_hook,))
    start = time.perf_counter()
    history = loop.fit(train, validation)
    elapsed = time.perf_counter() - start
    result = {
        "benchmark": "rid-v3-native-training-orchestration",
        "seed": 280025,
        "samples": count,
        "epochs_completed": loop.completed_epochs,
        "optimizer_steps": loop.global_step,
        "initial_validation_loss": history.epochs[0]["val_loss"],
        "final_validation_loss": history.epochs[-1]["val_loss"],
        "best_validation_loss": loop.early_stopping.best,
        "loss_reduced": history.epochs[-1]["val_loss"] < history.epochs[0]["val_loss"],
        "epoch_seconds": epoch_durations,
        "median_epoch_seconds": statistics.median(epoch_durations),
        "total_seconds": elapsed,
        "samples_per_second": (count * loop.completed_epochs / elapsed) if elapsed else 0.0,
        "history_records": len(history.epochs),
        "checkpoint_bytes": len(loop.best_checkpoint or b""),
        "managed_memory_bytes": engine.memory_snapshot()["total"],
        "runtime_dependencies": [],
    }
    if not result["loss_reduced"]:
        raise SystemExit("orchestration benchmark did not reduce validation loss")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
