"""Run a small CPU smoke test on the pinned GOOD-PCBA scaffold splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .goodpcba_gnn import GoodPCBAGNN, evaluate, train_epoch
from .goodpcba_loader import build_goodpcba_loaders


def run_smoke(
    preflight_dir: str | Path,
    *,
    output: str | Path = "goodpcba-smoke-results",
    seed: int = 2026,
    train_graphs: int = 256,
    eval_graphs: int = 128,
    epochs: int = 1,
    batch_size: int = 32,
):
    import torch

    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    np.random.seed(seed)
    loaders, metadata = build_goodpcba_loaders(
        preflight_dir,
        batch_size=batch_size,
        train_limit=train_graphs,
        discovery_limit=eval_graphs,
        validation_limit=eval_graphs,
        seed=seed,
    )
    model = GoodPCBAGNN(\n        metadata["atom_feature_cardinalities"],\n        metadata["bond_feature_cardinalities"],\n        metadata["num_tasks"],\n    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    train_losses = [
        train_epoch(model, loaders["train"], optimizer, device="cpu")
        for _ in range(epochs)
    ]
    discovery = evaluate(model, loaders["discovery"], device="cpu")
    validation = evaluate(model, loaders["validation"], device="cpu")
    result = {
        "status": "smoke_test_passed_not_a_confirmatory_experiment",
        "dataset": "GOOD-PCBA scaffold covariate",
        "protocol": "CPU; one small seeded subset; no hyperparameter tuning",
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        **metadata,
        "train_loss_by_epoch": train_losses,
        "discovery": {
            "mean_loss": discovery.mean_loss,
            "macro_average_precision": discovery.macro_average_precision,
            "observed_label_count": discovery.observed_label_count,
            "evaluable_task_count": discovery.evaluable_task_count,
        },
        "validation": {
            "mean_loss": validation.mean_loss,
            "macro_average_precision": validation.macro_average_precision,
            "observed_label_count": validation.observed_label_count,
            "evaluable_task_count": validation.evaluable_task_count,
        },
        "limitations": [
            "This smoke test verifies loading, forward/backward training, and metrics only.",
            "The sampled subsets and one-epoch run are not a benchmark or performance claim.",
            "The official OOD test split is not loaded or evaluated.",
        ],
    }
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "smoke-summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=True), encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-dir", required=True)
    parser.add_argument("--output", default="goodpcba-smoke-results")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-graphs", type=int, default=256)
    parser.add_argument("--eval-graphs", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(run_smoke(
        args.preflight_dir, output=args.output, seed=args.seed,
        train_graphs=args.train_graphs, eval_graphs=args.eval_graphs,
        epochs=args.epochs, batch_size=args.batch_size,
    ), indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
