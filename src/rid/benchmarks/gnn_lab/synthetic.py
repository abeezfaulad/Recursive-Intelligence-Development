"""Few-shot graph-classification lab for GCN/GAT and the RID validation gate.

This deterministic synthetic harness is a software/protocol smoke test, not
real-world graph-transfer evidence. Support, discovery, validation, retention,
and final-query graph sets are generated independently.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np


def _require_optional():
    try:
        import torch
        from torch_geometric.data import Data
        from torch_geometric.loader import DataLoader
    except ImportError as exc:
        raise ImportError(
            'Install the optional graph stack with python -m pip install -e ".[gnn]".'
        ) from exc
    return torch, Data, DataLoader


def make_graphs(count: int, *, seed: int, nodes: int = 12, features: int = 8):
    """Create independent binary graph examples with weak feature/topology signal."""
    torch, Data, _ = _require_optional()
    rng = np.random.default_rng(seed)
    graphs = []
    for _ in range(count):
        label = int(rng.integers(0, 2))
        x = rng.normal(0.0, 1.0, size=(nodes, features)).astype(np.float32)
        x[:, 0] += 0.65 if label else -0.65
        x[:, 1] += 0.20 if label else -0.20
        edge_set = set()
        for i in range(nodes):
            j = (i + 1) % nodes
            edge_set.add((i, j))
            edge_set.add((j, i))
        probability = 0.12 + (0.06 if label else 0.0)
        for i in range(nodes):
            for j in range(i + 2, nodes):
                if rng.random() < probability:
                    edge_set.add((i, j))
                    edge_set.add((j, i))
        edges = np.asarray(sorted(edge_set), dtype=np.int64).T
        graphs.append(Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=torch.tensor(edges, dtype=torch.long),
            y=torch.tensor([label], dtype=torch.long),
        ))
    return graphs


def _seed_everything(seed: int):
    torch, _, _ = _require_optional()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fit(kind, support, *, seed, epochs, learning_rate, keep_probability, device):
    torch, _, DataLoader = _require_optional()
    from .models import GraphClassifier
    _seed_everything(seed)
    model = GraphClassifier(kind, in_channels=8, hidden_channels=16, dropout=0.15).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    loader = DataLoader(support, batch_size=min(8, len(support)), shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch, edge_keep_probability=keep_probability)
            loss = torch.nn.functional.cross_entropy(logits, batch.y.view(-1))
            loss.backward()
            optimizer.step()
    return model


def _per_graph_accuracy(model, graphs, device):
    torch, _, DataLoader = _require_optional()
    if not graphs:
        raise ValueError("evaluation graph set cannot be empty")
    model.eval()
    correct = []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=16, shuffle=False):
            batch = batch.to(device)
            pred = model(batch).argmax(dim=-1)
            correct.extend((pred == batch.y.view(-1)).float().cpu().tolist())
    return np.asarray(correct, dtype=float)


def _evaluate_candidate(kind, candidate, support, future, retention, *,
                        seed, epochs, learning_rate, device):
    keep_probability = float(candidate.payload)
    model = _fit(kind, support, seed=seed, epochs=epochs,
                 learning_rate=learning_rate,
                 keep_probability=keep_probability, device=device)
    return _per_graph_accuracy(model, future, device), _per_graph_accuracy(model, retention, device)


def run_lab(*, seeds: int = 3, epochs: int = 20, output_dir: str = "gnn-lab-results",
            device: str | None = None):
    """Run paired GCN/GAT episodes and a two-stage RID structural gate."""
    started = time.perf_counter()
    torch, _, _ = _require_optional()
    from rid import RIDFramework
    from rid.sfs import Candidate

    if seeds < 2 or epochs < 1:
        raise ValueError("seeds must be >= 2 and epochs must be >= 1")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")

    candidates = [
        Candidate("edge_keep_100", "No edge thinning", payload="1.0"),
        Candidate("edge_keep_090", "Mild stochastic edge thinning", payload="0.9"),
        Candidate("edge_keep_075", "Moderate stochastic edge thinning", payload="0.75"),
    ]
    rows = []
    for seed in range(seeds):
        support = make_graphs(12, seed=10_000 + seed)
        discovery = make_graphs(24, seed=20_000 + seed)
        validation = make_graphs(24, seed=30_000 + seed)
        retention_discovery = make_graphs(24, seed=40_000 + seed)
        retention_validation = make_graphs(24, seed=41_000 + seed)
        query = make_graphs(48, seed=50_000 + seed)
        for kind in ("gcn", "gat"):
            baseline_discovery, baseline_retention = _evaluate_candidate(
                kind, candidates[0], support, discovery, retention_discovery,
                seed=seed + 700, epochs=epochs, learning_rate=0.01, device=device_obj
            )

            def discovery_evaluator(candidate):
                future, old = _evaluate_candidate(
                    kind, candidate, support, discovery, retention_discovery,
                    seed=seed + 700, epochs=epochs, learning_rate=0.01, device=device_obj
                )
                return {
                    "future_gains": (future - baseline_discovery).tolist(),
                    "old_task_damages": (baseline_retention - old).tolist(),
                }

            def validation_evaluator(candidate):
                future, old = _evaluate_candidate(
                    kind, candidate, support, validation, retention_validation,
                    seed=seed + 900, epochs=epochs, learning_rate=0.01, device=device_obj
                )
                base_future, base_old = _evaluate_candidate(
                    kind, candidates[0], support, validation, retention_validation,
                    seed=seed + 900, epochs=epochs, learning_rate=0.01, device=device_obj
                )
                return {
                    "future_gains": (future - base_future).tolist(),
                    "old_task_damages": (base_old - old).tolist(),
                }

            rid = RIDFramework(
                {"architecture": kind, "edge_keep_probability": 1.0},
                retention_weight=1.0, retention_budget=0.20, confidence_z=1.645
            )
            run = rid.evaluate_and_apply_validated(
                candidates[1:], discovery_evaluator, validation_evaluator
            )
            selected_keep = (
                float(run.selected.candidate.payload)
                if run.selected is not None else 1.0
            )
            baseline_model = _fit(
                kind, support, seed=seed + 1100, epochs=epochs,
                learning_rate=0.01, keep_probability=1.0, device=device_obj
            )
            selected_model = _fit(
                kind, support, seed=seed + 1100, epochs=epochs,
                learning_rate=0.01, keep_probability=selected_keep, device=device_obj
            )
            base_query = _per_graph_accuracy(baseline_model, query, device_obj)
            selected_query = _per_graph_accuracy(selected_model, query, device_obj)
            rows.append({
                "seed": seed, "architecture": kind,
                "selected_edge_keep_probability": selected_keep,
                "rid_committed": run.committed_version is not None,
                "query_accuracy_baseline": float(base_query.mean()),
                "query_accuracy_rid": float(selected_query.mean()),
                "paired_query_accuracy_difference": float((selected_query - base_query).mean()),
                "query_baseline_correct": base_query.tolist(),
                "query_rid_correct": selected_query.tolist(),
                "query_graphs": len(query), "discovery_observations": len(discovery),
                "validation_observations": len(validation), "retention_discovery_graphs": len(retention_discovery), "retention_validation_graphs": len(retention_validation),
                "epochs": epochs,
            })

    summary = {}
    for kind in ("gcn", "gat"):
        group = [r for r in rows if r["architecture"] == kind]
        differences = np.asarray([r["paired_query_accuracy_difference"] for r in group])
        mean = float(differences.mean())
        se = float(differences.std(ddof=1) / math.sqrt(len(differences)))
        summary[kind] = {
            "episodes": len(group),
            "mean_paired_query_accuracy_difference_rid_minus_baseline": mean,
            "normal_95pct_ci": [mean - 1.96 * se, mean + 1.96 * se],
            "rid_commit_rate": float(np.mean([r["rid_committed"] for r in group])),
            "mean_query_accuracy_baseline": float(np.mean([r["query_accuracy_baseline"] for r in group])),
            "mean_query_accuracy_rid": float(np.mean([r["query_accuracy_rid"] for r in group])),
        }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "runs.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    csv_rows = []
    for row in rows:
        csv_rows.append({
            key: json.dumps(value) if isinstance(value, (list, dict)) else value
            for key, value in row.items()
        })
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    try:
        pyg_version = importlib.metadata.version("torch-geometric")
    except importlib.metadata.PackageNotFoundError:
        pyg_version = "unknown"
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_geometric": pyg_version,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device_obj),
        "git_sha": os.environ.get("GITHUB_SHA") or os.environ.get("RID_COMMIT_SHA") or "not-provided",
    }
    (output / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    result = {
        "protocol": "synthetic_graph_classification_fewshot_v1",
        "status": "synthetic_smoke_evidence_not_real_world_validation",
        "seeds": seeds, "epochs": epochs, "device": str(device_obj),
        "elapsed_seconds": time.perf_counter() - started,
        "environment": environment,
        "configuration": {"support_graphs": 12, "discovery_graphs": 24,
                          "validation_graphs": 24, "retention_graphs_per_stage": 24,
                          "final_query_graphs": 48, "candidate_edge_keep_probabilities": [0.9, 0.75]},
        "summary": summary, "runs": len(rows),
        "limitations": [
            "Synthetic graph generator only; no public real-world graph dataset was evaluated.",
            "Few-shot support is small and the encoder is trained from scratch per episode.",
            "Normal intervals across seeds are descriptive and underpowered at small seed counts.",
            "The RID engine confidence gate uses a normal approximation, not a distribution-free guarantee.",
            "Edge thinning is a narrow structural intervention, not the full five-module RID architecture.",
            "No superiority claim follows from this smoke experiment.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output-dir", default="gnn-lab-results")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    print(json.dumps(run_lab(seeds=args.seeds, epochs=args.epochs,
                             output_dir=args.output_dir, device=args.device), indent=2))


if __name__ == "__main__":
    main()
