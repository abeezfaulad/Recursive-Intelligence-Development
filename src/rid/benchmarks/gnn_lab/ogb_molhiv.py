"""OGB ogbg-molhiv scaffold-split development experiment for RID.

All RID selection uses partitions of official train. Official validation is
reported as an external development metric. This module never indexes,
predicts on, or reports examples from the official test partition.
"""
from __future__ import annotations

import argparse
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


def stratified_partition(labels, sizes, *, seed=0):
    """Return disjoint, label-stratified index arrays for requested sizes."""
    labels = np.asarray(labels).reshape(-1)
    if any(int(size) < 0 for size in sizes):
        raise ValueError("partition sizes must be non-negative")
    if sum(sizes) > len(labels):
        raise ValueError("requested partitions exceed available examples")
    classes = np.unique(labels)
    if len(classes) != 2:
        raise ValueError("ogbg-molhiv requires both binary classes")
    rng = np.random.default_rng(seed)
    pools = {label: rng.permutation(np.flatnonzero(labels == label)).tolist()
             for label in classes}
    totals = {label: len(pools[label]) for label in classes}
    cursors = {label: 0 for label in classes}
    result = []
    for size in sizes:
        remaining = {label: len(pools[label]) - cursors[label] for label in classes}
        remaining_total = sum(remaining.values())
        if size > remaining_total:
            raise ValueError("not enough examples remain for requested partitions")
        exact = {label: size * remaining[label] / remaining_total for label in classes}
        target = {label: int(math.floor(exact[label])) for label in classes}
        left = size - sum(target.values())
        for label in sorted(classes, key=lambda key: exact[key] - target[key], reverse=True):
            if left and target[label] < remaining[label]:
                target[label] += 1
                left -= 1
        chosen = []
        for label in classes:
            start = cursors[label]
            end = start + target[label]
            chosen.extend(pools[label][start:end])
            cursors[label] = end
        result.append(np.asarray(rng.permutation(chosen), dtype=np.int64))
    return result


def _optional_dependencies():
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
        from torch_geometric.loader import DataLoader
        from torch_geometric.nn import GATConv, GCNConv, global_mean_pool
        from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
        from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims
    except ImportError as exc:
        raise ImportError(
            'Install the optional graph dependencies: pip install "rid-framework[ogb]"'
        ) from exc
    return (torch, nn, F, DataLoader, GATConv, GCNConv, global_mean_pool,
            PygGraphPropPredDataset, Evaluator, get_atom_feature_dims,
            get_bond_feature_dims)


def _build_model(kind, atom_dims, bond_dims, hidden=64):
    (torch, nn, F, _, GATConv, GCNConv, global_mean_pool, *_rest) = _optional_dependencies()

    class MolecularGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.atom_embeddings = nn.ModuleList(
                [nn.Embedding(int(size), hidden) for size in atom_dims]
            )
            self.bond_embeddings = nn.ModuleList(
                [nn.Embedding(int(size), hidden) for size in bond_dims]
            )
            self.kind = kind
            if kind == "gcn":
                self.conv1 = GCNConv(hidden, hidden)
                self.conv2 = GCNConv(hidden, hidden)
            elif kind == "gat":
                self.conv1 = GATConv(hidden, hidden // 4, heads=4, edge_dim=hidden, dropout=0.1)
                self.conv2 = GATConv(hidden, hidden, heads=1, edge_dim=hidden, dropout=0.1)
            else:
                raise ValueError("kind must be 'gcn' or 'gat'")
            self.norm1 = nn.BatchNorm1d(hidden)
            self.norm2 = nn.BatchNorm1d(hidden)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

        def forward(self, batch, edge_keep_probability=1.0):
            x = sum(emb(batch.x[:, i].long()) for i, emb in enumerate(self.atom_embeddings))
            edge_index = batch.edge_index
            edge_attr = batch.edge_attr
            if self.training and edge_keep_probability < 1.0 and edge_index.numel():
                keep = torch.rand(edge_index.size(1), device=edge_index.device) < edge_keep_probability
                edge_index = edge_index[:, keep]
                if edge_attr is not None:
                    edge_attr = edge_attr[keep]
            edge = None
            if edge_attr is not None:
                edge = sum(emb(edge_attr[:, i].long()) for i, emb in enumerate(self.bond_embeddings))
            if self.kind == "gcn":
                x = F.relu(self.norm1(self.conv1(x, edge_index)))
                x = F.dropout(x, p=0.2, training=self.training)
                x = F.relu(self.norm2(self.conv2(x, edge_index)))
            else:
                x = F.relu(self.norm1(self.conv1(x, edge_index, edge_attr=edge)))
                x = F.dropout(x, p=0.2, training=self.training)
                x = F.relu(self.norm2(self.conv2(x, edge_index, edge_attr=edge)))
            pooled = global_mean_pool(x, batch.batch)
            return self.head(pooled).view(-1)

    return MolecularGNN()


def _fit(kind, support, atom_dims, bond_dims, *, seed, epochs, device, keep_probability):
    (torch, _, F, DataLoader, *_rest) = _optional_dependencies()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = _build_model(kind, atom_dims, bond_dims).to(device)
    labels = torch.cat([item.y.view(-1) for item in support]).float()
    positives = float(labels.sum().item())
    negatives = float(len(labels) - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    loader = DataLoader(support, batch_size=32, shuffle=True)
    for _ in range(epochs):
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch, edge_keep_probability=keep_probability)
            loss = F.binary_cross_entropy_with_logits(
                logits, batch.y.view(-1).float(), pos_weight=pos_weight
            )
            loss.backward()
            optimizer.step()
    return model


def _predictions(model, graphs, device):
    (torch, _, _, DataLoader, *_rest) = _optional_dependencies()
    model.eval()
    preds, labels, losses = [], [], []
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=128, shuffle=False):
            batch = batch.to(device)
            logits = model(batch)
            y = batch.y.view(-1).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
            preds.extend(torch.sigmoid(logits).cpu().tolist())
            labels.extend(y.cpu().tolist())
            losses.extend(loss.cpu().tolist())
    return np.asarray(preds), np.asarray(labels), np.asarray(losses)


def _evaluate(kind, candidate, support, future, retention, atom_dims, bond_dims,
              *, seed, epochs, device):
    model = _fit(kind, support, atom_dims, bond_dims, seed=seed, epochs=epochs,
                 device=device, keep_probability=float(candidate.payload))
    _, _, future_loss = _predictions(model, future, device)
    _, _, retention_loss = _predictions(model, retention, device)
    return future_loss, retention_loss


def _load_ogb_dataset(dataset_class, *, torch, root):
    """Load OGB's locally processed PyG dataset with a narrow safe-global allowlist.

    PyTorch >=2.6 defaults torch.load to weights_only=True. OGB 1.3.6 reloads
    a locally processed PyG InMemoryDataset containing DataEdgeAttr instances;
    allowlist only that inert PyG metadata class rather than disabling the
    weights-only protection for the whole checkpoint.
    """
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is None:
        return dataset_class(name="ogbg-molhiv", root=root)
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    with safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage]):
        return dataset_class(name="ogbg-molhiv", root=root)


def run_ogb_molhiv(*, seeds=2, epochs=20, root="data/ogb", output_dir="ogb-molhiv-results",
                   device=None, support_size=256, discovery_size=256,
                   validation_size=256, retention_size=256):
    """Run GCN/GAT RID selection; report official validation only, never test."""
    started = time.perf_counter()
    (torch, _, _, _, _, _, _, Dataset, Evaluator, atom_dims_fn, bond_dims_fn) = _optional_dependencies()
    from rid import RIDFramework
    from rid.sfs import Candidate

    if seeds < 1 or epochs < 1:
        raise ValueError("seeds and epochs must be positive")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")

    dataset = _load_ogb_dataset(Dataset, torch=torch, root=root)
    split = dataset.get_idx_split()
    train_idx = np.asarray(split["train"], dtype=np.int64)
    official_valid = [dataset[int(i)] for i in split["valid"].tolist()]
    train_labels = np.asarray([float(dataset[int(i)].y.view(-1)[0]) for i in train_idx])
    required = support_size + discovery_size + validation_size + 2 * retention_size
    if required > len(train_idx):
        raise ValueError("requested internal partitions exceed official training split")
    atom_dims, bond_dims = atom_dims_fn(), bond_dims_fn()
    candidates = [
        Candidate("edge_keep_090", "Mild stochastic edge thinning", payload="0.9"),
        Candidate("edge_keep_075", "Moderate stochastic edge thinning", payload="0.75"),
    ]
    rows = []
    evaluator = Evaluator(name="ogbg-molhiv")

    for seed in range(seeds):
        # Internal decisions are confined to official train; official valid/test stay untouched.
        selected = stratified_partition(
            train_labels,
            [support_size, discovery_size, validation_size, retention_size, retention_size],
            seed=seed,
        )
        pools = [[dataset[int(train_idx[j])] for j in indices] for indices in selected]
        support, discovery, validation, retention_discovery, retention_validation = pools
        for kind in ("gcn", "gat"):
            base_disc, base_ret = _evaluate(
                kind, Candidate("baseline", "No edge thinning", payload="1.0"),
                support, discovery, retention_discovery, atom_dims, bond_dims,
                seed=seed + 100, epochs=epochs, device=device
            )

            def discovery_eval(candidate):
                fut, old = _evaluate(kind, candidate, support, discovery, retention_discovery,
                                     atom_dims, bond_dims, seed=seed + 100, epochs=epochs, device=device)
                return {"future_gains": (base_disc - fut).tolist(),
                        "old_task_damages": (old - base_ret).tolist()}

            def validation_eval(candidate):
                fut, old = _evaluate(kind, candidate, support, validation, retention_validation,
                                     atom_dims, bond_dims, seed=seed + 200, epochs=epochs, device=device)
                base_fut, base_old = _evaluate(
                    kind, Candidate("baseline", "No edge thinning", payload="1.0"),
                    support, validation, retention_validation, atom_dims, bond_dims,
                    seed=seed + 200, epochs=epochs, device=device
                )
                return {"future_gains": (base_fut - fut).tolist(),
                        "old_task_damages": (old - base_old).tolist()}

            controller = RIDFramework(
                {"architecture": kind, "edge_keep_probability": 1.0},
                retention_weight=1.0, retention_budget=0.10, confidence_z=1.645
            )
            decision = controller.evaluate_and_apply_validated(
                candidates, discovery_eval, validation_eval
            )
            keep = float(decision.selected.candidate.payload) if decision.selected else 1.0
            baseline_model = _fit(kind, support, atom_dims, bond_dims, seed=seed + 300,
                                  epochs=epochs, device=device, keep_probability=1.0)
            rid_model = _fit(kind, support, atom_dims, bond_dims, seed=seed + 300,
                             epochs=epochs, device=device, keep_probability=keep)
            valid_pred, valid_y, _ = _predictions(baseline_model, official_valid, device)
            rid_valid_pred, _, _ = _predictions(rid_model, official_valid, device)
            valid_base_auc = evaluator.eval({"y_true": valid_y.reshape(-1, 1), "y_pred": valid_pred.reshape(-1, 1)})["rocauc"]
            valid_rid_auc = evaluator.eval({"y_true": valid_y.reshape(-1, 1), "y_pred": rid_valid_pred.reshape(-1, 1)})["rocauc"]
            rows.append({
                "seed": seed, "architecture": kind, "selected_edge_keep_probability": keep,
                "rid_committed": decision.committed_version is not None,
                "official_valid_roc_auc_baseline": float(valid_base_auc),
                "official_valid_roc_auc_rid": float(valid_rid_auc),
                "official_valid_roc_auc_difference": float(valid_rid_auc - valid_base_auc),
                "support_graphs": len(support), "discovery_graphs": len(discovery),
                "validation_graphs": len(validation), "retention_graphs_per_gate": retention_size,
                "official_valid_graphs": len(official_valid),
                "epochs": epochs,
            })

    summary = {}
    for kind in ("gcn", "gat"):
        group = [r for r in rows if r["architecture"] == kind]
        differences = np.asarray([r["official_valid_roc_auc_difference"] for r in group])
        mean = float(differences.mean())
        se = float(differences.std(ddof=1) / math.sqrt(len(differences))) if len(differences) > 1 else float("nan")
        summary[kind] = {
            "episodes": len(group), "mean_validation_roc_auc_difference": mean,
            "descriptive_normal_95pct_interval": [mean - 1.96 * se, mean + 1.96 * se] if math.isfinite(se) else None,
            "rid_commit_rate": float(np.mean([r["rid_committed"] for r in group])),
            "mean_validation_roc_auc_baseline": float(np.mean([r["official_valid_roc_auc_baseline"] for r in group])),
            "mean_validation_roc_auc_rid": float(np.mean([r["official_valid_roc_auc_rid"] for r in group])),
        }
    try:
        ogb_version = importlib.metadata.version("ogb")
    except importlib.metadata.PackageNotFoundError:
        ogb_version = "unknown"
    result = {
        "dataset": "ogbg-molhiv", "split": "official scaffold split",
        "status": "real_dataset_experiment_descriptive_not_confirmatory",
        "seeds": seeds, "epochs": epochs, "device": str(device),
        "dataset_size": len(dataset), "official_split_sizes": {k: len(v) for k, v in split.items()},
        "versions": {"python": sys.version, "torch": torch.__version__,
                     "torch_geometric": importlib.metadata.version("torch-geometric"),
                     "ogb": ogb_version, "numpy": np.__version__},
        "git_sha": os.environ.get("GITHUB_SHA", "not-provided"),
        "elapsed_seconds": time.perf_counter() - started,
        "summary": summary, "runs": rows,
        "limitations": [
            "The internal RID gate partitions are random stratified subsets of official train, not scaffold-disjoint from each other.",
            "The official test partition is never indexed, predicted on, or evaluated by this experiment module.",
            "Official validation is a development metric and repeated CI executions are not confirmatory evidence.",
            "Edge thinning is training-time structural regularization, not a general knowledge-graph edit.",
            "Support-only training from scratch is a deliberately constrained few-shot setup and may underfit.",
            "Seed-level intervals are descriptive; graph-level uncertainty and multiple-testing corrections are still required.",
            "No superiority claim follows without preregistered replication and independent review.",
        ],
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    import csv
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--root", default="data/ogb")
    parser.add_argument("--output-dir", default="ogb-molhiv-results")
    parser.add_argument("--device", default=None)
    parser.add_argument("--support-size", type=int, default=256)
    parser.add_argument("--discovery-size", type=int, default=256)
    parser.add_argument("--validation-size", type=int, default=256)
    parser.add_argument("--retention-size", type=int, default=256)
    args = parser.parse_args(argv)
    result = run_ogb_molhiv(
        seeds=args.seeds, epochs=args.epochs, root=args.root, output_dir=args.output_dir,
        device=args.device, support_size=args.support_size, discovery_size=args.discovery_size,
        validation_size=args.validation_size, retention_size=args.retention_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
