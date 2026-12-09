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


def run_ogb_molhiv(*, seeds=2, epochs=20, root="data/ogb", output_dir="ogb-molhiv-results",
                   device=None, support_size=256, discovery_size=256,
                   validation_size=256, retention_size=256):
    """Disabled: OGB MolHIV is not approved for RID V2 data use.

    Source-specific dataset rights and the confirmatory S1 protocol have not
    been cleared. The partition helper remains available for synthetic tests;
    this runner must not download, load, or evaluate OGB data.
    """
    raise RuntimeError(
        "OGB MolHIV experiments are disabled: dataset rights and confirmatory "
        "protocol approval are unresolved."
    )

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
