"""Categorical, bond-aware GINE model and masked multi-label metrics for GOOD-PCBA."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _torch_stack():
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
        from torch_geometric.nn import GINEConv, global_mean_pool
    except ImportError as exc:
        raise ImportError(
            'Install optional dependencies with python -m pip install "ridpy[gnn]".'
        ) from exc
    return torch, nn, F, GINEConv, global_mean_pool


def masked_bce_with_logits(logits, targets):
    """Mean BCE over finite labels; all-missing batches yield differentiable zero."""
    torch, _, F, _, _ = _torch_stack()
    if logits.shape != targets.shape:
        raise ValueError("logits and targets must have identical shapes")
    observed = torch.isfinite(targets)
    if not bool(observed.any()):
        return logits.sum() * 0.0
    safe = torch.where(observed, targets, torch.zeros_like(targets))
    if bool(((safe[observed] != 0) & (safe[observed] != 1)).any()):
        raise ValueError("observed targets must be binary (0 or 1)")
    return F.binary_cross_entropy_with_logits(logits, safe, reduction="none")[observed].mean()


def per_task_average_precision(targets, probabilities):
    """Per-task AP; tasks without both observed classes are NaN."""
    from sklearn.metrics import average_precision_score
    y, p = np.asarray(targets, dtype=float), np.asarray(probabilities, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if p.shape != y.shape:
        raise ValueError("targets and probabilities must have identical shapes")
    scores = []
    for task in range(y.shape[1]):
        mask = np.isfinite(y[:, task])
        task_y = y[mask, task]
        scores.append(float(average_precision_score(task_y, p[mask, task]))
                      if task_y.size and np.unique(task_y).size == 2 else float("nan"))
    return np.asarray(scores, dtype=float)


def macro_average_precision(targets, probabilities):
    values = per_task_average_precision(targets, probabilities)
    valid = np.isfinite(values)
    if not valid.any():
        raise ValueError("no task has both positive and negative observed labels")
    return float(values[valid].mean())


def _encode_categories(values, cardinalities):
    """Shift known nonnegative IDs by one; reserve zero for unknown/missing IDs."""
    torch, _, _, _, _ = _torch_stack()
    if values.is_floating_point():
        if not bool(torch.isfinite(values).all()) or not bool((values == values.round()).all()):
            raise ValueError("categorical feature IDs must be finite integers")
    values = values.long()
    if values.ndim == 1:
        values = values.unsqueeze(-1)
    if values.shape[-1] != len(cardinalities):
        raise ValueError("feature width does not match fitted training vocabulary")
    columns = []
    for index, cardinality in enumerate(cardinalities):
        value = values[:, index]
        valid = (value >= 0) & (value < cardinality - 1)
        columns.append(torch.where(valid, value + 1, torch.zeros_like(value)))
    return torch.stack(columns, dim=-1)


class GoodPCBAGNN:
    """Two-layer bond-aware GINE with train-fitted categorical vocabularies.

    Cardinalities must be computed from the training split only. Index zero in
    every embedding is reserved for unknown categories, preventing validation
    or test feature values from expanding the vocabulary.
    """
    def __new__(
        cls,
        atom_feature_cardinalities: tuple[int, ...],
        bond_feature_cardinalities: tuple[int, ...],
        num_tasks: int,
        hidden_channels: int = 64,
        dropout: float = 0.2,
    ):
        torch, nn, F, GINEConv, global_mean_pool = _torch_stack()
        if not atom_feature_cardinalities or any(int(x) < 1 for x in atom_feature_cardinalities):
            raise ValueError("atom feature cardinalities must be positive")
        if not bond_feature_cardinalities or any(int(x) < 1 for x in bond_feature_cardinalities):
            raise ValueError("bond feature cardinalities must be positive")
        if num_tasks < 1 or hidden_channels < 4:
            raise ValueError("num_tasks must be positive and hidden_channels at least four")

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.atom_cardinalities = tuple(int(x) for x in atom_feature_cardinalities)
                self.bond_cardinalities = tuple(int(x) for x in bond_feature_cardinalities)
                self.atom_embeddings = nn.ModuleList(
                    [nn.Embedding(cardinality, hidden_channels, padding_idx=0)
                     for cardinality in self.atom_cardinalities]
                )
                self.bond_embeddings = nn.ModuleList(
                    [nn.Embedding(cardinality, hidden_channels, padding_idx=0)
                     for cardinality in self.bond_cardinalities]
                )
                def mlp():
                    return nn.Sequential(
                        nn.Linear(hidden_channels, hidden_channels),
                        nn.ReLU(),
                        nn.Linear(hidden_channels, hidden_channels),
                    )
                self.conv1 = GINEConv(mlp(), edge_dim=hidden_channels)
                self.conv2 = GINEConv(mlp(), edge_dim=hidden_channels)
                self.norm1 = nn.LayerNorm(hidden_channels)
                self.norm2 = nn.LayerNorm(hidden_channels)
                self.dropout = float(dropout)
                self.head = nn.Linear(hidden_channels, num_tasks)

            def _sum_embeddings(self, values, embeddings, cardinalities):
                encoded = _encode_categories(values, cardinalities)
                return sum(embedding(encoded[:, i]) for i, embedding in enumerate(embeddings))

            def forward(self, batch):
                x = self._sum_embeddings(
                    batch.x, self.atom_embeddings, self.atom_cardinalities
                )
                edge_index = batch.edge_index
                edge_attr = getattr(batch, "edge_attr", None)
                if edge_attr is None:
                    edge = x.new_zeros((edge_index.shape[1], x.shape[-1]))
                else:
                    edge = self._sum_embeddings(
                        edge_attr, self.bond_embeddings, self.bond_cardinalities
                    )
                x = F.relu(self.norm1(self.conv1(x, edge_index, edge_attr=edge)))
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = F.relu(self.norm2(self.conv2(x, edge_index, edge_attr=edge)))
                return self.head(global_mean_pool(x, batch.batch))

        return Model()


@dataclass(frozen=True)
class Evaluation:
    mean_loss: float
    macro_average_precision: float
    per_task_average_precision: tuple[float, ...]
    graph_losses: tuple[float, ...]
    observed_label_count: int
    evaluable_task_count: int


def _graph_losses(logits, targets):
    torch, _, F, _, _ = _torch_stack()
    observed = torch.isfinite(targets)
    safe = torch.where(observed, targets, torch.zeros_like(targets))
    losses = F.binary_cross_entropy_with_logits(logits, safe, reduction="none")
    counts = observed.sum(dim=1)
    totals = (losses * observed).sum(dim=1)
    return torch.where(counts > 0, totals / counts.clamp_min(1), torch.nan)


def train_epoch(model, loader, optimizer, device="cpu"):
    torch, _, _, _, _ = _torch_stack()
    model.train()
    total, steps = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        targets = batch.y.float()
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        if not bool(torch.isfinite(targets).any()):
            continue
        optimizer.zero_grad(set_to_none=True)
        loss = masked_bce_with_logits(model(batch), targets)
        if loss.requires_grad and bool(torch.isfinite(loss)):
            loss.backward()
            optimizer.step()
        total += float(loss.detach().cpu())
        steps += 1
    if not steps:
        raise ValueError("training loader has no batches with observed labels")
    return total / steps


def evaluate(model, loader, device="cpu"):
    """Return aggregate metrics and per-graph losses for RID gate analysis."""
    torch, _, _, _, _ = _torch_stack()
    model.eval()
    ys, ps, graph_losses = [], [], []
    loss_sum, batches, observed_count = 0.0, 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            y = batch.y.float()
            if y.ndim == 1:
                y = y.reshape(-1, 1)
            logits = model(batch)
            mask = torch.isfinite(y)
            element_losses = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.where(mask, y, torch.zeros_like(y)), reduction="none"
            )
            loss_sum += float(element_losses[mask].sum().cpu())
            batches += 1
            observed_count += int(mask.sum().cpu())
            ys.append(y.cpu().numpy())
            ps.append(torch.sigmoid(logits).cpu().numpy())
            graph_losses.extend(_graph_losses(logits, y).cpu().numpy().tolist())
    if not batches:
        raise ValueError("evaluation loader is empty")
    y, p = np.concatenate(ys), np.concatenate(ps)
    per_task = per_task_average_precision(y, p)
    valid = np.isfinite(per_task)
    mean_loss = loss_sum / observed_count if observed_count else float("nan")
    return Evaluation(mean_loss, float(per_task[valid].mean()) if valid.any() else float("nan"),
                      tuple(float(x) for x in per_task), tuple(float(x) for x in graph_losses),
                      observed_count, int(valid.sum()))
