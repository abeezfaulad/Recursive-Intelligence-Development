"""Masked multi-label GNN adapter for GOOD-PCBA; NaN labels are ignored."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

def _torch_stack():
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
        from torch_geometric.nn import GCNConv, global_mean_pool
    except ImportError as exc:
        raise ImportError('Install optional dependencies with python -m pip install "ridpy[gnn]".') from exc
    return torch, nn, F, GCNConv, global_mean_pool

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

class GoodPCBAGNN:
    """Two-layer GCN, graph mean pooling, and multi-label logit head."""
    def __new__(cls, in_channels: int, num_tasks: int, hidden_channels: int = 64, dropout: float = 0.2):
        torch, nn, F, GCNConv, global_mean_pool = _torch_stack()
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = GCNConv(in_channels, hidden_channels)
                self.conv2 = GCNConv(hidden_channels, hidden_channels)
                self.norm1 = nn.BatchNorm1d(hidden_channels)
                self.norm2 = nn.BatchNorm1d(hidden_channels)
                self.dropout = float(dropout)
                self.head = nn.Linear(hidden_channels, num_tasks)
            def forward(self, batch):
                x = F.relu(self.norm1(self.conv1(batch.x.float(), batch.edge_index)))
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = F.relu(self.norm2(self.conv2(x, batch.edge_index)))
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
