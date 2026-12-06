"""Two-layer graph classifiers used in the optional RID GNN laboratory."""
from __future__ import annotations

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch_geometric.nn import GATConv, GCNConv, global_mean_pool
except ImportError as exc:
    raise ImportError(
        'The GCN/GAT lab requires optional dependencies; install with '
        'python -m pip install -e ".[gnn]".'
    ) from exc


class GraphEncoder(nn.Module):
    """Two-layer GCN or GAT with graph-level mean pooling."""

    def __init__(self, kind: str, in_channels: int, hidden_channels: int = 16,
                 dropout: float = 0.2):
        super().__init__()
        kind = kind.lower()
        if kind not in {"gcn", "gat"}:
            raise ValueError("kind must be 'gcn' or 'gat'")
        self.kind = kind
        self.dropout = float(dropout)
        if kind == "gcn":
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, hidden_channels)
            first_width = hidden_channels
        else:
            heads = 2
            self.conv1 = GATConv(in_channels, hidden_channels, heads=heads,
                                 concat=True, dropout=dropout)
            self.conv2 = GATConv(hidden_channels * heads, hidden_channels,
                                 heads=1, concat=False, dropout=dropout)
            first_width = hidden_channels * heads
        self.norm1 = nn.LayerNorm(first_width)
        self.norm2 = nn.LayerNorm(hidden_channels)

    def forward(self, data, *, edge_keep_probability: float = 1.0):
        if not 0.0 < edge_keep_probability <= 1.0:
            raise ValueError("edge_keep_probability must be in (0, 1]")
        edge_index = data.edge_index
        if self.training and edge_keep_probability < 1.0 and edge_index.numel():
            keep = torch.rand(edge_index.size(1), device=edge_index.device) < edge_keep_probability
            edge_index = edge_index[:, keep]
        x = F.relu(self.norm1(self.conv1(data.x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.norm2(self.conv2(x, edge_index)))
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return global_mean_pool(x, batch)


class GraphClassifier(nn.Module):
    def __init__(self, kind: str, in_channels: int, hidden_channels: int = 16,
                 dropout: float = 0.2, classes: int = 2):
        super().__init__()
        self.encoder = GraphEncoder(kind, in_channels, hidden_channels, dropout)
        self.head = nn.Linear(hidden_channels, classes)

    def forward(self, data, *, edge_keep_probability: float = 1.0):
        return self.head(self.encoder(data, edge_keep_probability=edge_keep_probability))
