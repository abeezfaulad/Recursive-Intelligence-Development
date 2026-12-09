"""Categorical, bond-aware GINE model and masked multi-label metrics for GOOD-PCBA."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import numpy as np

from rid.structure import RIDStructure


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
        rid_structure: RIDStructure | None = None,
        include_relationship_interactions: bool = True,
        rid_relationship_gates=None,
        max_structural_features: int = 4096,
    ):
        torch, nn, F, GINEConv, global_mean_pool = _torch_stack()
        if not atom_feature_cardinalities or any(int(x) < 1 for x in atom_feature_cardinalities):
            raise ValueError("atom feature cardinalities must be positive")
        if not bond_feature_cardinalities or any(int(x) < 1 for x in bond_feature_cardinalities):
            raise ValueError("bond feature cardinalities must be positive")
        if num_tasks < 1 or hidden_channels < 4:
            raise ValueError("num_tasks must be positive and hidden_channels at least four")
        if rid_structure is not None and not isinstance(rid_structure, RIDStructure):
            raise TypeError("rid_structure must be a RIDStructure or None")
        if not isinstance(include_relationship_interactions, bool):
            raise TypeError("include_relationship_interactions must be a bool")
        if rid_structure is not None and len(rid_structure.nodes) != hidden_channels:
            raise ValueError("rid_structure node count must equal hidden_channels")
        if (
            isinstance(max_structural_features, bool)
            or not isinstance(max_structural_features, int)
            or max_structural_features < hidden_channels
        ):
            raise ValueError("max_structural_features must be an integer >= hidden_channels")
        relationship_count = 0 if rid_structure is None else len(rid_structure.relationships)
        interaction_count = (
            relationship_count * (relationship_count - 1) // 2
            if include_relationship_interactions else 0
        )
        structural_feature_dim = hidden_channels + relationship_count + interaction_count
        if structural_feature_dim > max_structural_features:
            raise ValueError(
                f"RID structural feature count {structural_feature_dim} exceeds "
                f"max_structural_features={max_structural_features}"
            )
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
                self.rid_structure = rid_structure
                self.include_relationship_interactions = include_relationship_interactions
                if rid_structure is None:
                    self.rid_relationship_specs = ()
                else:
                    node_index = {name: index for index, name in enumerate(rid_structure.nodes)}
                    self.rid_relationship_specs = tuple(
                        (node_index[item.source], node_index[item.target], float(item.weight))
                        for item in rid_structure.relationships
                    )
                self.register_buffer(
                    "rid_relationship_indices",
                    torch.tensor(
                        [(source, target) for source, target, _ in self.rid_relationship_specs],
                        dtype=torch.long,
                    ).reshape(-1, 2),
                    persistent=True,
                )
                self.register_buffer(
                    "rid_relationship_weights",
                    torch.tensor(
                        [weight for _, _, weight in self.rid_relationship_specs],
                        dtype=torch.float32,
                    ),
                    persistent=True,
                )
                relationship_count = len(self.rid_relationship_specs)
                if rid_relationship_gates is None:
                    gate_values = (1.0,) * relationship_count
                else:
                    if not isinstance(rid_relationship_gates, (tuple, list)):
                        raise TypeError("rid_relationship_gates must be a tuple/list or None")
                    if len(rid_relationship_gates) != relationship_count:
                        raise ValueError("rid_relationship_gates length must match relationship count")
                    gate_values = tuple(float(value) for value in rid_relationship_gates)
                    if any(not np.isfinite(value) or value < 0.0 for value in gate_values):
                        raise ValueError("RID relationship gates must be finite and non-negative")
                self.register_buffer(
                    "rid_relationship_gates",
                    torch.tensor(gate_values, dtype=torch.float32),
                    persistent=True,
                )
                self.rid_structural_feature_dim = structural_feature_dim
                self.max_structural_features = max_structural_features
                self.head = nn.Linear(self.rid_structural_feature_dim, num_tasks)

            def _sum_embeddings(self, values, embeddings, cardinalities):
                encoded = _encode_categories(values, cardinalities)
                return sum(embedding(encoded[:, i]) for i, embedding in enumerate(embeddings))

            def apply_rid_structure_features(self, pooled):
                """Apply the differentiable RID relationship map to pooled GINE states."""
                if pooled.ndim != 2 or pooled.shape[1] != hidden_channels:
                    raise ValueError(
                        f"pooled states must have shape (batch, {hidden_channels})"
                    )
                if self.rid_relationship_indices.shape[0] == 0:
                    return pooled
                relationship_features = (
                    pooled.index_select(1, self.rid_relationship_indices[:, 0])
                    * pooled.index_select(1, self.rid_relationship_indices[:, 1])
                    * self.rid_relationship_weights.unsqueeze(0)
                    * self.rid_relationship_gates.unsqueeze(0)
                )
                feature_parts = [pooled, relationship_features]
                if (
                    self.include_relationship_interactions
                    and relationship_features.shape[1] > 1
                ):
                    interaction_features = torch.stack(
                        [
                            relationship_features[:, left] * relationship_features[:, right]
                            for left, right in combinations(
                                range(relationship_features.shape[1]), 2
                            )
                        ],
                        dim=1,
                    )
                    feature_parts.append(interaction_features)
                return torch.cat(feature_parts, dim=1)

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
                pooled = global_mean_pool(x, batch.batch)
                pooled = self.apply_rid_structure_features(pooled)
                return self.head(pooled)

        return Model()



def goodpcba_gine_edge_stability_bound(model, graph_a, graph_b):
    """Compute a conservative inference-time logit-drift bound for edge edits.

    Preconditions: one graph per input; same node count and categorical atom
    features; common directed edges retain identical categorical bond features;
    fixed model parameters; eval mode (dropout disabled); unique directed edges.
    The bound is for topology-only edge additions/deletions, not training
    trajectories, support adaptation, or changes to node/edge categories.
    """
    torch, _, _, _, _ = _torch_stack()
    if model.training:
        raise ValueError("model must be in eval mode so dropout is disabled")
    if graph_a.x.shape != graph_b.x.shape or not torch.equal(graph_a.x, graph_b.x):
        raise ValueError("the compared graphs must have identical node features")
    if graph_a.x.ndim != 2:
        raise ValueError("node features must be a two-dimensional categorical matrix")
    if graph_a.edge_attr is None or graph_b.edge_attr is None:
        raise ValueError("both graphs must provide categorical edge_attr")
    if graph_a.edge_index.shape[0] != 2 or graph_b.edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, number_of_edges)")
    n_nodes = int(graph_a.x.shape[0])
    if int(graph_b.x.shape[0]) != n_nodes:
        raise ValueError("the compared graphs must have the same node count")

    def edge_map(graph):
        result = {}
        edge_index = graph.edge_index.detach().cpu().T.tolist()
        edge_attr = graph.edge_attr.detach().cpu().tolist()
        if len(edge_index) != len(edge_attr):
            raise ValueError("edge_attr rows must align with edge_index")
        for (source, target), attributes in zip(edge_index, edge_attr):
            key = (int(source), int(target))
            if key in result:
                raise ValueError("duplicate directed edges are not supported by this certificate")
            result[key] = tuple(int(value) for value in attributes)
        return result

    edges_a, edges_b = edge_map(graph_a), edge_map(graph_b)
    common = set(edges_a).intersection(edges_b)
    if any(edges_a[key] != edges_b[key] for key in common):
        raise ValueError("common directed edges must retain identical bond attributes")
    changed_a, changed_b = set(edges_a) - common, set(edges_b) - common
    changed_counts = [0] * n_nodes
    degrees = [0] * n_nodes
    for _, target in set(edges_a).union(edges_b):
        degrees[target] += 1
    for _, target in changed_a.union(changed_b):
        changed_counts[target] += 1
    max_degree = max(degrees, default=0)
    max_changed = max(changed_counts, default=0)

    with torch.no_grad():
        node_a = model._sum_embeddings(
            graph_a.x, model.atom_embeddings, model.atom_cardinalities
        )
        node_b = model._sum_embeddings(
            graph_b.x, model.atom_embeddings, model.atom_cardinalities
        )
        if not torch.equal(node_a, node_b):
            raise AssertionError("identical atom categories did not produce identical embeddings")
        h0 = float(torch.linalg.vector_norm(node_a, dim=1).max().cpu())

        def edge_bound(graph, conv):
            embedded = model._sum_embeddings(
                graph.edge_attr, model.bond_embeddings, model.bond_cardinalities
            )
            projected = conv.lin(embedded) if conv.lin is not None else embedded
            if projected.shape[0] == 0:
                return 0.0
            return float(torch.linalg.vector_norm(projected, dim=1).max().cpu())

        def layer_constants(conv, norm):
            first, second = conv.nn[0], conv.nn[2]
            mlp_lip = float(
                torch.linalg.matrix_norm(first.weight, ord=2).cpu()
                * torch.linalg.matrix_norm(second.weight, ord=2).cpu()
            )
            ln_lip = float(norm.weight.detach().abs().max().cpu()) / (float(norm.eps) ** 0.5)
            gamma = float(norm.weight.detach().abs().max().cpu())
            beta = float(torch.linalg.vector_norm(norm.bias.detach()).cpu())
            hidden_bound = (model.head.in_features * 0.0 + model.conv1.nn[0].out_features) ** 0.5 * gamma + beta
            epsilon = float(conv.eps.detach().cpu()) if torch.is_tensor(conv.eps) else float(conv.eps)
            return mlp_lip, ln_lip, hidden_bound, abs(1.0 + epsilon)

        layers = (
            (model.conv1, model.norm1, edge_bound(graph_a, model.conv1), edge_bound(graph_b, model.conv1)),
            (model.conv2, model.norm2, edge_bound(graph_a, model.conv2), edge_bound(graph_b, model.conv2)),
        )
        d = 0.0
        hidden_bounds = []
        recurrence = []
        for conv, norm, edge_a, edge_b in layers:
            mlp_lip, ln_lip, hidden_bound, self_scale = layer_constants(conv, norm)
            edge_norm = max(edge_a, edge_b)
            message_bound = hidden_bounds[-1] + edge_norm if hidden_bounds else h0 + edge_norm
            next_d = ln_lip * mlp_lip * (
                (self_scale + max_degree) * d + max_changed * message_bound
            )
            hidden_bounds.append(hidden_bound)
            recurrence.append({
                "mlp_lipschitz": mlp_lip,
                "layernorm_lipschitz": ln_lip,
                "edge_embedding_norm_bound": edge_norm,
                "message_norm_bound": message_bound,
                "self_scale": self_scale,
                "layer_output_difference_bound": next_d,
                "layer_output_norm_bound": hidden_bound,
            })
            d = next_d

        pooled_bound = hidden_bounds[-1]
        feature_squared = d * d
        relation_bounds = []
        relation_abs_bounds = []
        for index, (_, _, weight) in enumerate(model.rid_relationship_specs):
            gate = float(model.rid_relationship_gates[index].detach().cpu())
            multiplier = abs(float(weight) * gate)
            delta = 2.0 * multiplier * pooled_bound * d
            magnitude = multiplier * pooled_bound * pooled_bound
            relation_bounds.append(delta)
            relation_abs_bounds.append(magnitude)
            feature_squared += delta * delta

        pair_bounds = []
        if model.include_relationship_interactions:
            for left, right in combinations(range(len(relation_bounds)), 2):
                delta = (
                    relation_abs_bounds[left] * relation_bounds[right]
                    + relation_abs_bounds[right] * relation_bounds[left]
                )
                pair_bounds.append(delta)
                feature_squared += delta * delta

        feature_bound = feature_squared ** 0.5
        head_lip = float(torch.linalg.matrix_norm(model.head.weight, ord=2).cpu())
        logit_bound = head_lip * feature_bound

    return {
        "logit_l2_difference_bound": float(logit_bound),
        "pooled_representation_difference_bound": float(d),
        "pooled_representation_norm_bound": float(pooled_bound),
        "feature_map_difference_bound": float(feature_bound),
        "head_operator_norm": float(head_lip),
        "max_degree": int(max_degree),
        "max_changed_in_edges_per_node": int(max_changed),
        "changed_directed_edges": int(len(changed_a) + len(changed_b)),
        "layer_certificates": recurrence,
        "relation_feature_difference_bounds": relation_bounds,
        "pair_interaction_difference_bounds": pair_bounds,
        "assumptions": [
            "same node set and categorical atom features",
            "common directed edges have identical categorical bond features",
            "fixed model parameters and eval mode",
            "unique directed edges and one graph per input",
            "the stated GINE architecture with two Linear-ReLU-Linear MLP blocks and LayerNorm",
        ],
    }

@dataclass(frozen=True)
class Evaluation:
    mean_loss: float
    macro_average_precision: float
    per_task_average_precision: tuple[float, ...]
    graph_losses: tuple[float, ...]
    observed_label_count: int
    evaluable_task_count: int



def clipped_bce_per_graph_losses(logits, targets, *, logit_clip: float):
    """Return finite per-graph BCE losses after predeclared logit clipping.

    Graphs with no observed labels are omitted, matching
    goodpcba_scaffold_cluster_ids. For binary labels and logits clipped to
    [-C,C], each returned graph loss lies in [0, log(1+exp(C))].
    Clipping changes the evaluation estimand and must be frozen in advance.
    """
    torch, _, F, _, _ = _torch_stack()
    if not np.isfinite(logit_clip) or logit_clip <= 0:
        raise ValueError("logit_clip must be finite and positive")
    if logits.shape != targets.shape:
        raise ValueError("logits and targets must have identical shapes")
    observed = torch.isfinite(targets)
    safe = torch.where(observed, targets, torch.zeros_like(targets))
    if bool(((safe[observed] != 0) & (safe[observed] != 1)).any()):
        raise ValueError("observed targets must be binary (0 or 1)")
    clipped = torch.clamp(logits, min=-float(logit_clip), max=float(logit_clip))
    losses = F.binary_cross_entropy_with_logits(clipped, safe, reduction="none")
    counts = observed.sum(dim=1)
    totals = (losses * observed).sum(dim=1)
    per_graph = totals / counts.clamp_min(1)
    return per_graph[counts > 0]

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

def _as_graph_batch(partition, device="cpu"):
    """Collate a Data, Batch, or sequence of molecular graphs without labels leaking."""
    torch, _, _, _, _ = _torch_stack()
    try:
        from torch_geometric.data import Batch, Data
    except ImportError as exc:
        raise ImportError('Install optional dependencies with "ridpy[gnn]".') from exc
    if isinstance(partition, Batch):
        batch = partition
    elif isinstance(partition, Data):
        batch = Batch.from_data_list([partition])
    elif isinstance(partition, (tuple, list)):
        if not partition or any(not isinstance(item, Data) for item in partition):
            raise ValueError("partition must contain at least one PyG Data graph")
        batch = Batch.from_data_list(list(partition))
    else:
        raise TypeError("partition must be a PyG Data, Batch, or sequence of Data")
    return batch.to(device)


def _as_graph_list(partition):
    """Normalize PyG graph containers without collating the full support set."""
    try:
        from torch_geometric.data import Batch, Data
    except ImportError as exc:
        raise ImportError('Install optional dependencies with "ridpy[gnn]".') from exc
    if isinstance(partition, Batch):
        graphs = partition.to_data_list()
    elif isinstance(partition, Data):
        graphs = [partition]
    elif isinstance(partition, (tuple, list)):
        if not partition or any(not isinstance(item, Data) for item in partition):
            raise ValueError("partition must contain at least one PyG Data graph")
        graphs = list(partition)
    else:
        raise TypeError("partition must be a PyG Data, Batch, or sequence of Data")
    return graphs


def adapt_goodpcba_gnn(
    model,
    support,
    *,
    steps: int = 20,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    batch_size: int | None = None,
    device: str = "cpu",
):
    """Adapt a copied GOOD-PCBA GNN on fixed support data.

    With batch_size=None, steps retains legacy full-support gradient-step
    behavior. With a positive batch_size, steps is the number of deterministic
    (unshuffled) epochs over all support graphs, avoiding a single giant batch.
    Fix batch_size and steps identically across every policy arm.
    """
    import math
    torch, _, _, _, _ = _torch_stack()
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not math.isfinite(float(learning_rate)) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(float(weight_decay)) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if batch_size is not None and (
        isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
    ):
        raise ValueError("batch_size must be None or a positive integer")

    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    if batch_size is None:
        batch = _as_graph_batch(support, device=device)
        targets = batch.y.float()
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        if not bool(torch.isfinite(targets).any()):
            raise ValueError("few-shot support contains no observed assay labels")
        batches = [batch] * steps
    else:
        try:
            from torch_geometric.loader import DataLoader
        except ImportError as exc:
            raise ImportError('Install optional dependencies with "ridpy[gnn]".') from exc
        graphs = _as_graph_list(support)
        if not any(
            getattr(graph, "y", None) is not None
            and bool(torch.isfinite(graph.y).any())
            for graph in graphs
        ):
            raise ValueError("few-shot support contains no observed assay labels")
        batches = [
            batch.to(device)
            for _ in range(steps)
            for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False)
        ]

    for batch in batches:
        targets = batch.y.float()
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        if not bool(torch.isfinite(targets).any()):
            continue
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = masked_bce_with_logits(model(batch), targets)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("few-shot adaptation produced a non-finite loss")
        loss.backward()
        optimizer.step()
    return model


def goodpcba_per_graph_losses(model, partition, *, device: str = "cpu") -> np.ndarray:
    """Return finite observed-label mean BCE losses, one per evaluable graph.

    Graphs with no observed assay labels are omitted. Since graph labels are
    preserved by the intervention adapter, paired baseline/candidate calls
    omit the same graph indices. These are losses for RID gate evaluation,
    not average-precision benchmark metrics.
    """
    torch, _, _, _, _ = _torch_stack()
    batch = _as_graph_batch(partition, device=device)
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        targets = batch.y.float()
        if targets.ndim == 1:
            targets = targets.reshape(-1, 1)
        logits = model(batch)
        values = _graph_losses(logits, targets).detach().cpu().numpy().reshape(-1)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("partition contains no graphs with observed assay labels")
    return values[finite].astype(float, copy=False)


def make_goodpcba_gine_state_transform(interventions):
    """Create label-preserving internal-state interventions for a GOOD-PCBA GINE.

    `interventions` maps candidate IDs to (parameter_name, positive_scale).
    Only bond-embedding tables and GINE message MLP weights are eligible. The
    transform edits a freshly copied model, never the molecular graph or its
    assay labels. This is a parameter-state intervention, not a graph edit or
    evidence that the chosen parameter has a semantic relationship meaning.

    Example:
        transform = make_goodpcba_gine_state_transform({
            "bond-embedding-attenuation": ("bond_embeddings.0.weight", 0.9),
            "message-1-amplification": ("conv1.nn.0.weight", 1.1),
        })
    """
    import math
    from collections.abc import Mapping

    if not isinstance(interventions, Mapping) or not interventions:
        raise ValueError("interventions must be a non-empty mapping")
    normalized = {}
    for candidate_id, specification in interventions.items():
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate IDs must be non-empty strings")
        if (
            not isinstance(specification, (tuple, list))
            or len(specification) != 2
        ):
            raise ValueError("each intervention must be (parameter_name, scale)")
        parameter_name, scale = specification
        if not isinstance(parameter_name, str) or not parameter_name.strip():
            raise ValueError("parameter_name must be a non-empty string")
        if not (
            (
                parameter_name.startswith("bond_embeddings.")
                or parameter_name.startswith("conv1.nn.")
                or parameter_name.startswith("conv2.nn.")
            )
            and parameter_name.endswith(".weight")
        ):
            raise ValueError(
                "only bond_embeddings and conv1/conv2 message MLP parameters "
                "may be structurally intervened"
            )
        if isinstance(scale, bool):
            raise ValueError("scale must be a finite positive number different from one")
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0.0 or scale == 1.0:
            raise ValueError("scale must be finite, positive, and different from one")
        normalized[candidate_id] = (parameter_name, scale)

    def transform(model, candidate):
        candidate_id = getattr(candidate, "candidate_id", None)
        if candidate_id not in normalized:
            raise ValueError(f"no GINE state intervention registered for {candidate_id!r}")
        if not callable(getattr(model, "named_parameters", None)):
            raise TypeError("model must expose named_parameters()")
        parameter_name, scale = normalized[candidate_id]
        parameters = dict(model.named_parameters())
        if parameter_name not in parameters:
            raise ValueError(f"model has no parameter named {parameter_name!r}")
        torch, _, _, _, _ = _torch_stack()
        with torch.no_grad():
            parameters[parameter_name].mul_(scale)
        return model

    return transform


def propose_goodpcba_gine_state_interventions(
    model,
    *,
    parameter_names=None,
    scales=(0.9, 1.1),
    max_candidates: int = 8,
):
    """Build a bounded, deterministic candidate pool of GINE message-state edits.

    By default, the pool covers the first two bond-embedding tables and the
    first message-MLP weight in each GINE layer, when present. Each candidate
    multiplicatively scales exactly one parameter before few-shot adaptation.
    The returned transform leaves every molecular graph and assay label
    unchanged. This is a parameter-state proposal pool, not a semantic graph
    editor; its scientific value must be evaluated on independent episodes.

    Returns:
        (candidates, candidate_model_transform_fn)
    """
    import math
    from rid.core.evaluation import Candidate

    if not callable(getattr(model, "named_parameters", None)):
        raise TypeError("model must expose named_parameters()")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    parameters = dict(model.named_parameters())
    eligible = {
        name for name in parameters
        if (
            name.startswith("bond_embeddings.") and name.endswith(".weight")
        ) or name in {"conv1.nn.0.weight", "conv2.nn.0.weight"}
    }
    if parameter_names is None:
        preferred = (
            "bond_embeddings.0.weight",
            "bond_embeddings.1.weight",
            "conv1.nn.0.weight",
            "conv2.nn.0.weight",
        )
        selected_names = tuple(name for name in preferred if name in eligible)
    else:
        if isinstance(parameter_names, (str, bytes)):
            raise ValueError("parameter_names must be a sequence of parameter paths")
        selected_names = tuple(parameter_names)
        if any(not isinstance(name, str) or not name.strip() for name in selected_names):
            raise ValueError("parameter_names must contain non-empty parameter paths")
        if not selected_names or len(set(selected_names)) != len(selected_names):
            raise ValueError("parameter_names must be non-empty and unique")
        if any(name not in eligible for name in selected_names):
            raise ValueError("parameter_names contains a non-eligible GINE parameter")

    try:
        normalized_scales = tuple(sorted(float(value) for value in scales))
    except (TypeError, ValueError) as exc:
        raise ValueError("scales must contain finite positive values different from one") from exc
    if not normalized_scales or any(
        not math.isfinite(value) or value <= 0.0 or value == 1.0
        for value in normalized_scales
    ):
        raise ValueError("scales must contain finite positive values different from one")
    if len(set(normalized_scales)) != len(normalized_scales):
        raise ValueError("scales must be unique")
    if not selected_names:
        raise ValueError("model exposes no eligible GINE message-state parameters")

    specifications = {}
    candidates = []
    for name in selected_names:
        for scale in normalized_scales:
            candidate_id = f"gine-state:{name}:scale={scale:g}"
            specifications[candidate_id] = (name, scale)
            candidates.append(Candidate(
                candidate_id,
                f"Scale GINE message-state parameter {name} by {scale:g}",
            ))
            if len(candidates) > max_candidates:
                raise ValueError(
                    f"GINE state candidate pool exceeds max_candidates={max_candidates}"
                )
    return tuple(candidates), make_goodpcba_gine_state_transform(specifications)


def propose_goodpcba_rid_relationship_gate_interventions(
    model,
    *,
    target_gate: float = 1.0,
    max_candidates: int = 8,
):
    """Propose activation interventions for predeclared, currently inactive RID edges.

    The model must have been constructed with a superset RIDStructure and
    zero-initialized gates for candidate relationships. Activating a gate
    changes only the differentiable RID latent feature map; it does not alter
    the molecular graph or assay labels. Keeping the superset fixed preserves
    the GINE head dimension across every coalition, so exact FLIS can evaluate
    all subsets from the same model initialization.

    Returns:
        (candidates, candidate_model_transform_fn)
    """
    import math
    from rid.core.evaluation import Candidate

    structure = getattr(model, "rid_structure", None)
    gates = getattr(model, "rid_relationship_gates", None)
    if not isinstance(structure, RIDStructure) or gates is None:
        raise TypeError("model must be a GOOD-PCBA GINE with an RIDStructure")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if isinstance(target_gate, bool):
        raise ValueError("target_gate must be finite and positive")
    target_gate = float(target_gate)
    if not math.isfinite(target_gate) or target_gate <= 0.0:
        raise ValueError("target_gate must be finite and positive")

    current = tuple(float(value) for value in gates.detach().cpu().tolist())
    if len(current) != len(structure.relationships):
        raise ValueError("model gate state does not match RIDStructure relationships")
    inactive = [index for index, value in enumerate(current) if value == 0.0]
    if not inactive:
        raise ValueError("RIDStructure has no inactive relationship gates to propose")
    if len(inactive) > max_candidates:
        raise ValueError(
            f"inactive relationship count {len(inactive)} exceeds "
            f"max_candidates={max_candidates}"
        )

    specifications = {}
    candidates = []
    for index in inactive:
        relationship = structure.relationships[index]
        candidate_id = (
            f"rid-edge-activate:{index}:{relationship.source!r}->"
            f"{relationship.target!r}:{relationship.relation_type!r}"
        )
        specifications[candidate_id] = (index, target_gate)
        candidates.append(Candidate(
            candidate_id,
            "Activate predeclared RID relationship "
            f"{relationship.source!r} -> {relationship.target!r} "
            f"({relationship.relation_type})",
        ))

    def transform(candidate_model, candidate):
        candidate_id = getattr(candidate, "candidate_id", None)
        if candidate_id not in specifications:
            raise ValueError(f"no RID relationship gate intervention for {candidate_id!r}")
        candidate_structure = getattr(candidate_model, "rid_structure", None)
        candidate_gates = getattr(candidate_model, "rid_relationship_gates", None)
        if candidate_structure is None or candidate_gates is None:
            raise TypeError("candidate model is missing RID relationship gate state")
        if len(candidate_structure.relationships) != len(structure.relationships):
            raise ValueError("candidate model RIDStructure does not match proposal structure")
        if any(
            actual.key != expected.key or actual.weight != expected.weight
            for actual, expected in zip(candidate_structure.relationships, structure.relationships)
        ):
            raise ValueError(
                "candidate model RID relationship ordering/weights do not match proposal structure"
            )
        index, value = specifications[candidate_id]
        if index >= candidate_gates.numel():
            raise ValueError("candidate model relationship gate index is out of range")
        torch, _, _, _, _ = _torch_stack()
        with torch.no_grad():
            candidate_gates[index] = value
        return candidate_model

    return tuple(candidates), transform
