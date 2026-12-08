"""Development-only five-shot transfer pilot on GOOD-PCBA.

The script trains two matched GINE encoders on meta-training assay columns:
(1) plain GINE and (2) GINE with a fixed RID latent-relation feature map.
For each development assay it fits a fresh logistic readout from five positive
and five negative support molecules, then scores disjoint scaffold-group
discovery and validation molecules.

This module deliberately has no confirmatory/OOD-test mode. Confirmatory query
loading belongs in a separate, frozen runner after preregistration.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any, Sequence

import numpy as np

from rid.structure import RIDStructure, Relationship
from .gnn_lab.goodpcba_gnn import GoodPCBAGNN, masked_bce_with_logits
from .gnn_lab.goodpcba_loader import build_goodpcba_loaders


DEFAULT_C_VALUES = (0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0)
PILOT_SEEDS = (2026, 2027, 2028)
PILOT_MARGIN_SENSITIVITY = (0.01, 0.02, 0.05)


def _torch_stack():
    try:
        import torch
        from torch_geometric.loader import DataLoader
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score
    except ImportError as exc:
        raise ImportError(
            'Install with python -m pip install "ridpy[gnn]".'
        ) from exc
    return torch, DataLoader, LogisticRegression, average_precision_score


def _rid_latent_structure(hidden_channels: int) -> RIDStructure:
    """Predeclared, sparse matching over latent channels.

    Eight disjoint channel-pair relations are used. The structure is fixed
    before model training and does not depend on validation or test labels.
    FLIS-specific attribution is reserved for S3.
    """
    if hidden_channels < 16:
        raise ValueError("hidden_channels must be at least 16")
    nodes = tuple(f"h{index}" for index in range(hidden_channels))
    starts = tuple((index * hidden_channels) // 8 for index in range(8))
    relationships = tuple(
        Relationship(
            f"h{start}",
            f"h{start + 1}",
            relation_type="latent_pair",
            weight=1.0,
        )
        for start in starts
    )
    return RIDStructure(nodes=nodes, relationships=relationships)


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _scaffold_id(graph: Any) -> int:
    value = getattr(graph, "domain_id", None)
    if value is None:
        raise ValueError("graph is missing audited scaffold domain_id")
    array = _as_numpy(value).reshape(-1)
    if array.size != 1:
        raise ValueError("each graph must have exactly one scaffold domain_id")
    return int(array[0])


def _support_sets(
    train_dataset: Any,
    task_ids: Sequence[int],
    *,
    seed: int,
    shots_per_class: int = 5,
) -> dict[int, list[Any]]:
    """Choose class-balanced support graphs, one per distinct scaffold/class."""
    labels = _as_numpy(train_dataset.data.y)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)
    groups = _as_numpy(train_dataset.data.domain_id).reshape(-1).astype(np.int64)
    if labels.shape[0] != len(train_dataset) or groups.size != len(train_dataset):
        raise ValueError("training labels/scaffold IDs do not align with dataset length")

    support: dict[int, list[Any]] = {}
    for task_id in task_ids:
        positive_indices = np.flatnonzero(
            np.isfinite(labels[:, task_id]) & (labels[:, task_id] == 1.0)
        )
        negative_indices = np.flatnonzero(
            np.isfinite(labels[:, task_id]) & (labels[:, task_id] == 0.0)
        )
        rng = np.random.default_rng(seed + 1009 * int(task_id))
        positive_indices = rng.permutation(positive_indices)
        negative_indices = rng.permutation(negative_indices)

        positive_by_group: dict[int, int] = {}
        negative_by_group: dict[int, int] = {}
        for index in positive_indices:
            positive_by_group.setdefault(int(groups[index]), int(index))
        for index in negative_indices:
            negative_by_group.setdefault(int(groups[index]), int(index))

        positive_only = sorted(set(positive_by_group) - set(negative_by_group))
        negative_only = sorted(set(negative_by_group) - set(positive_by_group))
        shared = sorted(set(positive_by_group) & set(negative_by_group))
        rng.shuffle(positive_only)
        rng.shuffle(negative_only)
        rng.shuffle(shared)

        positive_groups = positive_only[:shots_per_class]
        positive_groups.extend(
            shared[: max(0, shots_per_class - len(positive_groups))]
        )
        chosen_shared_for_positive = set(positive_groups) & set(shared)
        remaining_shared = [
            group for group in shared if group not in chosen_shared_for_positive
        ]
        negative_groups = negative_only[:shots_per_class]
        negative_groups.extend(
            remaining_shared[: max(0, shots_per_class - len(negative_groups))]
        )
        if (
            len(positive_groups) != shots_per_class
            or len(negative_groups) != shots_per_class
            or set(positive_groups).intersection(negative_groups)
        ):
            raise ValueError(
                f"task {task_id} cannot supply {shots_per_class} positive and "
                f"{shots_per_class} negative support examples from ten distinct "
                "training scaffolds in the selected training split"
            )

        selected = [
            positive_by_group[group] for group in positive_groups
        ] + [
            negative_by_group[group] for group in negative_groups
        ]
        graphs = [train_dataset[index] for index in selected]
        observed = [float(_as_numpy(graph.y).reshape(-1)[task_id]) for graph in graphs]
        if sum(value == 1.0 for value in observed) != shots_per_class:
            raise AssertionError("support sampler did not return the required positive shots")
        if sum(value == 0.0 for value in observed) != shots_per_class:
            raise AssertionError("support sampler did not return the required negative shots")
        selected_groups = [_scaffold_id(graph) for graph in graphs]
        if len(set(selected_groups)) != 2 * shots_per_class:
            raise AssertionError("support examples must use ten distinct scaffolds")
        support[int(task_id)] = graphs
    return support


def _make_model(
    metadata: dict,
    task_count: int,
    *,
    rid_enabled: bool,
    matched_control: bool = False,
    learned_relations: bool = False,
    learned_control: bool = False,
    learned_relation_first_order: bool = True,
    learned_relation_interactions: bool = True,
    hidden_channels: int,
):
    relation_structure = _rid_latent_structure(hidden_channels)
    structure = relation_structure if rid_enabled else None
    relation_count = len(relation_structure.relationships)
    control_features = (
        relation_count + relation_count * (relation_count - 1) // 2
        if (matched_control or learned_control) else 0
    )
    if learned_relations and (rid_enabled or matched_control or learned_control):
        raise ValueError("learned relation arm must be selected independently")
    if learned_control and (rid_enabled or matched_control or learned_relations):
        raise ValueError("learned control arm must be selected independently")
    return GoodPCBAGNN(
        atom_feature_cardinalities=tuple(metadata["atom_feature_cardinalities"]),
        bond_feature_cardinalities=tuple(metadata["bond_feature_cardinalities"]),
        num_tasks=int(task_count),
        hidden_channels=hidden_channels,
        dropout=0.2,
        rid_structure=structure,
        include_relationship_interactions=True,
        nonrelational_quadratic_features=control_features,
        learned_relation_channels=relation_count if learned_relations else 0,
        nonrelational_adapter_rank=4 if learned_control else 0,
        learned_relation_first_order=learned_relation_first_order,
        learned_relation_interactions=learned_relation_interactions,
    )


def _train_encoder(
    train_dataset: Any,
    metadata: dict,
    meta_train_task_ids: Sequence[int],
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    hidden_channels: int,
    rid_enabled: bool,
    matched_control: bool = False,
    learned_relations: bool = False,
    learned_control: bool = False,
    learned_relation_first_order: bool = True,
    learned_relation_interactions: bool = True,
    device: str,
):
    torch, DataLoader, _, _ = _torch_stack()
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    model = _make_model(
        metadata,
        len(meta_train_task_ids),
        rid_enabled=rid_enabled,
        matched_control=matched_control,
        learned_relations=learned_relations,
        learned_control=learned_control,
        learned_relation_first_order=learned_relation_first_order,
        learned_relation_interactions=learned_relation_interactions,
        hidden_channels=hidden_channels,
    ).to(device)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    history = []
    columns = torch.as_tensor(meta_train_task_ids, dtype=torch.long)
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            batch = batch.to(device)
            targets = batch.y.float().index_select(1, columns.to(device))
            if not bool(torch.isfinite(targets).any()):
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = masked_bce_with_logits(model(batch), targets)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("encoder training produced non-finite loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            steps += 1
        if steps == 0:
            raise ValueError("meta-training dataset has no observed labels for meta-training assays")
        history.append(total_loss / steps)
    return model, history


def _encode_dataset(model: Any, dataset: Any, *, batch_size: int, device: str):
    """Extract the input to the task head, labels, and scaffold IDs."""
    torch, DataLoader, _, _ = _torch_stack()
    captured: list[np.ndarray] = []

    def capture_head_input(_module, arguments):
        captured.append(arguments[0].detach().cpu().numpy())

    handle = model.head.register_forward_pre_hook(capture_head_input)
    features, labels, groups = [], [], []
    model.eval()
    try:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for batch in loader:
                captured.clear()
                batch = batch.to(device)
                model(batch)
                if len(captured) != 1:
                    raise RuntimeError("feature hook did not capture exactly one head input")
                features.append(captured[0])
                labels.append(batch.y.detach().cpu().numpy())
                group_values = getattr(batch, "domain_id", None)
                if group_values is None:
                    raise ValueError("query graph batch is missing scaffold domain_id")
                groups.append(group_values.detach().cpu().numpy().reshape(-1))
    finally:
        handle.remove()
    if not features:
        raise ValueError("cannot encode an empty graph dataset")
    return (
        np.concatenate(features, axis=0).astype(np.float32, copy=False),
        np.concatenate(labels, axis=0).astype(np.float32, copy=False),
        np.concatenate(groups, axis=0).astype(np.int64, copy=False),
    )


def _encode_support(model: Any, graphs: Sequence[Any], *, batch_size: int, device: str):
    torch, _, _, _ = _torch_stack()
    from torch_geometric.loader import DataLoader

    captured: list[np.ndarray] = []

    def capture_head_input(_module, arguments):
        captured.append(arguments[0].detach().cpu().numpy())

    handle = model.head.register_forward_pre_hook(capture_head_input)
    values = []
    model.eval()
    try:
        with torch.no_grad():
            for batch in DataLoader(list(graphs), batch_size=batch_size, shuffle=False):
                captured.clear()
                model(batch.to(device))
                if len(captured) != 1:
                    raise RuntimeError("support feature hook did not capture exactly one head input")
                values.append(captured[0])
    finally:
        handle.remove()
    return np.concatenate(values, axis=0).astype(np.float32, copy=False)


def _task_risk(
    estimator: Any,
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    task_id: int,
) -> tuple[float, float | None, int, int]:
    from sklearn.metrics import average_precision_score

    target = labels[:, task_id]
    mask = np.isfinite(target)
    if int(mask.sum()) < 2:
        raise ValueError(f"query partition has fewer than two observed examples for assay {task_id}")
    probability = estimator.predict_proba(features[mask])[:, 1]
    probability = np.clip(probability, 1e-7, 1.0 - 1e-7)
    observed_target = target[mask]
    loss = -(
        observed_target * np.log(probability)
        + (1.0 - observed_target) * np.log(1.0 - probability)
    )
    observed_groups = groups[mask]
    positive_mask = observed_target == 1.0
    negative_mask = observed_target == 0.0
    if not positive_mask.any() or not negative_mask.any():
        raise ValueError(
            f"query partition for assay {task_id} must contain both observed classes"
        )
    group_losses_by_class = {
        "positive": {
            int(group): float(np.mean(loss[(observed_groups == group) & positive_mask]))
            for group in np.unique(observed_groups[positive_mask])
        },
        "negative": {
            int(group): float(np.mean(loss[(observed_groups == group) & negative_mask]))
            for group in np.unique(observed_groups[negative_mask])
        },
    }
    positive_risk = float(np.mean(list(group_losses_by_class["positive"].values())))
    negative_risk = float(np.mean(list(group_losses_by_class["negative"].values())))
    # Primary endpoint: class-balanced loss, with equal scaffold weight within class.
    risk = 0.5 * (positive_risk + negative_risk)
    natural_risk = float(np.mean([
        np.mean(loss[observed_groups == group])
        for group in np.unique(observed_groups)
    ]))
    ap = float(average_precision_score(observed_target, probability))
    return (
        risk,
        natural_risk,
        ap,
        int(mask.sum()),
        int(np.unique(observed_groups).size),
        group_losses_by_class,
    )


def _fit_task_heads(
    support: dict[int, list[Any]],
    support_features: dict[int, np.ndarray],
    query_features: np.ndarray,
    query_labels: np.ndarray,
    query_groups: np.ndarray,
    task_ids: Sequence[int],
    *,
    c_value: float,
    seed: int,
    skip_unevaluable: bool = False,
) -> dict[int, dict]:
    _, _, LogisticRegression, _ = _torch_stack()
    results = {}
    for task_id in task_ids:
        graphs = support[int(task_id)]
        target = np.asarray([
            float(_as_numpy(graph.y).reshape(-1)[int(task_id)])
            for graph in graphs
        ], dtype=np.float64)
        if np.unique(target).size != 2 or target.size != 10:
            raise ValueError("few-shot readout requires exactly five examples from each class")
        estimator = LogisticRegression(
            C=float(c_value),
            solver="liblinear",
            max_iter=1000,
            random_state=int(seed),
        )
        estimator.fit(support_features[int(task_id)], target)
        try:
            risk, natural_risk, ap, observed_count, cluster_count, group_losses = _task_risk(
                estimator, query_features, query_labels, query_groups, int(task_id)
            )
        except ValueError as exc:
            if skip_unevaluable and (
                "both observed classes" in str(exc)
                or "fewer than two observed examples" in str(exc)
            ):
                results[int(task_id)] = {
                    "status": "not_evaluable",
                    "reason": str(exc),
                }
                continue
            raise
        results[int(task_id)] = {
            "status": "evaluable",
            "query_class_balanced_log_loss": risk,
            "query_natural_prevalence_log_loss": natural_risk,
            "query_average_precision": ap,
            "observed_query_graphs": observed_count,
            "query_scaffold_groups": cluster_count,
            "query_class_balanced_log_loss_by_scaffold_and_class": {
                class_id: {
                    str(group): value for group, value in class_losses.items()
                }
                for class_id, class_losses in group_losses.items()
            },
        }
    return results


def _run_one_seed(
    *,
    seed: int,
    train_dataset: Any,
    support_dataset: Any,
    discovery_dataset: Any,
    validation_dataset: Any,
    metadata: dict,
    task_splits: dict,
    epochs: int,
    batch_size: int,
    hidden_channels: int,
    device: str,
    c_values: Sequence[float],
):
    meta_train_ids = [int(x) for x in task_splits["meta_train_task_ids"]]
    development_ids = [int(x) for x in task_splits["development_task_ids"]]
    support = _support_sets(support_dataset, development_ids, seed=seed)
    arm_results = {}

    arms = (
        ("plain_gine", False, False, False, False, True, True),
        ("matched_nonrelational_control", False, True, False, False, True, True),
        ("rid_relational_gine", True, False, False, False, True, True),
        ("learned_rid_relational_gine", False, False, True, False, True, True),
        ("learned_rid_matched_adapter_control", False, False, False, True, True, True),
        ("learned_rid_first_order_only", False, False, True, False, True, False),
        ("learned_rid_interaction_only", False, False, True, False, False, True),
    )
    for (arm, rid_enabled, matched_control, learned_relations, learned_control,
         learned_first_order, learned_interactions) in arms:
        model, train_history = _train_encoder(
            train_dataset,
            metadata,
            meta_train_ids,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            hidden_channels=hidden_channels,
            rid_enabled=rid_enabled,
            matched_control=matched_control,
            learned_relations=learned_relations,
            learned_control=learned_control,
            learned_relation_first_order=learned_first_order,
            learned_relation_interactions=learned_interactions,
            device=device,
        )
        support_features = {
            task_id: _encode_support(
                model, graphs, batch_size=batch_size, device=device
            )
            for task_id, graphs in support.items()
        }
        discovery_features, discovery_labels, discovery_groups = _encode_dataset(
            model, discovery_dataset, batch_size=batch_size, device=device
        )
        validation_features, validation_labels, validation_groups = _encode_dataset(
            model, validation_dataset, batch_size=batch_size, device=device
        )

        discovery_by_c = {}
        for c_value in c_values:
            per_task = _fit_task_heads(
                support,
                support_features,
                discovery_features,
                discovery_labels,
                discovery_groups,
                development_ids,
                c_value=float(c_value),
                seed=seed,
            )
            discovery_by_c[str(c_value)] = per_task
        mean_by_c = {
            c: float(np.mean([item["query_class_balanced_log_loss"] for item in task_results.values()]))
            for c, task_results in discovery_by_c.items()
        }
        selected_c_text = min(mean_by_c, key=lambda c: (mean_by_c[c], float(c)))
        selected_c = float(selected_c_text)
        validation_by_task = _fit_task_heads(
            support,
            support_features,
            validation_features,
            validation_labels,
            validation_groups,
            development_ids,
            c_value=selected_c,
            seed=seed,
        )
        arm_results[arm] = {
            "training_loss_by_epoch": train_history,
            "selected_logistic_C": selected_c,
            "discovery_mean_class_balanced_log_loss_by_C": mean_by_c,
            "discovery_mean_class_balanced_log_loss_selected_C": mean_by_c[selected_c_text],
            "validation_by_task": validation_by_task,
            "validation_mean_class_balanced_log_loss": float(np.mean([
                item["query_class_balanced_log_loss"] for item in validation_by_task.values()
            ])),
            "validation_mean_natural_prevalence_log_loss": float(np.mean([
                item["query_natural_prevalence_log_loss"] for item in validation_by_task.values()
            ])),
            "validation_mean_average_precision": float(np.nanmean([
                np.nan if item["query_average_precision"] is None
                else item["query_average_precision"]
                for item in validation_by_task.values()
            ])),
            "encoder_parameter_count": int(sum(
                parameter.numel() for parameter in model.parameters()
            )),
            "rid_enabled": rid_enabled,
            "matched_nonrelational_control": matched_control,
            "learned_relations": learned_relations,
            "learned_control": learned_control,
            "head_input_feature_count": int(model.head.in_features),
            "total_parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        }
        del model

    def paired_difference(candidate_arm: str, baseline_arm: str, output_key: str):
        paired = {}
        paired_cells = []
        for task_id in development_ids:
            candidate_by_class = arm_results[candidate_arm]["validation_by_task"][
                task_id
            ]["query_class_balanced_log_loss_by_scaffold_and_class"]
            baseline_by_class = arm_results[baseline_arm]["validation_by_task"][
                task_id
            ]["query_class_balanced_log_loss_by_scaffold_and_class"]
            class_means = {}
            for class_id in ("positive", "negative"):
                candidate_groups = candidate_by_class[class_id]
                baseline_groups = baseline_by_class[class_id]
                if set(candidate_groups) != set(baseline_groups):
                    raise ValueError(
                        f"paired validation {class_id} scaffold cells differ for assay {task_id}"
                    )
                cell_differences = {
                    scaffold: float(candidate_groups[scaffold] - baseline_groups[scaffold])
                    for scaffold in candidate_groups
                }
                class_means[class_id] = float(np.mean(list(cell_differences.values())))
                paired_cells.extend({
                    "task_id": int(task_id),
                    "scaffold_id": int(scaffold),
                    "class_id": class_id,
                    "difference": difference,
                } for scaffold, difference in cell_differences.items())
            paired[str(task_id)] = 0.5 * (
                class_means["positive"] + class_means["negative"]
            )
        arm_results[output_key + "_by_task"] = paired
        arm_results[output_key + "_by_task_scaffold_class"] = paired_cells

    paired_difference(
        "rid_relational_gine", "plain_gine", "paired_rid_minus_plain_validation"
    )
    paired_difference(
        "rid_relational_gine",
        "matched_nonrelational_control",
        "paired_rid_minus_matched_control_validation",
    )
    paired_difference(
        "learned_rid_relational_gine",
        "learned_rid_matched_adapter_control",
        "paired_learned_rid_minus_matched_adapter_control_validation",
    )
    paired_difference(
        "learned_rid_first_order_only",
        "learned_rid_matched_adapter_control",
        "paired_first_order_only_minus_matched_adapter_validation",
    )
    paired_difference(
        "learned_rid_interaction_only",
        "learned_rid_matched_adapter_control",
        "paired_interaction_only_minus_matched_adapter_validation",
    )
    paired_difference(
        "learned_rid_relational_gine",
        "learned_rid_first_order_only",
        "paired_full_learned_minus_first_order_only_validation",
    )
    paired_difference(
        "learned_rid_relational_gine",
        "learned_rid_interaction_only",
        "paired_full_learned_minus_interaction_only_validation",
    )
    # Remove per-arm cell maps after paired comparisons are constructed.
    for arm, *_ in arms:
        for task_result in arm_results[arm]["validation_by_task"].values():
            task_result.pop(
                "query_class_balanced_log_loss_by_scaffold_and_class", None
            )
    return arm_results


def _sample_size_sensitivity(sd: float, margins: Sequence[float]) -> dict[str, int]:
    normal = NormalDist()
    z_alpha = normal.inv_cdf(0.975)
    z_power = normal.inv_cdf(0.80)
    result = {}
    for margin in margins:
        if margin <= 0:
            raise ValueError("practical margins must be positive")
        result[str(margin)] = max(
            1,
            int(math.ceil(((z_alpha + z_power) * sd / float(margin)) ** 2)),
        )
    return result


def run_development_pilot(
    preflight_dir: str | Path,
    *,
    output_dir: str | Path = "s1-goodpcba-development",
    seeds: Sequence[int] = PILOT_SEEDS,
    train_graphs: int = 50_000,
    epochs: int = 5,
    batch_size: int = 128,
    hidden_channels: int = 64,
    device: str = "cpu",
    c_values: Sequence[float] = DEFAULT_C_VALUES,
) -> dict:
    """Run development-only pilot; it never opens covariate_test.pt."""
    torch, _, _, _ = _torch_stack()
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if train_graphs < 1 or epochs < 1 or batch_size < 1:
        raise ValueError("training graph count, epochs, and batch size must be positive")
    if not c_values or any(not math.isfinite(float(c)) or float(c) <= 0 for c in c_values):
        raise ValueError("all logistic C values must be finite and positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")

    root = Path(preflight_dir)
    summary = json.loads((root / "preflight-summary.json").read_text(encoding="utf-8"))
    feasibility = summary["few_shot_task_feasibility"]
    if feasibility.get("status") != "feasibility_screen_passed_not_preregistered":
        raise ValueError("S1 task feasibility screen did not pass")
    task_splits = feasibility["task_splits"]
    if not all(task_splits.get(name) for name in (
        "meta_train_task_ids", "development_task_ids", "confirmatory_task_ids"
    )):
        raise ValueError("preflight task identity split is incomplete")

    loaders, loader_metadata = build_goodpcba_loaders(
        root,
        batch_size=batch_size,
        train_limit=train_graphs,
        discovery_limit=None,
        validation_limit=None,
        seed=2026,
    )
    train_dataset = loaders["train"].dataset
    # The Subset's parent is the full train split. Support examples are sampled
    # from this training-only split; query datasets are separate OOD-validation
    # scaffold groups.
    full_train_dataset = train_dataset.dataset
    discovery_dataset = loaders["discovery"].dataset
    validation_dataset = loaders["validation"].dataset

    per_seed = {}
    for seed in seeds:
        per_seed[str(seed)] = _run_one_seed(
            seed=int(seed),
            train_dataset=train_dataset,
            support_dataset=full_train_dataset,
            discovery_dataset=discovery_dataset,
            validation_dataset=validation_dataset,
            metadata=loader_metadata,
            task_splits=task_splits,
            epochs=epochs,
            batch_size=batch_size,
            hidden_channels=hidden_channels,
            device=device,
            c_values=c_values,
        )

    development_ids = [int(value) for value in task_splits["development_task_ids"]]
    paired_by_task = {
        str(task_id): float(np.mean([
            per_seed[str(seed)]["paired_rid_minus_matched_control_validation_by_task"][str(task_id)]
            for seed in seeds
        ]))
        for task_id in development_ids
    }
    paired_plain_by_task = {
        str(task_id): float(np.mean([
            per_seed[str(seed)]["paired_rid_minus_plain_validation_by_task"][str(task_id)]
            for seed in seeds
        ]))
        for task_id in development_ids
    }
    # The learned relation hypothesis must be analysed against its own
    # parameter-matched adapter control. Do not mistake the fixed-RID versus
    # quadratic-control contrast above for this learned-mechanism comparison.
    learned_paired_by_task = {
        str(task_id): float(np.mean([
            per_seed[str(seed)][
                "paired_learned_rid_minus_matched_adapter_control_validation_by_task"
            ][str(task_id)]
            for seed in seeds
        ]))
        for task_id in development_ids
    }
    paired_values = np.asarray(list(paired_by_task.values()), dtype=float)
    learned_paired_values = np.asarray(
        list(learned_paired_by_task.values()), dtype=float
    )
    sd = float(np.std(paired_values, ddof=1)) if paired_values.size > 1 else float("nan")
    paired_cells_by_key: dict[tuple[int, int, str], list[float]] = {}
    for seed in seeds:
        for row in per_seed[str(seed)]["paired_rid_minus_matched_control_validation_by_task_scaffold_class"]:
            key = (
                int(row["task_id"]),
                int(row["scaffold_id"]),
                str(row["class_id"]),
            )
            paired_cells_by_key.setdefault(key, []).append(float(row["difference"]))
    paired_cells = [
        {
            "task_id": task_id,
            "scaffold_id": scaffold_id,
            "class_id": class_id,
            "difference": float(np.mean(values)),
        }
        for (task_id, scaffold_id, class_id), values in sorted(paired_cells_by_key.items())
    ]
    from rid.benchmarks.crossed_cluster_inference import (
        two_way_class_balanced_cluster_robust_interval,
        two_way_class_balanced_pigeonhole_bootstrap,
    )
    crossed_bootstrap = two_way_class_balanced_pigeonhole_bootstrap(
        paired_cells,
        n_resamples=2000,
        seed=2026,
        confidence=0.95,
    )
    learned_paired_cells_by_key: dict[tuple[int, int, str], list[float]] = {}
    for seed in seeds:
        for row in per_seed[str(seed)][
            "paired_learned_rid_minus_matched_adapter_control_validation_by_task_scaffold_class"
        ]:
            key = (
                int(row["task_id"]),
                int(row["scaffold_id"]),
                str(row["class_id"]),
            )
            learned_paired_cells_by_key.setdefault(key, []).append(
                float(row["difference"])
            )
    learned_paired_cells = [
        {
            "task_id": task_id,
            "scaffold_id": scaffold_id,
            "class_id": class_id,
            "difference": float(np.mean(values)),
        }
        for (task_id, scaffold_id, class_id), values
        in sorted(learned_paired_cells_by_key.items())
    ]
    learned_crossed_bootstrap = two_way_class_balanced_pigeonhole_bootstrap(
        learned_paired_cells,
        n_resamples=2000,
        seed=2027,
        confidence=0.95,
    )
    learned_cluster_robust = two_way_class_balanced_cluster_robust_interval(
        learned_paired_cells, confidence=0.95
    )
    fixed_cluster_robust = two_way_class_balanced_cluster_robust_interval(
        paired_cells, confidence=0.95
    )
    ablation_specs = (
        ("first_order_only_minus_adapter", "paired_first_order_only_minus_matched_adapter_validation"),
        ("interaction_only_minus_adapter", "paired_interaction_only_minus_matched_adapter_validation"),
        ("full_learned_minus_first_order_only", "paired_full_learned_minus_first_order_only_validation"),
        ("full_learned_minus_interaction_only", "paired_full_learned_minus_interaction_only_validation"),
    )
    ablation_results = {}
    ablation_csv_rows = []
    for offset, (contrast_name, key) in enumerate(ablation_specs, start=2030):
        task_values = {
            str(task_id): float(np.mean([
                per_seed[str(seed)][key + "_by_task"][str(task_id)]
                for seed in seeds
            ]))
            for task_id in development_ids
        }
        cell_values: dict[tuple[int, int, str], list[float]] = {}
        for seed in seeds:
            for row in per_seed[str(seed)][key + "_by_task_scaffold_class"]:
                cell = (int(row["task_id"]), int(row["scaffold_id"]), str(row["class_id"]))
                cell_values.setdefault(cell, []).append(float(row["difference"]))
        cells = [
            {"task_id": task, "scaffold_id": scaffold, "class_id": class_id,
             "difference": float(np.mean(values))}
            for (task, scaffold, class_id), values in sorted(cell_values.items())
        ]
        bootstrap = two_way_class_balanced_pigeonhole_bootstrap(
            cells, n_resamples=2000, seed=offset, confidence=0.95
        )
        task_array = np.asarray(list(task_values.values()), dtype=float)
        ablation_results[contrast_name] = {
            "contrast": key,
            "positive_difference_favors_control_or_right_hand_arm": True,
            "mean_across_development_tasks": float(task_array.mean()),
            "sd_across_development_tasks": (
                float(task_array.std(ddof=1)) if task_array.size > 1 else float("nan")
            ),
            "task_effects": task_values,
            "task_scaffold_class_cell_count": len(cells),
            "crossed_bootstrap_not_confirmatory": bootstrap,
            "two_way_cluster_robust_sensitivity_not_confirmatory": (
                two_way_class_balanced_cluster_robust_interval(cells, confidence=0.95)
            ),
        }
        ablation_csv_rows.extend({
            "contrast": contrast_name,
            "task_id": row["task_id"],
            "scaffold_id": row["scaffold_id"],
            "class_id": row["class_id"],
            "difference": row["difference"],
        } for row in cells)
    # Keep the potentially large task/scaffold/class tables only in CSV files.
    # The JSON artifact retains per-task effects and all aggregate statistics.
    for seed_result in per_seed.values():
        seed_result.pop(
            "paired_rid_minus_plain_validation_by_task_scaffold_class", None
        )
        seed_result.pop(
            "paired_rid_minus_matched_control_validation_by_task_scaffold_class", None
        )
    result = {
        "status": "development_pilot_completed_not_confirmatory",
        "dataset": "GOOD-PCBA scaffold/covariate",
        "task_definition": "assay column as one binary prediction task",
        "dataset_snapshot": summary["mirror_snapshot"],
        "archive_sha256": summary["archive_sha256"],
        "task_splits": task_splits,
        "primary_development_metric": (
            "fixed-relation RID minus parameter-matched non-relational quadratic "
            "control: equal-task mean of class-balanced query log loss, with "
            "positive and negative class losses averaged equally across observed "
            "scaffold groups; negative difference favors fixed RID"
        ),
        "secondary_metric": (
            "natural-prevalence query binary log loss with equal scaffold weighting"
        ),
        "support_design": {
            "positive_per_task": 5,
            "negative_per_task": 5,
            "total_per_task": 10,
            "distinct_scaffold_per_support_example_within_class": True,
        },
        "model": {
            "encoder": "two-layer bond-aware GINE",
            "hidden_channels": hidden_channels,
            "training_graph_limit": train_graphs,
            "epochs": epochs,
            "batch_size": batch_size,
            "meta_training_task_count": len(task_splits["meta_train_task_ids"]),
            "readout": "fresh L2 logistic regression on task-specific 10-example support",
            "C_grid": [float(value) for value in c_values],
            "arms": [
                "plain_gine",
                "matched_nonrelational_control (same GINE backbone and same head input width as RID; append 36 coordinate-wise squared pooled channels)",
                "rid_relational_gine (8 fixed latent-pair relations plus 28 pairwise relation interactions)",
                "learned_rid_relational_gine (8 trainable linear relation channels plus all 28 pairwise products)",
                "learned_rid_matched_adapter_control (rank-4 residual adapter plus 36 coordinate-wise squared channels)",
                "learned_rid_first_order_only (8 trainable relation channels; no pairwise products)",
                "learned_rid_interaction_only (28 pairwise products; no first-order relation channels)",
            ],
            "parameter_matching": (
                "The learned relation projection has 8*hidden_channels trainable weights; "
                "the matched control has a bias-free rank-4 down/up adapter with "
                "2*4*hidden_channels weights. At hidden width 64 both add 512 parameters "
                "and both expose 36 appended features. This matches parameter count and "
                "head width, not FLOPs, inductive bias, or optimization geometry."
            ),
            "random_seeds": [int(value) for value in seeds],
            "device": device,
        },
        "per_seed_results": per_seed,
        "paired_validation_rid_minus_matched_control_by_task": paired_by_task,
        "paired_validation_mean_rid_minus_matched_control": float(paired_values.mean()),
        "paired_validation_rid_minus_plain_by_task_secondary": paired_plain_by_task,
        "paired_validation_mean_rid_minus_plain_secondary": float(np.mean(list(paired_plain_by_task.values()))),
        "paired_validation_learned_rid_minus_matched_adapter_by_task": learned_paired_by_task,
        "paired_validation_mean_learned_rid_minus_matched_adapter": float(
            learned_paired_values.mean()
        ),
        "paired_validation_sd_learned_rid_minus_matched_adapter_across_task_ids": (
            float(np.std(learned_paired_values, ddof=1))
            if learned_paired_values.size > 1 else float("nan")
        ),
        "paired_validation_learned_task_scaffold_class_cell_count": len(
            learned_paired_cells
        ),
        "development_two_way_pigeonhole_bootstrap_learned_rid_vs_adapter_not_confirmatory": (
            learned_crossed_bootstrap
        ),
        "development_two_way_cluster_robust_sensitivity_learned_rid_vs_adapter_not_confirmatory": (
            learned_cluster_robust
        ),
        "development_two_way_cluster_robust_sensitivity_fixed_rid_vs_quadratic_control_not_confirmatory": (
            fixed_cluster_robust
        ),
        "learned_ablation_contrasts_development_only": ablation_results,
        "paired_validation_sd_across_task_ids": sd,
        "paired_validation_task_scaffold_class_cell_count": len(paired_cells),
        "development_two_way_pigeonhole_bootstrap_not_confirmatory": crossed_bootstrap,
        "sample_size_sensitivity_not_a_power_certificate": (
            _sample_size_sensitivity(sd, PILOT_MARGIN_SENSITIVITY)
            if math.isfinite(sd) else {}
        ),
        "sample_size_sensitivity_learned_rid_not_a_power_certificate": (
            _sample_size_sensitivity(
                float(np.std(learned_paired_values, ddof=1)),
                PILOT_MARGIN_SENSITIVITY,
            )
            if learned_paired_values.size > 1 else {}
        ),
        "limitations": [
            "Development-only pilot; no official OOD-test labels or predictions are accessed.",
            "No confirmatory inference is performed and no superiority claim is permitted.",
            "The pilot uses one molecular graph domain and cannot establish cross-domain generalization.",
            "The RID arm tests a fixed relational latent-feature map; FLIS attribution is reserved for S3.",
            "Power sensitivity is a planning diagnostic using the observed development-task dispersion, not a confirmatory power guarantee.",
            "The support graphs come from the official training scaffold partition; query graphs are from disjoint OOD-validation scaffold groups.",
        ],
        "official_ood_test_file_opened_by_this_script": False,
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "s1-development-summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (destination / "paired-validation-by-task.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=("task_id", "rid_minus_matched_control_query_log_loss"))
        writer.writeheader()
        for task_id, value in paired_by_task.items():
            writer.writerow({"task_id": task_id, "rid_minus_matched_control_query_log_loss": value})
    with (destination / "paired-validation-by-task-scaffold-class.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "task_id", "scaffold_id", "class_id",
                "rid_minus_matched_control_class_balanced_log_loss",
            ),
        )
        writer.writeheader()
        for row in paired_cells:
            writer.writerow({
                "task_id": row["task_id"],
                "scaffold_id": row["scaffold_id"],
                "class_id": row["class_id"],
                "rid_minus_matched_control_class_balanced_log_loss": row["difference"],
            })
    with (destination / "learned-rid-vs-adapter-by-task-scaffold-class.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "task_id", "scaffold_id", "class_id",
                "learned_rid_minus_matched_adapter_class_balanced_log_loss",
            ),
        )
        writer.writeheader()
        for row in learned_paired_cells:
            writer.writerow({
                "task_id": row["task_id"],
                "scaffold_id": row["scaffold_id"],
                "class_id": row["class_id"],
                "learned_rid_minus_matched_adapter_class_balanced_log_loss": row["difference"],
            })
    with (destination / "learned-ablation-comparisons-by-task-scaffold-class.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("contrast", "task_id", "scaffold_id", "class_id", "difference"),
        )
        writer.writeheader()
        writer.writerows(ablation_csv_rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-dir", required=True)
    parser.add_argument("--output-dir", default="s1-goodpcba-development")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--train-graphs", type=int, default=50_000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--c-values", default="0.00001,0.0001,0.001,0.01,0.1,1")
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    c_values = tuple(float(value) for value in args.c_values.split(",") if value.strip())
    result = run_development_pilot(
        args.preflight_dir,
        output_dir=args.output_dir,
        seeds=seeds,
        train_graphs=args.train_graphs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_channels=args.hidden_channels,
        device=args.device,
        c_values=c_values,
    )
    printable = {
        "status": result["status"],
        "dataset": result["dataset"],
        "task_splits": result["task_splits"],
        "primary_development_metric": result["primary_development_metric"],
        "model": result["model"],
        "paired_validation_mean_rid_minus_matched_control": (
            result["paired_validation_mean_rid_minus_matched_control"]
        ),
        "learned_ablation_contrasts_development_only": result["learned_ablation_contrasts_development_only"],
        "development_two_way_cluster_robust_sensitivity_learned_rid_vs_adapter_not_confirmatory": result["development_two_way_cluster_robust_sensitivity_learned_rid_vs_adapter_not_confirmatory"],
        "paired_validation_mean_learned_rid_minus_matched_adapter": (
            result["paired_validation_mean_learned_rid_minus_matched_adapter"]
        ),
        "paired_validation_sd_learned_rid_minus_matched_adapter_across_task_ids": (
            result[
                "paired_validation_sd_learned_rid_minus_matched_adapter_across_task_ids"
            ]
        ),
        "development_two_way_pigeonhole_bootstrap_learned_rid_vs_adapter_not_confirmatory": (
            result[
                "development_two_way_pigeonhole_bootstrap_learned_rid_vs_adapter_not_confirmatory"
            ]
        ),
        "paired_validation_sd_across_task_ids": (
            result["paired_validation_sd_across_task_ids"]
        ),
        "development_two_way_pigeonhole_bootstrap_not_confirmatory": (
            result["development_two_way_pigeonhole_bootstrap_not_confirmatory"]
        ),
        "sample_size_sensitivity_not_a_power_certificate": (
            result["sample_size_sensitivity_not_a_power_certificate"]
        ),
        "sample_size_sensitivity_learned_rid_not_a_power_certificate": (
            result["sample_size_sensitivity_learned_rid_not_a_power_certificate"]
        ),
        "official_ood_test_file_opened_by_this_script": False,
        "evidence_files": [
            "s1-development-summary.json",
            "paired-validation-by-task.csv",
            "paired-validation-by-task-scaffold-class.csv",
            "learned-rid-vs-adapter-by-task-scaffold-class.csv",
            "learned-ablation-comparisons-by-task-scaffold-class.csv",
        ],
    }
    print(json.dumps(printable, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
