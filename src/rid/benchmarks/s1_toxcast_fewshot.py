"""Development-only few-shot GNN pilot on the pinned ToxCast split.

This runner never parses confirmatory query labels. It trains on meta-training
assays, tunes readout C on development discovery compounds, and evaluates on
development validation compounds only.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from rid.benchmarks.gnn_lab.toxcast_loader import load_toxcast_development_bundle
from rid.benchmarks.s1_goodpcba_fewshot import (
    _encode_dataset,
    _encode_support,
    _fit_task_heads,
    _train_encoder,
)


DEFAULT_C_VALUES = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
DEFAULT_SEEDS = (2026, 2027, 2028)


def _family_cluster_bootstrap(
    differences_by_task: dict[int, float],
    task_groups_by_id: dict[int, str],
    *,
    seed: int,
    replicates: int = 2000,
) -> dict:
    """Summarize paired task risks with families as the resampling units.

    The task-weighted mean and equal-family-weighted mean are both reported.
    The bootstrap interval targets the equal-family-weighted estimand: first
    average task differences within each family, then resample family means.
    """
    task_ids = sorted(differences_by_task)
    if set(task_ids).difference(task_groups_by_id):
        raise ValueError("task group mapping is missing one or more observed task IDs")
    if replicates < 1:
        raise ValueError("bootstrap replicates must be positive")

    families: dict[str, list[int]] = {}
    for task_id in task_ids:
        families.setdefault(task_groups_by_id[task_id], []).append(task_id)

    task_weighted_mean = (
        float(np.mean([differences_by_task[task_id] for task_id in task_ids]))
        if task_ids else None
    )
    task_win_fraction = (
        float(np.mean([differences_by_task[task_id] < 0.0 for task_id in task_ids]))
        if task_ids else None
    )
    family_means = {
        family: float(np.mean([differences_by_task[task_id] for task_id in members]))
        for family, members in families.items()
    }
    family_weighted_mean = (
        float(np.mean(list(family_means.values()))) if family_means else None
    )
    family_win_fraction = (
        float(np.mean([value < 0.0 for value in family_means.values()]))
        if family_means else None
    )

    base = {
        # Backwards-compatible alias; explicitly task-weighted.
        "mean_candidate_minus_control": task_weighted_mean,
        "mean_task_weighted_candidate_minus_control": task_weighted_mean,
        "mean_family_weighted_candidate_minus_control": family_weighted_mean,
        "candidate_wins_task_fraction": task_win_fraction,
        "candidate_wins_family_fraction": family_win_fraction,
        "task_count": len(task_ids),
        "family_cluster_count": len(families),
        "bootstrap_replicates": 0,
    }
    if len(families) < 2:
        return {
            **base,
            "status": "insufficient_independent_clusters_for_interval",
            "family_cluster_bootstrap_95pct_interval": None,
            "interpretation": (
                "no interval computed: at least two observed task groups are required; "
                "a one-group smoke run is a pipeline check, not inferential evidence"
            ),
        }

    rng = np.random.default_rng(seed)
    family_names = sorted(family_means)
    observed_family_means = np.asarray(
        [family_means[name] for name in family_names], dtype=np.float64
    )
    bootstrap_means = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled_indices = rng.integers(0, len(family_names), size=len(family_names))
        bootstrap_means[index] = float(np.mean(observed_family_means[sampled_indices]))
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        **base,
        "status": "descriptive_family_cluster_bootstrap",
        "family_cluster_bootstrap_95pct_interval": [float(lower), float(upper)],
        "bootstrap_replicates": replicates,
        "interval_estimand": "equal-weight mean of within-family mean task differences",
        "interpretation": (
            "development-only descriptive interval; EPA v2 AID assay groups are the "
            "provisional cluster units and require independent scientific review"
        ),
    }


def _run_one_seed(
    *,
    seed: int,
    bundle,
    epochs: int,
    batch_size: int,
    hidden_channels: int,
    device: str,
    c_values: Sequence[float],
) -> dict:
    meta_train_ids = bundle.task_splits["meta_train_task_ids"]
    development_ids = bundle.task_splits["development_task_ids"]
    support = bundle.support
    arms = (
        ("plain_gine", False, False, False, False),
        ("matched_nonrelational_control", False, True, False, False),
        ("rid_relational_gine", True, False, False, False),
        ("learned_rid_relational_gine", False, False, True, False),
        ("learned_rid_matched_adapter_control", False, False, False, True),
    )
    arm_results = {}
    for arm, rid_enabled, matched_control, learned_relations, learned_control in arms:
        started = time.perf_counter()
        model, train_history = _train_encoder(
            bundle.train_dataset,
            bundle.metadata,
            meta_train_ids,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            hidden_channels=hidden_channels,
            rid_enabled=rid_enabled,
            matched_control=matched_control,
            learned_relations=learned_relations,
            learned_control=learned_control,
            device=device,
        )
        support_features = {
            task_id: _encode_support(
                model, graphs, batch_size=batch_size, device=device
            )
            for task_id, graphs in support.items()
        }
        discovery_features, discovery_labels, discovery_groups = _encode_dataset(
            model, bundle.discovery_dataset, batch_size=batch_size, device=device
        )
        validation_features, validation_labels, validation_groups = _encode_dataset(
            model, bundle.validation_dataset, batch_size=batch_size, device=device
        )

        discovery_by_c = {}
        for c_value in c_values:
            per_task = _fit_task_heads(
                support, support_features,
                discovery_features, discovery_labels, discovery_groups,
                development_ids, c_value=float(c_value), seed=seed,
            )
            discovery_by_c[str(float(c_value))] = per_task
        mean_by_c = {
            c: float(np.mean([
                item["query_class_balanced_log_loss"]
                for item in task_results.values()
            ]))
            for c, task_results in discovery_by_c.items()
        }
        selected_c_text = min(mean_by_c, key=lambda value: (mean_by_c[value], float(value)))
        selected_c = float(selected_c_text)
        validation_by_task = _fit_task_heads(
            support, support_features,
            validation_features, validation_labels, validation_groups,
            development_ids, c_value=selected_c, seed=seed,
        )
        parameter_count = int(sum(
            parameter.numel() for parameter in model.parameters()
        ))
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
            "total_parameter_count": parameter_count,
            "head_input_feature_count": int(model.head.in_features),
            "training_seconds": float(time.perf_counter() - started),
            "rid_enabled": rid_enabled,
            "matched_nonrelational_control": matched_control,
            "learned_relations": learned_relations,
            "learned_control": learned_control,
        }
        del model

    def paired_difference(candidate: str, control: str) -> dict[int, float]:
        differences = {}
        for task_id in development_ids:
            candidate_cells = arm_results[candidate]["validation_by_task"][task_id][
                "query_class_balanced_log_loss_by_scaffold_and_class"
            ]
            control_cells = arm_results[control]["validation_by_task"][task_id][
                "query_class_balanced_log_loss_by_scaffold_and_class"
            ]
            class_differences = []
            for class_name in ("positive", "negative"):
                candidate_groups = candidate_cells[class_name]
                control_groups = control_cells[class_name]
                if set(candidate_groups) != set(control_groups):
                    raise ValueError(
                        f"paired validation scaffold cells differ for task {task_id}"
                    )
                class_differences.append(float(np.mean([
                    candidate_groups[group] - control_groups[group]
                    for group in candidate_groups
                ])))
            differences[int(task_id)] = 0.5 * sum(class_differences)
        return differences

    comparisons = {
        "learned_rid_minus_matched_adapter_control": paired_difference(
            "learned_rid_relational_gine", "learned_rid_matched_adapter_control"
        ),
        "learned_rid_minus_plain_gine": paired_difference(
            "learned_rid_relational_gine", "plain_gine"
        ),
        "fixed_rid_minus_plain_gine": paired_difference(
            "rid_relational_gine", "plain_gine"
        ),
        "fixed_rid_minus_matched_nonrelational_control": paired_difference(
            "rid_relational_gine", "matched_nonrelational_control"
        ),
    }
    # Keep per-task class/scaffold cells only long enough to form paired risks.
    for arm, *_ in arms:
        for task_result in arm_results[arm]["validation_by_task"].values():
            task_result.pop("query_class_balanced_log_loss_by_scaffold_and_class", None)

    learned_count = arm_results["learned_rid_relational_gine"]["total_parameter_count"]
    control_count = arm_results["learned_rid_matched_adapter_control"]["total_parameter_count"]
    return {
        "arms": arm_results,
        "paired_differences_by_task": {
            name: {str(task_id): value for task_id, value in values.items()}
            for name, values in comparisons.items()
        },
        "primary_parameter_match": {
            "learned_rid_parameters": learned_count,
            "matched_control_parameters": control_count,
            "exact_match": learned_count == control_count,
            "relative_difference": (
                abs(learned_count - control_count) / max(learned_count, control_count)
            ),
            "head_feature_counts_match": (
                arm_results["learned_rid_relational_gine"]["head_input_feature_count"]
                == arm_results["learned_rid_matched_adapter_control"]["head_input_feature_count"]
            ),
        },
    }


def run_toxcast_development_pilot(
    csv_path: str | Path,
    manifest_path: str | Path,
    task_group_map_path: str | Path,
    *,
    output_dir: str | Path = "s1-toxcast-development",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    epochs: int = 5,
    batch_size: int = 128,
    hidden_channels: int = 64,
    device: str = "cpu",
    c_values: Sequence[float] = DEFAULT_C_VALUES,
    max_training_graphs: int | None = None,
    max_development_tasks: int | None = None,
) -> dict:
    import torch

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if epochs < 1 or batch_size < 1 or hidden_channels < 16:
        raise ValueError("epochs/batch size must be positive and hidden channels at least 16")
    if not c_values or any(not math.isfinite(float(value)) or float(value) <= 0 for value in c_values):
        raise ValueError("all logistic C values must be finite and positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")

    bundle = load_toxcast_development_bundle(
        csv_path,
        manifest_path,
        task_group_map_path,
        max_training_graphs=max_training_graphs,
        max_development_tasks=max_development_tasks,
        seed=2026,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "development_query_feasibility.json").write_text(
        json.dumps(bundle.development_query_audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    per_seed = {}
    for seed in seeds:
        per_seed[str(int(seed))] = _run_one_seed(
            seed=int(seed),
            bundle=bundle,
            epochs=epochs,
            batch_size=batch_size,
            hidden_channels=hidden_channels,
            device=device,
            c_values=c_values,
        )

    task_to_id = {name: index for index, name in enumerate(bundle.task_names)}
    task_groups_by_id = {
        task_to_id[name]: group for name, group in bundle.task_to_group.items()
    }
    comparison_names = (
        "learned_rid_minus_matched_adapter_control",
        "learned_rid_minus_plain_gine",
        "fixed_rid_minus_plain_gine",
        "fixed_rid_minus_matched_nonrelational_control",
    )
    summary = {}
    for comparison in comparison_names:
        aggregate: dict[int, list[float]] = {}
        for seed_result in per_seed.values():
            for task_text, value in seed_result["paired_differences_by_task"][comparison].items():
                aggregate.setdefault(int(task_text), []).append(float(value))
        mean_by_task = {
            task_id: float(np.mean(values)) for task_id, values in aggregate.items()
        }
        summary[comparison] = _family_cluster_bootstrap(
            mean_by_task, task_groups_by_id, seed=2026 + len(comparison)
        )

    primary_matches = [
        item["primary_parameter_match"] for item in per_seed.values()
    ]
    primary_parameter_match = all(
        item["exact_match"] and item["head_feature_counts_match"]
        for item in primary_matches
    )
    result = {
        "status": "development_pilot_only_not_confirmatory",
        "source_sha256": bundle.source_sha256,
        "task_group_mapping_sha256": bundle.task_group_mapping_sha256,
        "confirmatory_query_labels_accessed": bundle.confirmatory_query_labels_accessed,
        "task_splits": bundle.task_splits,
        "development_query_feasibility": bundle.development_query_audit,
        "training": {
            "seeds": [int(seed) for seed in seeds],
            "epochs": epochs,
            "batch_size": batch_size,
            "hidden_channels": hidden_channels,
            "device": device,
            "max_training_graphs": max_training_graphs,
            "max_development_tasks": max_development_tasks,
            "logistic_C_grid": [float(value) for value in c_values],
        },
        "primary_parameter_match_passed": primary_parameter_match,
        "primary_parameter_match_by_seed": {
            seed: value["primary_parameter_match"] for seed, value in per_seed.items()
        },
        "per_seed": per_seed,
        "family_cluster_bootstrap_summary": summary,
        "limitations": [
            "development-only pilot; confirmatory query labels were not accessed",
            "task groups are exact EPA October 2015 v2 assay IDs; AID independence remains subject to independent scientific review",
            "source-level and target-family-held-out sensitivities are underpowered and do not support broader transfer claims",
            "this pilot does not establish a scientific S1 pass or general RID superiority",
        ],
    }
    (output / "development_pilot.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the development-only ToxCast S1 few-shot pilot")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--task-group-map", required=True)
    parser.add_argument("--output-dir", default="s1-toxcast-development")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--c-values", type=float, nargs="+", default=list(DEFAULT_C_VALUES))
    parser.add_argument("--max-training-graphs", type=int)
    parser.add_argument("--max-development-tasks", type=int)
    args = parser.parse_args(argv)
    result = run_toxcast_development_pilot(
        args.csv, args.manifest, args.task_group_map,
        output_dir=args.output_dir,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_channels=args.hidden_channels,
        device=args.device,
        c_values=args.c_values,
        max_training_graphs=args.max_training_graphs,
        max_development_tasks=args.max_development_tasks,
    )
    print(json.dumps({
        "status": result["status"],
        "development_tasks": len(result["task_splits"]["development_task_ids"]),
        "primary_parameter_match_passed": result["primary_parameter_match_passed"],
        "summary": result["family_cluster_bootstrap_summary"],
    }, indent=2, sort_keys=True))
    return 0 if result["primary_parameter_match_passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
