"""Frozen S1 GOOD-PCBA confirmatory few-shot transfer experiment.

This runner is intentionally separate from the development runner. It validates
the frozen protocol and an inference-calibration artifact before it loads the
official covariate OOD test payload. The test labels are used only for the
preassigned confirmatory assay identities and are never used for tuning.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rid.benchmarks.crossed_cluster_inference import (
    two_way_class_balanced_cluster_robust_interval,
    two_way_class_balanced_pigeonhole_bootstrap,
)
from rid.benchmarks.gnn_lab.goodpcba_loader import (
    build_goodpcba_loaders,
    load_goodpcba_confirmatory_dataset,
)
from rid.benchmarks.s1_goodpcba_fewshot import (
    _encode_dataset,
    _encode_support,
    _fit_task_heads,
    _make_model,
    _support_sets,
    _torch_stack,
    _train_encoder,
)


def _primary_contrast_spec(protocol):
    """Read and validate the primary contrast at its frozen schema location."""
    model_spec = protocol.get("model")
    if not isinstance(model_spec, dict):
        raise ValueError("confirmatory protocol must define model.primary_contrast in a model object")
    contrast = model_spec.get("primary_contrast")
    if not isinstance(contrast, dict):
        raise ValueError("confirmatory protocol must define model.primary_contrast")
    candidate = contrast.get("candidate")
    control = contrast.get("control")
    if not isinstance(candidate, str) or not candidate:
        raise ValueError("model.primary_contrast.candidate must be a non-empty string")
    if not isinstance(control, str) or not control:
        raise ValueError("model.primary_contrast.control must be a non-empty string")
    return contrast


def _load_frozen_protocol(path):
    protocol_path = Path(path)
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    if protocol.get("protocol_id") != "RID-S1-GOODPCBA-CONFIRMATORY-v1":
        raise ValueError("unrecognized S1 confirmatory protocol")
    if protocol.get("status") != "frozen_before_confirmatory_ood_test_label_access":
        raise ValueError("confirmatory protocol is not marked frozen")
    _primary_contrast_spec(protocol)  # fail closed before any test payload can be opened
    expected_hash = protocol["dataset"]["archive_sha256"]
    from rid.benchmarks.gnn_lab.goodpcba_preflight import ARCHIVE_SHA256
    if expected_hash != ARCHIVE_SHA256:
        raise ValueError("protocol dataset hash does not match the pinned archive")
    return protocol, hashlib.sha256(protocol_bytes).hexdigest()


def _calibration_gate(path):
    calibration = json.loads(Path(path).read_text())
    results = calibration.get("results", [])
    if not results:
        raise ValueError("S1 inference calibration artifact has no scenario results")
    checks = []
    for result in results:
        coverage = float(result["empirical_coverage"])
        valid = int(result["valid_replicates"])
        checks.append({
            "missingness_rate_mcar": float(result["missingness_rate_mcar"]),
            "empirical_coverage": coverage,
            "valid_replicates": valid,
            "within_acceptance_band": bool(0.92 <= coverage <= 0.98 and valid >= 450),
        })
    return {
        "status": "passed" if all(row["within_acceptance_band"] for row in checks) else "failed",
        "acceptance_band": [0.92, 0.98],
        "minimum_valid_replicates_per_scenario": 450,
        "scenarios": checks,
        "source": "S1 crossed task/scaffold random-effects simulation under MCAR only",
    }




def _encode_confirmatory_query(model, dataset, task_ids, task_count, *, batch_size, device):
    """Encode graphs and copy only preassigned confirmatory label columns."""
    torch, DataLoader, _, _ = _torch_stack()
    captured = []

    def capture_head_input(_module, arguments):
        captured.append(arguments[0].detach().cpu().numpy())

    handle = model.head.register_forward_pre_hook(capture_head_input)
    features, labels, groups = [], [], []
    columns = torch.as_tensor(list(task_ids), dtype=torch.long)
    model.eval()
    try:
        with torch.no_grad():
            for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
                captured.clear()
                batch = batch.to(device)
                model(batch)
                if len(captured) != 1:
                    raise RuntimeError("confirmatory feature hook did not capture one head input")
                features.append(captured[0])
                selected = batch.y.float().index_select(1, columns.to(device))
                label_matrix = np.full(
                    (selected.shape[0], int(task_count)), np.nan, dtype=np.float32
                )
                label_matrix[:, list(task_ids)] = selected.detach().cpu().numpy()
                labels.append(label_matrix)
                group_values = getattr(batch, "domain_id", None)
                if group_values is None:
                    raise ValueError("confirmatory query batch is missing scaffold domain_id")
                groups.append(group_values.detach().cpu().numpy().reshape(-1))
    finally:
        handle.remove()
    if not features:
        raise ValueError("confirmatory OOD test dataset is empty")
    return (
        np.concatenate(features, axis=0).astype(np.float32, copy=False),
        np.concatenate(labels, axis=0).astype(np.float32, copy=False),
        np.concatenate(groups, axis=0).astype(np.int64, copy=False),
    )


def _arm_configuration(name):
    if name == "learned_rid_relational_gine":
        return dict(
            rid_enabled=False, matched_control=False, learned_relations=True,
            learned_control=False,
        )
    if name == "learned_rid_matched_adapter_control":
        return dict(
            rid_enabled=False, matched_control=False, learned_relations=False,
            learned_control=True,
        )
    if name == "rid_relational_gine":
        return dict(
            rid_enabled=True, matched_control=False, learned_relations=False,
            learned_control=False,
        )
    if name == "plain_gine":
        return dict(
            rid_enabled=False, matched_control=False, learned_relations=False,
            learned_control=False,
        )
    raise ValueError(f"unknown confirmatory arm: {name}")


def _paired_contrast(per_seed, seeds, task_ids, left, right):
    valid_tasks = []
    unevaluable = {}
    for task_id in task_ids:
        task_ok = True
        reasons = []
        for seed in seeds:
            left_result = per_seed[str(seed)][left]["confirmatory_by_task"].get(str(task_id), {})
            right_result = per_seed[str(seed)][right]["confirmatory_by_task"].get(str(task_id), {})
            if left_result.get("status") != "evaluable" or right_result.get("status") != "evaluable":
                task_ok = False
                reasons.append({
                    "seed": int(seed),
                    "left": left_result.get("reason", left_result.get("status")),
                    "right": right_result.get("reason", right_result.get("status")),
                })
        if task_ok:
            valid_tasks.append(int(task_id))
        else:
            unevaluable[str(task_id)] = reasons

    cell_values = defaultdict(list)
    task_effects = {}
    for task_id in valid_tasks:
        per_seed_task_effects = []
        for seed in seeds:
            left_result = per_seed[str(seed)][left]["confirmatory_by_task"][str(task_id)]
            right_result = per_seed[str(seed)][right]["confirmatory_by_task"][str(task_id)]
            left_classes = left_result["query_class_balanced_log_loss_by_scaffold_and_class"]
            right_classes = right_result["query_class_balanced_log_loss_by_scaffold_and_class"]
            class_means = []
            for class_id in ("positive", "negative"):
                left_cells = left_classes[class_id]
                right_cells = right_classes[class_id]
                if set(left_cells) != set(right_cells):
                    raise ValueError(
                        f"paired confirmatory scaffold cells differ for task {task_id}"
                    )
                differences = []
                for scaffold_text, left_value in left_cells.items():
                    difference = float(left_value) - float(right_cells[scaffold_text])
                    cell_values[(task_id, int(scaffold_text), class_id)].append(difference)
                    differences.append(difference)
                class_means.append(float(np.mean(differences)))
            per_seed_task_effects.append(0.5 * (class_means[0] + class_means[1]))
        task_effects[str(task_id)] = float(np.mean(per_seed_task_effects))

    cells = [
        {
            "task_id": task_id,
            "scaffold_id": scaffold,
            "class_id": class_id,
            "difference": float(np.mean(values)),
        }
        for (task_id, scaffold, class_id), values in sorted(cell_values.items())
    ]
    result = {
        "left_method": left,
        "right_method": right,
        "contrast": f"{left} minus {right}",
        "sign": "negative favors left method",
        "preassigned_task_count": len(task_ids),
        "evaluable_task_count": len(valid_tasks),
        "evaluable_task_ids": valid_tasks,
        "unevaluable_tasks": unevaluable,
        "task_effects": task_effects,
        "mean_across_evaluable_tasks": (
            float(np.mean(list(task_effects.values()))) if task_effects else None
        ),
        "task_scaffold_class_cell_count": len(cells),
        "paired_cells": cells,
    }
    if len(valid_tasks) >= 2 and len({row["scaffold_id"] for row in cells}) >= 2:
        robust = two_way_class_balanced_cluster_robust_interval(cells, confidence=0.95)
        result["primary_two_way_cluster_robust_interval"] = robust
        try:
            result["two_way_pigeonhole_bootstrap_sensitivity"] = (
                two_way_class_balanced_pigeonhole_bootstrap(
                    cells, n_resamples=5000, seed=2026, confidence=0.95
                )
            )
            result["bootstrap_status"] = "completed"
        except (ValueError, RuntimeError) as exc:
            result["two_way_pigeonhole_bootstrap_sensitivity"] = None
            result["bootstrap_status"] = f"failed: {exc}"
    else:
        result["primary_two_way_cluster_robust_interval"] = None
        result["two_way_pigeonhole_bootstrap_sensitivity"] = None
        result["bootstrap_status"] = "not_run_insufficient_evaluable_clusters"
    return result


def run_confirmatory(
    preflight_dir,
    *,
    protocol_path,
    calibration_path,
    output_dir="s1-goodpcba-confirmatory",
):
    protocol, protocol_sha256 = _load_frozen_protocol(protocol_path)
    calibration = _calibration_gate(calibration_path)
    if calibration["status"] != "passed":
        raise ValueError(
            "inference calibration gate failed; official OOD test labels were not opened"
        )

    torch, _, _, _ = _torch_stack()
    model_spec = protocol["model"]
    seeds = tuple(int(value) for value in model_spec["seeds"])
    arms = tuple(model_spec["arms"])
    train_graphs = int(model_spec["training_graph_limit"])
    epochs = int(model_spec["epochs"])
    batch_size = int(model_spec["batch_size"])
    hidden_channels = int(model_spec["hidden_channels"])
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("protocol seeds must be unique and non-empty")
    if model_spec["device"] != "cpu":
        raise ValueError("this frozen protocol requires CPU execution")

    root = Path(preflight_dir)
    preflight = json.loads((root / "preflight-summary.json").read_text())
    if preflight.get("archive_sha256") != protocol["dataset"]["archive_sha256"]:
        raise ValueError("preflight data hash does not match the frozen protocol")
    task_splits = preflight["few_shot_task_feasibility"]["task_splits"]
    meta_train_ids = [int(x) for x in task_splits["meta_train_task_ids"]]
    development_ids = [int(x) for x in task_splits["development_task_ids"]]
    confirmatory_ids = [int(x) for x in task_splits["confirmatory_task_ids"]]
    if len(confirmatory_ids) != int(protocol["task_split"]["expected_confirmatory_task_count"]):
        raise ValueError("preflight confirmatory task count differs from frozen protocol")

    loaders, metadata = build_goodpcba_loaders(
        root, batch_size=batch_size, train_limit=train_graphs,
        discovery_limit=None, validation_limit=None, seed=2026,
    )
    train_dataset = loaders["train"].dataset
    full_train_dataset = train_dataset.dataset
    discovery_dataset = loaders["discovery"].dataset
    c_values = tuple(float(value) for value in protocol["hyperparameter_selection"]["logistic_C_grid"])
    per_seed = {}

    # All encoder fitting and C selection use training, discovery, and development
    # task labels only. The official OOD test file has not been loaded at this point.
    model_objects = {}
    for seed in seeds:
        dev_support = _support_sets(
            full_train_dataset, development_ids, seed=seed
        )
        confirm_support = _support_sets(
            full_train_dataset, confirmatory_ids, seed=seed
        )
        seed_result = {}
        for arm in arms:
            config = _arm_configuration(arm)
            model, train_history = _train_encoder(
                train_dataset, metadata, meta_train_ids,
                seed=seed, epochs=epochs, batch_size=batch_size,
                hidden_channels=hidden_channels, device="cpu", **config,
            )
            dev_support_features = {
                task_id: _encode_support(
                    model, graphs, batch_size=batch_size, device="cpu"
                )
                for task_id, graphs in dev_support.items()
            }
            confirm_support_features = {
                task_id: _encode_support(
                    model, graphs, batch_size=batch_size, device="cpu"
                )
                for task_id, graphs in confirm_support.items()
            }
            discovery_features, discovery_labels, discovery_groups = _encode_dataset(
                model, discovery_dataset, batch_size=batch_size, device="cpu"
            )
            discovery_by_c = {}
            for c_value in c_values:
                task_results = _fit_task_heads(
                    dev_support, dev_support_features,
                    discovery_features, discovery_labels, discovery_groups,
                    development_ids, c_value=c_value, seed=seed,
                )
                discovery_by_c[str(c_value)] = task_results
            mean_by_c = {
                c: float(np.mean([
                    item["query_class_balanced_log_loss"]
                    for item in task_results.values()
                ]))
                for c, task_results in discovery_by_c.items()
            }
            selected_c_text = min(mean_by_c, key=lambda value: (mean_by_c[value], float(value)))
            seed_result[arm] = {
                "training_loss_by_epoch": train_history,
                "selected_logistic_C": float(selected_c_text),
                "discovery_mean_class_balanced_log_loss_by_C": mean_by_c,
                "development_task_count_for_C_selection": len(development_ids),
                "confirmatory_by_task": None,
            }
            model_objects[(seed, arm)] = {
                "model": model,
                "support_features": confirm_support_features,
                "support_graphs": confirm_support,
                "selected_C": float(selected_c_text),
            }
        per_seed[str(seed)] = seed_result

    # Only now, after the protocol, calibration, encoder training, and C choices
    # are fixed, load the official covariate OOD test payload and its label values.
    confirmatory_dataset = load_goodpcba_confirmatory_dataset(root)
    for seed in seeds:
        for arm in arms:
            item = model_objects[(seed, arm)]
            test_features, test_labels, test_groups = _encode_confirmatory_query(
                item["model"], confirmatory_dataset, confirmatory_ids,
                metadata["num_tasks"], batch_size=batch_size, device="cpu",
            )
            arm_result = _fit_task_heads(
                item["support_graphs"],
                item["support_features"],
                test_features, test_labels, test_groups,
                confirmatory_ids, c_value=item["selected_C"],
                seed=seed, skip_unevaluable=True,
            )
            per_seed[str(seed)][arm]["confirmatory_by_task"] = {
                str(task_id): result for task_id, result in arm_result.items()
            }
            del item["model"]

    primary = protocol["primary_inference"]
    primary_spec = _primary_contrast_spec(protocol)
    comparisons = {
        "primary_learned_rid_vs_adapter": _paired_contrast(
            per_seed, seeds, confirmatory_ids,
            primary_spec["candidate"], primary_spec["control"],
        ),
        "secondary_fixed_rid_vs_plain": _paired_contrast(
            per_seed, seeds, confirmatory_ids,
            "rid_relational_gine", "plain_gine",
        ),
        "secondary_learned_rid_vs_plain": _paired_contrast(
            per_seed, seeds, confirmatory_ids,
            "learned_rid_relational_gine", "plain_gine",
        ),
    }
    primary_result = comparisons["primary_learned_rid_vs_adapter"]
    robust = primary_result.get("primary_two_way_cluster_robust_interval")
    bootstrap = primary_result.get("two_way_pigeonhole_bootstrap_sensitivity")
    margin = float(protocol["primary_endpoint"]["practical_superiority_margin"])
    all_tasks_evaluable = (
        primary_result["evaluable_task_count"]
        == primary_result["preassigned_task_count"]
    )
    robust_pass = bool(
        robust is not None
        and not robust["variance_clipped_to_zero"]
        and robust["one_sided_upper_confidence_bound"] < margin
    )
    bootstrap_pass = bool(
        bootstrap is not None
        and bootstrap["one_sided_upper_confidence_bound"] < margin
    )
    success = bool(
        all_tasks_evaluable
        and calibration["status"] == "passed"
        and robust_pass
        and bootstrap_pass
    )
    result = {
        "status": "confirmatory_completed_passed" if success else "confirmatory_completed_no_pass",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "protocol": protocol,
        "inference_calibration": calibration,
        "dataset_archive_sha256": preflight["archive_sha256"],
        "task_splits": task_splits,
        "model_metadata": metadata,
        "random_seeds": list(seeds),
        "confirmatory_test_payload_opened": True,
        "official_ood_test_label_values_used": True,
        "confirmatory_test_labels_used_only_for_query_evaluation": True,
        "primary_practical_margin": margin,
        "primary_all_preassigned_tasks_evaluable": all_tasks_evaluable,
        "primary_cr1_superiority_rule_passed": robust_pass,
        "primary_bootstrap_sensitivity_rule_passed": bootstrap_pass,
        "primary_success": success,
        "comparisons": comparisons,
        "per_seed_results": per_seed,
        "limitations": [
            "This is one dataset and one narrow assay-task definition.",
            "The confirmatory inference assumes independent task and scaffold clusters; calibration covers MCAR crossed random effects only.",
            "Any missing confirmatory task prevents a pass under the frozen rule.",
            "A positive result would support only the preregistered GOOD-PCBA few-shot claim, not broad AI superiority.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "s1-confirmatory-summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    with (out / "primary-confirmatory-task-effects.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=("task_id", "difference"))
        writer.writeheader()
        writer.writerows(
            {"task_id": task_id, "difference": difference}
            for task_id, difference in primary_result["task_effects"].items()
        )
    with (out / "primary-confirmatory-scaffold-class-cells.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("task_id", "scaffold_id", "class_id", "difference")
        )
        writer.writeheader()
        writer.writerows(primary_result["paired_cells"])
    print(json.dumps({
        "status": result["status"],
        "protocol_id": protocol["protocol_id"],
        "primary_success": success,
        "primary_all_preassigned_tasks_evaluable": all_tasks_evaluable,
        "primary_cr1_superiority_rule_passed": robust_pass,
        "primary_bootstrap_sensitivity_rule_passed": bootstrap_pass,
        "primary_interval": robust,
    }, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-dir", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output-dir", default="s1-goodpcba-confirmatory")
    args = parser.parse_args(argv)
    run_confirmatory(
        args.preflight_dir, protocol_path=args.protocol,
        calibration_path=args.calibration, output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
