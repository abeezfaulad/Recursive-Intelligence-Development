"""Exploratory GINE certificate audit on real GOOD-PCBA discovery scaffolds.

The audit trains only on the pinned training split, evaluates only the
predeclared discovery subset of GOOD's OOD-validation split, and never opens
the official OOD-test archive member. It applies one deterministic
bidirected-edge deletion per eligible molecule as a mathematical topology
perturbation. This is NOT a chemically valid intervention and does not
evaluate assay-label transfer or RID superiority.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rid.structure import RIDStructure, Relationship
from .goodpcba_gnn import GoodPCBAGNN, goodpcba_gine_edge_stability_bound, train_epoch
from .goodpcba_loader import build_goodpcba_loaders


def _edge_pairs(graph):
    edge_index = graph.edge_index.detach().cpu().T.tolist()
    edge_attr = graph.edge_attr.detach().cpu().tolist()
    if len(edge_index) != len(edge_attr):
        raise ValueError("edge attributes are not aligned with directed edges")
    mapping = {}
    for (source, target), attr in zip(edge_index, edge_attr):
        key = (int(source), int(target))
        if key in mapping:
            raise ValueError("duplicate directed edge in molecular graph")
        mapping[key] = tuple(int(value) for value in attr)
    pairs = []
    for (source, target), attr in mapping.items():
        if source >= target:
            continue
        reverse = (target, source)
        if reverse not in mapping or mapping[reverse] != attr:
            raise ValueError("molecular graph is not bidirected with matching bond features")
        pairs.append((source, target, attr))
    if len(pairs) * 2 != len(mapping):
        raise ValueError("unexpected self-loop or unpaired directed edge")
    return sorted(pairs)


def _delete_one_bond(graph, *, seed: int, graph_index: int):
    pairs = _edge_pairs(graph)
    if not pairs:
        return None
    domain = int(graph.domain_id.reshape(-1)[0])
    digest = hashlib.sha256(f"{seed}:{domain}:{graph_index}".encode()).digest()
    chosen = pairs[int.from_bytes(digest[:8], "big") % len(pairs)]
    source, target, _ = chosen
    edge_index = graph.edge_index
    keep = ~(
        ((edge_index[0] == source) & (edge_index[1] == target))
        | ((edge_index[0] == target) & (edge_index[1] == source))
    )
    edited = graph.clone()
    edited.edge_index = graph.edge_index[:, keep]
    edited.edge_attr = graph.edge_attr[keep]
    return edited, chosen


def _fixed_probe_structure(hidden_channels: int = 64):
    nodes = tuple(f"h{i}" for i in range(hidden_channels))
    relationships = (
        Relationship("h0", "h1", "probe-0", 0.5),
        Relationship("h8", "h9", "probe-1", -0.25),
        Relationship("h16", "h17", "probe-2", 0.75),
        Relationship("h24", "h25", "probe-3", 0.3),
    )
    return RIDStructure(nodes, relationships)


def run_audit(
    preflight_dir: str | Path,
    *,
    output: str | Path,
    seed: int = 2026,
    train_graphs: int = 5000,
    discovery_graphs: int = 256,
    epochs: int = 1,
    batch_size: int = 64,
):
    import torch
    from torch_geometric.data import Batch

    if min(train_graphs, discovery_graphs, epochs, batch_size) < 1:
        raise ValueError("all run sizes must be positive")
    torch.manual_seed(seed)
    np.random.seed(seed)
    loaders, metadata = build_goodpcba_loaders(
        preflight_dir,
        batch_size=batch_size,
        train_limit=train_graphs,
        discovery_limit=discovery_graphs,
        validation_limit=1,
        seed=seed,
    )
    model = GoodPCBAGNN(
        metadata["atom_feature_cardinalities"],
        metadata["bond_feature_cardinalities"],
        metadata["num_tasks"],
        hidden_channels=64,
        dropout=0.2,
        rid_structure=_fixed_probe_structure(64),
        include_relationship_interactions=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    train_losses = [
        float(train_epoch(model, loaders["train"], optimizer, device="cpu"))
        for _ in range(epochs)
    ]
    model.eval()

    subset = loaders["discovery"].dataset
    records = []
    skipped_no_bonds = 0
    skipped_no_labels = 0
    for local_index in range(len(subset)):
        graph = subset[local_index]
        edited = _delete_one_bond(graph, seed=seed, graph_index=local_index)
        if edited is None:
            skipped_no_bonds += 1
            continue
        edited_graph, chosen_bond = edited
        original_batch = Batch.from_data_list([graph])
        edited_batch = Batch.from_data_list([edited_graph])
        certificate = goodpcba_gine_edge_stability_bound(
            model, original_batch, edited_batch
        )
        with torch.no_grad():
            original_logits = model(original_batch)
            edited_logits = model(edited_batch)
            observed_drift = float(torch.linalg.vector_norm(
                original_logits - edited_logits
            ).cpu())
            trivial_pair_bound = float(
                torch.linalg.vector_norm(original_logits).cpu()
                + torch.linalg.vector_norm(edited_logits).cpu()
            )
        upper = certificate["logit_l2_difference_bound"]
        covered = observed_drift <= upper + 1e-6
        if not covered:
            raise AssertionError(
                f"certificate violation at discovery graph {local_index}: "
                f"observed={observed_drift}, upper={upper}"
            )
        ratio = upper / max(observed_drift, 1e-12)
        scaffold_id = int(graph.domain_id.reshape(-1)[0])
        records.append({
            "discovery_local_index": local_index,
            "scaffold_id": scaffold_id,
            "node_count": int(graph.num_nodes),
            "directed_edge_count_before": int(graph.edge_index.shape[1]),
            "deleted_bond": [int(chosen_bond[0]), int(chosen_bond[1])],
            "observed_logit_l2_drift": observed_drift,
            "certified_logit_l2_upper_bound": upper,
            "upper_to_observed_ratio": ratio,
            "trivial_pairwise_triangle_bound": trivial_pair_bound,
            "certificate_tighter_than_pairwise_triangle_bound": upper < trivial_pair_bound,
            "certificate_covers_observed_drift": covered,
            "max_degree": certificate["max_degree"],
            "max_changed_in_edges_per_node": certificate["max_changed_in_edges_per_node"],
            "layer_certificates": certificate["layer_certificates"],
            "relation_feature_difference_bounds": certificate["relation_feature_difference_bounds"],
            "pair_interaction_difference_bounds": certificate["pair_interaction_difference_bounds"],
        })

    if not records:
        raise ValueError("no eligible discovery molecules had a bidirected bond")
    ratios = np.asarray([row["upper_to_observed_ratio"] for row in records], dtype=float)
    uppers = np.asarray([row["certified_logit_l2_upper_bound"] for row in records])
    drifts = np.asarray([row["observed_logit_l2_drift"] for row in records])
    summary = {
        "status": "exploratory_real_scaffold_certificate_audit_not_confirmatory_transfer_experiment",
        "dataset": "GOOD-PCBA pinned scaffold/covariate archive",
        "archive_sha256": "fea58cf7450da618768bb739c381acd2d059aa49285257deecaa739800b0e234",
        "official_ood_test_opened": False,
        "training_split_only_for_model_fit": True,
        "evaluation_partition": "discovery half of GOOD OOD-validation scaffold groups",
        "seed": int(seed),
        "training_graph_limit": int(train_graphs),
        "discovery_graph_limit": int(discovery_graphs),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "train_loss_by_epoch": train_losses,
        "scaffold_group_audit": metadata["scaffold_group_audit"],
        "selected_graph_counts": metadata["selected_graph_counts"],
        "fixed_rid_probe_structure": {
            "relationship_count": 4,
            "weights": [0.5, -0.25, 0.75, 0.3],
            "purpose": "fixed deterministic probe; not a learned or optimized RID structure",
        },
        "perturbation": "one deterministic bidirected-edge deletion per eligible discovery molecule",
        "chemical_validity_claim": False,
        "assay_label_transfer_claim": False,
        "n_eligible_graphs": len(records),
        "n_scaffold_groups": len({row["scaffold_id"] for row in records}),
        "n_skipped_no_bond": skipped_no_bonds,
        "n_certificate_coverage_violations": 0,
        "certificate_covers_all_observed_drifts": True,
        "bound_to_observed_drift_ratio_quantiles": {
            str(q): float(np.quantile(ratios, q))
            for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
        },
        "certified_bound_quantiles": {
            str(q): float(np.quantile(uppers, q))
            for q in (0.0, 0.5, 0.9, 0.95, 1.0)
        },
        "observed_drift_quantiles": {
            str(q): float(np.quantile(drifts, q))
            for q in (0.0, 0.5, 0.9, 0.95, 1.0)
        },
        "fraction_tighter_than_pairwise_triangle_bound": float(np.mean([
            row["certificate_tighter_than_pairwise_triangle_bound"] for row in records
        ])),
        "interpretation": (
            "A certificate is informative relative to this pairwise triangle bound only "
            "when its upper bound is smaller. Reported ratios and quantiles are descriptive; "
            "no universal tightness threshold is asserted."
        ),
        "limitations": [
            "The one-edge deletion is a topology stress test, not a chemically valid molecular intervention.",
            "The fixed RID probe structure is deterministic and not learned or tuned.",
            "The model is trained for the declared small budget and does not establish benchmark-quality prediction.",
            "This audit evaluates inference-time perturbation stability only, not few-shot adaptation or future-task transfer.",
            "The official OOD test partition is neither extracted nor inspected.",
        ],
        "per_graph": records,
    }
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "gine-certificate-audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-dir", required=True)
    parser.add_argument("--output", default="goodpcba-certificate-audit")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-graphs", type=int, default=5000)
    parser.add_argument("--discovery-graphs", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = run_audit(
        args.preflight_dir,
        output=args.output,
        seed=args.seed,
        train_graphs=args.train_graphs,
        discovery_graphs=args.discovery_graphs,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "per_graph"},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
