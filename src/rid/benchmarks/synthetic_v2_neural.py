"""Train/evaluate the RID interaction network on held-out synthetic episodes.

Training episodes may use their own query outcomes as supervised labels.
Validation episodes control early stopping and the independent admission gate.
Test episode query outcomes are scoring-only and never enter model fitting.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import statistics
from dataclasses import asdict, replace
from pathlib import Path

from .synthetic_v2 import (
    BOUND, SCENARIOS, Config, _actions, _choose, _cost_samples, _make_world,
    _means, _old_damage_samples, _target_samples,
)
from rid.nn.interaction_net import RIDInteractionNet


def _std(values):
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def _episode(scenario: str, seed: int, cfg: Config, *, supervised: bool = True):
    base = seed * 1000003 + SCENARIOS.index(scenario) * 7919
    world = _make_world(random.Random(base + 1), cfg)
    noise = cfg.noise * (2.5 if scenario == "noisy" else 1.0)
    discovery = _target_samples(random.Random(base + 2), scenario, cfg, world, cfg.discovery_tasks, noise)
    validation = _target_samples(random.Random(base + 3), scenario, cfg, world, cfg.validation_tasks, noise)
    query = _target_samples(random.Random(base + 4), scenario, cfg, world, cfg.query_tasks, noise)
    old_discovery = _old_damage_samples(random.Random(base + 5), cfg, world, cfg.old_discovery_tasks)
    old_validation = _old_damage_samples(random.Random(base + 6), cfg, world, cfg.old_validation_tasks)
    cost_discovery = _cost_samples(random.Random(base + 8), cfg, world, cfg.old_discovery_tasks)
    cost_validation = _cost_samples(random.Random(base + 9), cfg, world, cfg.old_validation_tasks)
    actions = _actions(cfg.candidates)
    gd, dd, cd = _means(discovery), _means(old_discovery), _means(cost_discovery)
    reward_div = {a: 0.0 for a in actions}
    utility_div = {a: 0.0 for a in actions}
    for a in actions:
        if len(a) == 2:
            i, j = a
            reward_div[a] = gd[a] - gd[(i,)] - gd[(j,)] + gd[()]
            ua = lambda z: gd[z] - cfg.retention_weight * dd[z] - cd[z]
            utility_div[a] = ua(a) - ua((i,)) - ua((j,)) + ua(())
    rows = []
    for a in actions:
        vals_g = [row[a] for row in discovery]
        vals_d = [row[a] for row in old_discovery]
        vals_c = [row[a] for row in cost_discovery]
        rows.append([
            gd[a], _std(vals_g), dd[a], _std(vals_d), cd[a], _std(vals_c),
            reward_div[a], utility_div[a], len(a) / 2.0,
            math.log1p(len(discovery)),
        ])
    # Supervision is available only for training/early-stopping episodes.
    labels = None
    if supervised:
        query_means = _means(query)
        _, _, true_damage, true_cost = world
        labels = [
            query_means[a] - cfg.retention_weight * sum(true_damage[i] for i in a)
            - sum(true_cost[i] for i in a)
            for a in actions
        ]
    baseline = _choose(
        discovery, old_discovery, cost_discovery, validation, old_validation,
        cost_validation, world, cfg, random.Random(base + 7),
    )
    return {
        "features": rows, "labels": labels, "actions": actions, "world": world,
        "validation": (validation, old_validation, cost_validation),
        "query": query, "baseline": baseline,
    }


def _validation_admit(action, episode, cfg):
    if not action:
        return False
    validation, old_validation, cost_validation = episode["validation"]
    gain = _means(validation)[action]
    damage = _means(old_validation)[action]
    cost = _means(cost_validation)[action]
    rg = 2 * BOUND * math.sqrt(math.log(3 / cfg.delta) / (2 * len(validation)))
    rd = 0.16 * math.sqrt(math.log(3 / cfg.delta) / (2 * len(old_validation)))
    rc = 0.03 * math.sqrt(math.log(3 / cfg.delta) / (2 * len(cost_validation)))
    return (
        gain - rg - cfg.retention_weight * (damage + rd) - (cost + rc) > 0
        and damage + rd <= cfg.retention_budget
    )


def run_benchmark(*, train_seeds=100, validation_seeds=40, test_seeds=100,
                  epochs=100, hidden_dim=128, device="auto",
                  cfg: Config | None = None, scenarios=SCENARIOS,
                  output_dir="benchmark-results-v2-neural"):
    import numpy as np
    cfg = replace(cfg or Config(), output_dir=str(output_dir))
    if min(train_seeds, validation_seeds, test_seeds) < 2:
        raise ValueError("train, validation, and test seeds must each be at least two")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    train, val = [], []
    for scenario in scenarios:
        for seed in range(train_seeds):
            train.append(_episode(scenario, seed, cfg))
        for seed in range(validation_seeds):
            val.append(_episode(scenario, 100000 + seed, cfg))
    x_train = np.asarray([e["features"] for e in train], dtype=np.float32)
    y_train = np.asarray([e["labels"] for e in train], dtype=np.float32)
    x_val = np.asarray([e["features"] for e in val], dtype=np.float32)
    y_val = np.asarray([e["labels"] for e in val], dtype=np.float32)
    model = RIDInteractionNet(x_train.shape[-1], hidden_dim=hidden_dim, seed=cfg.seeds, device=device)
    history = model.fit(x_train, y_train, epochs=epochs, validation=(x_val, y_val), patience=15)
    rows = []
    for scenario in scenarios:
        for seed in range(200000, 200000 + test_seeds):
            episode = _episode(scenario, seed, cfg, supervised=False)
            means, stds = model.predict(np.asarray([episode["features"]], dtype=np.float32))
            # The learned sigma is a ranking penalty, not a formal confidence bound.
            index = int(np.argmax(means[0] - 1.64 * stds[0]))
            candidate = episode["actions"][index]
            action = candidate if _validation_admit(candidate, episode, cfg) else ()
            query_means = _means(episode["query"])
            _, _, true_damage, true_cost = episode["world"]
            net = query_means[action] - cfg.retention_weight * sum(true_damage[i] for i in action) - sum(true_cost[i] for i in action)
            rows.append({
                "scenario": scenario, "seed": seed, "policy": "rid_interaction_net",
                "action": "+".join(map(str, action)) if action else "abstain",
                "admitted": int(bool(action)), "net_utility": net,
                "query_gain": query_means[action],
                "old_damage": sum(true_damage[i] for i in action),
                "harmful_admission": int(bool(action) and net <= 0),
                "retention_budget_violation": int(bool(action) and sum(true_damage[i] for i in action) > cfg.retention_budget),
            })
            for policy, baseline_action in episode["baseline"].items():
                a = baseline_action
                score = query_means[a] - cfg.retention_weight * sum(true_damage[i] for i in a) - sum(true_cost[i] for i in a)
                rows.append({
                    "scenario": scenario, "seed": seed, "policy": policy,
                    "action": "+".join(map(str, a)) if a else "abstain",
                    "admitted": int(bool(a)), "net_utility": score,
                    "query_gain": query_means[a],
                    "old_damage": sum(true_damage[i] for i in a),
                    "harmful_admission": int(bool(a) and score <= 0),
                    "retention_budget_violation": int(bool(a) and sum(true_damage[i] for i in a) > cfg.retention_budget),
                })
    summary = []
    for scenario in scenarios:
        for policy in sorted({r["policy"] for r in rows}):
            group = [r for r in rows if r["scenario"] == scenario and r["policy"] == policy]
            if not group:
                continue
            values = [r["net_utility"] for r in group]
            admitted = sum(r["admitted"] for r in group)
            harmful = sum(r["harmful_admission"] for r in group)
            budget_violations = sum(r["retention_budget_violation"] for r in group)
            admitted_damage = [r["old_damage"] for r in group if r["admitted"]]
            summary.append({
                "scenario": scenario, "policy": policy, "runs": len(group),
                "mean_net_utility": statistics.fmean(values),
                "net_utility_se": statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0,
                "coverage": admitted / len(group), "admissions": admitted,
                "harmful_admissions": harmful,
                "conditional_false_admission_rate": harmful / admitted if admitted else None,
                "retention_budget_violations": budget_violations,
                "retention_budget_violation_rate": budget_violations / admitted if admitted else None,
                "abstention_rate": 1.0 - admitted / len(group),
                "mean_old_damage_when_admitted": statistics.fmean(admitted_damage) if admitted_damage else None,
                "max_true_old_damage_when_admitted": max(admitted_damage) if admitted_damage else None,
            })
    paired = []
    for scenario in scenarios:
        keys = sorted({r["seed"] for r in rows if r["scenario"] == scenario})
        lookup = {(r["seed"], r["policy"]): r["net_utility"] for r in rows if r["scenario"] == scenario}
        for policy in sorted({r["policy"] for r in rows if r["scenario"] == scenario} - {"no_change"}):
            diffs = [lookup[(seed, policy)] - lookup[(seed, "no_change")] for seed in keys]
            mean_diff = statistics.fmean(diffs)
            se_diff = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
            paired.append({
                "scenario": scenario, "policy": policy, "reference": "no_change",
                "n": len(diffs), "mean_difference": mean_diff, "se": se_diff,
                "ci95_low": mean_diff - 1.96 * se_diff,
                "ci95_high": mean_diff + 1.96 * se_diff,
                "win_rate": sum(x > 0 for x in diffs) / len(diffs),
            })
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps({
        "status": "exploratory_synthetic_neural_experiment",
        "warning": "Neural scorer trained on separate synthetic episodes; no real-world superiority claim.",
        "config": asdict(cfg), "train_episodes": len(train),
        "validation_episodes": len(val), "test_episodes_per_scenario": test_seeds,
        "training_history": history, "summary": summary, "paired_vs_no_change": paired,
    }, indent=2), encoding="utf-8")
    return {"rows": rows, "summary": summary, "history": history}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-seeds", type=int, default=100)
    parser.add_argument("--validation-seeds", type=int, default=40)
    parser.add_argument("--test-seeds", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="benchmark-results-v2-neural")
    args = parser.parse_args(argv)
    run_benchmark(train_seeds=args.train_seeds, validation_seeds=args.validation_seeds,
                  test_seeds=args.test_seeds, epochs=args.epochs,
                  hidden_dim=args.hidden_dim, device=args.device,
                  output_dir=args.output_dir)
    print(f"Neural benchmark results: {args.output_dir}")


if __name__ == "__main__":
    main()
