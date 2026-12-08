"""Reproducible synthetic benchmark for RID's early decision policies.

This benchmark compares simple policies on identical generated tasks within each
scenario/seed. It is a controlled simulation, not evidence of real-world AI
superiority. Only Python's standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable

POLICIES = ("no_change", "random", "greedy", "gradient_proxy", "flis", "rid_conservative")
SCENARIOS = (
    "gaussian",
    "heavy_tailed",
    "skewed",
    "correlated",
    "noisy",
    "partial_shift",
    "major_shift",
    "missing_at_random",
    "missing_not_at_random",
)


@dataclass(frozen=True)
class Config:
    seeds: int = 20
    support_tasks: int = 80
    query_tasks: int = 250
    candidates: int = 8
    dimensions: int = 5
    noise: float = 0.15
    retention_budget: float = 0.22
    retention_weight: float = 0.75
    confidence_z: float = 1.645
    output_dir: str = "benchmark-results"


@dataclass
class RunResult:
    scenario: str
    seed: int
    policy: str
    mean_future_gain: float
    mean_old_task_damage: float
    net_utility: float
    false_admission: int
    selected_actions: int
    selected_pair_actions: int


def _normal(rng: random.Random) -> float:
    return rng.gauss(0.0, 1.0)


def _features(rng: random.Random, scenario: str, dimensions: int, future: bool):
    shift = 0.0
    if future and scenario == "partial_shift":
        shift = 0.45
    elif future and scenario == "major_shift":
        shift = 1.35

    values = []
    common = _normal(rng)
    for _ in range(dimensions):
        if scenario == "heavy_tailed":
            # Student-t with 4 degrees of freedom, rescaled to unit variance.
            chi_square = sum(_normal(rng) ** 2 for _ in range(4))
            value = _normal(rng) / math.sqrt(max(chi_square, 1e-12) / 4) * math.sqrt(0.5)
        elif scenario == "skewed":
            value = rng.expovariate(1.0) - 1.0
        elif scenario == "correlated":
            value = 0.8 * common + math.sqrt(1.0 - 0.8**2) * _normal(rng)
        else:
            value = _normal(rng)
        values.append(value + shift)
    if scenario in {"missing_at_random", "missing_not_at_random"}:
        observed = []
        for value in values:
            probability = (
                0.20 if scenario == "missing_at_random"
                else 0.10 + 0.65 * abs(value) / (1.0 + abs(value))
            )
            observed.append(0.0 if rng.random() < probability else value)
        return observed
    return values


def _mask_missing_features(values, scenario, rng):
    observed = []
    for value in values:
        probability = (
            0.20 if scenario == "missing_at_random"
            else 0.10 + 0.65 * abs(value) / (1.0 + abs(value))
        )
        observed.append(0.0 if rng.random() < probability else value)
    return observed


def _dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def _mean(values):
    return statistics.fmean(values) if values else 0.0


def _stderr(values):
    if len(values) < 2:
        return float("inf")
    return statistics.stdev(values) / math.sqrt(len(values))


def _make_world(rng: random.Random, cfg: Config):
    d, n = cfg.dimensions, cfg.candidates
    individual = [[rng.uniform(-0.55, 0.75) for _ in range(d)] for _ in range(n)]
    pair_weights = {
        pair: [rng.uniform(-0.22, 0.28) for _ in range(d)]
        for pair in combinations(range(n), 2)
    }
    damage = [rng.uniform(0.015, 0.30) for _ in range(n)]
    costs = [rng.uniform(0.01, 0.08) for _ in range(n)]
    return individual, pair_weights, damage, costs


def _action_value(action, features, individual, pair_weights, observation_noise, rng):
    if not action:
        return 0.0
    value = sum(_dot(individual[i], features) for i in action)
    if len(action) == 2:
        value += _dot(pair_weights[tuple(sorted(action))], features)
    if observation_noise:
        value += rng.gauss(0.0, observation_noise)
    return value


def _actions(candidates):
    return [()] + [(i,) for i in range(candidates)] + list(combinations(range(candidates), 2))


def _collect_tasks(rng, scenario, cfg, world, future):
    individual, pair_weights, damage, costs = world
    noise = cfg.noise * (2.5 if scenario == "noisy" else 1.0)
    tasks = []
    for _ in range(cfg.query_tasks if future else cfg.support_tasks):
        latent_x = _features(rng, scenario, cfg.dimensions, future)
        observed_x = latent_x
        if scenario in {"missing_at_random", "missing_not_at_random"}:
            observed_x = _mask_missing_features(latent_x, scenario, rng)
        observed = {
            action: _action_value(action, latent_x, individual, pair_weights, noise, rng)
            for action in _actions(cfg.candidates)
        }
        tasks.append((observed_x, observed))
    return tasks


def _action_damage(action, damage, costs):
    if not action:
        return 0.0, 0.0
    # Pair changes share the same retention/cost accounting convention.
    return sum(damage[i] for i in action), sum(costs[i] for i in action)


def _policy_actions(tasks, world, cfg, rng):
    individual, pair_weights, damage, costs = world
    actions = _actions(cfg.candidates)
    observed = {action: [task[1][action] for task in tasks] for action in actions}
    means = {action: _mean(values) for action, values in observed.items()}

    # Greedy: choose the best single intervention by empirical support mean.
    # This intentionally does not consider pairs; FLIS tests interaction-aware
    # selection beyond this single-change baseline.
    singles = [(i,) for i in range(cfg.candidates)]
    greedy = max(singles, key=lambda a: means[a])

    # Gradient proxy: estimate a linear response gradient for each candidate
    # from support features and rewards, then choose the largest gradient norm.
    # This is a transparent linear proxy, not autodiff through a neural model.
    gradient_scores = {}
    for action in singles:
        denom = [
            sum(task[0][j] ** 2 for task in tasks) + 1e-12
            for j in range(cfg.dimensions)
        ]
        slopes = [
            sum(task[0][j] * task[1][action] for task in tasks) / denom[j]
            for j in range(cfg.dimensions)
        ]
        gradient_scores[action] = math.sqrt(sum(value * value for value in slopes))
    gradient = max(singles, key=lambda a: gradient_scores[a])

    # FLIS: estimate each pair's interaction as joint gain minus both singleton
    # gains; rank pairs by singleton gains plus the estimated interaction.
    # By Möbius reconstruction this equals the measured joint gain here, while
    # retaining the interaction decomposition for analysis.
    pair_scores = {}
    for pair in combinations(range(cfg.candidates), 2):
        a, b = (pair[0],), (pair[1],)
        interaction = means[pair] - means[a] - means[b]
        pair_scores[pair] = means[a] + means[b] + interaction
    flis = max(pair_scores, key=pair_scores.get) if pair_scores else ()

    # RID conservative proxy: split support tasks into discovery and validation.
    # Require a positive one-sided lower confidence bound on validation gain,
    # and an upper retention-damage estimate within budget. Penalize cost.
    split = max(1, len(tasks) // 2)
    discovery, validation = tasks[:split], tasks[split:]
    discovery_means = {
        action: _mean([task[1][action] for task in discovery])
        for action in actions
    }
    # Select exactly one candidate on discovery data using estimated net value.
    # Validate that single, preselected candidate on untouched data; this avoids
    # repeatedly querying the validation set and inflating admission probability.
    nonempty = [action for action in actions if action]
    selected = max(
        nonempty,
        key=lambda action: (
            discovery_means[action]
            - cfg.retention_weight * _action_damage(action, damage, costs)[0]
            - _action_damage(action, damage, costs)[1]
        ),
    )
    validation_values = [task[1][selected] for task in validation]
    lower_gain = _mean(validation_values) - cfg.confidence_z * _stderr(validation_values)
    damage_est, cost_est = _action_damage(selected, damage, costs)
    # Retention damage is known by construction in this simulator. A real RID
    # deployment must estimate it using independent old-task validation data.
    damage_upper = damage_est
    conservative_net = lower_gain - cfg.retention_weight * damage_upper - cost_est
    rid = (
        selected
        if lower_gain > 0
        and damage_upper <= cfg.retention_budget
        and conservative_net > 0
        else ()
    )

    return {
        "no_change": (),
        "random": rng.choice(actions),
        "greedy": greedy,
        "gradient_proxy": gradient,
        "flis": flis,
        "rid_conservative": rid,
    }


def run_one(scenario: str, seed: int, cfg: Config):
    # Independent deterministic streams ensure the world and task samples are
    # reproducible. Policies receive identical support/query task instances.
    world_rng = random.Random(seed * 1009 + SCENARIOS.index(scenario) * 7919)
    world = _make_world(world_rng, cfg)
    support_rng = random.Random(seed * 2003 + 17)
    query_rng = random.Random(seed * 3001 + 29)
    support = _collect_tasks(support_rng, scenario, cfg, world, future=False)
    query = _collect_tasks(query_rng, scenario, cfg, world, future=True)
    policy_rng = random.Random(seed * 4001 + 43)
    selected = _policy_actions(support, world, cfg, policy_rng)

    individual, pair_weights, damage, costs = world
    results = []
    for policy in POLICIES:
        action = selected[policy]
        gains = [task[1][action] for task in query]
        old_damage, action_cost = _action_damage(action, damage, costs)
        mean_gain = _mean(gains)
        net = mean_gain - cfg.retention_weight * old_damage - action_cost
        # False admission: policy changed structure although its realized
        # query-task mean gain was non-positive.
        false_admission = int(bool(action) and mean_gain <= 0.0)
        results.append(
            RunResult(
                scenario=scenario,
                seed=seed,
                policy=policy,
                mean_future_gain=mean_gain,
                mean_old_task_damage=old_damage,
                net_utility=net,
                false_admission=false_admission,
                selected_actions=len(action),
                selected_pair_actions=int(len(action) == 2),
            )
        )
    return results


def _aggregate(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row.scenario, row.policy), []).append(row)
    summary = []
    for (scenario, policy), values in sorted(grouped.items()):
        gains = [v.mean_future_gain for v in values]
        nets = [v.net_utility for v in values]
        summary.append({
            "scenario": scenario,
            "policy": policy,
            "runs": len(values),
            "mean_future_gain": _mean(gains),
            "future_gain_se": _stderr(gains),
            "mean_old_task_damage": _mean([v.mean_old_task_damage for v in values]),
            "mean_net_utility": _mean(nets),
            "net_utility_se": _stderr(nets),
            "false_admission_rate": _mean([v.false_admission for v in values]),
            "false_admission_rate_conditional_on_admission": (
                sum(v.false_admission for v in values) /
                sum(v.selected_actions > 0 for v in values)
                if any(v.selected_actions > 0 for v in values) else None
            ),
            "coverage": _mean([float(v.selected_actions > 0) for v in values]),
            "all_abstain": all(v.selected_actions == 0 for v in values),
            "mean_selected_actions": _mean([v.selected_actions for v in values]),
            "pair_selection_rate": _mean([v.selected_pair_actions for v in values]),
        })
    return summary


def _write_outputs(rows, summary, output_dir, cfg):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "runs.csv"
    summary_path = output / "summary.csv"
    json_path = output / "results.json"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    json_path.write_text(json.dumps({
        "benchmark": "RID synthetic future-task policy benchmark",
        "status": "synthetic_simulation",
        "warning": "Not evidence of real-world AI superiority. See benchmarks/README.md.",
        "configuration": asdict(cfg),
        "summary": summary,
    }, indent=2), encoding="utf-8")
    return raw_path, summary_path, json_path


CONFIG = Config()


def run_benchmark(cfg: Config = CONFIG, scenarios=SCENARIOS):
    rows = []
    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario}")
        for seed in range(cfg.seeds):
            rows.extend(run_one(scenario, seed, cfg))
    return rows, _aggregate(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=CONFIG.seeds)
    parser.add_argument("--support-tasks", type=int, default=CONFIG.support_tasks)
    parser.add_argument("--query-tasks", type=int, default=CONFIG.query_tasks)
    parser.add_argument("--output-dir", default=CONFIG.output_dir)
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    args = parser.parse_args(argv)
    if args.seeds < 2 or args.support_tasks < 4 or args.query_tasks < 2:
        parser.error("use at least 2 seeds, 4 support tasks, and 2 query tasks")
    cfg = Config(
        seeds=args.seeds,
        support_tasks=args.support_tasks,
        query_tasks=args.query_tasks,
        output_dir=args.output_dir,
    )
    rows, summary = run_benchmark(cfg, args.scenarios)
    paths = _write_outputs(rows, summary, cfg.output_dir, cfg)
    print(f"Completed {len(rows)} policy evaluations.")
    for path in paths:
        print(path)
    print("\nscenario | policy | mean net utility | false admission rate")
    for item in summary:
        print(
            f"{item['scenario']} | {item['policy']} | "
            f"{item['mean_net_utility']:.4f} | {item['false_admission_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
