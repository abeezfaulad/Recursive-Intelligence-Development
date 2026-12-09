"""Corrected v2 synthetic benchmark with matched target-task support/query data.

This is an exploratory simulator, not evidence of real-world RID superiority.
All policy inputs are noisy samples; hidden simulator parameters are used only
for final scoring. Python standard library only.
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

SCENARIOS = ("gaussian", "heavy_tailed", "skewed", "correlated", "noisy", "partial_shift", "major_shift")
POLICIES = ("no_change", "random", "greedy", "risk_adjusted_single", "flis", "adaptive_flis", "rid_conservative")
BOUND = 1.0


@dataclass(frozen=True)
class Config:
    seeds: int = 100
    discovery_tasks: int = 80
    validation_tasks: int = 80
    query_tasks: int = 250
    old_discovery_tasks: int = 80
    old_validation_tasks: int = 80
    candidates: int = 8
    dimensions: int = 5
    noise: float = 0.15
    retention_budget: float = 0.22
    retention_weight: float = 0.75
    delta: float = 0.05
    output_dir: str = "benchmark-results-v2"

    def __post_init__(self):
        count_fields = (
            self.seeds, self.discovery_tasks, self.validation_tasks,
            self.query_tasks, self.old_discovery_tasks, self.old_validation_tasks,
            self.candidates, self.dimensions,
        )
        if any(value < 1 for value in count_fields):
            raise ValueError("all sample counts, candidates, and dimensions must be positive")
        if self.candidates < 2:
            raise ValueError("at least two candidates are required for pair interactions")
        if not 0.0 < self.delta < 1.0:
            raise ValueError("delta must lie strictly between zero and one")
        if self.retention_budget < 0.0 or self.retention_weight < 0.0:
            raise ValueError("retention budget and weight must be non-negative")


@dataclass
class RunResult:
    scenario: str
    seed: int
    policy: str
    action: str
    admitted: int
    query_gain: float
    old_damage: float
    net_utility: float
    harmful_admission: int
    retention_budget_violation: int = 0


def _clip(x: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, x))


def _normal(rng: random.Random) -> float:
    return rng.gauss(0.0, 1.0)


def _features(rng: random.Random, scenario: str, d: int, shifted: bool) -> list[float]:
    shift = (0.45 if scenario == "partial_shift" else 1.35 if scenario == "major_shift" else 0.0) if shifted else 0.0
    common = _normal(rng)
    values = []
    for _ in range(d):
        if scenario == "heavy_tailed":
            chi = sum(_normal(rng) ** 2 for _ in range(4))
            x = _normal(rng) / math.sqrt(max(chi, 1e-12) / 4) * math.sqrt(0.5)
        elif scenario == "skewed":
            x = rng.expovariate(1.0) - 1.0
        elif scenario == "correlated":
            x = 0.8 * common + math.sqrt(1 - 0.8**2) * _normal(rng)
        else:
            x = _normal(rng)
        values.append(x + shift)
    return values


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def _actions(n: int) -> list[tuple[int, ...]]:
    return [()] + [(i,) for i in range(n)] + list(combinations(range(n), 2))


def _make_world(rng: random.Random, cfg: Config):
    singles = [[rng.uniform(-0.55, 0.75) for _ in range(cfg.dimensions)] for _ in range(cfg.candidates)]
    synergies = {p: [rng.uniform(-0.22, 0.28) for _ in range(cfg.dimensions)] for p in combinations(range(cfg.candidates), 2)}
    damage = [rng.uniform(0.015, 0.30) for _ in range(cfg.candidates)]
    costs = [rng.uniform(0.01, 0.08) for _ in range(cfg.candidates)]
    return singles, synergies, damage, costs


def _reward(action, x, world, noise, rng):
    if not action:
        return 0.0
    singles, synergies, _, _ = world
    value = sum(_dot(singles[i], x) for i in action)
    if len(action) == 2:
        value += _dot(synergies[action], x)
    return _clip(value + rng.gauss(0.0, noise), -BOUND, BOUND)


def _target_samples(rng, scenario, cfg, world, count, noise):
    # For shifted scenarios, discovery, validation, and query all sample the
    # same target-task distribution. Every candidate is evaluated on the same
    # feature vector within each task (paired action comparison).
    samples = []
    for _ in range(count):
        x = _features(rng, scenario, cfg.dimensions, True)
        samples.append({action: _reward(action, x, world, noise, rng)
                        for action in _actions(cfg.candidates)})
    return samples


def _old_damage_samples(rng, cfg, world, count):
    # No hidden damage parameter is returned to the policy. For each fixed
    # action, observations are unbiased and lie in [D(a)-0.08, D(a)+0.08].
    # The known range width (0.16) is used by the validation confidence bound.
    _, _, damage, _ = world
    rows = []
    for _ in range(count):
        rows.append({
            a: (sum(damage[i] for i in a) + rng.uniform(-0.08, 0.08)) if a else 0.0
            for a in _actions(cfg.candidates)
        })
    return rows


def _action_cost(action, world):
    return sum(world[3][i] for i in action)


def _cost_samples(rng, cfg, world, count):
    """Noisy observable cost estimates; true costs remain scoring-only."""
    costs = world[3]
    rows = []
    for _ in range(count):
        rows.append({
            action: (sum(costs[i] for i in action) + rng.uniform(-0.015, 0.015)) if action else 0.0
            for action in _actions(cfg.candidates)
        })
    return rows


def _means(samples):
    actions = list(samples[0]) if samples else [()]
    return {a: _mean([row[a] for row in samples]) for a in actions}


def _damage_means(samples):
    return _means(samples)


def _hoeffding_radius(width: float, n: int, delta: float) -> float:
    if n <= 0:
        return float("inf")
    return width * math.sqrt(math.log(1.0 / delta) / (2.0 * n))


def _choose(discovery, old_discovery, cost_discovery, validation, old_validation,
            cost_validation, world, cfg, rng):
    gain = _means(discovery)
    old = _damage_means(old_discovery)
    cost = _means(cost_discovery)
    actions = list(gain)
    singles = [(i,) for i in range(cfg.candidates)]
    # Policy decisions use observed cost estimates only. True world costs are
    # reserved for final held-out scoring in run_one().
    net = {a: gain[a] - cfg.retention_weight * old[a] - cost[a] for a in actions}

    greedy = max(singles, key=lambda a: gain[a])
    # Risk-adjusted singleton baseline. This is deliberately not labelled a
    # gradient method: it prices the estimated retention damage and observed cost estimate.
    risk_adjusted = max(singles, key=lambda action: net[action])

    # FLIS: pair dividend Δ_ij = F({i,j}) - F({i}) - F({j}) + F(∅).
    # Select the pair with largest positive interaction dividend, but only
    # admit it when its estimated total net utility is also positive.
    pair_dividends = {
        p: gain[p] - gain[(p[0],)] - gain[(p[1],)] + gain[()]
        for p in combinations(range(cfg.candidates), 2)
    }
    best_pair = max(pair_dividends, key=pair_dividends.get)
    flis = best_pair if pair_dividends[best_pair] > 0 and net[best_pair] > 0 else ()

    # Adaptive FLIS evaluates singleton and pair candidates. A pair must have
    # positive net-utility dividend; singleton actions remain eligible.
    utility_dividends = {
        p: net[p] - net[(p[0],)] - net[(p[1],)] + net[()]
        for p in combinations(range(cfg.candidates), 2)
    }
    adaptive_candidates = list(singles)
    adaptive_candidates.extend(
        p for p, dividend in utility_dividends.items()
        if dividend > 0 and net[p] > 0
    )
    adaptive_flis = max(adaptive_candidates, key=lambda a: net[a])
    if net[adaptive_flis] <= 0:
        adaptive_flis = ()

    # Select once on discovery data; validate only that frozen action. Bounds
    # use bounded outcomes and independent validation samples, not oracle truth.
    candidate = max((a for a in actions if a), key=net.get)
    val_gain = _mean([row[candidate] for row in validation])
    val_damage = _mean([row[candidate] for row in old_validation])
    val_cost = _mean([row[candidate] for row in cost_validation])
    gain_radius = _hoeffding_radius(2 * BOUND, len(validation), cfg.delta / 3)
    damage_radius = _hoeffding_radius(0.16, len(old_validation), cfg.delta / 3)
    cost_radius = _hoeffding_radius(0.03, len(cost_validation), cfg.delta / 3)
    gain_lower = val_gain - gain_radius
    damage_upper = val_damage + damage_radius
    cost_upper = val_cost + cost_radius
    conservative = candidate if (
        gain_lower > 0
        and damage_upper <= cfg.retention_budget
        and gain_lower - cfg.retention_weight * damage_upper - cost_upper > 0
    ) else ()

    adaptive_validation_gain = _mean([row[adaptive_flis] for row in validation])
    adaptive_validation_damage = _mean([row[adaptive_flis] for row in old_validation])
    adaptive_validation_cost = _mean([row[adaptive_flis] for row in cost_validation])
    adaptive_gain_lower = adaptive_validation_gain - gain_radius
    adaptive_damage_upper = adaptive_validation_damage + damage_radius
    adaptive_cost_upper = adaptive_validation_cost + cost_radius
    adaptive_flis = adaptive_flis if (
        adaptive_flis
        and adaptive_gain_lower - cfg.retention_weight * adaptive_damage_upper - adaptive_cost_upper > 0
        and adaptive_damage_upper <= cfg.retention_budget
    ) else ()

    return {
        "no_change": (),
        "random": rng.choice(actions),
        "greedy": greedy,
        "risk_adjusted_single": risk_adjusted,
        "flis": flis,
        "adaptive_flis": adaptive_flis,
        "rid_conservative": conservative,
    }


def run_one(scenario: str, seed: int, cfg: Config) -> list[RunResult]:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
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
    selected = _choose(discovery, old_discovery, cost_discovery, validation,
                       old_validation, cost_validation, world, cfg, random.Random(base + 7))
    query_means = _means(query)
    _, _, true_damage, _ = world
    results = []
    for policy in POLICIES:
        action = selected[policy]
        gain = query_means[action]
        damage = sum(true_damage[i] for i in action)  # scoring only; never used for admission
        net_utility = gain - cfg.retention_weight * damage - _action_cost(action, world)
        admitted = int(bool(action))
        results.append(RunResult(
            scenario, seed, policy, "+".join(map(str, action)) if action else "abstain",
            admitted, gain, damage, net_utility, int(admitted and net_utility <= 0),
            int(admitted and damage > cfg.retention_budget),
        ))
    return results


def aggregate(rows):
    summary = []
    for scenario in SCENARIOS:
        scenario_rows = [r for r in rows if r.scenario == scenario]
        no_change_by_seed = {
            r.seed: r.net_utility for r in scenario_rows if r.policy == "no_change"
        }
        risk_adjusted_by_seed = {
            r.seed: r.net_utility for r in scenario_rows if r.policy == "risk_adjusted_single"
        }
        for policy in POLICIES:
            group = [r for r in scenario_rows if r.policy == policy]
            if not group:
                continue
            admitted = sum(r.admitted for r in group)
            harmful = sum(r.harmful_admission for r in group)
            budget_violations = sum(r.retention_budget_violation for r in group)
            max_true_damage = max((r.old_damage for r in group), default=0.0)
            nets = [r.net_utility for r in group]
            paired = [r.net_utility - no_change_by_seed[r.seed] for r in group]
            paired_risk = (
                [r.net_utility - risk_adjusted_by_seed[r.seed] for r in group]
                if all(r.seed in risk_adjusted_by_seed for r in group) else []
            )
            paired_risk_mean = _mean(paired_risk) if paired_risk else None
            paired_risk_se = (
                statistics.stdev(paired_risk) / math.sqrt(len(paired_risk))
                if len(paired_risk) > 1 else (0.0 if paired_risk else None)
            )
            summary.append({
                "scenario": scenario, "policy": policy, "runs": len(group),
                "mean_net_utility": _mean(nets),
                "net_utility_se": statistics.stdev(nets) / math.sqrt(len(nets)) if len(nets) > 1 else float("nan"),
                "paired_vs_no_change_mean": _mean(paired),
                "paired_vs_no_change_se": statistics.stdev(paired) / math.sqrt(len(paired)) if len(paired) > 1 else float("nan"),
                "paired_vs_risk_adjusted_single_mean": paired_risk_mean,
                "paired_vs_risk_adjusted_single_se": paired_risk_se,
                "paired_vs_risk_adjusted_single_ci95_low": (
                    paired_risk_mean - 1.96 * paired_risk_se
                    if paired_risk_mean is not None and paired_risk_se is not None else None
                ),
                "paired_vs_risk_adjusted_single_ci95_high": (
                    paired_risk_mean + 1.96 * paired_risk_se
                    if paired_risk_mean is not None and paired_risk_se is not None else None
                ),
                "paired_vs_risk_adjusted_single_win_rate": (
                    sum(value > 0 for value in paired_risk) / len(paired_risk)
                    if paired_risk else None
                ),
                "coverage": admitted / len(group),
                "admissions": admitted,
                "harmful_admissions": harmful,
                "conditional_false_admission_rate": harmful / admitted if admitted else None,
                "retention_budget_violations": budget_violations,
                "retention_budget_violation_rate": budget_violations / admitted if admitted else None,
                "abstention_rate": 1.0 - admitted / len(group),
                "mean_query_gain": _mean([r.query_gain for r in group]),
                "mean_old_damage": _mean([r.old_damage for r in group]),
                "max_true_old_damage": max_true_damage,
            })
    return summary

def run_benchmark(cfg: Config = Config(), scenarios=SCENARIOS):
    rows = []
    for scenario in scenarios:
        for seed in range(cfg.seeds):
            rows.extend(run_one(scenario, seed, cfg))
    return rows, aggregate(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--output-dir", default="benchmark-results-v2")
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    args = parser.parse_args(argv)
    if args.seeds < 2:
        parser.error("--seeds must be at least 2")
    cfg = Config(seeds=args.seeds, output_dir=args.output_dir)
    rows, summary = run_benchmark(cfg, args.scenarios)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    (out / "summary.json").write_text(json.dumps({
        "status": "exploratory_synthetic_simulation",
        "warning": "Not evidence of real-world AI superiority; see protocol.",
        "config": asdict(cfg), "summary": summary,
    }, indent=2), encoding="utf-8")
    print(f"Completed {len(rows)} evaluations. Results: {out}")


if __name__ == "__main__":
    main()
