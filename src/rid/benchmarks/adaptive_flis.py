"""Observable-data adaptive FLIS selection primitives.

The selector consumes only discovery and independent validation observations.
It must never receive simulator truth or query outcomes.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import statistics
from typing import Mapping, Sequence

Action = tuple[int, ...]

def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0

def _radius(values: Sequence[float], delta: float, width: float) -> float:
    if not values:
        return math.inf
    return width * math.sqrt(math.log(1.0 / delta) / (2.0 * len(values)))

def _validate_samples(samples: Mapping[Action, Sequence[float]], name: str) -> None:
    if not samples or () not in samples:
        raise ValueError(f"{name} must include the empty action")
    for action, values in samples.items():
        if not isinstance(action, tuple) or len(action) > 2:
            raise ValueError("actions must be singleton or pair tuples")
        if any(not math.isfinite(float(x)) for x in values):
            raise ValueError(f"{name} must contain finite observations")

@dataclass(frozen=True)
class AdaptiveFLISResult:
    action: Action
    selected_on_discovery: Action
    discovery_scores: Mapping[Action, float]
    validation_lcb: float
    reward_dividends: Mapping[Action, float]
    utility_dividends: Mapping[Action, float]
    admitted: bool
    reason: str

def select_adaptive_flis(
    gain_discovery: Mapping[Action, Sequence[float]],
    damage_discovery: Mapping[Action, Sequence[float]],
    cost_discovery: Mapping[Action, Sequence[float]],
    gain_validation: Mapping[Action, Sequence[float]],
    damage_validation: Mapping[Action, Sequence[float]],
    cost_validation: Mapping[Action, Sequence[float]],
    *, retention_weight: float = 0.75, delta: float = 0.05,
    minimum_interaction: float = 0.0, retention_budget: float = math.inf,
) -> AdaptiveFLISResult:
    """Select among abstention, all singletons, and all observed pairs.

    Discovery selects one frozen action. Independent validation then tests only
    that action. All costs are observed samples, not simulator parameters.
    Bounds assume gain in [-1,1], damage and cost in [0,1], and independent
    observations. Caller must ensure validation data is independent.
    """
    datasets = (
        ("gain_discovery", gain_discovery), ("damage_discovery", damage_discovery),
        ("cost_discovery", cost_discovery), ("gain_validation", gain_validation),
        ("damage_validation", damage_validation), ("cost_validation", cost_validation),
    )
    for name, data in datasets:
        _validate_samples(data, name)
    if not 0 < delta < 1 or retention_weight < 0 or minimum_interaction < 0:
        raise ValueError("invalid confidence or utility parameters")
    if retention_budget < 0:
        raise ValueError("retention_budget must be non-negative")
    actions = set(gain_discovery) & set(damage_discovery) & set(cost_discovery)
    actions &= set(gain_validation) & set(damage_validation) & set(cost_validation)
    actions.discard(())
    if not actions:
        raise ValueError("at least one non-empty action must be present")
    utility = {
        a: _mean(gain_discovery[a]) - retention_weight * _mean(damage_discovery[a])
           - _mean(cost_discovery[a]) for a in actions
    }
    reward_dividends, utility_dividends = {}, {}
    for pair in (a for a in actions if len(a) == 2):
        i, j = pair
        left, right = (i,), (j,)
        if left not in actions or right not in actions:
            continue
        reward_dividends[pair] = (
            _mean(gain_discovery[pair]) - _mean(gain_discovery[left])
            - _mean(gain_discovery[right]) + _mean(gain_discovery[()])
        )
        utility_dividends[pair] = utility[pair] - utility[left] - utility[right]
    scores = dict(utility)
    for pair, dividend in utility_dividends.items():
        if dividend <= minimum_interaction:
            scores[pair] = -math.inf
    candidate = max(scores, key=scores.get)
    if scores[candidate] <= 0:
        return AdaptiveFLISResult((), candidate, scores, -math.inf,
            reward_dividends, utility_dividends, False,
            "non-positive discovery utility")
    gd, dd, cd = (list(x) for x in (
        gain_validation[candidate], damage_validation[candidate], cost_validation[candidate]
    ))
    rg, rd, rc = (_radius(gd, delta / 3, 2.0),
                  _radius(dd, delta / 3, 1.0), _radius(cd, delta / 3, 1.0))
    lcb = _mean(gd) - rg - retention_weight * (_mean(dd) + rd) - (_mean(cd) + rc)
    damage_upper = _mean(dd) + rd
    if lcb <= 0:
        admitted, reason = False, "validation net-utility lower bound is non-positive"
    elif damage_upper > retention_budget:
        admitted, reason = False, "validation retention upper bound exceeds budget"
    else:
        admitted, reason = True, "independent validation bounds passed"
    return AdaptiveFLISResult(candidate if admitted else (), candidate, scores, lcb,
        reward_dividends, utility_dividends, admitted, reason)

__all__ = ["AdaptiveFLISResult", "select_adaptive_flis"]
