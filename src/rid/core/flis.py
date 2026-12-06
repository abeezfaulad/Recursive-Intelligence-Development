"""Exact finite-set FLIS analysis.

FLIS summarizes how combinations of structural interventions interact under a
scalar evaluation loss. It does not train a model or establish future transfer.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, permutations
from math import isfinite
from statistics import pvariance
from typing import Hashable, Iterable, Mapping, TypeVar

Item = TypeVar("Item", bound=Hashable)
Coalition = frozenset[Hashable]


class _FrozenDict(dict):
    """Read-only dict snapshot that remains deepcopy/asdict/JSON compatible."""

    def __init__(self, values=(), **kwargs):
        dict.__init__(self, values, **kwargs)

    @staticmethod
    def _immutable(*args, **kwargs):
        raise TypeError("FLIS result mappings are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable

    def __deepcopy__(self, memo):
        copied = type(self)(deepcopy(dict(self), memo))
        memo[id(self)] = copied
        return copied

    def __reduce__(self):
        return type(self), (dict(self),)


def _finite_number(value: float, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite real number")
    return number


def _all_subsets(items: tuple[Item, ...]) -> Iterable[frozenset[Item]]:
    for size in range(len(items) + 1):
        for subset in combinations(items, size):
            yield frozenset(subset)


def _normalize_coalition_losses(losses, items):
    known = set(items)
    normalized = {}
    for raw_coalition, raw_loss in losses.items():
        coalition = frozenset(raw_coalition)
        if not coalition <= known:
            raise ValueError("loss mapping contains an unknown intervention")
        if coalition in normalized:
            raise ValueError("loss mapping contains duplicate coalition keys")
        normalized[coalition] = _finite_number(raw_loss, "coalition loss")
    missing = set(_all_subsets(items)) - set(normalized)
    if missing:
        raise ValueError(
            f"loss mapping is incomplete; {len(missing)} coalition(s) are missing"
        )
    return normalized


@dataclass(frozen=True)
class FLISResult:
    """Exact FLIS output for a finite set of interventions."""

    interventions: tuple[Hashable, ...]
    baseline_loss: float
    improvements: Mapping[Coalition, float]
    interactions: Mapping[Coalition, float]
    order_variance: float | None = None

    def __post_init__(self) -> None:
        # A frozen dataclass does not freeze nested dictionaries. Copy and wrap
        # both maps so callers cannot mutate an already-computed FLIS result.
        object.__setattr__(self, "interventions", tuple(self.interventions))
        object.__setattr__(self, "improvements", _FrozenDict(self.improvements))
        object.__setattr__(self, "interactions", _FrozenDict(self.interactions))

    def reconstructed_improvement(self, coalition: Iterable[Hashable]) -> float:
        """Reconstruct improvement by summing interactions within a coalition."""
        target = frozenset(coalition)
        if not target <= set(self.interventions):
            raise ValueError("coalition contains an unknown intervention")
        return sum(
            value for subset, value in self.interactions.items() if subset <= target
        )


def compute_flis(
    coalition_losses: Mapping[Iterable[Item], float],
    interventions: Iterable[Item],
    *,
    ordered_losses: Mapping[tuple[Item, ...], float] | None = None,
) -> FLISResult:
    """Compute exact Möbius interactions and optional order sensitivity.

    coalition_losses must contain the measured loss for every subset, including
    the empty subset. ordered_losses, if supplied, must contain every
    permutation of all interventions. Exact computation requires 2**n coalition
    evaluations and n! ordered evaluations. No sampling is performed.
    """
    items = tuple(interventions)
    if len(set(items)) != len(items):
        raise ValueError("intervention identifiers must be unique")
    try:
        hash(items)
    except TypeError as exc:
        raise ValueError("intervention identifiers must be hashable") from exc

    losses = _normalize_coalition_losses(coalition_losses, items)
    baseline = losses[frozenset()]
    improvements = {
        coalition: baseline - loss for coalition, loss in losses.items()
    }

    interactions = {}
    for coalition in _all_subsets(items):
        if not coalition:
            continue
        members = tuple(item for item in items if item in coalition)
        coefficient = 0.0
        for subset in _all_subsets(members):
            sign = -1.0 if (len(coalition) - len(subset)) % 2 else 1.0
            coefficient += sign * improvements[subset]
        interactions[coalition] = coefficient

    variance = None
    if ordered_losses is not None:
        expected_orders = set(permutations(items))
        observed = {}
        for raw_order, raw_loss in ordered_losses.items():
            order = tuple(raw_order)
            if order not in expected_orders:
                raise ValueError("ordered loss mapping contains an invalid order")
            if order in observed:
                raise ValueError("ordered loss mapping contains duplicate orders")
            observed[order] = _finite_number(raw_loss, "ordered loss")
        missing_orders = expected_orders - set(observed)
        if missing_orders:
            raise ValueError(
                f"ordered loss mapping is incomplete; {len(missing_orders)} order(s) missing"
            )
        variance = pvariance(observed.values())

    return FLISResult(
        interventions=items,
        baseline_loss=baseline,
        improvements=improvements,
        interactions=interactions,
        order_variance=variance,
    )
