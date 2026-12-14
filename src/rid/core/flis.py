"""Exact finite-set FLIS analysis.

FLIS summarizes how combinations of structural interventions interact under a
scalar evaluation loss. It does not train a model or establish future transfer.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, permutations
from math import fsum, isfinite
from statistics import pvariance
from typing import Callable, Hashable, Iterable, Mapping, TypeVar

Item = TypeVar("Item", bound=Hashable)
Coalition = frozenset[Hashable]
MAX_INTERVENTIONS = 20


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
    except (TypeError, ValueError, OverflowError) as exc:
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
        if isinstance(raw_coalition, (str, bytes)):
            raise ValueError("coalition keys must be collections, not strings or bytes")
        try:
            raw_members = tuple(raw_coalition)
        except TypeError as exc:
            raise ValueError("coalition keys must be iterable") from exc
        try:
            coalition = frozenset(raw_members)
        except TypeError as exc:
            raise ValueError("coalition members must be hashable intervention identifiers") from exc
        if len(coalition) != len(raw_members):
            raise ValueError("coalition contains duplicate intervention identifiers")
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

    @property
    def shapley_values(self) -> Mapping[Hashable, float]:
        """Return exact Shapley allocations by distributing each dividend equally."""
        values = {item: 0.0 for item in self.interventions}
        for coalition, dividend in self.interactions.items():
            share = dividend / len(coalition)
            for item in coalition:
                values[item] = _finite_number(
                    values[item] + share, "Shapley allocation"
                )
        return _FrozenDict(values)

    def reconstructed_improvement(self, coalition: Iterable[Hashable]) -> float:
        """Reconstruct improvement by summing interactions within a coalition."""
        target = frozenset(coalition)
        if not target <= set(self.interventions):
            raise ValueError("coalition contains an unknown intervention")
        return sum(
            value for subset, value in self.interactions.items() if subset <= target
        )


def _mobius_transform(values: list[float], n_items: int) -> None:
    """In-place subset Möbius transform in O(n_items * 2**n_items) time."""
    expected = 1 << n_items
    if len(values) != expected:
        raise ValueError("subset value vector has the wrong length")
    for bit in range(n_items):
        bit_mask = 1 << bit
        for mask in range(expected):
            if mask & bit_mask:
                values[mask] -= values[mask ^ bit_mask]


def compute_flis(
    coalition_losses: Mapping[Iterable[Item], float],
    interventions: Iterable[Item],
    *,
    ordered_losses: Mapping[tuple[Item, ...], float] | None = None,
) -> FLISResult:
    """Compute exact Möbius interactions and optional order sensitivity.

    coalition_losses must contain the measured loss for every subset, including
    the empty subset. ordered_losses, if supplied, must contain every
    permutation of all interventions. Coalition evaluation still requires
    2**n measurements; after those values are supplied, the Möbius transform
    takes O(n * 2**n) arithmetic operations and O(2**n) auxiliary memory.
    Order sensitivity, when requested, requires n! ordered measurements.
    No sampling is performed.
    """
    items = tuple(interventions)
    if len(items) > MAX_INTERVENTIONS:
        raise ValueError(
            f"at most {MAX_INTERVENTIONS} interventions are supported by the Python reference"
        )
    try:
        unique_count = len(set(items))
    except TypeError as exc:
        raise ValueError("intervention identifiers must be hashable") from exc
    if unique_count != len(items):
        raise ValueError("intervention identifiers must be unique")

    losses = _normalize_coalition_losses(coalition_losses, items)
    baseline = losses[frozenset()]
    improvements = {
        coalition: _finite_number(baseline - loss, "coalition improvement")
        for coalition, loss in losses.items()
    }

    # Encode each coalition as a bit mask, then apply the fast subset Möbius
    # transform. This is algebraically identical to the defining alternating
    # sum, but avoids recomputing all sub-subsets independently (O(3**n)).
    n_items = len(items)
    subset_values = [0.0] * (1 << n_items)
    for mask in range(1 << n_items):
        coalition = frozenset(
            items[index] for index in range(n_items) if mask & (1 << index)
        )
        subset_values[mask] = improvements[coalition]
    _mobius_transform(subset_values, n_items)
    subset_values = [
        _finite_number(value, "FLIS interaction") for value in subset_values
    ]
    interactions = {
        frozenset(
            items[index] for index in range(n_items) if mask & (1 << index)
        ): subset_values[mask]
        for mask in range(1, 1 << n_items)
    }

    variance = None
    if ordered_losses is not None:
        expected_orders = set(permutations(items))
        observed = {}
        for raw_order, raw_loss in ordered_losses.items():
            if isinstance(raw_order, (str, bytes)):
                raise ValueError("ordered loss keys must be sequences, not strings or bytes")
            try:
                order = tuple(raw_order)
            except TypeError as exc:
                raise ValueError("ordered loss keys must be iterable sequences") from exc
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
        try:
            variance = _finite_number(pvariance(observed.values()), "order variance")
        except OverflowError as exc:
            raise ValueError("order variance exceeds finite numeric range") from exc

    return FLISResult(
        interventions=items,
        baseline_loss=baseline,
        improvements=improvements,
        interactions=interactions,
        order_variance=variance,
    )


@dataclass(frozen=True)
class LowOrderFLISResult:
    """Exact FLIS dividends through a requested order, using shared coalition corners.

    This result is exact only for interactions whose order is at most
    max_order. It does not reconstruct the value of larger coalitions without
    their higher-order interaction terms.
    """

    interventions: tuple[Hashable, ...]
    baseline_loss: float
    max_order: int
    coalition_losses: Mapping[Coalition, float]
    improvements: Mapping[Coalition, float]
    interactions: Mapping[Coalition, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "interventions", tuple(self.interventions))
        object.__setattr__(self, "coalition_losses", _FrozenDict(self.coalition_losses))
        object.__setattr__(self, "improvements", _FrozenDict(self.improvements))
        object.__setattr__(self, "interactions", _FrozenDict(self.interactions))

    @property
    def coalition_evaluations(self) -> int:
        """Number of distinct coalition losses required for this result."""
        return len(self.coalition_losses)

    def reconstructed_improvement(self, coalition: Iterable[Hashable]) -> float:
        """Reconstruct exactly when the target coalition order is <= max_order."""
        if isinstance(coalition, (str, bytes)):
            raise ValueError("coalition keys must be collections, not strings or bytes")
        try:
            raw_members = tuple(coalition)
        except TypeError as exc:
            raise ValueError("coalition must be an iterable of intervention identifiers") from exc
        try:
            target = frozenset(raw_members)
        except TypeError as exc:
            raise ValueError("coalition members must be hashable intervention identifiers") from exc
        if len(target) != len(raw_members):
            raise ValueError("coalition contains duplicate intervention identifiers")
        if not target <= set(self.interventions):
            raise ValueError("coalition contains an unknown intervention")
        if len(target) > self.max_order:
            raise ValueError(
                "low-order result cannot exactly reconstruct a coalition above max_order"
            )
        return _finite_number(
            fsum(
                dividend
                for subset, dividend in self.interactions.items()
                if subset <= target
            ),
            "reconstructed low-order improvement",
        )


def compute_low_order_flis(
    coalition_losses: Mapping[Iterable[Item], float]
    | Callable[[frozenset[Item]], float],
    interventions: Iterable[Item],
    *,
    max_order: int = 3,
) -> LowOrderFLISResult:
    """Compute exact singleton/pair/triple Möbius dividends without all 2**d corners.

    coalition_losses may be either:
      * a mapping containing every coalition corner of order <= max_order
        (a complete 2**d mapping is also accepted; higher-order entries are
        validated but not used); or
      * a callable that receives one frozenset coalition at a time.

    Each required coalition corner is evaluated or read exactly once and
    shared by every interaction that uses it. For max_order=3, the number of
    distinct coalition evaluations is

        1 + d + C(d, 2) + C(d, 3),

    and the total arithmetic work is O(d**3) for fixed order three. The result
    contains exact Möbius dividends only through max_order; it must not be used
    as a complete decomposition for larger coalitions.
    """
    if isinstance(max_order, bool) or not isinstance(max_order, int):
        raise ValueError("max_order must be an integer in [1, 3]")
    if not 1 <= max_order <= 3:
        raise ValueError("max_order must be an integer in [1, 3]")

    items = tuple(interventions)
    if len(items) > MAX_INTERVENTIONS:
        raise ValueError(
            f"at most {MAX_INTERVENTIONS} interventions are supported by the Python reference"
        )
    try:
        known = set(items)
    except TypeError as exc:
        raise ValueError("intervention identifiers must be hashable") from exc
    if len(known) != len(items):
        raise ValueError("intervention identifiers must be unique")

    order = min(max_order, len(items))
    required_order: list[frozenset[Item]] = []
    for size in range(order + 1):
        required_order.extend(
            frozenset(members) for members in combinations(items, size)
        )
    required = set(required_order)

    normalized: dict[frozenset[Item], float] = {}
    if isinstance(coalition_losses, Mapping):
        for raw_coalition, raw_loss in coalition_losses.items():
            if isinstance(raw_coalition, (str, bytes)):
                raise ValueError("coalition keys must be collections, not strings or bytes")
            try:
                raw_members = tuple(raw_coalition)
            except TypeError as exc:
                raise ValueError("coalition keys must be iterable") from exc
            try:
                coalition = frozenset(raw_members)
            except TypeError as exc:
                raise ValueError(
                    "coalition members must be hashable intervention identifiers"
                ) from exc
            if len(coalition) != len(raw_members):
                raise ValueError("coalition contains duplicate intervention identifiers")
            if not coalition <= known:
                raise ValueError("loss mapping contains an unknown intervention")
            if coalition in normalized:
                raise ValueError("loss mapping contains duplicate coalition keys")
            normalized[coalition] = _finite_number(raw_loss, "coalition loss")
        missing = required - set(normalized)
        if missing:
            raise ValueError(
                f"low-order loss mapping is incomplete; {len(missing)} required "
                "coalition loss(es) are missing"
            )
        losses = {coalition: normalized[coalition] for coalition in required_order}
    elif callable(coalition_losses):
        losses = {}
        for coalition in required_order:
            losses[coalition] = _finite_number(
                coalition_losses(coalition), "coalition loss"
            )
    else:
        raise ValueError("coalition_losses must be a mapping or a coalition-loss callable")

    baseline = losses[frozenset()]
    improvements = {
        coalition: _finite_number(baseline - loss, "coalition improvement")
        for coalition, loss in losses.items()
    }

    interactions: dict[frozenset[Item], float] = {}
    for size in range(1, order + 1):
        for members in combinations(items, size):
            target = frozenset(members)
            terms: list[float] = []
            for subset_size in range(size + 1):
                sign = -1.0 if (size - subset_size) % 2 else 1.0
                for subset_members in combinations(members, subset_size):
                    subset = frozenset(subset_members)
                    terms.append(sign * improvements[subset])
            try:
                dividend = fsum(terms)
            except OverflowError as exc:
                raise ValueError("FLIS interaction exceeds finite numeric range") from exc
            interactions[target] = _finite_number(dividend, "FLIS interaction")

    return LowOrderFLISResult(
        interventions=items,
        baseline_loss=baseline,
        max_order=order,
        coalition_losses=losses,
        improvements=improvements,
        interactions=interactions,
    )


__all__ = ["FLISResult", "LowOrderFLISResult", "MAX_INTERVENTIONS", "compute_flis", "compute_low_order_flis"]
