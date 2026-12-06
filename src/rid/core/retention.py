"""Fixed-reference cumulative retention accounting.

The ledger accumulates caller-supplied upper bounds on consecutive risk
increments. The reference_id identifies one fixed old-task evaluation
distribution/dataset and metric protocol, not a fixed model snapshot. For
commit t, the supplied samples must estimate J_old(S_t) - J_old(S_{t-1})
using comparable episodes from that same fixed evaluation reference. Only
then does summing the increments telescope to J_old(S_T) - J_old(S_0).
This module cannot verify that measurement protocol, calibrate confidence
intervals, or prove that supplied bounds are valid.
"""
from __future__ import annotations

from math import isfinite
from typing import Any, Mapping

LEDGER_KEY = "_rid_cumulative_retention_ledger"


class RetentionBudgetExceeded(ValueError):
    """Raised when a proposed update exceeds the cumulative damage budget."""


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def validate_retention_ledger(ledger: Mapping[str, Any], *, reference_id: str,
                              budget: float) -> dict[str, Any]:
    """Validate and normalize a stored ledger without mutating its input."""
    if not isinstance(ledger, Mapping):
        raise ValueError("retention ledger must be a mapping")
    if ledger.get("schema_version") != 1:
        raise ValueError("unsupported retention ledger schema")
    if ledger.get("reference_id") != reference_id:
        raise ValueError("retention reference_id does not match the existing ledger")
    stored_budget = _finite(ledger.get("budget"), "stored retention budget")
    if stored_budget != budget:
        raise ValueError("retention budget cannot change within a ledger")
    raw_entries = ledger.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError("retention ledger entries must be a list")
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    total = 0.0
    for index, raw in enumerate(raw_entries):
        if not isinstance(raw, Mapping):
            raise ValueError(f"retention ledger entry {index} must be a mapping")
        candidate_id = raw.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError(f"retention ledger entry {index} has invalid candidate_id")
        if candidate_id in seen:
            raise ValueError("retention ledger contains duplicate candidate IDs")
        seen.add(candidate_id)
        upper_bound = _finite(raw.get("damage_upper_bound"), "damage_upper_bound")
        version = raw.get("committed_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("committed_version must be a positive integer")
        entries.append({"candidate_id": candidate_id, "damage_upper_bound": upper_bound,
                        "committed_version": version})
        total += upper_bound
    recorded_total = _finite(ledger.get("cumulative_upper_bound"), "cumulative_upper_bound")
    if abs(recorded_total - total) > 1e-10 * max(1.0, abs(total)):
        raise ValueError("retention ledger cumulative total does not match its entries")
    if total > budget:
        raise ValueError("existing retention ledger already exceeds its budget")
    return {"schema_version": 1, "reference_id": reference_id, "budget": budget,
            "entries": entries, "cumulative_upper_bound": total,
            "remaining_budget": budget - total}


def append_retention_record(state: Mapping[str, Any], *, candidate_id: str,
                            damage_upper_bound: float, reference_id: str,
                            budget: float, committed_version: int) -> dict[str, Any]:
    """Return copied state with one record, or raise if the budget is exceeded.

    damage_upper_bound must upper-bound the consecutive increment
    J_old(S_t) - J_old(S_{t-1}), measured on one unchanged old-task
    evaluation distribution/dataset and metric protocol identified by
    reference_id. The reference is the evaluation distribution, not a fixed
    model snapshot. A sequence of valid simultaneous bounds then bounds
    J_old(S_T) - J_old(S_0) by their sum (telescoping).

    Measuring each S_t only against S_0 and summing those differences is
    incorrect: those terms do not telescope. This function receives only a
    scalar bound and metadata; it cannot verify the caller's measurements.
    """
    if not isinstance(state, Mapping):
        raise TypeError("knowledge state must be a mapping")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id is required")
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError("reference_id is required")
    budget_value = _finite(budget, "budget")
    if budget_value < 0:
        raise ValueError("budget must be non-negative")
    damage = _finite(damage_upper_bound, "damage_upper_bound")
    if isinstance(committed_version, bool) or not isinstance(committed_version, int) or committed_version < 1:
        raise ValueError("committed_version must be a positive integer")
    existing = state.get(LEDGER_KEY)
    if existing is None:
        ledger = {"schema_version": 1, "reference_id": reference_id,
                  "budget": budget_value, "entries": [],
                  "cumulative_upper_bound": 0.0, "remaining_budget": budget_value}
    else:
        ledger = validate_retention_ledger(existing, reference_id=reference_id,
                                           budget=budget_value)
    if any(item["candidate_id"] == candidate_id for item in ledger["entries"]):
        raise ValueError("candidate already exists in retention ledger")
    cumulative = ledger["cumulative_upper_bound"] + damage
    if cumulative > budget_value:
        raise RetentionBudgetExceeded(
            f"cumulative retention upper bound {cumulative:.12g} exceeds budget {budget_value:.12g}"
        )
    updated = dict(state)
    entries = [dict(item) for item in ledger["entries"]]
    entries.append({"candidate_id": candidate_id, "damage_upper_bound": damage,
                    "committed_version": committed_version})
    updated[LEDGER_KEY] = {"schema_version": 1, "reference_id": reference_id,
                           "budget": budget_value, "entries": entries,
                           "cumulative_upper_bound": cumulative,
                           "remaining_budget": budget_value - cumulative}
    return updated


__all__ = ["LEDGER_KEY", "RetentionBudgetExceeded", "append_retention_record",
           "validate_retention_ledger"]
