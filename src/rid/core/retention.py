"""Fixed-estimand, predecessor-linked cumulative retention accounting.

The ledger records caller-supplied upper bounds on consecutive increments
J_old(S_t)-J_old(S_{t-1}). Each entry binds the fixed estimand, predecessor
and committed operational-state digests, predecessor version, and reserved
sample-manifest digest. These bindings make the evidence auditable and enforce
a continuous state chain; they do not prove that the caller measured the
claimed causal/statistical contrast or that samples are independent/fresh.
"""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_CEILING, localcontext
from math import inf, isfinite, nextafter
from typing import Any, Mapping

LEDGER_KEY = "_rid_cumulative_retention_ledger"


class RetentionBudgetExceeded(ValueError):
    """Raised when a proposed update exceeds the cumulative damage budget."""


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _float_upper(value: Decimal) -> float:
    """Convert a Decimal upper bound to the least float not below it."""
    result = float(value)
    if not isfinite(result):
        raise ValueError("retention cumulative bound exceeds finite float range")
    if Decimal.from_float(result) < value:
        result = nextafter(result, inf)
    if not isfinite(result):
        raise ValueError("retention cumulative bound exceeds finite float range")
    return result


def _float_lower(value: Decimal) -> float:
    """Convert a Decimal lower bound to the greatest float not above it."""
    result = float(value)
    if not isfinite(result):
        raise ValueError("retention remaining budget exceeds finite float range")
    if Decimal.from_float(result) > value:
        result = nextafter(result, -inf)
    if not isfinite(result):
        raise ValueError("retention remaining budget exceeds finite float range")
    return result


def _sum_upper(values) -> float:
    """Sum represented float bounds with Decimal upward rounding."""
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_CEILING
        total = Decimal(0)
        for value in values:
            total = total + Decimal.from_float(_finite(value, "damage_upper_bound"))
        return _float_upper(total)


def _digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def retention_state_digest(state: Mapping[str, Any]) -> str:
    """Hash operational state while excluding the ledger's self-referential metadata."""
    if not isinstance(state, Mapping):
        raise TypeError("knowledge state must be a mapping")
    payload = {key: value for key, value in state.items() if key != LEDGER_KEY}
    try:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("operational state must be canonical-JSON serializable for retention chaining") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_retention_ledger(
    ledger: Mapping[str, Any], *, reference_id: str, budget: float,
    estimand_digest: str,
) -> dict[str, Any]:
    """Validate and normalize a predecessor-linked ledger."""
    if not isinstance(ledger, Mapping):
        raise ValueError("retention ledger must be a mapping")
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError("reference_id is required")
    estimand_digest = _digest(estimand_digest, "estimand_digest")
    budget_value = _finite(budget, "budget")
    if budget_value < 0:
        raise ValueError("budget must be non-negative")
    if ledger.get("schema_version") != 3:
        raise ValueError("unsupported retention ledger schema; schema version 3 is required")
    if ledger.get("reference_id") != reference_id:
        raise ValueError("retention reference_id does not match the existing ledger")
    if ledger.get("estimand_digest") != estimand_digest:
        raise ValueError("retention estimand digest does not match the existing ledger")
    stored_budget = _finite(ledger.get("budget"), "stored retention budget")
    if stored_budget != budget_value:
        raise ValueError("retention budget cannot change within a ledger")
    raw_entries = ledger.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError("retention ledger entries must be a list")
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    bounds = []
    previous_version = None
    previous_state_digest = None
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
        predecessor_version = raw.get("predecessor_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("committed_version must be a positive integer")
        if isinstance(predecessor_version, bool) or not isinstance(predecessor_version, int) or predecessor_version != version - 1:
            raise ValueError("retention entry must identify its immediately preceding version")
        predecessor_digest = _digest(raw.get("predecessor_state_digest"), "predecessor_state_digest")
        committed_digest = _digest(raw.get("committed_state_digest"), "committed_state_digest")
        sample_digest = _digest(raw.get("sample_manifest_digest"), "sample_manifest_digest")
        if previous_version is not None and predecessor_version != previous_version:
            raise ValueError("retention ledger versions are not consecutive")
        if previous_state_digest is not None and predecessor_digest != previous_state_digest:
            raise ValueError("retention predecessor state digest breaks the committed state chain")
        entries.append({
            "candidate_id": candidate_id,
            "damage_upper_bound": upper_bound,
            "predecessor_version": predecessor_version,
            "committed_version": version,
            "predecessor_state_digest": predecessor_digest,
            "committed_state_digest": committed_digest,
            "sample_manifest_digest": sample_digest,
        })
        previous_version = version
        previous_state_digest = committed_digest
        bounds.append(upper_bound)
    total = _sum_upper(bounds)
    recorded_total = _finite(ledger.get("cumulative_upper_bound"), "cumulative_upper_bound")
    if recorded_total != total:
        raise ValueError("retention ledger cumulative upper bound does not match its entries")
    if total > budget_value:
        raise ValueError("existing retention ledger already exceeds its budget")
    remaining = _float_lower(
        Decimal.from_float(budget_value) - Decimal.from_float(total)
    )
    recorded_remaining = _finite(ledger.get("remaining_budget"), "remaining_budget")
    if recorded_remaining != remaining:
        raise ValueError(
            "retention ledger remaining budget does not match its budget and cumulative bound"
        )
    return {
        "schema_version": 3, "reference_id": reference_id,
        "estimand_digest": estimand_digest, "budget": budget_value,
        "entries": entries, "cumulative_upper_bound": total,
        "remaining_budget": remaining,
    }


def append_retention_record(
    state: Mapping[str, Any], *, candidate_id: str,
    damage_upper_bound: float, reference_id: str, budget: float,
    committed_version: int, predecessor_version: int,
    estimand_digest: str, predecessor_state_digest: str,
    committed_state_digest: str, sample_manifest_digest: str,
) -> dict[str, Any]:
    """Append one auditable consecutive-increment bound to a fixed-estimand chain.

    The caller must measure the increment from the immediately preceding
    committed state to this candidate, on the same fixed old-task estimand.
    Digests bind declarations and state identity; they cannot authenticate
    measurement semantics, independence, freshness, or the validity of the
    supplied statistical upper bound.
    """
    if not isinstance(state, Mapping):
        raise TypeError("knowledge state must be a mapping")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id is required")
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError("reference_id is required")
    estimand_digest = _digest(estimand_digest, "estimand_digest")
    predecessor_state_digest = _digest(predecessor_state_digest, "predecessor_state_digest")
    committed_state_digest = _digest(committed_state_digest, "committed_state_digest")
    sample_manifest_digest = _digest(sample_manifest_digest, "sample_manifest_digest")
    budget_value = _finite(budget, "budget")
    if budget_value < 0:
        raise ValueError("budget must be non-negative")
    damage = _finite(damage_upper_bound, "damage_upper_bound")
    if isinstance(committed_version, bool) or not isinstance(committed_version, int) or committed_version < 1:
        raise ValueError("committed_version must be a positive integer")
    if isinstance(predecessor_version, bool) or not isinstance(predecessor_version, int) or predecessor_version != committed_version - 1:
        raise ValueError("predecessor_version must identify the immediately preceding version (committed_version - 1)")

    existing = state.get(LEDGER_KEY)
    if existing is None:
        ledger = {
            "schema_version": 3, "reference_id": reference_id,
            "estimand_digest": estimand_digest, "budget": budget_value,
            "entries": [], "cumulative_upper_bound": 0.0,
            "remaining_budget": budget_value,
        }
    else:
        ledger = validate_retention_ledger(
            existing, reference_id=reference_id, budget=budget_value,
            estimand_digest=estimand_digest,
        )
    entries = [dict(item) for item in ledger["entries"]]
    if any(item["candidate_id"] == candidate_id for item in entries):
        raise ValueError("candidate already exists in retention ledger")
    if entries:
        last = entries[-1]
        if predecessor_version != last["committed_version"]:
            raise ValueError("new retention increment does not follow the last committed version")
        if predecessor_state_digest != last["committed_state_digest"]:
            raise ValueError("new retention increment does not follow the last committed state")
    cumulative = _sum_upper(
        [item["damage_upper_bound"] for item in entries] + [damage]
    )
    if cumulative > budget_value:
        raise RetentionBudgetExceeded(
            f"cumulative retention upper bound {cumulative:.12g} exceeds budget {budget_value:.12g}"
        )
    entries.append({
        "candidate_id": candidate_id, "damage_upper_bound": damage,
        "predecessor_version": predecessor_version,
        "committed_version": committed_version,
        "predecessor_state_digest": predecessor_state_digest,
        "committed_state_digest": committed_state_digest,
        "sample_manifest_digest": sample_manifest_digest,
    })
    updated = dict(state)
    updated[LEDGER_KEY] = {
        "schema_version": 3, "reference_id": reference_id,
        "estimand_digest": estimand_digest, "budget": budget_value,
        "entries": entries, "cumulative_upper_bound": cumulative,
        "remaining_budget": _float_lower(
            Decimal.from_float(budget_value) - Decimal.from_float(cumulative)
        ),
    }
    return updated


__all__ = [
    "LEDGER_KEY", "RetentionBudgetExceeded", "append_retention_record",
    "retention_state_digest", "validate_retention_ledger",
]
