"""Evidence-gated candidate retention and tamper-evident governance ledger.

Metrics are compared on paired observations. Promotion is automatic only when
the primary metric clears its confidence-bound improvement threshold and every
guardrail clears its permitted-regression bound. Inconclusive evidence retains
the champion.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence


def _canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


@dataclass(frozen=True)
class MetricComparison:
    """Paired candidate/champion scores; direction states which way is better."""

    candidate: tuple[float, ...]
    champion: tuple[float, ...]
    direction: str = "min"

    def __post_init__(self) -> None:
        if self.direction not in ("min", "max"):
            raise ValueError("metric direction must be 'min' or 'max'")
        if (not isinstance(self.candidate, (tuple, list))
                or not isinstance(self.champion, (tuple, list))
                or len(self.candidate) != len(self.champion)
                or len(self.candidate) < 20):
            raise ValueError("paired metric observations must contain at least 20 aligned samples")
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in (*self.candidate, *self.champion)):
            raise ValueError("metric observations must be finite numbers")
        object.__setattr__(self, "candidate", tuple(float(v) for v in self.candidate))
        object.__setattr__(self, "champion", tuple(float(v) for v in self.champion))


@dataclass(frozen=True)
class PromotionPolicy:
    primary_metric: str
    minimum_improvement: float = 0.0
    max_guardrail_regression: float = 0.0
    confidence: float = 0.95
    bootstrap_samples: int = 2000
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.primary_metric, str) or not self.primary_metric.strip():
            raise ValueError("primary_metric must be a non-empty string")
        for name, value in (
            ("minimum_improvement", self.minimum_improvement),
            ("max_guardrail_regression", self.max_guardrail_regression),
        ):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (type(self.confidence) not in (int, float)
                or not math.isfinite(self.confidence) or not 0.5 < self.confidence < 1):
            raise ValueError("confidence must be between 0.5 and 1")
        if type(self.bootstrap_samples) is not int or self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be an integer >= 100")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")


class CandidatePromotionGate:
    """Paired bootstrap gate with family-wise Bonferroni confidence control."""

    def __init__(self, policy: PromotionPolicy) -> None:
        if not isinstance(policy, PromotionPolicy):
            raise TypeError("policy must be a PromotionPolicy")
        self.policy = policy

    def evaluate(
        self, candidate_id: str, comparisons: Mapping[str, MetricComparison],
    ) -> dict:
        if not isinstance(candidate_id, str) or not candidate_id.strip() or len(candidate_id) > 256:
            raise ValueError("candidate_id must be a non-empty string of at most 256 characters")
        if not isinstance(comparisons, Mapping) or self.policy.primary_metric not in comparisons:
            raise ValueError("primary metric evidence is required")
        if any(not isinstance(name, str) or not name for name in comparisons):
            raise ValueError("metric names must be non-empty strings")
        if any(not isinstance(item, MetricComparison) for item in comparisons.values()):
            raise TypeError("all comparisons must be MetricComparison instances")

        family_size = len(comparisons)
        adjusted_confidence = 1.0 - (1.0 - self.policy.confidence) / family_size
        tail = (1.0 - adjusted_confidence) / 2.0
        evidence = {}
        for index, (name, comparison) in enumerate(sorted(comparisons.items())):
            # Negative oriented deltas always mean the candidate is better.
            deltas = [
                (candidate - champion) if comparison.direction == "min"
                else (champion - candidate)
                for candidate, champion in zip(
                    comparison.candidate, comparison.champion, strict=True
                )
            ]
            rng = random.Random(self.policy.seed + index)
            count = len(deltas)
            bootstrapped = [
                math.fsum(deltas[rng.randrange(count)] for _ in range(count)) / count
                for _ in range(self.policy.bootstrap_samples)
            ]
            lower, upper = _quantile(bootstrapped, tail), _quantile(
                bootstrapped, 1.0 - tail
            )
            evidence[name] = {
                "sample_count": count,
                "mean_oriented_delta": math.fsum(deltas) / count,
                "confidence_interval": (lower, upper),
                "adjusted_confidence": adjusted_confidence,
                "direction": comparison.direction,
                "role": "primary" if name == self.policy.primary_metric else "guardrail",
            }

        primary = evidence[self.policy.primary_metric]
        reasons = []
        guardrail_failures = []
        for name, record in evidence.items():
            if name == self.policy.primary_metric:
                continue
            lower, upper = record["confidence_interval"]
            if lower > self.policy.max_guardrail_regression:
                guardrail_failures.append(name)
            elif upper > self.policy.max_guardrail_regression:
                reasons.append(f"guardrail_inconclusive:{name}")

        primary_lower, primary_upper = primary["confidence_interval"]
        threshold = -float(self.policy.minimum_improvement)
        if guardrail_failures:
            decision = "reject_regression"
            reasons.extend(f"guardrail_regression:{name}" for name in guardrail_failures)
        elif reasons:
            decision = "inconclusive"
        elif primary_upper < threshold:
            decision = "promote"
            reasons.append("primary_metric_improvement_and_guardrails_passed")
        elif primary_lower >= threshold and primary_upper <= 0:
            decision = "retain_champion"
            reasons.append("minimum_improvement_not_established")
        elif primary_lower > 0:
            decision = "retain_champion"
            reasons.append("candidate_regression_or_no_improvement")
        else:
            decision = "inconclusive"
            reasons.append("primary_metric_confidence_interval_crosses_decision_boundary")
        else:
            decision = "inconclusive"
            reasons.append("primary_metric_confidence_interval_crosses_threshold")

        return {
            "candidate_id": candidate_id,
            "decision": decision,
            "reasons": tuple(reasons),
            "policy": {
                "primary_metric": self.policy.primary_metric,
                "minimum_improvement": float(self.policy.minimum_improvement),
                "max_guardrail_regression": float(self.policy.max_guardrail_regression),
                "confidence": float(self.policy.confidence),
                "bootstrap_samples": self.policy.bootstrap_samples,
                "seed": self.policy.seed,
                "family_size": family_size,
                "multiple_testing": "bonferroni",
            },
            "metrics": evidence,
        }


class GovernanceLedger:
    """Append-only in-memory hash chain for candidate promotion decisions.

    The chain detects accidental or unauthorized edits to recorded decisions;
    it is not a digital signature and does not replace protected storage.
    """

    def __init__(self, entries: Sequence[dict] = ()) -> None:
        self._entries = [dict(item) for item in entries]
        if not self.verify():
            raise ValueError("governance ledger integrity check failed")

    @property
    def entries(self) -> tuple[dict, ...]:
        return tuple(dict(item) for item in self._entries)

    def append(self, decision: dict) -> str:
        if not isinstance(decision, dict):
            raise TypeError("decision must be a dictionary")
        candidate_id = decision.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("decision requires a candidate_id")
        if any(item["decision"].get("candidate_id") == candidate_id
               for item in self._entries):
            raise ValueError("candidate decision already exists in the ledger")
        # Enforce data-only, finite, canonical JSON records.
        normalized = json.loads(_canonical(decision).decode("utf-8"))
        record = {
            "sequence": len(self._entries),
            "previous_hash": self._entries[-1]["entry_hash"] if self._entries else "0" * 64,
            "decision": normalized,
        }
        digest = hashlib.sha256(_canonical(record)).hexdigest()
        record["entry_hash"] = digest
        self._entries.append(record)
        return digest

    def verify(self) -> bool:
        previous = "0" * 64
        seen = set()
        for index, entry in enumerate(self._entries):
            if not isinstance(entry, dict):
                return False
            if entry.get("sequence") != index or entry.get("previous_hash") != previous:
                return False
            decision = entry.get("decision")
            if not isinstance(decision, dict):
                return False
            candidate_id = decision.get("candidate_id")
            if not isinstance(candidate_id, str) or candidate_id in seen:
                return False
            seen.add(candidate_id)
            unsigned = {key: value for key, value in entry.items() if key != "entry_hash"}
            try:
                digest = hashlib.sha256(_canonical(unsigned)).hexdigest()
            except (TypeError, ValueError):
                return False
            if entry.get("entry_hash") != digest:
                return False
            previous = digest
        return True

    def to_bytes(self) -> bytes:
        if not self.verify():
            raise ValueError("governance ledger integrity check failed")
        return _canonical({"format": "RIDV3-GOV-1", "entries": self._entries})

    @classmethod
    def from_bytes(cls, data: bytes) -> "GovernanceLedger":
        if not isinstance(data, bytes) or len(data) > 32 * 1024 * 1024:
            raise ValueError("governance ledger must be bytes no larger than 32 MiB")
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid governance ledger encoding") from exc
        if (not isinstance(payload, dict) or payload.get("format") != "RIDV3-GOV-1"
                or not isinstance(payload.get("entries"), list)):
            raise ValueError("unsupported governance ledger format")
        return cls(payload["entries"])


__all__ = (
    "MetricComparison", "PromotionPolicy", "CandidatePromotionGate", "GovernanceLedger",
)
