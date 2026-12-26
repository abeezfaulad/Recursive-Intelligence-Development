"""Phase 43 adaptive retention and governance evidence tests."""
from __future__ import annotations

import json

import pytest

from rid_v3.governance import (
    CandidatePromotionGate, GovernanceLedger, MetricComparison, PromotionPolicy,
)


def comparison(delta, *, direction="min", count=80):
    champion = tuple(float(index) for index in range(count))
    candidate = tuple(value + delta for value in champion)
    return MetricComparison(candidate, champion, direction=direction)


def gate():
    return CandidatePromotionGate(PromotionPolicy(
        primary_metric="validation_loss",
        minimum_improvement=0.05,
        max_guardrail_regression=0.02,
        confidence=0.95,
        bootstrap_samples=500,
        seed=17,
    ))


def test_candidate_is_promoted_only_when_primary_improves_and_guardrails_hold():
    result = gate().evaluate("candidate-1", {
        "validation_loss": comparison(-0.2),
        "latency": comparison(0.01),
        "memory": comparison(0.0),
    })
    assert result["decision"] == "promote"
    assert result["policy"]["multiple_testing"] == "bonferroni"
    assert result["policy"]["family_size"] == 3
    assert all(
        metric["adjusted_confidence"] > 0.95
        for metric in result["metrics"].values()
    )


def test_candidate_with_significant_guardrail_regression_is_rejected():
    result = gate().evaluate("candidate-2", {
        "validation_loss": comparison(-0.5),
        "latency": comparison(0.2),
    })
    assert result["decision"] == "reject_regression"
    assert "guardrail_regression:latency" in result["reasons"]


def test_inconclusive_evidence_retains_champion():
    noisy = MetricComparison(
        tuple(float(i) + (0.2 if i % 2 else -0.2) for i in range(80)),
        tuple(float(i) for i in range(80)),
    )
    result = gate().evaluate("candidate-3", {
        "validation_loss": noisy,
        "latency": comparison(0.0),
    })
    assert result["decision"] == "inconclusive"


def test_maximization_metric_is_oriented_as_improvement():
    result = CandidatePromotionGate(PromotionPolicy(
        primary_metric="accuracy", bootstrap_samples=200, seed=3,
    )).evaluate("candidate-4", {
        "accuracy": comparison(0.1, direction="max"),
    })
    assert result["decision"] == "promote"
    assert result["metrics"]["accuracy"]["mean_oriented_delta"] == pytest.approx(-0.1)


def test_promotion_policy_rejects_unpaired_or_nonfinite_evidence():
    with pytest.raises(ValueError, match="at least 20"):
        MetricComparison((1.0, 2.0), (1.0, 2.0))
    with pytest.raises(ValueError, match="finite"):
        MetricComparison(tuple([1.0] * 19 + [float("nan")]), tuple([1.0] * 20))


def test_governance_ledger_roundtrip_and_hash_chain():
    ledger = GovernanceLedger()
    first = gate().evaluate("candidate-5", {
        "validation_loss": comparison(-0.3),
    })
    second = gate().evaluate("candidate-6", {
        "validation_loss": comparison(0.0),
    })
    first_hash = ledger.append(first)
    second_hash = ledger.append(second)
    assert first_hash != second_hash
    assert ledger.verify()

    restored = GovernanceLedger.from_bytes(ledger.to_bytes())
    assert restored.verify()
    assert [item["decision"]["candidate_id"] for item in restored.entries] == [
        "candidate-5", "candidate-6",
    ]


def test_governance_ledger_rejects_duplicate_and_tampered_decisions():
    ledger = GovernanceLedger()
    decision = gate().evaluate("candidate-7", {
        "validation_loss": comparison(-0.3),
    })
    ledger.append(decision)
    with pytest.raises(ValueError, match="already exists"):
        ledger.append(decision)

    payload = json.loads(ledger.to_bytes())
    payload["entries"][0]["decision"]["decision"] = "tampered_decision"
    with pytest.raises(ValueError, match="integrity"):
        GovernanceLedger.from_bytes(json.dumps(payload).encode())


def test_governance_ledger_rejects_non_json_decision():
    ledger = GovernanceLedger()
    with pytest.raises(ValueError, match="Out of range"):
        ledger.append({"candidate_id": "bad", "metric": float("inf")})
