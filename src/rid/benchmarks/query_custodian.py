"""Custodian-separated query evaluation for confirmatory RID episodes.

The selection process receives only an opaque query reference and scalar
custodian receipts. Query labels remain in a separately operated custodian.
This module defines the client-side contract; it does not itself deploy or
authenticate a remote custodian. Production use requires an external service
and a verifier backed by a pinned public key.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Protocol, Sequence

from rid.benchmarks.confirmatory_episode import run_confirmatory_structural_episode
from rid.benchmarks.structural_episode import (
    MeasureCandidate,
    StructuralEpisode,
    StructuralEpisodeResult,
)
from rid.benchmarks.resource_accounting import ExecutionBudget
from rid.core.evaluation import Candidate


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _candidate_digest(candidate: Candidate) -> str:
    return _digest({
        "candidate_id": candidate.candidate_id,
        "description": candidate.description,
        "cost": candidate.cost,
        "payload": candidate.payload,
    })


@dataclass(frozen=True)
class QueryCustodyReference:
    """Opaque locator only; it must contain no query labels or file credentials."""

    reference_id: str
    custodian_id: str
    manifest_sha256: str

    def __post_init__(self) -> None:
        for name in ("reference_id", "custodian_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.manifest_sha256, str) or not _SHA256.fullmatch(
            self.manifest_sha256
        ):
            raise ValueError("manifest_sha256 must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class FrozenQuerySelection:
    """Hash-bound selection metadata sent to the query custodian."""

    episode_id: str
    protocol_sha256: str
    partition_manifest_sha256: str
    query_manifest_sha256: str
    selection_manifest_sha256: str
    candidate_id: str
    candidate_sha256: str
    validation_evidence_sha256: str
    compute_budget_sha256: str
    compute_budget: ExecutionBudget
    random_seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        for name in (
            "protocol_sha256", "partition_manifest_sha256",
            "query_manifest_sha256", "selection_manifest_sha256",
            "candidate_sha256", "validation_evidence_sha256", "compute_budget_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        if not isinstance(self.compute_budget, ExecutionBudget):
            raise TypeError("compute_budget must be an ExecutionBudget")
        if self.compute_budget.sha256 != self.compute_budget_sha256:
            raise ValueError("compute budget digest does not match the supplied budget")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError("random_seed must be a non-negative integer")


@dataclass(frozen=True)
class QueryCustodianReceipt:
    """Scalar-only custodian response; never contains per-example query labels."""

    receipt_id: str
    reference_id: str
    candidate_id: str
    selection_manifest_sha256: str
    query_loss: float
    signature: str

    def __post_init__(self) -> None:
        for name in ("receipt_id", "reference_id", "candidate_id", "signature"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.selection_manifest_sha256, str) or not _SHA256.fullmatch(
            self.selection_manifest_sha256
        ):
            raise ValueError("selection_manifest_sha256 must be a lowercase SHA-256 digest")
        if isinstance(self.query_loss, bool) or not isinstance(self.query_loss, (int, float)):
            raise ValueError("query_loss must be a finite real number")
        if not isfinite(float(self.query_loss)):
            raise ValueError("query_loss must be a finite real number")
        object.__setattr__(self, "query_loss", float(self.query_loss))


class QueryCustodian(Protocol):
    """External service contract. Implementations must keep query labels private."""

    @property
    def custodian_id(self) -> str: ...

    def evaluate(
        self,
        reference: QueryCustodyReference,
        selection: FrozenQuerySelection,
    ) -> QueryCustodianReceipt: ...


class QueryReceiptVerifier(Protocol):
    """Verifier backed by a pinned custodian public key and trusted key policy."""

    @property
    def custodian_id(self) -> str: ...

    def verify(
        self,
        reference: QueryCustodyReference,
        selection: FrozenQuerySelection,
        receipt: QueryCustodianReceipt,
    ) -> bool: ...


def run_custodied_confirmatory_structural_episode(
    episode: StructuralEpisode,
    candidates: Sequence[Candidate],
    *,
    no_change_candidate_id: str,
    measure_candidate: MeasureCandidate,
    query_custodian: QueryCustodian,
    receipt_verifier: QueryReceiptVerifier,
    protocol_sha256: str,
    execution_budget: ExecutionBudget,
    random_seed: int,
    retention_weight: float = 1.0,
    retention_budget: float = 0.1,
    confidence_z: float = 1.645,
    familywise_alpha: float = 0.05,
) -> StructuralEpisodeResult:
    """Run a confirmatory episode without exposing query-label bytes to selection.

    episode.query must be a QueryCustodyReference, not a labelled batch.
    The query custodian receives a frozen, hash-bound policy selection only
    after every discovery and validation measurement is complete. The main
    process receives only a signed scalar query-loss receipt.

    The verifier must authenticate the custodian signature using a public key
    pinned outside the selection process. An in-process fake is suitable for
    synthetic tests only; confirmatory deployment requires a separately
    administered service, access controls, and immutable access logs.
    """
    if not isinstance(episode, StructuralEpisode):
        raise TypeError("episode must be a StructuralEpisode")
    reference = episode.query
    if not isinstance(reference, QueryCustodyReference):
        raise TypeError("confirmatory query must be an opaque QueryCustodyReference")
    if not isinstance(protocol_sha256, str) or not _SHA256.fullmatch(protocol_sha256):
        raise ValueError("protocol_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(execution_budget, ExecutionBudget):
        raise TypeError("execution_budget must be an explicit ExecutionBudget")
    if not callable(getattr(query_custodian, "evaluate", None)):
        raise TypeError("query_custodian must implement evaluate(reference, selection)")
    if not callable(getattr(receipt_verifier, "verify", None)):
        raise TypeError("receipt_verifier must implement verify(reference, selection, receipt)")
    if getattr(query_custodian, "custodian_id", None) != reference.custodian_id:
        raise ValueError("query custodian identity does not match the opaque query reference")
    if getattr(receipt_verifier, "custodian_id", None) != reference.custodian_id:
        raise ValueError("receipt verifier identity does not match the opaque query reference")

    frozen: dict[str, object] = {}

    def freeze_selection(selected, validation_summary: Mapping[str, tuple[float, float]]) -> None:
        selected_rows = [
            {
                "method": method,
                "candidate_id": candidate.candidate_id if candidate is not None else None,
                "candidate_sha256": _candidate_digest(candidate) if candidate is not None else None,
            }
            for method, candidate in selected
        ]
        validation_rows = {
            candidate_id: [float(values[0]), float(values[1])]
            for candidate_id, values in sorted(validation_summary.items())
        }
        selection_payload = {
            "episode_id": episode.episode_id,
            "protocol_sha256": protocol_sha256,
            "partition_manifest_sha256": episode.partition_audit.manifest_sha256,
            "query_manifest_sha256": reference.manifest_sha256,
            "compute_budget_sha256": execution_budget.sha256,
            "compute_budget": {
                "max_wall_seconds": execution_budget.max_wall_seconds,
                "max_cpu_seconds": execution_budget.max_cpu_seconds,
                "max_candidate_count": execution_budget.max_candidate_count,
                "max_measure_calls": execution_budget.max_measure_calls,
                "max_query_calls": execution_budget.max_query_calls,
            },
            "random_seed": int(random_seed),
            "selected": selected_rows,
            "validation": validation_rows,
        }
        frozen["selection_manifest_sha256"] = _digest(selection_payload)
        frozen["candidate_hashes"] = {
            candidate.candidate_id: _candidate_digest(candidate)
            for _, candidate in selected if candidate is not None
        }
        frozen["validation_hashes"] = {
            candidate_id: _digest(values)
            for candidate_id, values in validation_rows.items()
        }

    def evaluate_query(candidate: Candidate, _support: object, query_reference: object) -> float:
        if query_reference is not reference:
            raise ValueError("query callback received an unexpected custody reference")
        if "selection_manifest_sha256" not in frozen:
            raise RuntimeError("query evaluation attempted before selection was frozen")
        candidate_hashes = frozen["candidate_hashes"]
        validation_hashes = frozen["validation_hashes"]
        if candidate.candidate_id not in candidate_hashes:
            raise ValueError("query candidate is absent from the frozen selection manifest")
        if candidate_hashes[candidate.candidate_id] != _candidate_digest(candidate):
            raise ValueError("query candidate differs from the frozen selection manifest")
        if candidate.candidate_id not in validation_hashes:
            raise ValueError("query candidate has no frozen validation evidence")
        selection = FrozenQuerySelection(
            episode_id=episode.episode_id,
            protocol_sha256=protocol_sha256,
            partition_manifest_sha256=episode.partition_audit.manifest_sha256,
            query_manifest_sha256=reference.manifest_sha256,
            selection_manifest_sha256=frozen["selection_manifest_sha256"],
            candidate_id=candidate.candidate_id,
            candidate_sha256=candidate_hashes[candidate.candidate_id],
            validation_evidence_sha256=validation_hashes[candidate.candidate_id],
            compute_budget_sha256=execution_budget.sha256,
            compute_budget=execution_budget,
            random_seed=int(random_seed),
        )
        receipt = query_custodian.evaluate(reference, selection)
        if not isinstance(receipt, QueryCustodianReceipt):
            raise TypeError("query custodian must return a QueryCustodianReceipt")
        if (
            receipt.reference_id != reference.reference_id
            or receipt.candidate_id != candidate.candidate_id
            or receipt.selection_manifest_sha256 != selection.selection_manifest_sha256
        ):
            raise ValueError("query custodian receipt does not match the frozen request")
        if receipt_verifier.verify(reference, selection, receipt) is not True:
            raise ValueError("query custodian receipt signature verification failed")
        return receipt.query_loss

    return run_confirmatory_structural_episode(
        episode,
        candidates,
        no_change_candidate_id=no_change_candidate_id,
        measure_candidate=measure_candidate,
        query_evaluator=evaluate_query,
        random_seed=random_seed,
        retention_weight=retention_weight,
        retention_budget=retention_budget,
        confidence_z=confidence_z,
        familywise_alpha=familywise_alpha,
        before_query_evaluation=freeze_selection,
        execution_budget=execution_budget,
    )


__all__ = [
    "FrozenQuerySelection",
    "QueryCustodian",
    "QueryCustodianReceipt",
    "QueryCustodyReference",
    "QueryReceiptVerifier",
    "run_custodied_confirmatory_structural_episode",
]
