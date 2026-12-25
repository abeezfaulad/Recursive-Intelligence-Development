"""End-to-end evidence-gated candidate training and retention lifecycle."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from collections.abc import Callable, Mapping

from .governance import CandidatePromotionGate, GovernanceLedger, MetricComparison


_REQUIRED_CONTRACT_SECTIONS = frozenset({
    "architecture", "model_schema", "optimizer", "training",
})


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


class CandidateTrainingLifecycle:
    """Train candidates, evaluate paired evidence, and govern champion retention.

    The contract freezes architecture, model schema, optimizer configuration,
    and training configuration for a candidate run. Train/evaluate callbacks may
    update model weights but may not mutate this governance contract. Promotion
    is automatic only through CandidatePromotionGate; all other outcomes retain
    the current champion and are recorded in the append-only ledger.
    """

    def __init__(
        self, gate: CandidatePromotionGate, *, champion_id: str,
        ledger: GovernanceLedger | None = None,
        retain_artifact: Callable[[str, object], object] | None = None,
        ledger_path: str | os.PathLike | None = None,
    ):
        if not isinstance(gate, CandidatePromotionGate):
            raise TypeError("gate must be a CandidatePromotionGate")
        if not isinstance(champion_id, str) or not champion_id.strip():
            raise ValueError("champion_id must be a non-empty string")
        if ledger is not None and not isinstance(ledger, GovernanceLedger):
            raise TypeError("ledger must be a GovernanceLedger")
        if retain_artifact is not None and not callable(retain_artifact):
            raise TypeError("retain_artifact must be callable or None")
        if ledger_path is not None and not isinstance(ledger_path, (str, os.PathLike)):
            raise TypeError("ledger_path must be path-like or None")
        self.gate = gate
        self.champion_id = champion_id
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        if self.ledger_path is not None and self.ledger_path.exists():
            if ledger is not None:
                raise ValueError("provide either ledger or an existing ledger_path, not both")
            self.ledger = GovernanceLedger.from_bytes(self.ledger_path.read_bytes())
        else:
            self.ledger = ledger or GovernanceLedger()
        if self.ledger.entries:
            last_decision = self.ledger.entries[-1]["decision"]
            recorded_champion = last_decision.get("champion_after")
            if recorded_champion != champion_id:
                raise ValueError("champion_id does not match the durable governance ledger")
        self.retain_artifact = retain_artifact
        self.champion_artifact = None

    @staticmethod
    def _contract_snapshot(contract: Mapping) -> tuple[dict, str]:
        if not isinstance(contract, Mapping) or set(contract) != _REQUIRED_CONTRACT_SECTIONS:
            raise ValueError(
                "contract must define exactly architecture, model_schema, optimizer, and training"
            )
        try:
            normalized = json.loads(_canonical(dict(contract)).decode("utf-8"))
        except (TypeError, ValueError) as exc:
            raise ValueError("governance contract must be finite canonical JSON data") from exc
        digest = hashlib.sha256(_canonical(normalized)).hexdigest()
        return normalized, digest


    def _persist_ledger(self, ledger: GovernanceLedger) -> None:
        if self.ledger_path is None:
            return
        destination = self.ledger_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, prefix=f".{destination.name}.",
                suffix=".tmp", delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write(ledger.to_bytes())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, destination)
            temporary_path = None
            try:
                directory_fd = os.open(destination.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass

    def run_candidate(
        self, candidate_id: str, contract: Mapping, *,
        train: Callable[[dict], object],
        evaluate: Callable[[object, str, dict], Mapping[str, MetricComparison]],
        inspect: Callable[[object], Mapping],
    ) -> dict:
        if not isinstance(candidate_id, str) or not candidate_id.strip() or len(candidate_id) > 256:
            raise ValueError("candidate_id must be a non-empty string of at most 256 characters")
        if not callable(train) or not callable(evaluate) or not callable(inspect):
            raise TypeError("train, evaluate, and inspect must be callable")
        if any(
            entry["decision"].get("candidate_id") == candidate_id
            for entry in self.ledger.entries
        ):
            raise ValueError("candidate decision already exists in the ledger")
        frozen_contract, contract_digest = self._contract_snapshot(contract)
        working_contract = json.loads(_canonical(frozen_contract).decode("utf-8"))
        champion_before = self.champion_id

        artifact = train(working_contract)
        _, after_training = self._contract_snapshot(working_contract)
        _, observed_after_training = self._contract_snapshot(inspect(artifact))
        if after_training != contract_digest or observed_after_training != contract_digest:
            raise RuntimeError(
                "candidate training changed a governed architecture/model/optimizer/training contract"
            )

        comparisons = evaluate(artifact, champion_before, working_contract)
        _, after_evaluation = self._contract_snapshot(working_contract)
        _, observed_after_evaluation = self._contract_snapshot(inspect(artifact))
        if after_evaluation != contract_digest or observed_after_evaluation != contract_digest:
            raise RuntimeError("candidate evaluation changed the governance contract")
        if not isinstance(comparisons, Mapping) or any(
            not isinstance(value, MetricComparison) for value in comparisons.values()
        ):
            raise TypeError("evaluation must return named MetricComparison evidence")

        decision = self.gate.evaluate(candidate_id, comparisons)
        record = {
            **decision,
            "champion_before": champion_before,
            "champion_after": candidate_id if decision["decision"] == "promote" else champion_before,
            "contract_sha256": contract_digest,
            "contract": frozen_contract,
            "lifecycle": "candidate_train_evaluate_retain",
        }
        retained_artifact = None
        if decision["decision"] == "promote":
            retained_artifact = (
                self.retain_artifact(candidate_id, artifact)
                if self.retain_artifact is not None else None
            )
            if retained_artifact is None:
                retained_artifact = artifact
        next_ledger = GovernanceLedger.from_bytes(self.ledger.to_bytes())
        next_ledger.append(record)
        self._persist_ledger(next_ledger)
        self.ledger = next_ledger
        if decision["decision"] == "promote":
            self.champion_id = candidate_id
            self.champion_artifact = retained_artifact
        return record


__all__ = ("CandidateTrainingLifecycle",)
