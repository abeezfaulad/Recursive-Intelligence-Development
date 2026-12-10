"""Integrated, evaluator-driven RID research loop."""
from collections.abc import Mapping
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite
from statistics import NormalDist

from rid.asse.selection import rank_candidates
from rid.sfs import CandidateEvaluation, evaluate_candidate
from rid.lkr.protocol import KnowledgeStoreProtocol
from rid.lkr.store import ConcurrentKnowledgeUpdate, VersionedKnowledgeStore
from rid.core.sequential import sequential_hoeffding_bounds
from rid.core.retention import (
    LEDGER_KEY,
    RetentionBudgetExceeded,
    append_retention_record,
)


@dataclass(frozen=True)
class RIDRun:
    evaluations: tuple[CandidateEvaluation, ...]
    selected: CandidateEvaluation | None
    committed_version: int | None
    sequential_round_index: int | None = None


class RIDFramework:
    """Coordinate proposals, evaluation, and guarded state commits.

    The one-stage evaluate_and_apply API is exploratory. The
    evaluate_and_apply_validated API adds a one-run fresh validation pass but
    does not provide time-uniform control across repeated adaptive calls.
    For repeated adaptive commits, use evaluate_and_apply_sequential with a
    SQLiteKnowledgeStore, frozen evaluator/configuration digest, unique source
    ID, and unique independent sampling-unit IDs. The engine enforces local
    non-reuse and atomicity; it cannot prove scientific independence, holdout
    freshness, or range validity.

    confidence_method="hoeffding" requires caller-declared deterministic
    ranges for future gains and old-task damages. Its finite-sample guarantee
    assumes independent, identically distributed episode outcomes within
    those ranges. The engine applies Bonferroni allocation across candidate
    and gate multiplicity, but does not provide sequential error control
    across repeated calls. An optional candidate_commit_transform callback can
    materialize a selected candidate into the versioned state after acceptance;
    by default the engine stores candidate metadata only. The transform runs
    inside the store transaction against a defensive snapshot and must be
    side-effect-free: external effects cannot be rolled back with the store.
    """

    def __init__(
        self,
        initial_state,
        *,
        retention_weight=1.0,
        retention_budget=0.1,
        confidence_z=1.645,
        familywise_alpha=0.05,
        confidence_method="normal",
        future_gain_bounds=None,
        old_task_damage_bounds=None,
        knowledge_store: KnowledgeStoreProtocol | None = None,
        cumulative_retention_budget=None,
        retention_reference_id=None,
        candidate_commit_transform=None,
    ):
        if not 0 < familywise_alpha < 1:
            raise ValueError("familywise_alpha must be between zero and one")
        if confidence_method not in {"normal", "hoeffding"}:
            raise ValueError("confidence_method must be 'normal' or 'hoeffding'")
        if confidence_method == "hoeffding":
            if future_gain_bounds is None or old_task_damage_bounds is None:
                raise ValueError(
                    "Hoeffding inference requires future_gain_bounds and old_task_damage_bounds"
                )
        self.knowledge = (
            knowledge_store
            if knowledge_store is not None
            else VersionedKnowledgeStore(initial_state)
        )
        self.retention_weight = retention_weight
        self.retention_budget = retention_budget
        self.confidence_z = confidence_z
        self.familywise_alpha = familywise_alpha
        self.confidence_method = confidence_method
        self.future_gain_bounds = future_gain_bounds
        self.old_task_damage_bounds = old_task_damage_bounds
        if candidate_commit_transform is not None and not callable(candidate_commit_transform):
            raise TypeError("candidate_commit_transform must be callable")
        self.candidate_commit_transform = candidate_commit_transform
        if cumulative_retention_budget is None:
            if retention_reference_id is not None:
                raise ValueError("retention_reference_id requires cumulative_retention_budget")
            self.cumulative_retention_budget = None
            self.retention_reference_id = None
        else:
            budget = float(cumulative_retention_budget)
            if not isfinite(budget) or budget < 0:
                raise ValueError("cumulative_retention_budget must be finite and non-negative")
            if not isinstance(retention_reference_id, str) or not retention_reference_id.strip():
                raise ValueError("retention_reference_id is required with a cumulative budget")
            self.cumulative_retention_budget = budget
            self.retention_reference_id = retention_reference_id.strip()

    def _evaluate(self, candidates, evaluator):
        if not candidates:
            return ()
        # Two one-sided claims per candidate: future-gain lower bound and
        # retention-damage upper bound. Allocate familywise alpha by Bonferroni.
        per_bound_alpha = self.familywise_alpha / (2 * len(candidates))
        adjusted_z = NormalDist().inv_cdf(1 - per_bound_alpha)
        reports = []
        for candidate in candidates:
            samples = evaluator(candidate)
            reports.append(
                evaluate_candidate(
                    candidate,
                    samples["future_gains"],
                    samples["old_task_damages"],
                    retention_weight=self.retention_weight,
                    retention_budget=self.retention_budget,
                    confidence_z=max(self.confidence_z, adjusted_z),
                    confidence_method=self.confidence_method,
                    confidence_alpha=per_bound_alpha,
                    future_gain_bounds=self.future_gain_bounds,
                    old_task_damage_bounds=self.old_task_damage_bounds,
                )
            )
        return tuple(rank_candidates(reports))

    def _patch_for(self, evaluation, current_state, *, transform_override=None, use_transform_override=False):
        """Build a commit patch against the locked store snapshot."""
        patch = {"last_applied_candidate": evaluation.candidate.candidate_id}
        if evaluation.candidate.payload:
            patch["last_candidate_payload"] = evaluation.candidate.payload
        transform = (
            transform_override if use_transform_override else self.candidate_commit_transform
        )
        if transform is not None:
            transformed = transform(
                evaluation.candidate, deepcopy(dict(current_state))
            )
            if not isinstance(transformed, Mapping):
                raise TypeError("candidate_commit_transform must return a mapping")
            if any(not isinstance(key, str) for key in transformed):
                raise ValueError("candidate_commit_transform keys must be strings")
            reserved = set(transformed).intersection(patch)
            if reserved:
                raise ValueError(
                    "candidate_commit_transform cannot overwrite reserved commit keys: "
                    + ", ".join(sorted(reserved))
                )
            if LEDGER_KEY in transformed:
                raise ValueError("candidate_commit_transform cannot overwrite the retention ledger")
            patch.update(deepcopy(dict(transformed)))
        return patch

    def _commit(self, evaluation, expected_version):
        """Build and commit all state changes inside the store transaction."""
        def build_patch(current_state, next_version):
            patch = self._patch_for(evaluation, current_state)
            if self.cumulative_retention_budget is not None:
                updated_state = append_retention_record(
                    current_state,
                    candidate_id=evaluation.candidate.candidate_id,
                    damage_upper_bound=evaluation.old_task_damage_ucb,
                    reference_id=self.retention_reference_id,
                    budget=self.cumulative_retention_budget,
                    committed_version=next_version,
                )
                patch[LEDGER_KEY] = updated_state[LEDGER_KEY]
            return patch

        try:
            version = self.knowledge.apply_transaction(
                evaluation, build_patch, expected_version=expected_version
            ).version
        except RetentionBudgetExceeded:
            return replace(
                evaluation,
                accepted=False,
                reasons=(*evaluation.reasons, "cumulative_retention_budget_exceeded"),
            ), None
        except ConcurrentKnowledgeUpdate:
            return replace(
                evaluation,
                accepted=False,
                reasons=(*evaluation.reasons, "concurrent_knowledge_update"),
            ), None
        return evaluation, version

        def build_patch(current_state, next_version):
            patch = self._patch_for(
                validation,
                current_state,
                transform_override=commit_transform,
                use_transform_override=True,
            )
            if cumulative_retention_budget is not None:
                updated_state = append_retention_record(
                    current_state,
                    candidate_id=validation.candidate.candidate_id,
                    damage_upper_bound=validation.old_task_damage_ucb,
                    reference_id=retention_reference_id,
                    budget=cumulative_retention_budget,
                    committed_version=next_version,
                )
                patch[LEDGER_KEY] = updated_state[LEDGER_KEY]
            return patch

        try:
            committed = self.knowledge.apply_sequential_transaction(
                round_index,
                validation,
                build_patch,
                candidate_digest=candidate_digest,
                evaluator_digest=evaluator_digest,
                sample_units=sample_units,
            )
        except RetentionBudgetExceeded:
            abstain_round(sample_units)
            rejected = replace(
                validation,
                accepted=False,
                reasons=(*validation.reasons, "cumulative_retention_budget_exceeded"),
            )
            return RIDRun(discovery + (rejected,), None, None, round_index)
        except Exception as exc:
            abstain_round(sample_units)
            from rid.lkr.store import ConcurrentKnowledgeUpdate
            if isinstance(exc, ConcurrentKnowledgeUpdate):
                rejected = replace(
                    validation,
                    accepted=False,
                    reasons=(*validation.reasons, "concurrent_knowledge_update"),
                )
                return RIDRun(discovery + (rejected,), None, None, round_index)
            raise

        return RIDRun(reports, validation, committed.version, round_index)

    def evaluate_and_apply(self, candidates, evaluator):
        """One-stage exploratory selection; not independent confirmation."""
        expected_version = self.knowledge.current.version
        reports = self._evaluate(candidates, evaluator)
        selected = next((item for item in reports if item.accepted), None)
        version = None
        if selected is not None:
            selected, version = self._commit(selected, expected_version)
            if version is None:
                reports = tuple(
                    selected if item.candidate.candidate_id == selected.candidate.candidate_id else item
                    for item in reports
                )
                selected = None
        return RIDRun(reports, selected, version)

    def evaluate_and_apply_validated(
        self, candidates, discovery_evaluator, validation_evaluator
    ):
        """Commit only after discovery selection and a fresh validation pass.

        Both evaluators return future_gains and old_task_damages vectors.
        Each vector is paired internally between baseline and candidate
        measurements; the two vectors may have different sample counts because
        future and retention observations come from distinct partitions.
        Validation is called for at most one candidate: the highest-ranked
        candidate that passed discovery. Failed validation causes abstention.

        The caller must ensure discovery and validation episodes are disjoint,
        query labels are not used for proposal generation, and validation was
        not used for tuning. This method cannot verify those design properties.
        """
        expected_version = self.knowledge.current.version
        discovery_reports = self._evaluate(candidates, discovery_evaluator)
        proposed = next(
            (item for item in discovery_reports if item.accepted), None
        )
        if proposed is None:
            return RIDRun(discovery_reports, None, None)

        validation_samples = validation_evaluator(proposed.candidate)
        # Validation evaluates one selected candidate but still has two
        # one-sided claims; allocate half the familywise alpha to each.
        validation_alpha = self.familywise_alpha / 2
        validation_z = max(
            self.confidence_z,
            NormalDist().inv_cdf(1 - validation_alpha),
        )
        validation = evaluate_candidate(
            proposed.candidate,
            validation_samples["future_gains"],
            validation_samples["old_task_damages"],
            retention_weight=self.retention_weight,
            retention_budget=self.retention_budget,
            confidence_z=validation_z,
            confidence_method=self.confidence_method,
            confidence_alpha=validation_alpha,
            future_gain_bounds=self.future_gain_bounds,
            old_task_damage_bounds=self.old_task_damage_bounds,
        )
        reports = discovery_reports + (validation,)
        if not validation.accepted:
            return RIDRun(reports, None, None)

        validation, version = self._commit(validation, expected_version)
        if version is None:
            reports = discovery_reports + (validation,)
            return RIDRun(reports, None, None)
        return RIDRun(reports, validation, version)


__all__ = ["RIDFramework", "RIDRun"]
