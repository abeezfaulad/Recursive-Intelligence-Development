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
    and gate multiplicity in one-shot modes. The sequential API uses a
    separately persisted alpha-spending schedule. An optional
    candidate_commit_transform callback can materialize a selected candidate
    into the versioned state after acceptance; by default the engine stores
    candidate metadata only. The transform runs inside the store transaction
    against a defensive snapshot and must be side-effect-free: external
    effects cannot be rolled back with the store.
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

    def _patch_for(
        self,
        evaluation,
        current_state,
        *,
        transform_override=None,
        use_transform_override=False,
    ):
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
                evaluation,
                build_patch,
                expected_version=expected_version,
                retention_weight=self.retention_weight,
                retention_budget=self.retention_budget,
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

    @staticmethod
    def _candidate_digest(candidate):
        payload = json.dumps(
            {
                "candidate_id": candidate.candidate_id,
                "description": candidate.description,
                "cost": candidate.cost,
                "payload": candidate.payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _sequential_configuration_digest(configuration):
        """Hash canonical RID settings and the inspectable callback code identities."""
        def callable_identity(callback):
            if callback is None:
                return None
            function_code = getattr(callback, "__code__", None)
            constants = None
            bytecode_digest = None
            names = None
            if function_code is not None:
                constants = [
                    repr(value) if isinstance(value, float)
                    else value if isinstance(value, (str, int, bool)) or value is None
                    else type(value).__name__
                    for value in function_code.co_consts
                ]
                bytecode_digest = hashlib.sha256(function_code.co_code).hexdigest()
                names = list(function_code.co_names)
            return {
                "module": getattr(callback, "__module__", type(callback).__module__),
                "qualname": getattr(callback, "__qualname__", type(callback).__qualname__),
                "bytecode_sha256": bytecode_digest,
                "constants": constants,
                "names": names,
            }

        transform_identity = callable_identity(configuration["candidate_commit_transform"])
        canonical = {
            "confidence_method": configuration["confidence_method"],
            "familywise_alpha": repr(float(configuration["familywise_alpha"])),
            "future_gain_bounds": (
                None if configuration["future_gain_bounds"] is None
                else [repr(float(value)) for value in configuration["future_gain_bounds"]]
            ),
            "old_task_damage_bounds": (
                None if configuration["old_task_damage_bounds"] is None
                else [repr(float(value)) for value in configuration["old_task_damage_bounds"]]
            ),
            "confidence_z": repr(float(configuration["confidence_z"])),
            "retention_weight": repr(float(configuration["retention_weight"])),
            "retention_budget": repr(float(configuration["retention_budget"])),
            "cumulative_retention_budget": (
                None if configuration["cumulative_retention_budget"] is None
                else repr(float(configuration["cumulative_retention_budget"]))
            ),
            "retention_reference_id": configuration["retention_reference_id"],
            "candidate_commit_transform": transform_identity,
            "discovery_evaluator": callable_identity(configuration["discovery_evaluator"]),
            "validation_evaluator": callable_identity(configuration["validation_evaluator"]),
        }
        payload = json.dumps(
            canonical,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _sequential_unit_manifest(manifest):
        required = {"future_unit_ids", "old_task_unit_ids"}
        if not isinstance(manifest, Mapping) or not required.issubset(manifest):
            raise ValueError(
                "validation_unit_manifest must declare future_unit_ids and old_task_unit_ids "
                "before validation is opened"
            )
        future_ids = tuple(manifest["future_unit_ids"])
        old_ids = tuple(manifest["old_task_unit_ids"])
        all_ids = tuple(value.strip() if isinstance(value, str) else value
                        for value in (*future_ids, *old_ids))
        if len(future_ids) < 2 or len(old_ids) < 2:
            raise ValueError(
                "validation unit manifest requires at least two IDs for each Hoeffding claim"
            )
        if any(not isinstance(value, str) or not value for value in all_ids):
            raise ValueError("manifest sampling-unit IDs must be non-empty strings")
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("manifest sampling-unit IDs must be unique after normalization")
        return tuple((value, "future_gain") for value in all_ids[:len(future_ids)]) + tuple(
            (value, "old_task_damage") for value in all_ids[len(future_ids):]
        )

    @staticmethod
    def _sequential_sample_units(samples):
        required = {
            "future_gains", "old_task_damages",
            "future_unit_ids", "old_task_unit_ids",
        }
        if not isinstance(samples, Mapping) or not required.issubset(samples):
            raise ValueError(
                "sequential validation must return future_gains, old_task_damages, "
                "future_unit_ids, and old_task_unit_ids"
            )
        gains = tuple(samples["future_gains"])
        damages = tuple(samples["old_task_damages"])
        future_ids = tuple(samples["future_unit_ids"])
        old_ids = tuple(samples["old_task_unit_ids"])
        if len(gains) != len(future_ids) or len(damages) != len(old_ids):
            raise ValueError("each validation observation must have one sampling-unit identifier")
        if not future_ids or not old_ids:
            raise ValueError("sequential validation requires non-empty unit identifiers for both claims")
        normalized_future = tuple(value.strip() if isinstance(value, str) else value for value in future_ids)
        normalized_old = tuple(value.strip() if isinstance(value, str) else value for value in old_ids)
        if any(not isinstance(value, str) or not value for value in (*normalized_future, *normalized_old)):
            raise ValueError("sampling-unit identifiers must be non-empty strings")
        if len(set((*normalized_future, *normalized_old))) != len(normalized_future) + len(normalized_old):
            raise ValueError("sampling-unit identifiers must be unique after normalization")
        units = tuple((value, "future_gain") for value in normalized_future) + tuple(
            (value, "old_task_damage") for value in normalized_old
        )
        return gains, damages, units

    def evaluate_and_apply_sequential(
        self,
        candidate,
        discovery_evaluator,
        validation_evaluator,
        *,
        evaluator_digest,
        validation_source_id,
        validation_unit_manifest,
    ):
        """Run one fail-closed, durably tracked alpha-spending validation round.

        This API requires SQLiteKnowledgeStore. The caller must supply a SHA-256
        digest of the frozen evaluator/configuration and a unique validation
        source ID and a complete validation_unit_manifest before validation
        is opened. The manifest's unit IDs are durably consumed at reservation;
        the callback must return exactly those IDs with its observations. These
        identifiers and caller-declared independence remain protocol assertions;
        software
        cannot infer scientific independence from strings.
        """
        unit_manifest = self._sequential_unit_manifest(validation_unit_manifest)
        store = self.knowledge
        confidence_method = self.confidence_method
        familywise_alpha = self.familywise_alpha
        future_gain_bounds = tuple(self.future_gain_bounds) if self.future_gain_bounds is not None else None
        old_task_damage_bounds = tuple(self.old_task_damage_bounds) if self.old_task_damage_bounds is not None else None
        confidence_z = self.confidence_z
        retention_weight = self.retention_weight
        retention_budget = self.retention_budget
        cumulative_retention_budget = self.cumulative_retention_budget
        retention_reference_id = self.retention_reference_id
        commit_transform = self.candidate_commit_transform
        engine_config_digest = self._sequential_configuration_digest({
            "confidence_method": confidence_method,
            "familywise_alpha": familywise_alpha,
            "future_gain_bounds": future_gain_bounds,
            "old_task_damage_bounds": old_task_damage_bounds,
            "confidence_z": confidence_z,
            "retention_weight": retention_weight,
            "retention_budget": retention_budget,
            "cumulative_retention_budget": cumulative_retention_budget,
            "retention_reference_id": retention_reference_id,
            "candidate_commit_transform": commit_transform,
            "discovery_evaluator": discovery_evaluator,
            "validation_evaluator": validation_evaluator,
        })

        def configuration_unchanged():
            return (
                self.knowledge is store
                and self.confidence_method == confidence_method
                and self.familywise_alpha == familywise_alpha
                and (tuple(self.future_gain_bounds) if self.future_gain_bounds is not None else None) == future_gain_bounds
                and (tuple(self.old_task_damage_bounds) if self.old_task_damage_bounds is not None else None) == old_task_damage_bounds
                and self.confidence_z == confidence_z
                and self.retention_weight == retention_weight
                and self.retention_budget == retention_budget
                and self.cumulative_retention_budget == cumulative_retention_budget
                and self.retention_reference_id == retention_reference_id
                and self.candidate_commit_transform is commit_transform
                and self._sequential_configuration_digest({
                    "confidence_method": confidence_method,
                    "familywise_alpha": familywise_alpha,
                    "future_gain_bounds": future_gain_bounds,
                    "old_task_damage_bounds": old_task_damage_bounds,
                    "confidence_z": confidence_z,
                    "retention_weight": retention_weight,
                    "retention_budget": retention_budget,
                    "cumulative_retention_budget": cumulative_retention_budget,
                    "retention_reference_id": retention_reference_id,
                    "candidate_commit_transform": commit_transform,
                    "discovery_evaluator": discovery_evaluator,
                    "validation_evaluator": validation_evaluator,
                }) == engine_config_digest
            )

        if confidence_method != "hoeffding":
            raise ValueError("sequential commits require confidence_method='hoeffding'")
        if future_gain_bounds is None or old_task_damage_bounds is None:
            raise ValueError("sequential commits require deterministic outcome bounds")
        required_store_methods = (
            "reserve_sequential_round",
            "record_sequential_alpha",
            "abstain_sequential_round",
            "apply_sequential_transaction",
        )
        if any(not callable(getattr(store, name, None)) for name in required_store_methods):
            raise TypeError("sequential commits require a durable SQLiteKnowledgeStore")
        if not callable(discovery_evaluator) or not callable(validation_evaluator):
            raise TypeError("discovery_evaluator and validation_evaluator must be callable")

        expected_version = store.current.version
        discovery = self._evaluate((candidate,), discovery_evaluator)
        if not configuration_unchanged():
            raise RuntimeError("sequential evaluation configuration changed during discovery")
        proposed = next((item for item in discovery if item.accepted), None)
        if proposed is None:
            return RIDRun(discovery, None, None)

        candidate_digest = self._candidate_digest(proposed.candidate)

        reservation = store.reserve_sequential_round(
            candidate_digest=candidate_digest,
            evaluator_digest=evaluator_digest,
            engine_config_digest=engine_config_digest,
            validation_source_id=validation_source_id,
            expected_version=expected_version,
            sample_units=unit_manifest,
        )
        round_index = reservation["round_index"]
        try:
            alpha_allocation = store.record_sequential_alpha(
                round_index, familywise_alpha=familywise_alpha
            )
        except BaseException:
            store.abstain_sequential_round(round_index)
            raise

        def abstain_round(units=()):
            try:
                store.abstain_sequential_round(
                    round_index, sample_units=units
                )
            except ValueError:
                # Reused unit IDs are already consumed by an earlier round;
                # still finalize this round and consume its unique source ID.
                store.abstain_sequential_round(round_index)

        sample_units = ()
        try:
            validation_samples = validation_evaluator(proposed.candidate)
            gains, damages, sample_units = self._sequential_sample_units(validation_samples)
            if set(sample_units) != set(unit_manifest):
                raise ValueError(
                    "validation evaluator returned sampling-unit IDs that differ from "
                    "the pre-reserved manifest"
                )
            bounds = sequential_hoeffding_bounds(
                gains,
                damages,
                round_index=round_index,
                familywise_alpha=familywise_alpha,
                future_gain_bounds=future_gain_bounds,
                old_task_damage_bounds=old_task_damage_bounds,
            )
            if not configuration_unchanged():
                raise RuntimeError("sequential evaluation configuration changed after reservation")
            if bounds["per_claim_alpha"] != alpha_allocation["per_claim_alpha"]:
                raise RuntimeError("computed alpha does not match the durable round allocation")
            validation = evaluate_candidate(
                proposed.candidate,
                gains,
                damages,
                retention_weight=retention_weight,
                retention_budget=retention_budget,
                confidence_z=confidence_z,
                confidence_method=confidence_method,
                confidence_alpha=bounds["per_claim_alpha"],
                future_gain_bounds=future_gain_bounds,
                old_task_damage_bounds=old_task_damage_bounds,
            )
        except BaseException:
            abstain_round(sample_units)
            raise

        reports = discovery + (validation,)
        if not validation.accepted:
            abstain_round(sample_units)
            return RIDRun(reports, None, None, round_index)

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
            committed = store.apply_sequential_transaction(
                round_index,
                validation,
                build_patch,
                candidate_digest=candidate_digest,
                evaluator_digest=evaluator_digest,
                engine_config_digest=engine_config_digest,
                sample_units=sample_units,
                future_gains=gains,
                old_task_damages=damages,
                retention_weight=retention_weight,
                retention_budget=retention_budget,
                confidence_z=confidence_z,
                future_gain_bounds=future_gain_bounds,
                old_task_damage_bounds=old_task_damage_bounds,
            )
        except RetentionBudgetExceeded:
            abstain_round(sample_units)
            rejected = replace(
                validation,
                accepted=False,
                reasons=(*validation.reasons, "cumulative_retention_budget_exceeded"),
            )
            return RIDRun(discovery + (rejected,), None, None, round_index)
        except BaseException as exc:
            abstain_round(sample_units)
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
