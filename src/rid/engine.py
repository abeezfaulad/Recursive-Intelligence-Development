"""Integrated, evaluator-driven RID research loop."""
from collections.abc import Mapping, Sequence
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite, nextafter

from rid.asse.selection import rank_candidates
from rid.sfs import CandidateEvaluation, evaluate_candidate
from rid.core.evaluation import upper_normal_quantile
from rid.lkr.protocol import KnowledgeStoreProtocol
from rid.lkr.store import ConcurrentKnowledgeUpdate, VersionedKnowledgeStore
from rid.core.sequential import sequential_hoeffding_bounds
from rid.core.retention import (
    LEDGER_KEY,
    RetentionBudgetExceeded,
    append_retention_record,
    retention_state_digest,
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
        per_task_retention_budgets=None,
        per_task_old_task_damage_bounds=None,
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
        self.per_task_retention_budgets = dict(per_task_retention_budgets or {})
        self.per_task_old_task_damage_bounds = (
            dict(per_task_old_task_damage_bounds)
            if per_task_old_task_damage_bounds is not None else None
        )
        if set(self.per_task_retention_budgets) != set(self.per_task_old_task_damage_bounds or self.per_task_retention_budgets):
            raise ValueError("per-task bounds must match configured per-task retention budgets")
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
        # Allocate one future-gain claim and one aggregate plus each task-wise
        # retention claim. evaluate_candidate splits the damage alpha equally.
        per_bound_alpha = self.familywise_alpha / (2 * len(candidates))
        adjusted_z = upper_normal_quantile(per_bound_alpha)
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
                    per_task_old_task_damage_samples=samples.get("old_task_damage_by_task"),
                    per_task_retention_budgets=(
                        self.per_task_retention_budgets or None
                    ),
                    per_task_old_task_damage_bounds=self.per_task_old_task_damage_bounds,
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
        """Commit a one-shot result; cumulative retention requires sequential evidence."""
        if self.cumulative_retention_budget is not None:
            raise ValueError(
                "cumulative retention cannot use one-shot commits; use "
                "evaluate_and_apply_sequential with a frozen estimand and fresh reserved units"
            )
        def build_patch(current_state, next_version):
            patch = self._patch_for(evaluation, current_state)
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
        """Hash RID settings and inspectable callback implementation identities.

        Python cannot authenticate arbitrary callback behavior: closure cells,
        mutable globals, native extensions, remote services, and external
        dependencies remain caller-attested. This fingerprint nevertheless
        includes nested Python code objects, function defaults, partial
        arguments, and inspectable callable-instance state.
        """
        import functools
        import types

        def value_identity(value, seen=None):
            """Return a deterministic, JSON-compatible description of a value."""
            if seen is None:
                seen = set()
            if value is None or isinstance(value, (bool, int, str)):
                return {"type": type(value).__name__, "value": value}
            if isinstance(value, float):
                return {"type": "float", "value": repr(value)}
            if isinstance(value, bytes):
                return {"type": "bytes", "hex": value.hex()}
            if isinstance(value, complex):
                return {"type": "complex", "value": repr(value)}
            if isinstance(value, types.CodeType):
                return code_identity(value)

            object_id = id(value)
            if object_id in seen:
                return {"type": type(value).__qualname__, "cycle": True}
            seen.add(object_id)
            try:
                if isinstance(value, tuple):
                    return {
                        "type": "tuple",
                        "items": [value_identity(item, seen) for item in value],
                    }
                if isinstance(value, list):
                    return {
                        "type": "list",
                        "items": [value_identity(item, seen) for item in value],
                    }
                if isinstance(value, (set, frozenset)):
                    items = [value_identity(item, seen) for item in value]
                    items.sort(key=lambda item: json.dumps(item, sort_keys=True, default=str))
                    return {"type": type(value).__name__, "items": items}
                if isinstance(value, Mapping):
                    items = [
                        (value_identity(key, seen), value_identity(item, seen))
                        for key, item in value.items()
                    ]
                    items.sort(key=lambda pair: json.dumps(pair[0], sort_keys=True, default=str))
                    return {"type": type(value).__qualname__, "items": items}
                if isinstance(value, type):
                    return {
                        "type": "type",
                        "module": value.__module__,
                        "qualname": value.__qualname__,
                    }

                state = getattr(value, "__dict__", None)
                slots = {}
                for cls in type(value).__mro__:
                    declared = getattr(cls, "__slots__", ())
                    if isinstance(declared, str):
                        declared = (declared,)
                    for name in declared:
                        if name in {"__dict__", "__weakref__"}:
                            continue
                        try:
                            slots[name] = getattr(value, name)
                        except AttributeError:
                            pass
                if state is not None or slots:
                    return {
                        "type": type(value).__module__ + "." + type(value).__qualname__,
                        "state": value_identity(state or {}, seen),
                        "slots": value_identity(slots, seen),
                    }
                return {
                    "type": type(value).__module__ + "." + type(value).__qualname__,
                    "inspectable_state": False,
                }
            finally:
                seen.discard(object_id)

        def code_identity(code):
            constants = [
                value_identity(value)
                for value in code.co_consts
            ]
            return {
                "bytecode_sha256": hashlib.sha256(code.co_code).hexdigest(),
                "constants": constants,
                "names": list(code.co_names),
                "varnames": list(code.co_varnames),
                "freevars": list(code.co_freevars),
                "cellvars": list(code.co_cellvars),
                "argcount": code.co_argcount,
                "posonlyargcount": code.co_posonlyargcount,
                "kwonlyargcount": code.co_kwonlyargcount,
                "flags": code.co_flags,
                "exceptiontable_sha256": hashlib.sha256(
                    getattr(code, "co_exceptiontable", b"")
                ).hexdigest(),
            }

        def callable_identity(callback):
            if callback is None:
                return None

            if isinstance(callback, functools.partial):
                return {
                    "kind": "functools.partial",
                    "function": callable_identity(callback.func),
                    "args": value_identity(callback.args),
                    "keywords": value_identity(callback.keywords or {}),
                }

            bound_self = getattr(callback, "__self__", None)
            function = getattr(callback, "__func__", callback)
            function_code = getattr(function, "__code__", None)

            builtin_callable_types = (types.BuiltinFunctionType, types.BuiltinMethodType)
            if function_code is None and not isinstance(callback, builtin_callable_types):
                call_method = getattr(type(callback), "__call__", None)
                function = call_method
                function_code = getattr(call_method, "__code__", None)

            identity = {
                "module": getattr(callback, "__module__", type(callback).__module__),
                "qualname": getattr(callback, "__qualname__", type(callback).__qualname__),
                "callable_type": type(callback).__module__ + "." + type(callback).__qualname__,
                "code": code_identity(function_code) if function_code is not None else None,
                "defaults": value_identity(getattr(function, "__defaults__", None)),
                "keyword_defaults": value_identity(getattr(function, "__kwdefaults__", None)),
            }
            if bound_self is not None:
                identity["bound_instance_state"] = value_identity(bound_self)
            elif not isinstance(
                callback,
                (types.FunctionType, types.BuiltinFunctionType, types.BuiltinMethodType),
            ):
                identity["callable_instance_state"] = value_identity(callback)
            return identity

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
            "retention_estimand_digest": configuration.get("retention_estimand_digest"),
            "candidate_commit_transform": callable_identity(
                configuration["candidate_commit_transform"]
            ),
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
        future_collection = manifest["future_unit_ids"]
        old_collection = manifest["old_task_unit_ids"]
        for name, collection in (
            ("future_unit_ids", future_collection),
            ("old_task_unit_ids", old_collection),
        ):
            if (
                isinstance(collection, (str, bytes, bytearray, Mapping))
                or not isinstance(collection, Sequence)
            ):
                raise ValueError(
                    f"manifest {name} must be an explicit collection of sampling-unit IDs"
                )
        future_ids = tuple(future_collection)
        old_ids = tuple(old_collection)
        all_ids = tuple(
            value.strip() if isinstance(value, str) else value
            for value in (*future_ids, *old_ids)
        )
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
    def _sequential_sample_units(samples, *, require_retention_pairs=False):
        required = {"future_gains", "future_unit_ids", "old_task_unit_ids"}
        if not isinstance(samples, Mapping) or not required.issubset(samples):
            raise ValueError(
                "sequential validation must return future_gains, future_unit_ids, "
                "and old_task_unit_ids"
            )
        try:
            raw_gains = tuple(float(value) for value in samples["future_gains"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("future gains must be finite numeric values") from exc
        future_ids = tuple(samples["future_unit_ids"])
        old_ids = tuple(samples["old_task_unit_ids"])
        if len(raw_gains) != len(future_ids):
            raise ValueError("each future-gain observation must have one sampling-unit identifier")
        if not future_ids or not old_ids:
            raise ValueError("sequential validation requires non-empty unit identifiers for both claims")
        normalized_future = tuple(value.strip() if isinstance(value, str) else value for value in future_ids)
        normalized_old = tuple(value.strip() if isinstance(value, str) else value for value in old_ids)
        if any(not isinstance(value, str) or not value for value in (*normalized_future, *normalized_old)):
            raise ValueError("sampling-unit identifiers must be non-empty strings")
        if len(set((*normalized_future, *normalized_old))) != len(normalized_future) + len(normalized_old):
            raise ValueError("sampling-unit identifiers must be unique after normalization")
        if any(not isfinite(value) for value in raw_gains):
            raise ValueError("future gains must be finite numeric values")

        # Future gains are treated as the callback's declared observations;
        # the confidence routine computes their mean with exact rational
        # arithmetic over these represented binary64 values.
        gains = raw_gains

        if require_retention_pairs:
            pair_fields = {
                "retention_candidate_losses",
                "retention_predecessor_losses",
                "retention_pair_unit_ids",
            }
            if not pair_fields.issubset(samples):
                raise ValueError(
                    "cumulative retention requires paired candidate/predecessor losses "
                    "and retention_pair_unit_ids"
                )
            pair_ids = tuple(
                value.strip() if isinstance(value, str) else value
                for value in samples["retention_pair_unit_ids"]
            )
            if pair_ids != normalized_old:
                raise ValueError("retention pair IDs must exactly match the reserved old-task units in order")
            candidate_losses = tuple(samples["retention_candidate_losses"])
            predecessor_losses = tuple(samples["retention_predecessor_losses"])
            if len(candidate_losses) != len(normalized_old) or len(predecessor_losses) != len(normalized_old):
                raise ValueError("paired retention loss vectors must match the old-task unit count")
            if any(isinstance(value, bool) for value in (*candidate_losses, *predecessor_losses)):
                raise ValueError("paired retention losses must be finite numeric values")
            nearest_damages = []
            upper_damages = []
            try:
                for candidate, predecessor in zip(candidate_losses, predecessor_losses):
                    candidate_value = float(candidate)
                    predecessor_value = float(predecessor)
                    if not isfinite(candidate_value) or not isfinite(predecessor_value):
                        raise ValueError("paired retention losses must be finite numeric values")
                    exact_difference = (
                        Fraction.from_float(candidate_value)
                        - Fraction.from_float(predecessor_value)
                    )
                    nearest = float(exact_difference)
                    if not isfinite(nearest):
                        raise ValueError("paired retention difference is outside finite float range")
                    upper = nearest
                    if Fraction.from_float(upper) < exact_difference:
                        upper = nextafter(upper, float("inf"))
                    if not isfinite(upper):
                        raise ValueError("outward-rounded retention difference is outside finite float range")
                    nearest_damages.append(nearest)
                    upper_damages.append(upper)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("paired retention losses must be finite numeric values") from exc
            raw_damages = tuple(nearest_damages)
            damages = tuple(upper_damages)
            if "old_task_damages" in samples:
                supplied_values = tuple(samples["old_task_damages"])
                if any(isinstance(value, bool) for value in supplied_values):
                    raise ValueError("old_task_damages must be finite numeric values")
                try:
                    supplied = tuple(float(value) for value in supplied_values)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("old_task_damages must be finite numeric values") from exc
                if supplied not in (raw_damages, damages):
                    raise ValueError("old_task_damages must equal candidate-minus-predecessor paired losses")
        else:
            if "old_task_damages" not in samples:
                raise ValueError("sequential validation must return old_task_damages")
            supplied_values = tuple(samples["old_task_damages"])
            if any(isinstance(value, bool) for value in supplied_values):
                raise ValueError("old_task_damages must be finite numeric values")
            try:
                raw_damages = tuple(float(value) for value in supplied_values)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("old_task_damages must be finite numeric values") from exc
            if len(raw_damages) != len(normalized_old):
                raise ValueError("each retention observation must have one sampling-unit identifier")
            if any(not isfinite(value) for value in raw_damages):
                raise ValueError("old-task damages must be finite numeric values")
            damages = raw_damages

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
        retention_estimand_digest=None,
    ):
        """Run one fail-closed, durably tracked alpha-spending validation round.

        This API requires SQLiteKnowledgeStore. The caller must supply a SHA-256
        digest of the frozen evaluator/configuration and a unique validation
        source ID and a complete validation_unit_manifest before validation
        is opened. The manifest's unit IDs are durably consumed at reservation;
        the callback must return exactly those IDs with its observations. These
        identifiers and caller-declared independence remain protocol assertions;
        software cannot infer scientific independence from strings.

        When cumulative_retention_budget is configured, the caller must also
        supply retention_estimand_digest. The validation callback must return
        predecessor and candidate losses paired by the reserved old-task unit
        IDs, plus retention_predecessor_version and the same estimand digest.
        The engine computes each increment as candidate loss minus predecessor
        loss. The IDs/digest bind declarations, not scientific truth or
        independence. One-shot commit APIs reject cumulative-retention claims.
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
        if cumulative_retention_budget is not None:
            if not isinstance(retention_estimand_digest, str) or len(retention_estimand_digest) != 64 or any(c not in "0123456789abcdef" for c in retention_estimand_digest):
                raise ValueError("cumulative retention requires a lowercase SHA-256 retention_estimand_digest")
        elif retention_estimand_digest is not None:
            raise ValueError("retention_estimand_digest is only valid with cumulative_retention_budget")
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
            "retention_estimand_digest": retention_estimand_digest,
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
                    "retention_estimand_digest": retention_estimand_digest,
                    "candidate_commit_transform": commit_transform,
                    "discovery_evaluator": discovery_evaluator,
                    "validation_evaluator": validation_evaluator,
                }) == engine_config_digest
            )

        if self.per_task_retention_budgets:
            raise ValueError(
                "sequential per-task retention is not yet supported: task IDs, "
                "per-task observations, and task-specific bounds must be durably "
                "reserved and recomputed at the SQLite commit boundary"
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

        decision_config = {
            "confidence_method": confidence_method,
            "confidence_z": confidence_z,
            "retention_weight": retention_weight,
            "retention_budget": retention_budget,
            "future_gain_bounds": future_gain_bounds,
            "old_task_damage_bounds": old_task_damage_bounds,
            "cumulative_retention_budget": cumulative_retention_budget,
            "retention_estimand_digest": retention_estimand_digest,
            "retention_reference_id": retention_reference_id,
        }
        reservation = store.reserve_sequential_round(
            candidate_digest=candidate_digest,
            evaluator_digest=evaluator_digest,
            engine_config_digest=engine_config_digest,
            validation_source_id=validation_source_id,
            expected_version=expected_version,
            sample_units=unit_manifest,
            decision_config=decision_config,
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
            gains, damages, sample_units = self._sequential_sample_units(
                validation_samples,
                require_retention_pairs=cumulative_retention_budget is not None,
            )
            if set(sample_units) != set(unit_manifest):
                raise ValueError(
                    "validation evaluator returned sampling-unit IDs that differ from "
                    "the pre-reserved manifest"
                )
            if cumulative_retention_budget is not None:
                if validation_samples.get("retention_predecessor_version") != expected_version:
                    raise ValueError("retention evidence must identify the immediately preceding committed version")
                if validation_samples.get("retention_estimand_digest") != retention_estimand_digest:
                    raise ValueError("retention evidence estimand digest does not match the frozen estimand")
                if "retention_pair_unit_ids" not in validation_samples:
                    raise ValueError("retention evidence must include paired predecessor/candidate loss observations")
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
                next_state = dict(current_state)
                next_state.update(patch)
                manifest_payload = json.dumps(
                    list(sample_units), separators=(",", ":"), ensure_ascii=False
                )
                sample_manifest_digest = hashlib.sha256(manifest_payload.encode("utf-8")).hexdigest()
                updated_state = append_retention_record(
                    current_state,
                    candidate_id=validation.candidate.candidate_id,
                    damage_upper_bound=validation.old_task_damage_ucb,
                    reference_id=retention_reference_id,
                    budget=cumulative_retention_budget,
                    predecessor_version=expected_version,
                    committed_version=next_version,
                    estimand_digest=retention_estimand_digest,
                    predecessor_state_digest=retention_state_digest(current_state),
                    committed_state_digest=retention_state_digest(next_state),
                    sample_manifest_digest=sample_manifest_digest,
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
                cumulative_retention_budget=cumulative_retention_budget,
                retention_estimand_digest=retention_estimand_digest,
                retention_reference_id=retention_reference_id,
                retention_candidate_losses=validation_samples.get("retention_candidate_losses"),
                retention_predecessor_losses=validation_samples.get("retention_predecessor_losses"),
                retention_pair_unit_ids=validation_samples.get("retention_pair_unit_ids"),
                retention_predecessor_version=validation_samples.get("retention_predecessor_version"),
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
        When per-task retention budgets are configured, both evaluators must
        additionally return old_task_damage_by_task with exactly the configured
        task IDs. Fresh validation applies the same multiplicity-adjusted
        per-task gates before commit.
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
            upper_normal_quantile(validation_alpha),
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
            per_task_old_task_damage_samples=(
                validation_samples.get("old_task_damage_by_task")
                if self.per_task_retention_budgets else None
            ),
            per_task_retention_budgets=(
                self.per_task_retention_budgets or None
            ),
            per_task_old_task_damage_bounds=self.per_task_old_task_damage_bounds,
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
