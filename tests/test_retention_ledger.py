import hashlib

import pytest

from rid import Candidate, RIDFramework, RetentionBudgetExceeded, SQLiteKnowledgeStore, append_retention_record
from rid.core.retention import LEDGER_KEY


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _append(state, candidate, damage, predecessor, committed, pred_state, next_state, sample):
    return append_retention_record(
        state,
        candidate_id=candidate,
        damage_upper_bound=damage,
        reference_id="fixed-old-task-reference",
        budget=0.08,
        predecessor_version=predecessor,
        committed_version=committed,
        estimand_digest=_hash("old-task-population-v1|metric=mse|protocol=v1"),
        predecessor_state_digest=pred_state,
        committed_state_digest=next_state,
        sample_manifest_digest=sample,
    )


def test_ledger_accumulates_only_a_contiguous_predecessor_linked_chain():
    first = _append({}, "candidate-a", 0.02, 0, 1, _hash("s0"), _hash("s1"), _hash("units-1"))
    second = _append(first, "candidate-b", 0.02, 1, 2, _hash("s1"), _hash("s2"), _hash("units-2"))
    ledger = second[LEDGER_KEY]
    assert ledger["schema_version"] == 3
    assert ledger["cumulative_upper_bound"] == pytest.approx(0.04)
    assert ledger["remaining_budget"] == pytest.approx(0.04)
    assert ledger["entries"][1]["predecessor_state_digest"] == ledger["entries"][0]["committed_state_digest"]


def test_ledger_rejects_budget_overrun_and_broken_predecessor_chain():
    first = _append({}, "candidate-a", 0.05, 0, 1, _hash("s0"), _hash("s1"), _hash("units-1"))
    with pytest.raises(RetentionBudgetExceeded):
        _append(first, "candidate-b", 0.04, 1, 2, _hash("s1"), _hash("s2"), _hash("units-2"))
    with pytest.raises(ValueError, match="state"):
        _append(first, "candidate-c", 0.01, 1, 2, _hash("wrong"), _hash("s2"), _hash("units-3"))
    with pytest.raises(ValueError, match="immediately preceding"):
        _append(first, "candidate-d", 0.01, 0, 2, _hash("s1"), _hash("s2"), _hash("units-4"))


def test_ledger_rejects_estimand_or_reference_changes():
    first = _append({}, "candidate-a", 0.01, 0, 1, _hash("s0"), _hash("s1"), _hash("units-1"))
    changed = dict(first[LEDGER_KEY])
    changed["estimand_digest"] = _hash("different-estimand")
    with pytest.raises(ValueError, match="estimand"):
        append_retention_record(
            {LEDGER_KEY: changed}, candidate_id="candidate-b",
            damage_upper_bound=0.01, reference_id="fixed-old-task-reference",
            budget=0.08, predecessor_version=1, committed_version=2,
            estimand_digest=_hash("old-task-population-v1|metric=mse|protocol=v1"),
            predecessor_state_digest=_hash("s1"), committed_state_digest=_hash("s2"),
            sample_manifest_digest=_hash("units-2"),
        )


def test_one_shot_commit_cannot_claim_cumulative_retention_guarantee():
    rid = RIDFramework(
        {"knowledge": "initial"},
        retention_budget=0.2,
        cumulative_retention_budget=0.05,
        retention_reference_id="frozen-old-task-set-v1",
    )
    with pytest.raises(ValueError, match="cumulative retention cannot use one-shot"):
        rid.evaluate_and_apply(
            [Candidate("one-shot", "not valid for cumulative assurance")],
            lambda _candidate: {
                "future_gains": [0.8] * 20,
                "old_task_damages": [0.01] * 20,
            },
        )
    assert rid.knowledge.current.version == 0


def _validation(prefix, predecessor_version, estimand_digest):
    return {
        "future_gains": [0.95] * 30,
        "future_unit_ids": [f"{prefix}-future-{i}" for i in range(30)],
        "old_task_unit_ids": [f"{prefix}-old-{i}" for i in range(30)],
        "retention_pair_unit_ids": [f"{prefix}-old-{i}" for i in range(30)],
        "retention_predecessor_losses": [0.20] * 30,
        "retention_candidate_losses": [0.201] * 30,
        "retention_predecessor_version": predecessor_version,
        "retention_estimand_digest": estimand_digest,
    }


def test_sequential_commits_bind_estimand_samples_and_predecessor_state(tmp_path):
    estimand = _hash("old-task-population-v1|metric=mse|protocol=v1")
    path = tmp_path / "predecessor-linked-retention.sqlite"
    with SQLiteKnowledgeStore(path, {"knowledge": "initial"}) as store:
        rid = RIDFramework(
            {}, knowledge_store=store, confidence_method="hoeffding",
            future_gain_bounds=(0.0, 1.0), old_task_damage_bounds=(0.0, 0.2),
            familywise_alpha=0.05, retention_budget=0.1,
            cumulative_retention_budget=0.2,
            retention_reference_id="fixed-old-task-reference",
        )
        def discovery(_candidate):
            return {"future_gains": [0.95] * 30, "old_task_damages": [0.001] * 30}

        current_samples = [None]
        def validation(_candidate):
            return current_samples[0]

        for index in range(2):
            predecessor = store.current.version
            samples = _validation(f"round-{index}", predecessor, estimand)
            candidate = Candidate(f"candidate-{index}", f"sequential candidate {index}")
            current_samples[0] = samples
            run = rid.evaluate_and_apply_sequential(
                candidate, discovery, validation,
                evaluator_digest=_hash("frozen-evaluator-v1"),
                validation_source_id=f"source-{index}",
                validation_unit_manifest={
                    "future_unit_ids": samples["future_unit_ids"],
                    "old_task_unit_ids": samples["old_task_unit_ids"],
                },
                retention_estimand_digest=estimand,
            )
            assert run.committed_version == predecessor + 1

        ledger = store.current.state[LEDGER_KEY]
        assert ledger["schema_version"] == 3
        assert len(ledger["entries"]) == 2
        assert ledger["entries"][0]["committed_state_digest"] == ledger["entries"][1]["predecessor_state_digest"]
        assert ledger["entries"][1]["predecessor_version"] == ledger["entries"][0]["committed_version"]
        assert store.verify_integrity()


def test_sequential_cumulative_retention_rejects_missing_increment_provenance(tmp_path):
    estimand = _hash("old-task-population-v1|metric=mse|protocol=v1")
    with SQLiteKnowledgeStore(tmp_path / "missing-retention-provenance.sqlite", {}) as store:
        rid = RIDFramework(
            {}, knowledge_store=store, confidence_method="hoeffding",
            future_gain_bounds=(0.0, 1.0), old_task_damage_bounds=(0.0, 0.2),
            cumulative_retention_budget=0.08,
            retention_reference_id="fixed-old-task-reference",
        )
        samples = _validation("missing", 0, estimand)
        samples.pop("retention_pair_unit_ids")
        with pytest.raises(ValueError, match="paired candidate/predecessor losses"):
            rid.evaluate_and_apply_sequential(
                Candidate("missing-proof", "missing provenance"),
                lambda _candidate: {"future_gains": [0.95] * 30, "old_task_damages": [0.001] * 30},
                lambda _candidate: samples,
                evaluator_digest=_hash("frozen-evaluator-v1"),
                validation_source_id="missing-source",
                validation_unit_manifest={
                    "future_unit_ids": samples["future_unit_ids"],
                    "old_task_unit_ids": samples["old_task_unit_ids"],
                },
                retention_estimand_digest=estimand,
            )
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"


def test_sequential_cumulative_retention_rejects_misaligned_pair_ids(tmp_path):
    estimand = _hash("old-task-population-v1|metric=mse|protocol=v1")
    with SQLiteKnowledgeStore(tmp_path / "misaligned-retention-pairs.sqlite", {}) as store:
        rid = RIDFramework(
            {}, knowledge_store=store, confidence_method="hoeffding",
            future_gain_bounds=(0.0, 1.0), old_task_damage_bounds=(0.0, 0.2),
            retention_weight=0.0, retention_budget=0.2,
            cumulative_retention_budget=0.08,
            retention_reference_id="fixed-old-task-reference",
        )
        samples = _validation("misaligned", 0, estimand)
        samples["retention_pair_unit_ids"][0] = "unreserved-old-task-unit"
        called = []
        with pytest.raises(ValueError, match="exactly match the reserved old-task units"):
            rid.evaluate_and_apply_sequential(
                Candidate("misaligned-pairs", "misaligned retention pairs"),
                lambda _candidate: {"future_gains": [0.95] * 30, "old_task_damages": [0.001] * 30},
                lambda _candidate: (called.append(True), samples)[1],
                evaluator_digest=_hash("frozen-evaluator-v1"),
                validation_source_id="misaligned-source",
                validation_unit_manifest={
                    "future_unit_ids": samples["future_unit_ids"],
                    "old_task_unit_ids": samples["old_task_unit_ids"],
                },
                retention_estimand_digest=estimand,
            )
        assert called
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"


def test_sequential_cumulative_retention_rejects_conflicting_unpaired_damage_values(tmp_path):
    estimand = _hash("old-task-population-v1|metric=mse|protocol=v1")
    with SQLiteKnowledgeStore(tmp_path / "conflicting-retention-pairs.sqlite", {}) as store:
        rid = RIDFramework(
            {}, knowledge_store=store, confidence_method="hoeffding",
            future_gain_bounds=(0.0, 1.0), old_task_damage_bounds=(0.0, 0.2),
            cumulative_retention_budget=0.08,
            retention_reference_id="fixed-old-task-reference",
        )
        samples = _validation("conflict", 0, estimand)
        samples["old_task_damages"] = [0.0] * 30
        called = []
        with pytest.raises(ValueError, match="must equal candidate-minus-predecessor"):
            rid.evaluate_and_apply_sequential(
                Candidate("conflicting-pairs", "conflicting retention values"),
                lambda _candidate: {"future_gains": [0.95] * 30, "old_task_damages": [0.001] * 30},
                lambda _candidate: (called.append(True), samples)[1],
                evaluator_digest=_hash("frozen-evaluator-v1"),
                validation_source_id="conflict-source",
                validation_unit_manifest={
                    "future_unit_ids": samples["future_unit_ids"],
                    "old_task_unit_ids": samples["old_task_unit_ids"],
                },
                retention_estimand_digest=estimand,
            )
        assert called
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"


def test_retention_cumulative_sum_rounds_up_and_remaining_budget_rounds_down():
    first = append_retention_record(
        {}, candidate_id="round-a", damage_upper_bound=0.1,
        reference_id="fixed-old-task-reference", budget=1.0,
        predecessor_version=0, committed_version=1,
        estimand_digest=_hash("old-task-population-v1|metric=mse|protocol=v1"),
        predecessor_state_digest=_hash("r0"), committed_state_digest=_hash("r1"),
        sample_manifest_digest=_hash("u1"),
    )
    second = append_retention_record(
        first,
        candidate_id="round-b",
        damage_upper_bound=0.7,
        reference_id="fixed-old-task-reference",
        budget=1.0,
        predecessor_version=1,
        committed_version=2,
        estimand_digest=_hash("old-task-population-v1|metric=mse|protocol=v1"),
        predecessor_state_digest=_hash("r1"),
        committed_state_digest=_hash("r2"),
        sample_manifest_digest=_hash("u2"),
    )
    ledger = second[LEDGER_KEY]
    exact_sum = __import__("decimal").Decimal.from_float(0.1) + __import__("decimal").Decimal.from_float(0.7)
    assert __import__("decimal").Decimal.from_float(ledger["cumulative_upper_bound"]) >= exact_sum
    exact_remaining = __import__("decimal").Decimal.from_float(1.0) - __import__("decimal").Decimal.from_float(ledger["cumulative_upper_bound"])
    assert __import__("decimal").Decimal.from_float(ledger["remaining_budget"]) <= exact_remaining


def test_paired_retention_difference_is_rounded_up_for_one_sided_ucb():
    from fractions import Fraction

    samples = {
        "future_gains": [0.5],
        "future_unit_ids": ["future-1"],
        "old_task_unit_ids": ["old-1"],
        "retention_pair_unit_ids": ["old-1"],
        "retention_candidate_losses": [0.3],
        "retention_predecessor_losses": [0.2],
        "retention_predecessor_version": 0,
    }
    gains, damages, _units = RIDFramework._sequential_sample_units(
        samples, require_retention_pairs=True
    )
    exact_difference = Fraction.from_float(0.3) - Fraction.from_float(0.2)
    assert gains == (0.5,)
    assert Fraction.from_float(damages[0]) >= exact_difference
    assert damages[0] >= 0.3 - 0.2


def test_retention_rejects_integer_values_outside_finite_float_range():
    common = {
        "state": {},
        "candidate_id": "overflow",
        "damage_upper_bound": 0.0,
        "reference_id": "fixed-old-task-reference",
        "budget": 0.08,
        "predecessor_version": 0,
        "committed_version": 1,
        "estimand_digest": _hash("old-task-population-v1|metric=mse|protocol=v1"),
        "predecessor_state_digest": _hash("overflow-before"),
        "committed_state_digest": _hash("overflow-after"),
        "sample_manifest_digest": _hash("overflow-units"),
    }
    common["damage_upper_bound"] = 10**10000
    with pytest.raises(ValueError, match="damage_upper_bound must be a finite real number"):
        append_retention_record(**common)

    common["damage_upper_bound"] = 0.0
    common["budget"] = 10**10000
    with pytest.raises(ValueError, match="budget must be a finite real number"):
        append_retention_record(**common)

def test_sequential_configuration_digest_binds_fixed_retention_estimand():
    def discovery(_candidate):
        return {"future_gains": (0.5,)}

    def validation(_candidate):
        return {"future_gains": (0.5,), "old_task_damages": (0.0,)}

    configuration = {
        "confidence_method": "hoeffding",
        "familywise_alpha": 0.05,
        "future_gain_bounds": (0.0, 1.0),
        "old_task_damage_bounds": (0.0, 0.2),
        "confidence_z": 1.96,
        "retention_weight": 0.0,
        "retention_budget": 0.2,
        "cumulative_retention_budget": 0.08,
        "retention_reference_id": "fixed-old-task-reference",
        "retention_estimand_digest": _hash("old-task-population-v1|metric=mse|protocol=v1"),
        "candidate_commit_transform": None,
        "discovery_evaluator": discovery,
        "validation_evaluator": validation,
    }
    first = RIDFramework._sequential_configuration_digest(configuration)
    changed = dict(configuration)
    changed["retention_estimand_digest"] = _hash(
        "different-old-task-population|metric=mse|protocol=v1"
    )
    second = RIDFramework._sequential_configuration_digest(changed)
    assert first != second


def test_retention_ledger_validation_rejects_boolean_and_oversized_budgets():
    from rid.core.retention import validate_retention_ledger

    state = {}
    digest = "a" * 64
    appended = append_retention_record(
        state,
        candidate_id="budget-validation",
        damage_upper_bound=0.0,
        reference_id="fixed-reference",
        budget=1.0,
        committed_version=1,
        predecessor_version=0,
        estimand_digest=digest,
        predecessor_state_digest="b" * 64,
        committed_state_digest="c" * 64,
        sample_manifest_digest="d" * 64,
    )
    ledger = appended[LEDGER_KEY]
    with pytest.raises(ValueError, match="budget must be a finite real number"):
        validate_retention_ledger(
            ledger, reference_id="fixed-reference", budget=True,
            estimand_digest=digest,
        )
    with pytest.raises(ValueError, match="budget must be a finite real number"):
        validate_retention_ledger(
            ledger, reference_id="fixed-reference", budget=10**10000,
            estimand_digest=digest,
        )
    with pytest.raises(ValueError, match="reference_id is required"):
        validate_retention_ledger(
            ledger, reference_id="", budget=1.0, estimand_digest=digest,
        )


def test_retention_ledger_validation_rejects_tampered_remaining_budget():
    from rid.core.retention import validate_retention_ledger

    state = _append(
        {}, "candidate-remaining", 0.02, 0, 1,
        _hash("pred-state"), _hash("next-state"), _hash("sample-units"),
    )
    ledger = dict(state[LEDGER_KEY])
    ledger["remaining_budget"] = 0.07
    with pytest.raises(ValueError, match="remaining budget"):
        validate_retention_ledger(
            ledger,
            reference_id="fixed-old-task-reference",
            budget=0.08,
            estimand_digest=_hash("old-task-population-v1|metric=mse|protocol=v1"),
        )


def test_sqlite_commit_reconstructs_paired_losses_before_commit(tmp_path, monkeypatch):
    estimand = _hash("old-task-population-v1|metric=mse|protocol=v1")
    with SQLiteKnowledgeStore(tmp_path / "paired-storage-boundary.sqlite", {}) as store:
        rid = RIDFramework(
            {}, knowledge_store=store, confidence_method="hoeffding",
            future_gain_bounds=(0.0, 1.0), old_task_damage_bounds=(0.0, 0.2),
            retention_budget=0.1, cumulative_retention_budget=0.2,
            retention_reference_id="fixed-old-task-reference",
        )
        samples = _validation("storage-boundary", 0, estimand)
        original_apply = store.apply_sequential_transaction

        def tamper_derived_damage(*args, **kwargs):
            kwargs["old_task_damages"] = tuple(
                0.0 for _ in kwargs["old_task_damages"]
            )
            return original_apply(*args, **kwargs)

        monkeypatch.setattr(
            store, "apply_sequential_transaction", tamper_derived_damage
        )
        with pytest.raises(
            ValueError, match="storage-reconstructed paired losses"
        ):
            rid.evaluate_and_apply_sequential(
                Candidate("tampered-pair-damage", "tampered paired damage"),
                lambda _candidate: {
                    "future_gains": [0.95] * 30,
                    "old_task_damages": [0.001] * 30,
                },
                lambda _candidate: samples,
                evaluator_digest=_hash("frozen-evaluator-v1"),
                validation_source_id="storage-boundary-source",
                validation_unit_manifest={
                    "future_unit_ids": samples["future_unit_ids"],
                    "old_task_unit_ids": samples["old_task_unit_ids"],
                },
                retention_estimand_digest=estimand,
            )
        assert store.current.version == 0
        assert LEDGER_KEY not in store.current.state
