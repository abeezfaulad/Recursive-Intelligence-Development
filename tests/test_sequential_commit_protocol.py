import hashlib
import json
import math

import pytest

from rid import Candidate, RIDFramework, SQLiteKnowledgeStore
from rid.core.evaluation import evaluate_candidate


def _framework(store):
    return RIDFramework(
        {},
        knowledge_store=store,
        confidence_method="hoeffding",
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(0.0, 0.2),
        familywise_alpha=0.05,
        retention_budget=0.1,
    )


def _decision_config(**overrides):
    config = {
        "confidence_method": "hoeffding",
        "confidence_z": 1.645,
        "retention_weight": 1.0,
        "retention_budget": 0.1,
        "future_gain_bounds": (0.0, 1.0),
        "old_task_damage_bounds": (0.0, 0.2),
    }
    config.update(overrides)
    return config


def _discovery(_candidate):
    return {
        "future_gains": [0.95] * 30,
        "old_task_damages": [0.001] * 30,
    }


def _validation(prefix="round-one", gain=0.95):
    return {
        "future_gains": [gain] * 30,
        "old_task_damages": [0.001] * 30,
        "future_unit_ids": [f"{prefix}-future-{i}" for i in range(30)],
        "old_task_unit_ids": [f"{prefix}-retention-{i}" for i in range(30)],
    }


def _run(framework, candidate, validation, *, source="source-one"):
    return framework.evaluate_and_apply_sequential(
        candidate,
        _discovery,
        lambda _candidate: validation,
        evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
        validation_source_id=source,
        validation_unit_manifest={
            "future_unit_ids": validation["future_unit_ids"],
            "old_task_unit_ids": validation["old_task_unit_ids"],
        },
    )


def test_sequential_round_commits_state_and_validation_ledger_atomically(tmp_path):
    path = tmp_path / "sequential.sqlite"
    candidate = Candidate("sequential-commit", "commit under sequential coverage")
    with SQLiteKnowledgeStore(path, {"initial": True}) as store:
        run = _run(_framework(store), candidate, _validation())
        assert run.selected is not None
        assert run.committed_version == 1
        assert run.sequential_round_index == 1
        assert store.current.state["last_applied_candidate"] == candidate.candidate_id
        assert store.sequential_rounds[0]["status"] == "committed"
        assert len(store.sequential_units) == 60
        assert {item["round_index"] for item in store.sequential_units} == {1}
        assert store.sequential_rounds[0]["familywise_alpha"] == pytest.approx(0.05)
        assert store.sequential_rounds[0]["committed_version"] == 1
        assert store.verify_integrity()

    with SQLiteKnowledgeStore(path) as reopened:
        assert reopened.current.version == 1
        assert reopened.sequential_rounds[0]["status"] == "committed"
        assert len(reopened.sequential_units) == 60
        assert reopened.verify_integrity()


def test_alpha_allocation_is_durable_before_validation_callback(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "alpha-before-data.sqlite", {}) as store:
        framework = _framework(store)
        candidate = Candidate("alpha-frozen", "alpha frozen before validation")

        def validation(_candidate):
            round_record = store.sequential_rounds[0]
            assert round_record["status"] == "reserved"
            assert round_record["familywise_alpha"] == pytest.approx(0.05)
            assert round_record["per_claim_alpha"] == pytest.approx(0.05 / 4.0)
            assert store._db.execute(
                "SELECT protocol_version FROM sequential_rounds WHERE round_index=1"
            ).fetchone()[0] == 2
            return _validation("alpha")

        run = framework.evaluate_and_apply_sequential(
            candidate,
            _discovery,
            validation,
            evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
            validation_source_id="alpha-source",
            validation_unit_manifest={
                "future_unit_ids": _validation("alpha")["future_unit_ids"],
                "old_task_unit_ids": _validation("alpha")["old_task_unit_ids"],
            },
        )
        assert run.committed_version == 1


def test_familywise_alpha_is_immutable_across_sequential_rounds(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "fixed-family-alpha.sqlite", {}) as store:
        evaluator_digest = hashlib.sha256(b"fixed-evaluator").hexdigest()
        engine_config_digest = hashlib.sha256(b"fixed-engine-config").hexdigest()
        first = Candidate("alpha-round-one", "first family round")
        second = Candidate("alpha-round-two", "second family round")
        first_round = store.reserve_sequential_round(
            candidate_digest=RIDFramework._candidate_digest(first),
            evaluator_digest=evaluator_digest,
            engine_config_digest=engine_config_digest,
            validation_source_id="family-alpha-source-one",
            expected_version=0,
            decision_config=_decision_config(),
            sample_units=(
                ("family-alpha-one-future", "future_gain"),
                ("family-alpha-one-retention", "old_task_damage"),
            ),
        )
        store.record_sequential_alpha(first_round["round_index"], familywise_alpha=0.05)
        store.abstain_sequential_round(first_round["round_index"])
        second_round = store.reserve_sequential_round(
            candidate_digest=RIDFramework._candidate_digest(second),
            evaluator_digest=evaluator_digest,
            engine_config_digest=engine_config_digest,
            validation_source_id="family-alpha-source-two",
            expected_version=0,
            decision_config=_decision_config(),
            sample_units=(
                ("family-alpha-two-future", "future_gain"),
                ("family-alpha-two-retention", "old_task_damage"),
            ),
        )
        with pytest.raises(ValueError, match="immutable sequential family alpha"):
            store.record_sequential_alpha(second_round["round_index"], familywise_alpha=0.10)
        store.abstain_sequential_round(second_round["round_index"])
        assert [round_["familywise_alpha"] for round_ in store.sequential_rounds] == [
            pytest.approx(0.05),
            None,
        ]
        assert store.verify_integrity()


def test_evaluator_digest_is_strict_and_immutable_across_rounds(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "fixed-evaluator.sqlite", {}) as store:
        framework = _framework(store)
        _run(
            framework,
            Candidate("evaluator-round-one", "first evaluator round"),
            _validation("evaluator-one"),
            source="evaluator-source-one",
        )
        with pytest.raises(ValueError, match="immutable sequential evaluator identity"):
            framework.evaluate_and_apply_sequential(
                Candidate("evaluator-round-two", "second evaluator round"),
                _discovery,
                lambda _candidate: _validation("evaluator-two"),
                evaluator_digest=hashlib.sha256(b"different-evaluator").hexdigest(),
                validation_source_id="evaluator-source-two",
                validation_unit_manifest={
                    "future_unit_ids": _validation("evaluator-two")["future_unit_ids"],
                    "old_task_unit_ids": _validation("evaluator-two")["old_task_unit_ids"],
                },
            )
        assert len(store.sequential_rounds) == 1
        assert store.verify_integrity()

    with SQLiteKnowledgeStore(tmp_path / "strict-digest.sqlite", {}) as store:
        with pytest.raises(ValueError, match="lowercase hexadecimal"):
            _framework(store).evaluate_and_apply_sequential(
                Candidate("bad-prefix", "prefixed digest"),
                _discovery,
                lambda _candidate: _validation("bad-prefix"),
                evaluator_digest="0x" + "a" * 62,
                validation_source_id="bad-prefix-source",
                validation_unit_manifest={
                    "future_unit_ids": _validation("bad-prefix")["future_unit_ids"],
                    "old_task_unit_ids": _validation("bad-prefix")["old_task_unit_ids"],
                },
            )
        assert store.sequential_rounds == ()


def test_canonical_engine_configuration_is_frozen_across_rounds(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "frozen-engine-config.sqlite", {}) as store:
        framework = _framework(store)
        _run(
            framework,
            Candidate("engine-config-round-one", "first config round"),
            _validation("engine-config-one"),
            source="engine-config-source-one",
        )
        framework.retention_budget = 0.2
        with pytest.raises(ValueError, match="immutable sequential configuration"):
            _run(
                framework,
                Candidate("engine-config-round-two", "changed config round"),
                _validation("engine-config-two"),
                source="engine-config-source-two",
            )
        assert len(store.sequential_rounds) == 1
        assert store.verify_integrity()


def test_evaluator_configuration_cannot_change_after_round_reservation(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "config-change.sqlite", {}) as store:
        framework = _framework(store)

        def mutate_config(_candidate):
            framework.retention_budget = 0.2
            return _validation("config-change")

        with pytest.raises(RuntimeError, match="configuration changed"):
            framework.evaluate_and_apply_sequential(
                Candidate("config-change", "attempt config mutation"),
                _discovery,
                mutate_config,
                evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
                validation_source_id="config-source",
                validation_unit_manifest={
                    "future_unit_ids": _validation("config-change")["future_unit_ids"],
                    "old_task_unit_ids": _validation("config-change")["old_task_unit_ids"],
                },
            )
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert len(store.sequential_units) == 60


def test_failed_validation_abstains_but_consumes_round_source_and_units(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "abstain.sqlite", {}) as store:
        run = _run(
            _framework(store),
            Candidate("sequential-reject", "reject weak future gain"),
            _validation("weak", gain=0.2),
            source="weak-source",
        )
        assert run.selected is None
        assert run.committed_version is None
        assert run.sequential_round_index == 1
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert len(store.sequential_units) == 60


def test_validation_source_cannot_be_reused(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "source-replay.sqlite", {}) as store:
        framework = _framework(store)
        _run(framework, Candidate("first", "first"), _validation(), source="same-source")
        with pytest.raises(ValueError, match="already been consumed"):
            _run(
                framework,
                Candidate("second", "second"),
                _validation("second"),
                source="same-source",
            )
        assert [item["status"] for item in store.sequential_rounds] == ["committed"]


def test_sampling_units_cannot_be_reused_across_sources(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "unit-replay.sqlite", {}) as store:
        framework = _framework(store)
        _run(framework, Candidate("first-unit", "first"), _validation(), source="source-a")
        reused = _validation("new-source")
        reused["future_unit_ids"][0] = "round-one-future-0"
        with pytest.raises(ValueError, match="already been consumed"):
            _run(
                framework,
                Candidate("second-unit", "second"),
                reused,
                source="source-b",
            )
        assert store.current.version == 1
        assert [item["status"] for item in store.sequential_rounds] == ["committed"]


def test_callback_failure_consumes_reserved_round_and_source(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "callback-failure.sqlite", {}) as store:
        framework = _framework(store)
        candidate = Candidate("callback-failure", "callback failure")
        def fail(_candidate):
            raise RuntimeError("validation source unavailable")

        with pytest.raises(RuntimeError, match="source unavailable"):
            framework.evaluate_and_apply_sequential(
                candidate,
                _discovery,
                fail,
                evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
                validation_source_id="failed-source",
                validation_unit_manifest={
                    "future_unit_ids": _validation("failed")["future_unit_ids"],
                    "old_task_unit_ids": _validation("failed")["old_task_unit_ids"],
                },
            )
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert len(store.sequential_units) == 60
        with pytest.raises(ValueError, match="already been consumed"):
            framework.evaluate_and_apply_sequential(
                Candidate("retry", "retry"),
                _discovery,
                fail,
                evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
                validation_source_id="new-source-same-consumed-units",
                validation_unit_manifest={
                    "future_unit_ids": _validation("failed")["future_unit_ids"],
                    "old_task_unit_ids": _validation("failed")["old_task_unit_ids"],
                },
            )


def test_failed_sqlite_commit_abstains_and_keeps_validation_units_consumed(tmp_path):
    import sqlite3

    with SQLiteKnowledgeStore(tmp_path / "atomic-failure.sqlite", {}) as store:
        store._db.execute(
            """
            CREATE TRIGGER fail_sequential_commit
            BEFORE INSERT ON versions
            WHEN NEW.version = 1
            BEGIN
                SELECT RAISE(ABORT, 'injected sequential commit failure');
            END;
            """
        )
        framework = _framework(store)
        with pytest.raises(sqlite3.IntegrityError, match="injected sequential commit failure"):
            _run(
                framework,
                Candidate("atomic-failure", "atomic failure"),
                _validation("atomic"),
            )
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert len(store.sequential_units) == 60
        store._db.execute("DROP TRIGGER fail_sequential_commit")


def test_keyboard_interrupt_cannot_release_pre_reserved_validation_units(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "interrupt-reservation.sqlite", {}) as store:
        framework = _framework(store)
        manifest = _validation("interrupt")

        def interrupt(_candidate):
            raise KeyboardInterrupt()

        with pytest.raises(KeyboardInterrupt):
            framework.evaluate_and_apply_sequential(
                Candidate("interrupt-candidate", "interrupt validation"),
                _discovery,
                interrupt,
                evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
                validation_source_id="interrupt-source",
                validation_unit_manifest={
                    "future_unit_ids": manifest["future_unit_ids"],
                    "old_task_unit_ids": manifest["old_task_unit_ids"],
                },
            )
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert len(store.sequential_units) == 60
        with pytest.raises(ValueError, match="already been consumed"):
            framework.evaluate_and_apply_sequential(
                Candidate("interrupt-retry", "attempt reuse after interrupt"),
                _discovery,
                interrupt,
                evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
                validation_source_id="different-source-after-interrupt",
                validation_unit_manifest={
                    "future_unit_ids": manifest["future_unit_ids"],
                    "old_task_unit_ids": manifest["old_task_unit_ids"],
                },
            )


def test_validation_output_must_match_pre_reserved_unit_manifest(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "manifest-mismatch.sqlite", {}) as store:
        framework = _framework(store)
        manifest = _validation("declared")
        returned = _validation("returned")
        with pytest.raises(ValueError, match="differ from the pre-reserved manifest"):
            framework.evaluate_and_apply_sequential(
                Candidate("manifest-mismatch", "mismatched IDs"),
                _discovery,
                lambda _candidate: returned,
                evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
                validation_source_id="manifest-source",
                validation_unit_manifest={
                    "future_unit_ids": manifest["future_unit_ids"],
                    "old_task_unit_ids": manifest["old_task_unit_ids"],
                },
            )
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert len(store.sequential_units) == 60
        assert store.verify_integrity()


def test_store_rejects_candidate_changed_after_reservation(tmp_path):
    from rid.core.evaluation import evaluate_candidate

    with SQLiteKnowledgeStore(tmp_path / "candidate-freeze.sqlite", {}) as store:
        frozen = Candidate("frozen", "original candidate")
        changed = Candidate("changed", "different candidate")
        digest = RIDFramework._candidate_digest(frozen)
        evaluator_digest = hashlib.sha256(b"frozen-evaluator-v1").hexdigest()
        reservation = store.reserve_sequential_round(
            candidate_digest=digest,
            evaluator_digest=evaluator_digest,
            engine_config_digest=hashlib.sha256(b"engine-config").hexdigest(),
            validation_source_id="frozen-source",
            expected_version=0,
            decision_config=_decision_config(),
            sample_units=(
                ("frozen-future", "future_gain"),
                ("frozen-retention", "old_task_damage"),
            ),
        )
        store.record_sequential_alpha(
            reservation["round_index"], familywise_alpha=0.05
        )
        evaluation = evaluate_candidate(
            changed,
            [0.95] * 30,
            [0.001] * 30,
            confidence_method="hoeffding",
            confidence_alpha=reservation["round_index"] * 0.01,
            future_gain_bounds=(0.0, 1.0),
            old_task_damage_bounds=(0.0, 0.2),
        )
        with pytest.raises(ValueError, match="does not match the frozen candidate digest"):
            store.apply_sequential_transaction(
                reservation["round_index"],
                evaluation,
                lambda _state, _version: {"committed": True},
                candidate_digest=digest,
                evaluator_digest=evaluator_digest,
                engine_config_digest=hashlib.sha256(b"engine-config").hexdigest(),
                sample_units=(
                    ("frozen-future", "future_gain"),
                    ("frozen-retention", "old_task_damage"),
                ),
                future_gains=[0.95] * 30,
                old_task_damages=[0.001] * 30,
                retention_weight=1.0,
                retention_budget=0.1,
                confidence_z=1.645,
                future_gain_bounds=(0.0, 1.0),
                old_task_damage_bounds=(0.0, 0.2),
            )
        store.abstain_sequential_round(reservation["round_index"])
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"


def test_store_recomputes_acceptance_instead_of_trusting_forged_evaluation(tmp_path):
    from rid.core.evaluation import evaluate_candidate

    with SQLiteKnowledgeStore(tmp_path / "forged-evaluation.sqlite", {}) as store:
        candidate = Candidate("forged-acceptance", "must fail recomputed gate")
        units = tuple(
            (f"forged-future-{i}", "future_gain") for i in range(30)
        ) + tuple(
            (f"forged-retention-{i}", "old_task_damage") for i in range(30)
        )
        digest = RIDFramework._candidate_digest(candidate)
        evaluator_digest = hashlib.sha256(b"frozen-evaluator-v1").hexdigest()
        engine_config_digest = hashlib.sha256(b"engine-config").hexdigest()
        reservation = store.reserve_sequential_round(
            candidate_digest=digest,
            evaluator_digest=evaluator_digest,
            engine_config_digest=engine_config_digest,
            validation_source_id="forged-source",
            expected_version=0,
            sample_units=units,
            decision_config=_decision_config(),
        )
        allocation = store.record_sequential_alpha(
            reservation["round_index"], familywise_alpha=0.05
        )
        approved_gains = [0.95] * 30
        damages = [0.001] * 30
        approved_evaluation = evaluate_candidate(
            candidate,
            approved_gains,
            damages,
            confidence_method="hoeffding",
            confidence_alpha=allocation["per_claim_alpha"],
            future_gain_bounds=(0.0, 1.0),
            old_task_damage_bounds=(0.0, 0.2),
        )
        assert approved_evaluation.accepted
        substituted_gains = [0.20] * 30
        with pytest.raises(ValueError, match="recomputed validation evidence fails"):
            store.apply_sequential_transaction(
                reservation["round_index"],
                approved_evaluation,
                lambda _state, _version: {"forged_commit": True},
                candidate_digest=digest,
                evaluator_digest=evaluator_digest,
                engine_config_digest=engine_config_digest,
                sample_units=units,
                future_gains=substituted_gains,
                old_task_damages=damages,
                retention_weight=1.0,
                retention_budget=0.1,
                confidence_z=1.645,
                future_gain_bounds=(0.0, 1.0),
                old_task_damage_bounds=(0.0, 0.2),
            )
        store.abstain_sequential_round(reservation["round_index"])
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert len(store.sequential_units) == 60



@pytest.mark.parametrize(
    ("field", "substituted"),
    [
        ("confidence_z", 1.7),
        ("retention_weight", 0.5),
        ("retention_budget", 0.2),
        ("future_gain_bounds", (0.0, 2.0)),
        ("old_task_damage_bounds", (0.0, 0.3)),
    ],
)
def test_store_rejects_each_decision_parameter_substitution_after_reservation(
    tmp_path, field, substituted
):
    from rid.core.evaluation import evaluate_candidate

    with SQLiteKnowledgeStore(tmp_path / f"decision-config-{field}.sqlite", {}) as store:
        candidate = Candidate("decision-config-freeze", "gate config must remain frozen")
        units = tuple(
            (f"decision-future-{i}", "future_gain") for i in range(30)
        ) + tuple(
            (f"decision-retention-{i}", "old_task_damage") for i in range(30)
        )
        digest = RIDFramework._candidate_digest(candidate)
        evaluator_digest = hashlib.sha256(b"frozen-evaluator-v1").hexdigest()
        engine_config_digest = hashlib.sha256(b"engine-config").hexdigest()
        reservation = store.reserve_sequential_round(
            candidate_digest=digest,
            evaluator_digest=evaluator_digest,
            engine_config_digest=engine_config_digest,
            validation_source_id=f"decision-config-source-{field}",
            expected_version=0,
            sample_units=units,
            decision_config=_decision_config(),
        )
        allocation = store.record_sequential_alpha(
            reservation["round_index"], familywise_alpha=0.05
        )
        gains = [0.95] * 30
        damages = [0.001] * 30
        commit_parameters = {
            "retention_weight": 1.0,
            "retention_budget": 0.1,
            "confidence_z": 1.645,
            "future_gain_bounds": (0.0, 1.0),
            "old_task_damage_bounds": (0.0, 0.2),
        }
        commit_parameters[field] = substituted
        # Construct a fully valid evaluation under the substituted gate so
        # the test reaches the durable reservation-binding check itself.
        evaluation_parameters = dict(commit_parameters)
        evaluation = evaluate_candidate(
            candidate,
            gains,
            damages,
            confidence_method="hoeffding",
            confidence_alpha=allocation["per_claim_alpha"],
            **evaluation_parameters,
        )
        assert evaluation.accepted
        with pytest.raises(ValueError, match="decision configuration does not match"):
            store.apply_sequential_transaction(
                reservation["round_index"],
                evaluation,
                lambda _state, _version: {"must_not_commit": True},
                candidate_digest=digest,
                evaluator_digest=evaluator_digest,
                engine_config_digest=engine_config_digest,
                sample_units=units,
                future_gains=gains,
                old_task_damages=damages,
                **commit_parameters,
            )
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "reserved"
        store.abstain_sequential_round(reservation["round_index"])
        assert store.verify_integrity()


def test_decision_configuration_persists_and_is_audited_after_reopen(tmp_path):
    database = tmp_path / "decision-config-reopen.sqlite"
    candidate = Candidate("decision-config-reopen", "persist frozen gate")
    units = tuple(
        (f"reopen-future-{i}", "future_gain") for i in range(2)
    ) + tuple(
        (f"reopen-retention-{i}", "old_task_damage") for i in range(2)
    )
    with SQLiteKnowledgeStore(database, {}) as store:
        reservation = store.reserve_sequential_round(
            candidate_digest=RIDFramework._candidate_digest(candidate),
            evaluator_digest=hashlib.sha256(b"reopen-evaluator").hexdigest(),
            engine_config_digest=hashlib.sha256(b"reopen-engine").hexdigest(),
            validation_source_id="reopen-source",
            expected_version=0,
            sample_units=units,
            decision_config=_decision_config(),
        )
        round_index = reservation["round_index"]
        assert store.verify_integrity()

    with SQLiteKnowledgeStore(database, {}) as reopened:
        assert reopened.verify_integrity()
        digest = reopened._db.execute(
            "SELECT value FROM metadata WHERE key=?",
            (f"sequential_decision_config:{round_index}",),
        ).fetchone()
        payload = reopened._db.execute(
            "SELECT value FROM metadata WHERE key=?",
            (f"sequential_decision_config_payload:{round_index}",),
        ).fetchone()
        assert digest is not None and payload is not None
        assert reopened.sequential_rounds[0]["status"] == "reserved"


@pytest.mark.parametrize(
    "corruption",
    ["missing_digest", "malformed_digest", "mismatch", "missing_payload", "malformed_payload", "duplicate_keys", "conflicting_duplicate_keys", "noncanonical_whitespace", "noncanonical_key_order"],
)
def test_integrity_audit_rejects_corrupt_decision_configuration_metadata(
    tmp_path, corruption
):
    database = tmp_path / f"decision-config-corrupt-{corruption}.sqlite"
    candidate = Candidate("decision-config-corrupt", "audit corrupt metadata")
    units = (
        ("corrupt-future-1", "future_gain"),
        ("corrupt-future-2", "future_gain"),
        ("corrupt-old-1", "old_task_damage"),
        ("corrupt-old-2", "old_task_damage"),
    )
    with SQLiteKnowledgeStore(database, {}) as store:
        reservation = store.reserve_sequential_round(
            candidate_digest=RIDFramework._candidate_digest(candidate),
            evaluator_digest=hashlib.sha256(b"corrupt-evaluator").hexdigest(),
            engine_config_digest=hashlib.sha256(b"corrupt-engine").hexdigest(),
            validation_source_id="corrupt-source",
            expected_version=0,
            sample_units=units,
            decision_config=_decision_config(),
        )
        key = f"sequential_decision_config:{reservation['round_index']}"
        if corruption == "missing_digest":
            store._db.execute("DELETE FROM metadata WHERE key=?", (key,))
        elif corruption == "malformed_digest":
            store._db.execute("UPDATE metadata SET value='not-a-digest' WHERE key=?", (key,))
        elif corruption == "mismatch":
            store._db.execute("UPDATE metadata SET value=? WHERE key=?", ("0" * 64, key))
        elif corruption == "missing_payload":
            store._db.execute(
                "DELETE FROM metadata WHERE key=?",
                (f"sequential_decision_config_payload:{reservation['round_index']}",),
            )
        elif corruption == "malformed_payload":
            store._db.execute(
                "UPDATE metadata SET value='not-json' WHERE key=?",
                (f"sequential_decision_config_payload:{reservation['round_index']}",),
            )
        else:
            payload_key = f"sequential_decision_config_payload:{reservation['round_index']}"
            original = store._db.execute(
                "SELECT value FROM metadata WHERE key=?", (payload_key,)
            ).fetchone()[0]
            if corruption == "duplicate_keys":
                corrupted = original.replace(
                    '"confidence_method":"hoeffding"',
                    '"confidence_method":"hoeffding","confidence_method":"hoeffding"',
                    1,
                )
            elif corruption == "conflicting_duplicate_keys":
                corrupted = original.replace(
                    '"confidence_method":"hoeffding"',
                    '"confidence_method":"unsupported","confidence_method":"hoeffding"',
                    1,
                )
            elif corruption == "noncanonical_whitespace":
                corrupted = original.replace(",", ", ", 1)
            else:
                parsed = json.loads(original)
                corrupted = json.dumps(
                    dict(reversed(list(parsed.items()))),
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            store._db.execute(
                "UPDATE metadata SET value=? WHERE key=?", (corrupted, payload_key)
            )
        with pytest.raises(RuntimeError, match="decision configuration"):
            store.verify_integrity()


def test_zero_width_outcome_bounds_are_valid_for_sequential_configuration():
    from rid.core.evaluation import evaluate_candidate

    config = _decision_config(
        future_gain_bounds=(0.5, 0.5),
        old_task_damage_bounds=(0.0, 0.0),
    )
    digest = SQLiteKnowledgeStore._sequential_decision_config_digest(config)
    assert len(digest) == 64
    result = evaluate_candidate(
        Candidate("constant-range", "zero-width bounded outcomes"),
        [0.5, 0.5],
        [0.0, 0.0],
        confidence_method="hoeffding",
        confidence_z=config["confidence_z"],
        retention_weight=config["retention_weight"],
        retention_budget=config["retention_budget"],
        confidence_alpha=0.05,
        future_gain_bounds=config["future_gain_bounds"],
        old_task_damage_bounds=config["old_task_damage_bounds"],
    )
    assert result.accepted


def test_legacy_sequential_round_is_explicitly_supported_without_decision_metadata(tmp_path):
    database = tmp_path / "legacy-sequential-protocol.sqlite"
    candidate = Candidate("legacy-round", "legacy protocol compatibility")
    units = (
        ("legacy-future-1", "future_gain"),
        ("legacy-future-2", "future_gain"),
        ("legacy-old-1", "old_task_damage"),
        ("legacy-old-2", "old_task_damage"),
    )
    with SQLiteKnowledgeStore(database, {}) as store:
        reservation = store.reserve_sequential_round(
            candidate_digest=RIDFramework._candidate_digest(candidate),
            evaluator_digest=hashlib.sha256(b"legacy-evaluator").hexdigest(),
            engine_config_digest=hashlib.sha256(b"legacy-engine").hexdigest(),
            validation_source_id="legacy-source",
            expected_version=0,
            sample_units=units,
            decision_config=_decision_config(),
        )
        round_index = reservation["round_index"]
        # Simulate the pre-v1 table schema: reopening must add the protocol
        # column with legacy-v0 as its explicit default.
        store._db.execute("ALTER TABLE sequential_rounds DROP COLUMN protocol_version")
        store._db.execute(
            "DELETE FROM metadata WHERE key IN (?, ?)",
            (
                f"sequential_decision_config:{round_index}",
                f"sequential_decision_config_payload:{round_index}",
            ),
        )

    with SQLiteKnowledgeStore(database, {}) as reopened:
        assert reopened.verify_integrity()
        assert reopened.sequential_rounds[0]["round_index"] == round_index

def test_in_memory_and_sqlite_stores_reject_forged_accepted_evaluations(tmp_path):
    from dataclasses import replace
    from rid.core.evaluation import evaluate_candidate
    from rid.lkr.store import VersionedKnowledgeStore

    candidate = Candidate("forged-store-evaluation", "forged store commit")
    valid = evaluate_candidate(
        candidate,
        [0.95] * 30,
        [0.001] * 30,
        confidence_method="hoeffding",
        confidence_alpha=0.05,
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(0.0, 0.2),
    )
    forged = replace(
        valid,
        future_gain_lcb=-99.0,
        conservative_net_gain=-100.0,
        accepted=True,
        reasons=(),
    )

    memory = VersionedKnowledgeStore({"initial": True})
    with pytest.raises(ValueError, match="not issued by evaluate_candidate"):
        memory.apply(forged, {"forged": True})
    assert memory.current.version == 0

    with SQLiteKnowledgeStore(tmp_path / "forged-standard-commit.sqlite", {}) as store:
        with pytest.raises(ValueError, match="not issued by evaluate_candidate"):
            store.apply(forged, {"forged": True})
        assert store.current.version == 0


def test_sequential_api_requires_durable_store_and_sha256_digests(tmp_path):
    in_memory = RIDFramework(
        {},
        confidence_method="hoeffding",
        future_gain_bounds=(0.0, 1.0),
        old_task_damage_bounds=(0.0, 0.2),
    )
    with pytest.raises(TypeError, match="durable SQLiteKnowledgeStore"):
        in_memory.evaluate_and_apply_sequential(
            Candidate("memory", "memory"),
            _discovery,
            lambda _candidate: _validation(),
            evaluator_digest="a" * 64,
            validation_source_id="memory-source",
            validation_unit_manifest={
                "future_unit_ids": _validation("memory")["future_unit_ids"],
                "old_task_unit_ids": _validation("memory")["old_task_unit_ids"],
            },
        )

    with SQLiteKnowledgeStore(tmp_path / "digest.sqlite", {}) as store:
        with pytest.raises(ValueError, match="SHA-256"):
            _framework(store).evaluate_and_apply_sequential(
                Candidate("bad-digest", "bad digest"),
                _discovery,
                lambda _candidate: _validation(),
                evaluator_digest="not-a-digest",
                validation_source_id="digest-source",
                validation_unit_manifest={
                    "future_unit_ids": _validation("digest")["future_unit_ids"],
                    "old_task_unit_ids": _validation("digest")["old_task_unit_ids"],
                },
            )
        assert store.sequential_rounds == ()


def _sequential_digest_for_callbacks(discovery, validation, transform=None):
    return RIDFramework._sequential_configuration_digest({
        "confidence_method": "hoeffding",
        "familywise_alpha": 0.05,
        "future_gain_bounds": (0.0, 1.0),
        "old_task_damage_bounds": (0.0, 0.2),
        "confidence_z": 1.645,
        "retention_weight": 1.0,
        "retention_budget": 0.1,
        "cumulative_retention_budget": None,
        "retention_reference_id": None,
        "candidate_commit_transform": transform,
        "discovery_evaluator": discovery,
        "validation_evaluator": validation,
    })


def test_sequential_callback_fingerprint_covers_nested_code_and_defaults():
    def nested_v1(candidate):
        return (lambda value: value + 1)(candidate)

    def nested_v2(candidate):
        return (lambda value: value + 2)(candidate)

    # Equalize the outer callable identity so this assertion exercises the
    # recursively fingerprinted nested code object rather than its name.
    nested_v2.__qualname__ = nested_v1.__qualname__
    assert _sequential_digest_for_callbacks(nested_v1, _validation) != (
        _sequential_digest_for_callbacks(nested_v2, _validation)
    )

    def positional_default(candidate, offset=1):
        return candidate + offset

    def keyword_default(candidate, *, offset=1):
        return candidate + offset

    def positional_default_changed(candidate, offset=2):
        return candidate + offset

    def keyword_default_changed(candidate, *, offset=2):
        return candidate + offset

    positional_default_changed.__qualname__ = positional_default.__qualname__
    keyword_default_changed.__qualname__ = keyword_default.__qualname__
    assert _sequential_digest_for_callbacks(positional_default, _validation) != (
        _sequential_digest_for_callbacks(positional_default_changed, _validation)
    )
    assert _sequential_digest_for_callbacks(keyword_default, _validation) != (
        _sequential_digest_for_callbacks(keyword_default_changed, _validation)
    )


def test_sequential_callback_fingerprint_covers_partials_and_callable_instances():
    from functools import partial

    def evaluator(candidate, scale=1):
        return candidate * scale

    class StatefulEvaluator:
        def __init__(self, offset):
            self.offset = offset

        def __call__(self, candidate):
            return candidate + self.offset

    assert _sequential_digest_for_callbacks(
        partial(evaluator, scale=2), _validation
    ) != _sequential_digest_for_callbacks(
        partial(evaluator, scale=3), _validation
    )
    assert _sequential_digest_for_callbacks(
        StatefulEvaluator(1), _validation
    ) != _sequential_digest_for_callbacks(
        StatefulEvaluator(2), _validation
    )


@pytest.mark.parametrize("bad_collection", ["abcd", b"abcd", {"unit-a": True}])
@pytest.mark.parametrize("field", ["future_unit_ids", "old_task_unit_ids"])
def test_sequential_manifest_rejects_non_collection_unit_inputs(bad_collection, field):
    manifest = {
        "future_unit_ids": ["future-1", "future-2"],
        "old_task_unit_ids": ["old-1", "old-2"],
    }
    manifest[field] = bad_collection
    with pytest.raises(ValueError, match="explicit collection"):
        RIDFramework._sequential_unit_manifest(manifest)


def test_sequential_ids_are_unicode_normalized_and_casefolded(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "canonical-identifiers.sqlite", {}) as store:
        framework = _framework(store)
        first = _validation("canonical")
        first["future_unit_ids"][0] = "Caf\u00e9-Unit"
        first["old_task_unit_ids"][0] = "Old-Unit"
        _run(framework, Candidate("canonical-first", "first"), first, source="Study-Source")
        second = _validation("canonical-second")
        second["future_unit_ids"][0] = " Cafe\u0301-Unit "
        second["old_task_unit_ids"][0] = " old-unit "
        with pytest.raises(ValueError, match="already been consumed"):
            _run(
                framework,
                Candidate("canonical-second", "second"),
                second,
                source=" study-source ",
            )
        assert len(store.sequential_rounds) == 1


def _create_pre_canonical_ledger(path, source_ids, unit_records):
    """Create a database using the legacy raw-string uniqueness schema."""
    import sqlite3

    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executescript(
            """
            CREATE TABLE versions(
                version INTEGER PRIMARY KEY,
                parent_version INTEGER,
                change_id TEXT NOT NULL,
                state_json TEXT NOT NULL,
                checksum TEXT NOT NULL
            );
            CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE sequential_rounds(
                round_index INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_digest TEXT NOT NULL,
                evaluator_digest TEXT NOT NULL,
                validation_source_id TEXT NOT NULL UNIQUE,
                expected_version INTEGER NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('reserved','committed','abstained'))
            );
            CREATE TABLE sequential_units(
                unit_id TEXT PRIMARY KEY,
                round_index INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('future_gain','old_task_damage')),
                FOREIGN KEY(round_index) REFERENCES sequential_rounds(round_index)
            );
            """
        )
        state_payload = "{}"
        state_digest = hashlib.sha256(state_payload.encode("utf-8")).hexdigest()
        frozen_digest = hashlib.sha256(b"legacy-frozen-config").hexdigest()
        evaluator_digest = hashlib.sha256(b"legacy-evaluator").hexdigest()
        connection.execute(
            "INSERT INTO versions VALUES(0,NULL,'initial',?,?)",
            (state_payload, state_digest),
        )
        connection.executemany(
            "INSERT INTO metadata(key,value) VALUES(?,?)",
            (
                ("current_version", "0"),
                ("sequential_engine_config_digest", frozen_digest),
            ),
        )
        for round_index, source_id in enumerate(source_ids, start=1):
            connection.execute(
                """INSERT INTO sequential_rounds
                   (round_index,candidate_digest,evaluator_digest,
                    validation_source_id,expected_version,status)
                   VALUES(?,?,?,?,0,'abstained')""",
                (
                    round_index,
                    hashlib.sha256(f"candidate-{round_index}".encode()).hexdigest(),
                    evaluator_digest,
                    source_id,
                ),
            )
        connection.executemany(
            "INSERT INTO sequential_units(unit_id,round_index,role) VALUES(?,?,?)",
            [
                (unit_id, round_index, "future_gain" if i % 2 == 0 else "old_task_damage")
                for i, (unit_id, round_index) in enumerate(unit_records)
            ],
        )
        connection.commit()
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("source_ids", "unit_records"),
    [
        (["Study-Source", "study-source"], []),
        (["Café-Source", "Cafe\u0301-Source"], []),
        (
            ["legacy-source-a", "legacy-source-b"],
            [("Café-Unit", 1), ("Cafe\u0301-Unit", 2)],
        ),
        (
            ["legacy-source-a", "legacy-source-b"],
            [("Study-Unit", 1), ("study-unit", 2)],
        ),
    ],
)
def test_legacy_canonical_identifier_collisions_fail_closed_and_rollback(
    tmp_path, source_ids, unit_records
):
    import sqlite3

    database = tmp_path / "legacy-identifier-collision.sqlite"
    _create_pre_canonical_ledger(database, source_ids, unit_records)

    with pytest.raises(RuntimeError, match="canonical identifier collision"):
        SQLiteKnowledgeStore(database)

    # The migration's DDL and backfill are one transaction: a rejected
    # migration must leave the original legacy schema and records untouched.
    with sqlite3.connect(database) as connection:
        source_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(sequential_rounds)")
        }
        unit_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(sequential_units)")
        }
        assert "validation_source_key" not in source_columns
        assert "unit_key" not in unit_columns
        assert connection.execute(
            "SELECT validation_source_id FROM sequential_rounds ORDER BY round_index"
        ).fetchall() == [(value,) for value in source_ids]


def test_legacy_identifier_migration_preserves_history_and_blocks_canonical_replay(
    tmp_path,
):
    database = tmp_path / "legacy-identifier-upgrade.sqlite"
    _create_pre_canonical_ledger(
        database,
        ["Study-Source"],
        [("Café-Unit", 1), ("Legacy-Old-Unit", 1)],
    )

    with SQLiteKnowledgeStore(database) as store:
        assert store.verify_integrity()
        # Keep the original historical identifiers for auditability.
        assert store._db.execute(
            "SELECT validation_source_id FROM sequential_rounds"
        ).fetchone() == ("Study-Source",)
        assert store._db.execute(
            "SELECT unit_id FROM sequential_units WHERE unit_key='café-unit'"
        ).fetchone() == ("Café-Unit",)
        assert store._db.execute(
            "SELECT validation_source_key FROM sequential_rounds"
        ).fetchone() == ("study-source",)

        digest = hashlib.sha256(b"legacy-evaluator").hexdigest()
        engine_digest = hashlib.sha256(b"legacy-frozen-config").hexdigest()
        candidate_digest = hashlib.sha256(b"new-candidate").hexdigest()

        with pytest.raises(ValueError, match="already been consumed"):
            store.reserve_sequential_round(
                candidate_digest=candidate_digest,
                evaluator_digest=digest,
                engine_config_digest=engine_digest,
                validation_source_id=" study-source ",
                expected_version=0,
                sample_units=(
                    ("fresh-future-source-check", "future_gain"),
                    ("fresh-old-source-check", "old_task_damage"),
                ),
                decision_config=_decision_config(),
            )

        with pytest.raises(ValueError, match="cannot mix legacy sequential alpha-spending protocols"):
            store.reserve_sequential_round(
                candidate_digest=candidate_digest,
                evaluator_digest=digest,
                engine_config_digest=engine_digest,
                validation_source_id="new-source",
                expected_version=0,
                sample_units=(
                    ("fresh-future-protocol-check", "future_gain"),
                    ("fresh-old-protocol-check", "old_task_damage"),
                ),
                decision_config=_decision_config(),
            )

        assert store.sequential_rounds[0]["validation_source_id"] == "Study-Source"
        assert store.verify_integrity()

def test_sequential_commit_rejects_corrupted_persisted_decision_payload(tmp_path):
    database = tmp_path / "corrupted-decision-payload.sqlite"
    validation = _validation("payload-corruption")
    with SQLiteKnowledgeStore(database, {}) as store:
        framework = _framework(store)
        original_payload = {}

        def corrupt_after_reservation(_candidate):
            key = "sequential_decision_config_payload:1"
            original_payload["value"] = store._db.execute(
                "SELECT value FROM metadata WHERE key=?", (key,)
            ).fetchone()[0]
            # Preserve the frozen digest but make the persisted bytes non-canonical.
            store._db.execute(
                "UPDATE metadata SET value=? WHERE key=?",
                (original_payload["value"] + " ", key),
            )
            return validation

        with pytest.raises(RuntimeError, match="decision configuration"):
            framework.evaluate_and_apply_sequential(
                Candidate("payload-corruption", "reject corrupted durable config"),
                _discovery,
                corrupt_after_reservation,
                evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
                validation_source_id="payload-corruption-source",
                validation_unit_manifest={
                    "future_unit_ids": validation["future_unit_ids"],
                    "old_task_unit_ids": validation["old_task_unit_ids"],
                },
            )

        assert store.current.version == 0
        assert store._db.execute("SELECT COUNT(*) FROM versions").fetchone()[0] == 1
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert store.sequential_rounds[0]["committed_version"] is None

        # Restore the test-only corruption so the database can be integrity-checked.
        store._db.execute(
            "UPDATE metadata SET value=? WHERE key=?",
            (original_payload["value"], "sequential_decision_config_payload:1"),
        )
        assert store.verify_integrity()



def test_sequential_per_task_retention_is_rejected_before_reservation_or_validation(tmp_path):
    with SQLiteKnowledgeStore(tmp_path / "sequential-per-task-excluded.sqlite", {}) as store:
        framework = RIDFramework(
            {},
            knowledge_store=store,
            confidence_method="hoeffding",
            future_gain_bounds=(0.0, 1.0),
            old_task_damage_bounds=(0.0, 0.2),
            familywise_alpha=0.05,
            retention_budget=0.1,
            per_task_retention_budgets={"protected-task": 0.05},
        )
        calls = {"discovery": 0, "validation": 0}

        def discovery(_candidate):
            calls["discovery"] += 1
            return _discovery(_candidate)

        def validation(_candidate):
            calls["validation"] += 1
            return _validation("must-not-run")

        manifest = _validation("must-not-reserve")
        with pytest.raises(
            ValueError,
            match="sequential per-task retention is not yet supported",
        ):
            framework.evaluate_and_apply_sequential(
                Candidate("sequential-per-task-excluded", "must fail closed"),
                discovery,
                validation,
                evaluator_digest=hashlib.sha256(b"frozen-evaluator-v1").hexdigest(),
                validation_source_id="sequential-per-task-excluded-source",
                validation_unit_manifest={
                    "future_unit_ids": manifest["future_unit_ids"],
                    "old_task_unit_ids": manifest["old_task_unit_ids"],
                },
            )

        assert calls == {"discovery": 0, "validation": 0}
        assert store.sequential_rounds == ()
        assert store.sequential_units == ()
        assert store.current.version == 0
        assert store.verify_integrity()


@pytest.mark.parametrize(
    "field, value",
    [
        ("confidence_z", 10**10000),
        ("retention_budget", 10**10000),
        ("future_gain_bounds", (10**10000, 1.0)),
    ],
    ids=["confidence-z", "retention-budget", "future-gain-bound"],
)
def test_sequential_decision_config_normalizes_oversized_integer_inputs(field, value):
    configuration = _decision_config(**{field: value})
    with pytest.raises(ValueError, match="representable as a finite real number"):
        SQLiteKnowledgeStore._sequential_decision_config_payload(configuration)



def _ordinary_round_one_damage_boundary():
    # The old float path rounds this radius one ULP below the directed result
    # for the same represented alpha, range, and sample count.
    return math.sqrt(-math.log(0.05 / 4.0) / (2.0 * 2))


def _rounding_boundary_decision_config(budget):
    return {
        "confidence_method": "hoeffding",
        "confidence_z": 1.645,
        "retention_weight": 0.0,
        "retention_budget": budget,
        "future_gain_bounds": (0.99, 1.0),
        "old_task_damage_bounds": (0.0, 1.0),
    }


def test_sequential_candidate_gate_uses_outward_rounded_bounds_end_to_end(tmp_path):
    budget = _ordinary_round_one_damage_boundary()
    candidate = Candidate("rounding-boundary", "reject inward-rounded damage UCB")
    gains = [1.0, 1.0]
    damages = [0.0, 0.0]

    # Reproduce the formerly-authorizing path: the ordinary float UCB equals
    # the budget, so the old comparison (UCB > budget) accepts.
    ordinary = evaluate_candidate(
        candidate,
        gains,
        damages,
        retention_weight=0.0,
        retention_budget=budget,
        confidence_method="hoeffding",
        confidence_alpha=0.05 / 4.0,
        future_gain_bounds=(0.99, 1.0),
        old_task_damage_bounds=(0.0, 1.0),
    )
    assert ordinary.accepted
    assert ordinary.old_task_damage_ucb == budget

    # The sequential evaluator recomputes the claim alpha from the exact
    # rational alpha-spending allocation and rounds the UCB outward.
    from rid.core.sequential import sequential_hoeffding_bounds

    reference = sequential_hoeffding_bounds(
        gains,
        damages,
        round_index=1,
        familywise_alpha=0.05,
        future_gain_bounds=(0.99, 1.0),
        old_task_damage_bounds=(0.0, 1.0),
    )
    conservative = evaluate_candidate(
        candidate,
        gains,
        damages,
        retention_weight=0.0,
        retention_budget=budget,
        confidence_method="hoeffding",
        confidence_alpha=reference["per_claim_alpha"],
        future_gain_bounds=(0.99, 1.0),
        old_task_damage_bounds=(0.0, 1.0),
        sequential_round_index=1,
        familywise_alpha=0.05,
    )
    assert conservative.future_gain_lcb == reference["future_gain_lcb"]
    assert conservative.old_task_damage_ucb == reference["old_task_damage_ucb"]
    assert conservative.old_task_damage_ucb > budget
    assert not conservative.accepted
    assert "retention_budget_exceeded" in conservative.reasons

    # Exercise the complete engine path, including reservation before the
    # validation callback. The candidate must abstain rather than commit.
    validation = {
        "future_gains": gains,
        "old_task_damages": damages,
        "future_unit_ids": ["rounding-future-0", "rounding-future-1"],
        "old_task_unit_ids": ["rounding-old-0", "rounding-old-1"],
    }

    def discovery(_candidate):
        return {
            "future_gains": [1.0] * 30,
            "old_task_damages": [0.0] * 30,
        }

    with SQLiteKnowledgeStore(tmp_path / "rounding-engine.sqlite", {}) as store:
        framework = RIDFramework(
            {},
            knowledge_store=store,
            confidence_method="hoeffding",
            future_gain_bounds=(0.99, 1.0),
            old_task_damage_bounds=(0.0, 1.0),
            familywise_alpha=0.05,
            retention_weight=0.0,
            retention_budget=budget,
        )
        run = framework.evaluate_and_apply_sequential(
            candidate,
            discovery,
            lambda _candidate: validation,
            evaluator_digest=hashlib.sha256(b"rounding-evaluator").hexdigest(),
            validation_source_id="rounding-engine-source",
            validation_unit_manifest={
                "future_unit_ids": validation["future_unit_ids"],
                "old_task_unit_ids": validation["old_task_unit_ids"],
            },
        )
        assert run.selected is None
        assert run.committed_version is None
        assert run.sequential_round_index == 1
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert store.verify_integrity()


def test_sqlite_commit_recomputes_conservative_bounds_against_ordinary_float_evaluation(
    tmp_path,
):
    budget = _ordinary_round_one_damage_boundary()
    candidate = Candidate("sqlite-rounding-boundary", "reject forged inward-rounded result")
    gains = [1.0, 1.0]
    damages = [0.0, 0.0]
    decision_config = _rounding_boundary_decision_config(budget)
    candidate_digest = RIDFramework._candidate_digest(candidate)
    evaluator_digest = hashlib.sha256(b"sqlite-rounding-evaluator").hexdigest()
    engine_config_digest = hashlib.sha256(b"sqlite-rounding-engine-config").hexdigest()
    sample_units = (
        ("sqlite-rounding-future-0", "future_gain"),
        ("sqlite-rounding-future-1", "future_gain"),
        ("sqlite-rounding-old-0", "old_task_damage"),
        ("sqlite-rounding-old-1", "old_task_damage"),
    )

    with SQLiteKnowledgeStore(tmp_path / "rounding-sqlite.sqlite", {}) as store:
        reservation = store.reserve_sequential_round(
            candidate_digest=candidate_digest,
            evaluator_digest=evaluator_digest,
            engine_config_digest=engine_config_digest,
            validation_source_id="sqlite-rounding-source",
            expected_version=0,
            sample_units=sample_units,
            decision_config=decision_config,
        )
        round_index = reservation["round_index"]
        allocation = store.record_sequential_alpha(
            round_index, familywise_alpha=0.05
        )

        # A caller supplying the old ordinary-float result would have passed
        # the former storage recomputation, since its UCB equals the budget.
        forged = evaluate_candidate(
            candidate,
            gains,
            damages,
            retention_weight=0.0,
            retention_budget=budget,
            confidence_method="hoeffding",
            confidence_alpha=allocation["per_claim_alpha"],
            future_gain_bounds=(0.99, 1.0),
            old_task_damage_bounds=(0.0, 1.0),
        )
        assert forged.accepted
        assert forged.old_task_damage_ucb == budget

        with pytest.raises(
            ValueError,
            match="recomputed validation evidence fails the sequential commit gates",
        ):
            store.apply_sequential_transaction(
                round_index,
                forged,
                lambda _state, _next_version: {"last_applied_candidate": candidate.candidate_id},
                candidate_digest=candidate_digest,
                evaluator_digest=evaluator_digest,
                engine_config_digest=engine_config_digest,
                sample_units=sample_units,
                future_gains=gains,
                old_task_damages=damages,
                retention_weight=0.0,
                retention_budget=budget,
                confidence_z=1.645,
                future_gain_bounds=(0.99, 1.0),
                old_task_damage_bounds=(0.0, 1.0),
            )

        # The failed transaction rolls back; explicitly finalize as abstained
        # while retaining the pre-reserved source and unit identities.
        store.abstain_sequential_round(round_index, sample_units=sample_units)
        assert store.current.version == 0
        assert store.sequential_rounds[0]["status"] == "abstained"
        assert store.verify_integrity()
