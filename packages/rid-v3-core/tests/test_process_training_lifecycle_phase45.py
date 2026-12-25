"""Phase 45 process training and governed candidate lifecycle tests."""
from __future__ import annotations

import pytest

from rid_v3 import (
    CandidateTrainingLifecycle, CandidatePromotionGate, MetricComparison,
    PromotionPolicy, SynchronousDataParallelTrainer, TensorEngine,
)
from rid_v3.distributed import WorkerDescriptor
from rid_v3.nn import Module, Parameter
from rid_v3.optim import SGD
from rid_v3.training_system import StepLR
from rid_v3.process_workers import ProcessWorkerPool
from rid_v3.distributed_checkpoint import load_distributed_checkpoint, save_distributed_checkpoint


class _Replica(Module):
    def __init__(self, engine):
        super().__init__()
        self.weight = Parameter(engine.tensor([2.0, 3.0], (2,)))

    def forward(self, inputs):
        return inputs


def _failing_process_gradient(replica_index, parameter_values, batch):
    raise RuntimeError("simulated replica computation failure")


def _process_gradient(replica_index, parameter_values, batch):
    return {
        "loss": batch["loss"],
        "sample_count": batch["sample_count"],
        "gradients": batch["gradients"],
    }


def _trainer():
    replicas = (_Replica(TensorEngine(4096)), _Replica(TensorEngine(4096)))
    optimizer = SGD(replicas[0].parameters(), learning_rate=0.1)
    return SynchronousDataParallelTrainer(replicas, optimizer, lambda prediction, target: prediction)


def _batches():
    return (
        {"loss": 2.0, "sample_count": 1, "gradients": [[1.0, 3.0]]},
        {"loss": 4.0, "sample_count": 3, "gradients": [[5.0, 7.0]]},
    )


def test_process_backed_trainer_reduces_worker_gradients_and_checkpoints(tmp_path):
    path = tmp_path / "training.ridckpt"
    trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
        )
        loss = coordinator.train_batch(_batches())
        assert loss == pytest.approx(3.5)
        assert trainer.steps == 1
        assert trainer.replicas[0].weight.tensor.to_flat_list() == pytest.approx([1.6, 2.4])
        assert trainer.replicas[1].weight.tensor.to_flat_list() == pytest.approx([1.6, 2.4])
        assert path.exists()


def test_process_training_checkpoint_captures_interrupted_batch_for_replay(tmp_path):
    path = tmp_path / "interrupted.ridckpt"
    trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = trainer.with_process_workers(pool, _process_gradient, checkpoint_path=path, retry_safe=True)
        coordinator._pending = {"step_id": "interrupted-step", "batches": list(_batches())}
        coordinator.save_checkpoint()

    resumed_trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = resumed_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
        )
        resumed.resume()
        assert resumed._pending is not None
        resumed.resume_pending()
        assert resumed_trainer.steps == 1
        assert resumed_trainer.replicas[0].weight.tensor.to_flat_list() == pytest.approx([1.6, 2.4])


def _comparison(delta):
    champion = tuple(float(i) for i in range(40))
    candidate = tuple(value + delta for value in champion)
    return MetricComparison(candidate, champion)


def _contract():
    return {
        "architecture": {"layers": ["linear", "relu", "linear"]},
        "model_schema": {"parameters": [{"shape": [4, 2]}, {"shape": [2]}]},
        "optimizer": {"name": "Adam", "learning_rate": 0.001},
        "training": {"seed": 17, "batch_size": 16, "epochs": 5},
    }


def test_candidate_lifecycle_promotes_only_evidence_backed_candidate():
    gate = CandidatePromotionGate(PromotionPolicy(
        primary_metric="validation_loss", minimum_improvement=0.05,
        bootstrap_samples=200, seed=9,
    ))
    lifecycle = CandidateTrainingLifecycle(gate, champion_id="champion-0")
    record = lifecycle.run_candidate(
        "candidate-1", _contract(),
        train=lambda contract: {"artifact": "candidate-1"},
        evaluate=lambda artifact, champion, contract: {
            "validation_loss": _comparison(-0.2),
        },
        inspect=lambda artifact: _contract(),
    )
    assert record["decision"] == "promote"
    assert lifecycle.champion_id == "candidate-1"
    assert lifecycle.ledger.verify()


def test_candidate_lifecycle_rejects_architecture_or_optimizer_contract_mutation():
    lifecycle = CandidateTrainingLifecycle(
        CandidatePromotionGate(PromotionPolicy(
            primary_metric="validation_loss", bootstrap_samples=200,
        )),
        champion_id="champion-0",
    )

    def mutate(contract):
        contract["architecture"]["layers"].append("unapproved-layer")
        return object()

    with pytest.raises(RuntimeError, match="changed a governed"):
        lifecycle.run_candidate(
            "candidate-mutated", _contract(), train=mutate,
            evaluate=lambda artifact, champion, contract: {
                "validation_loss": _comparison(-0.3),
            },
            inspect=lambda artifact: _contract(),
        )
    assert lifecycle.champion_id == "champion-0"
    assert lifecycle.ledger.entries == ()


def test_candidate_lifecycle_detects_runtime_architecture_mutation():
    lifecycle = CandidateTrainingLifecycle(
        CandidatePromotionGate(PromotionPolicy(
            primary_metric="validation_loss", bootstrap_samples=200,
        )), champion_id="champion-0",
    )
    artifact = {"contract": _contract()}

    def evaluate(candidate, champion, contract):
        candidate["contract"]["architecture"]["layers"].append("unapproved-runtime-layer")
        return {"validation_loss": _comparison(-0.3)}

    with pytest.raises(RuntimeError, match="changed the governance contract"):
        lifecycle.run_candidate(
            "runtime-mutated", _contract(), train=lambda contract: artifact,
            evaluate=evaluate, inspect=lambda candidate: candidate["contract"],
        )
    assert lifecycle.champion_id == "champion-0"
    assert lifecycle.champion_artifact is None


def test_training_job_resumes_from_last_committed_step(tmp_path):
    path = tmp_path / "job-resume.ridckpt"
    first_trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        first = first_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
        )
        first.train_batch(_batches())
        assert first.next_sequence == 1

    resumed_trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = resumed_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
        )
        resumed.resume()
        losses = resumed.run_steps(lambda sequence: _batches(), total_steps=2)
        assert len(losses) == 1
        assert resumed_trainer.steps == 2
        assert resumed.next_sequence == 2
        assert resumed_trainer.replicas[0].weight.tensor.to_flat_list() == pytest.approx([1.2, 1.8])


def test_checkpoint_rejects_divergent_replica_progress_before_restoring_model(tmp_path):
    model = _Replica(TensorEngine(4096))
    optimizer = SGD(model.parameters(), learning_rate=0.1)
    path = tmp_path / "inconsistent-workers.ridckpt"
    worker_states = {
        "replica-a": {
            "generation": 1, "completed_tasks": 4, "next_sequence": 4,
            "state": {"last_committed_step": 4},
        },
        "replica-b": {
            "generation": 1, "completed_tasks": 3, "next_sequence": 3,
            "state": {"last_committed_step": 3},
        },
    }
    save_distributed_checkpoint(path, model, optimizer, worker_states=worker_states, step=4)
    model.weight._tensor = model.weight.tensor.engine.tensor([9.0, 9.0], (2,))
    before = model.weight.tensor.to_flat_list()
    with pytest.raises(ValueError, match="progress is inconsistent"):
        load_distributed_checkpoint(
            path, model, optimizer,
            expected_worker_ids=("replica-a", "replica-b"),
            require_consistent_worker_progress=True,
        )
    assert model.weight.tensor.to_flat_list() == before


def test_failed_commit_requires_restore_before_replay(tmp_path):
    path = tmp_path / "commit-failure.ridckpt"
    trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = trainer.with_process_workers(pool, _process_gradient, checkpoint_path=path, retry_safe=True)
        save = coordinator.save_checkpoint
        calls = 0

        def fail_second_checkpoint(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated durable commit failure")
            return save(*args, **kwargs)

        coordinator.save_checkpoint = fail_second_checkpoint
        with pytest.raises(OSError, match="durable commit failure"):
            coordinator.train_batch(_batches())
        with pytest.raises(RuntimeError, match="restore the last checkpoint"):
            coordinator.train_batch(_batches())
        coordinator.save_checkpoint = save
        coordinator.resume()
        assert coordinator._pending is not None
        coordinator.resume_pending()
        assert trainer.steps == 1
        assert trainer.replicas[0].weight.tensor.to_flat_list() == pytest.approx([1.6, 2.4])


def test_scheduler_state_commits_and_restores_with_training_step(tmp_path):
    path = tmp_path / "scheduler.ridckpt"
    trainer = _trainer()
    scheduler = StepLR(trainer.optimizer, step_size=1, gamma=0.5)
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True, scheduler=scheduler,
        )
        coordinator.train_batch(_batches())
        assert trainer.optimizer.learning_rate == pytest.approx(0.05)
        assert scheduler.last_epoch == 0

    resumed_trainer = _trainer()
    resumed_scheduler = StepLR(resumed_trainer.optimizer, step_size=1, gamma=0.5)
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = resumed_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True, scheduler=resumed_scheduler,
        )
        resumed.resume()
        assert resumed_scheduler.last_epoch == 0
        assert resumed_trainer.optimizer.learning_rate == pytest.approx(0.05)


def test_governance_ledger_persists_and_restores_candidate_decisions(tmp_path):
    ledger_path = tmp_path / "governance" / "decisions.ridgov"
    gate = CandidatePromotionGate(PromotionPolicy(
        primary_metric="validation_loss", minimum_improvement=0.05,
        bootstrap_samples=200, seed=9,
    ))
    lifecycle = CandidateTrainingLifecycle(
        gate, champion_id="champion-0", ledger_path=ledger_path,
    )
    lifecycle.run_candidate(
        "candidate-persisted", _contract(),
        train=lambda contract: {"artifact": "candidate-persisted"},
        evaluate=lambda artifact, champion, contract: {
            "validation_loss": _comparison(-0.2),
        },
        inspect=lambda artifact: _contract(),
    )
    restored = CandidateTrainingLifecycle(
        gate, champion_id="candidate-persisted", ledger_path=ledger_path,
    )
    assert restored.ledger.verify()
    assert restored.ledger.entries[0]["decision"]["candidate_id"] == "candidate-persisted"


def test_governance_persistence_failure_does_not_promote_candidate(tmp_path):
    gate = CandidatePromotionGate(PromotionPolicy(
        primary_metric="validation_loss", bootstrap_samples=200, seed=9,
    ))
    lifecycle = CandidateTrainingLifecycle(
        gate, champion_id="champion-0", ledger_path=tmp_path / "decisions.ridgov",
    )

    def fail_persist(ledger):
        raise OSError("ledger disk failure")

    lifecycle._persist_ledger = fail_persist
    with pytest.raises(OSError, match="ledger disk failure"):
        lifecycle.run_candidate(
            "candidate-not-committed", _contract(),
            train=lambda contract: {"artifact": "candidate"},
            evaluate=lambda artifact, champion, contract: {
                "validation_loss": _comparison(-0.2),
            },
            inspect=lambda artifact: _contract(),
        )
    assert lifecycle.champion_id == "champion-0"
    assert lifecycle.ledger.entries == ()


def test_failed_replica_step_must_be_replayed_before_new_batch(tmp_path):
    path = tmp_path / "worker-failure.ridckpt"
    trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = trainer.with_process_workers(
            pool, _failing_process_gradient, checkpoint_path=path, retry_safe=True,
        )
        with pytest.raises(RuntimeError, match="simulated replica computation failure"):
            coordinator.train_batch(_batches())
        with pytest.raises(RuntimeError, match="uncommitted step exists"):
            coordinator.train_batch(_batches())
        coordinator.replica_step = _process_gradient
        coordinator.resume_pending()
        assert trainer.steps == 1
        assert coordinator.next_sequence == 1


def test_governance_restart_rejects_champion_mismatch(tmp_path):
    ledger_path = tmp_path / "decisions.ridgov"
    gate = CandidatePromotionGate(PromotionPolicy(
        primary_metric="validation_loss", bootstrap_samples=200, seed=9,
    ))
    first = CandidateTrainingLifecycle(gate, champion_id="champion-0", ledger_path=ledger_path)
    first.run_candidate(
        "candidate-committed", _contract(),
        train=lambda contract: {"artifact": "candidate"},
        evaluate=lambda artifact, champion, contract: {
            "validation_loss": _comparison(-0.2),
        },
        inspect=lambda artifact: _contract(),
    )
    with pytest.raises(ValueError, match="does not match the durable governance ledger"):
        CandidateTrainingLifecycle(gate, champion_id="champion-0", ledger_path=ledger_path)


def test_process_trainer_requires_explicit_replay_safety_opt_in(tmp_path):
    trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=tmp_path / "safe.ridckpt",
            retry_safe=False,
        )
        with pytest.raises(ValueError, match="retry_safe=True"):
            coordinator.train_batch(_batches())


def test_training_resume_rejects_architecture_or_config_drift_before_restore(tmp_path):
    path = tmp_path / "governed-training.ridckpt"
    contract = _contract()
    trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            governance_contract=contract,
        )
        coordinator.train_batch(_batches())

    changed = _contract()
    changed["architecture"]["layers"].append("unapproved-layer")
    resumed_trainer = _trainer()
    resumed_trainer.replicas[0].weight._tensor = resumed_trainer.replicas[0].weight.tensor.engine.tensor([8.0, 8.0], (2,))
    before = resumed_trainer.replicas[0].weight.tensor.to_flat_list()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = resumed_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            governance_contract=changed,
        )
        with pytest.raises(ValueError, match="worker state mismatch"):
            resumed.resume()
    assert resumed_trainer.replicas[0].weight.tensor.to_flat_list() == before


def _crash_once_then_gradient(replica_index, parameter_values, batch):
    # A durable marker makes exactly one child generation terminate abruptly.
    # The replacement worker can then replay the same idempotent task.
    from pathlib import Path
    import os

    marker = Path(batch["crash_marker"])
    if replica_index == 0 and not marker.exists():
        marker.write_text("crashed", encoding="utf-8")
        os._exit(73)
    return _process_gradient(replica_index, parameter_values, batch)


def test_real_process_exit_is_recovered_and_step_is_committed_once(tmp_path):
    marker = tmp_path / "worker-crash.marker"
    batches = tuple(
        {**batch, "crash_marker": str(marker)} for batch in _batches()
    )
    trainer = _trainer()
    checkpoint = tmp_path / "crash-recovery.ridckpt"
    with ProcessWorkerPool([
        WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b"),
    ]) as pool:
        coordinator = trainer.with_process_workers(
            pool, _crash_once_then_gradient, checkpoint_path=checkpoint,
            retry_safe=True, max_attempts=3,
        )
        loss = coordinator.train_batch(batches)
        assert marker.exists()
        assert pool.snapshot()["recoveries"]["replica-a"] + pool.snapshot()["recoveries"]["replica-b"] >= 1
        assert loss == pytest.approx(3.5)
        assert trainer.steps == 1
        assert coordinator.next_sequence == 1
        assert trainer.replicas[0].weight.tensor.to_flat_list() == pytest.approx([1.6, 2.4])
        assert trainer.replicas[1].weight.tensor.to_flat_list() == pytest.approx([1.6, 2.4])


def test_multistep_job_matches_uninterrupted_execution_across_restart(tmp_path):
    checkpoint = tmp_path / "multi-step.ridckpt"

    def batches_for(sequence):
        scale = float(sequence + 1)
        return tuple({
            "loss": batch["loss"] * scale,
            "sample_count": batch["sample_count"],
            "gradients": [[value * scale for value in batch["gradients"][0]]],
        } for batch in _batches())

    interrupted_trainer = _trainer()
    with ProcessWorkerPool([
        WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b"),
    ]) as pool:
        first = interrupted_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=checkpoint, retry_safe=True,
        )
        first_losses = first.run_steps(batches_for, total_steps=2)
        assert len(first_losses) == 2
        assert first.next_sequence == 2

    resumed_trainer = _trainer()
    with ProcessWorkerPool([
        WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b"),
    ]) as pool:
        resumed = resumed_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=checkpoint, retry_safe=True,
        )
        resumed.resume()
        resumed_losses = resumed.run_steps(batches_for, total_steps=5)
        assert len(resumed_losses) == 3
        assert resumed.next_sequence == 5
        assert resumed_trainer.steps == 5
        assert resumed.completed_tasks == 10

    reference_trainer = _trainer()
    with ProcessWorkerPool([
        WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b"),
    ]) as pool:
        reference = reference_trainer.with_process_workers(
            pool, _process_gradient, retry_safe=True,
        )
        reference.run_steps(batches_for, total_steps=5)

    expected = reference_trainer.replicas[0].weight.tensor.to_flat_list()
    assert resumed_trainer.replicas[0].weight.tensor.to_flat_list() == pytest.approx(expected)
    assert resumed_trainer.replicas[1].weight.tensor.to_flat_list() == pytest.approx(expected)


def _run_process_candidate(tmp_path, candidate_id, delta):
    gate = CandidatePromotionGate(PromotionPolicy(
        primary_metric="validation_loss", minimum_improvement=0.05,
        bootstrap_samples=200, seed=9,
    ))
    lifecycle = CandidateTrainingLifecycle(
        gate, champion_id="champion-0",
        ledger_path=tmp_path / f"{candidate_id}.ridgov",
    )

    def train(contract):
        trainer = _trainer()
        with ProcessWorkerPool([
            WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b"),
        ]) as pool:
            coordinator = trainer.with_process_workers(
                pool, _process_gradient,
                checkpoint_path=tmp_path / f"{candidate_id}.ridckpt",
                retry_safe=True, governance_contract=contract,
            )
            coordinator.run_steps(lambda sequence: _batches(), total_steps=3)
        return {
            "steps": trainer.steps,
            "weights": trainer.replicas[0].weight.tensor.to_flat_list(),
        }

    record = lifecycle.run_candidate(
        candidate_id, _contract(), train=train,
        evaluate=lambda artifact, champion, contract: {
            "validation_loss": _comparison(delta),
        },
        inspect=lambda artifact: _contract(),
    )
    return lifecycle, record


def test_end_to_end_process_training_promotes_candidate_and_persists_champion(tmp_path):
    lifecycle, record = _run_process_candidate(tmp_path, "process-promote", -0.2)
    assert record["decision"] == "promote"
    assert lifecycle.champion_id == "process-promote"
    assert lifecycle.champion_artifact["steps"] == 3
    assert lifecycle.ledger.verify()
    restored = CandidateTrainingLifecycle(
        lifecycle.gate, champion_id="process-promote",
        ledger_path=tmp_path / "process-promote.ridgov",
    )
    assert restored.ledger.verify()


def test_end_to_end_process_training_rejects_candidate_and_keeps_champion(tmp_path):
    lifecycle, record = _run_process_candidate(tmp_path, "process-reject", 0.2)
    assert record["decision"] == "retain_champion"
    assert lifecycle.champion_id == "champion-0"
    assert lifecycle.champion_artifact is None
    assert lifecycle.ledger.verify()
    assert lifecycle.ledger.entries[-1]["decision"]["champion_after"] == "champion-0"


def test_resume_rejects_changed_training_job_contract_before_state_mutation(tmp_path):
    path = tmp_path / "job-contract.ridckpt"
    original = _trainer()
    contract = {
        "dataset_sha256": "a" * 64,
        "preprocessing_version": "v1",
        "batch_order_seed": 17,
        "provider_version": "1",
    }
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        first = original.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            job_contract=contract,
        )
        first.train_batch(_batches())

    changed = _trainer()
    changed.replicas[0].weight._tensor = changed.replicas[0].weight.tensor.engine.tensor([9.0, 9.0], (2,))
    before = changed.replicas[0].weight.tensor.to_flat_list()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = changed.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            job_contract={**contract, "dataset_sha256": "b" * 64},
        )
        with pytest.raises(ValueError, match="worker state mismatch"):
            resumed.resume()
    assert changed.replicas[0].weight.tensor.to_flat_list() == before


def test_resume_accepts_identical_training_job_contract(tmp_path):
    path = tmp_path / "job-contract-identical.ridckpt"
    contract = {
        "dataset_sha256": "c" * 64,
        "preprocessing_version": "v2",
        "batch_order_seed": 23,
        "provider_version": "2",
    }
    first_trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        first = first_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            job_contract=contract,
        )
        first.train_batch(_batches())

    resumed_trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = resumed_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            job_contract=contract,
        )
        resumed.resume()
    assert resumed.next_sequence == 1
    assert resumed_trainer.replicas[0].weight.tensor.to_flat_list() == pytest.approx([1.6, 2.4])



def test_resume_rejects_changed_replica_step_identity_before_state_mutation(tmp_path):
    path = tmp_path / "replica-step-contract.ridckpt"
    trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        first = trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            job_contract={"dataset": "dataset-v1"}, replica_step_id="gradient-v1",
        )
        first.train_batch(_batches())

    changed = _trainer()
    changed.replicas[0].weight._tensor = changed.replicas[0].weight.tensor.engine.tensor([9.0, 9.0], (2,))
    before = changed.replicas[0].weight.tensor.to_flat_list()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = changed.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            job_contract={"dataset": "dataset-v1"}, replica_step_id="gradient-v2",
        )
        with pytest.raises(ValueError, match="worker state mismatch"):
            resumed.resume()
    assert changed.replicas[0].weight.tensor.to_flat_list() == before


def test_resume_accepts_matching_replica_step_identity(tmp_path):
    path = tmp_path / "replica-step-contract-match.ridckpt"
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        first = _trainer().with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            job_contract={"dataset": "dataset-v1"}, replica_step_id="gradient-v1",
        )
        first.train_batch(_batches())

    resumed_trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = resumed_trainer.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            job_contract={"dataset": "dataset-v1"}, replica_step_id="gradient-v1",
        )
        resumed.resume()
    assert resumed.next_sequence == 1
    assert resumed_trainer.replicas[0].weight.tensor.to_flat_list() == pytest.approx([1.6, 2.4])



def test_resume_rolls_back_all_replicas_and_training_state_when_broadcast_fails(tmp_path):
    path = tmp_path / "atomic-resume.ridckpt"
    source = _trainer()
    source_scheduler = StepLR(source.optimizer, step_size=1, gamma=0.5)
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        source_coordinator = source.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            scheduler=source_scheduler,
        )
        source_coordinator.train_batch(_batches())

    target = _trainer()
    target.optimizer.learning_rate = 0.7
    target_scheduler = StepLR(target.optimizer, step_size=1, gamma=0.5)
    for model in target.replicas:
        model.weight._tensor = model.weight.tensor.engine.tensor([9.0, 8.0], (2,))
    before_parameters = [
        model.weight.tensor.to_flat_list() for model in target.replicas
    ]
    before_optimizer = target.optimizer.learning_rate, target.optimizer._update_mode
    before_scheduler = dict(vars(target_scheduler))

    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        resumed = target.with_process_workers(
            pool, _process_gradient, checkpoint_path=path, retry_safe=True,
            scheduler=target_scheduler,
        )
        resumed.trainer.steps = 7
        resumed.epoch = 3
        resumed.completed_tasks = 12
        resumed.next_sequence = 7
        before_cursor = (
            target.steps, resumed.epoch, resumed.completed_tasks,
            resumed.next_sequence, resumed._pending, resumed._needs_restore,
        )
        original_sync = target.reducer.synchronize_parameters

        def fail_after_partial_broadcast(replicas, *, source=0):
            replicas[1].weight._tensor = replicas[1].weight.tensor.engine.tensor(
                [-100.0, -200.0], (2,)
            )
            raise RuntimeError("injected replica broadcast failure")

        target.reducer.synchronize_parameters = fail_after_partial_broadcast
        with pytest.raises(RuntimeError, match="replica broadcast failure"):
            resumed.resume()
        target.reducer.synchronize_parameters = original_sync

        assert [model.weight.tensor.to_flat_list() for model in target.replicas] == before_parameters
        assert (target.optimizer.learning_rate, target.optimizer._update_mode) == before_optimizer
        assert vars(target_scheduler) == before_scheduler
        assert (
            target.steps, resumed.epoch, resumed.completed_tasks,
            resumed.next_sequence, resumed._pending, resumed._needs_restore,
        ) == before_cursor



class _CommittedStreamState:
    def __init__(self):
        self.committed = 0

    def acknowledge_batch(self, index):
        if index != self.committed:
            raise ValueError("stream cursor acknowledgement is out of order")
        self.committed += 1

    def state_dict(self):
        return {"committed": self.committed}

    def load_state_dict(self, state):
        if set(state) != {"committed"} or type(state["committed"]) is not int or state["committed"] < 0:
            raise ValueError("invalid stream cursor state")
        self.committed = state["committed"]


def test_stream_cursor_and_distributed_update_share_one_checkpoint_commit(tmp_path):
    from rid_v3.process_training import ProcessBackedSynchronousTrainer

    path = tmp_path / "stream-transaction.ridckpt"
    trainer = _trainer()
    sampler = _CommittedStreamState()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = ProcessBackedSynchronousTrainer(
            trainer, pool, _process_gradient, checkpoint_path=path,
            retry_safe=True, sampler=sampler,
        )
        loss = coordinator.train_batch(
            _batches(), on_commit=lambda: sampler.acknowledge_batch(0),
        )
        assert loss == pytest.approx(3.5)
        assert sampler.committed == 1
        assert trainer.steps == 1

    restored_trainer = _trainer()
    restored_sampler = _CommittedStreamState()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        restored = ProcessBackedSynchronousTrainer(
            restored_trainer, pool, _process_gradient, checkpoint_path=path,
            retry_safe=True, sampler=restored_sampler,
        )
        restored.resume()
        assert restored_sampler.committed == 1
        assert restored_trainer.steps == 1


def test_stream_cursor_is_not_acknowledged_when_worker_update_fails(tmp_path):
    from rid_v3.process_training import ProcessBackedSynchronousTrainer

    trainer = _trainer()
    sampler = _CommittedStreamState()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = ProcessBackedSynchronousTrainer(
            trainer, pool, _failing_process_gradient, retry_safe=True, sampler=sampler,
        )
        with pytest.raises(RuntimeError, match="simulated replica computation failure"):
            coordinator.train_batch(
                _batches(), on_commit=lambda: sampler.acknowledge_batch(0),
            )
    assert sampler.committed == 0



def test_run_streaming_commits_real_replica_group_with_distributed_checkpoint(tmp_path):
    from rid_v3.data import (
        StreamingDataLoader, StreamingReplicaGroup, StreamingTensorDataset,
    )
    from rid_v3.process_training import ProcessBackedSynchronousTrainer

    engine = TensorEngine(8 * 1024 * 1024)

    def source():
        for index in range(8):
            yield (engine.tensor([float(index)], (1,)),)

    dataset = StreamingTensorDataset(
        source, 1, max_samples=8, source_id="process-stream-v1",
    )
    group = StreamingReplicaGroup(tuple(
        StreamingDataLoader(dataset, 2, rank=rank, world_size=2)
        for rank in range(2)
    ))
    path = tmp_path / "replica-stream.ridckpt"
    trainer = _trainer()

    def encode(batch):
        values = batch[0].to_flat_list()
        return {
            "loss": sum(values),
            "sample_count": len(values),
            "gradients": [[1.0, 3.0]],
        }

    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        coordinator = ProcessBackedSynchronousTrainer(
            trainer, pool, _process_gradient, checkpoint_path=path,
            retry_safe=True, sampler=group,
        )
        losses = coordinator.run_streaming(
            group.iter_indexed(), total_steps=2, encode_batch=encode,
        )
        assert len(losses) == 2
        assert trainer.steps == 2
        assert [loader.sampler.committed_batches for loader in group.loaders] == [2, 2]

    restored_group = StreamingReplicaGroup(tuple(
        StreamingDataLoader(dataset, 2, rank=rank, world_size=2)
        for rank in range(2)
    ))
    restored_trainer = _trainer()
    with ProcessWorkerPool([WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]) as pool:
        restored = ProcessBackedSynchronousTrainer(
            restored_trainer, pool, _process_gradient, checkpoint_path=path,
            retry_safe=True, sampler=restored_group,
        )
        restored.resume()
        assert restored_trainer.steps == 2
        assert [loader.sampler.committed_batches for loader in restored_group.loaders] == [2, 2]
