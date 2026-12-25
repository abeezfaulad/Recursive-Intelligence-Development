"""Deterministic tests for RID v3 distributed placement and lease control."""
import threading

import pytest

from rid_v3.distributed import (
    DistributedExecutionError,
    DistributedScheduler,
    NoEligibleWorkerError,
    WorkerDescriptor,
)


def test_placement_is_deterministic_and_balances_normalized_capacity():
    scheduler = DistributedScheduler()
    scheduler.register_worker(WorkerDescriptor("worker-b", capacity=2), now=1)
    scheduler.register_worker(WorkerDescriptor("worker-a", capacity=1), now=1)

    first = scheduler.schedule("task-1", now=2)
    second = scheduler.schedule("task-2", now=2)
    third = scheduler.schedule("task-3", now=2)

    assert first.worker_id == "worker-a"
    assert second.worker_id == "worker-b"
    assert third.worker_id == "worker-b"


def test_labels_and_memory_are_enforced_before_reservation():
    scheduler = DistributedScheduler()
    scheduler.register_worker(
        WorkerDescriptor("cpu", labels=frozenset({"cpu"}), memory_bytes=1024), now=1
    )
    scheduler.register_worker(
        WorkerDescriptor("gpu", labels=frozenset({"gpu"}), memory_bytes=4096), now=1
    )

    lease = scheduler.schedule("gpu-task", required_labels={"gpu"}, memory_bytes=3072, now=2)
    assert lease.worker_id == "gpu"
    with pytest.raises(NoEligibleWorkerError):
        scheduler.schedule("too-large", required_labels={"gpu"}, memory_bytes=2048, now=2)
    with pytest.raises(NoEligibleWorkerError):
        scheduler.schedule("wrong-label", required_labels={"tpu"}, now=2)


def test_lease_completion_releases_capacity_and_is_single_use():
    scheduler = DistributedScheduler()
    scheduler.register_worker(WorkerDescriptor("only", capacity=1, memory_bytes=128), now=1)
    lease = scheduler.schedule("one", memory_bytes=64, now=2)

    with pytest.raises(NoEligibleWorkerError):
        scheduler.schedule("two", now=2)
    scheduler.complete(lease)
    scheduler.complete if False else None
    with pytest.raises(DistributedExecutionError, match="unknown, stale"):
        scheduler.complete(lease)
    next_lease = scheduler.schedule("two", memory_bytes=128, now=3)
    assert next_lease.worker_id == "only"


def test_heartbeat_timeout_removes_worker_from_placement_until_recovered():
    scheduler = DistributedScheduler(heartbeat_timeout_s=5)
    scheduler.register_worker(WorkerDescriptor("worker"), now=10)

    with pytest.raises(NoEligibleWorkerError):
        scheduler.schedule("stale", now=16)
    assert scheduler.snapshot(now=16)["workers"][0]["healthy"] is False

    scheduler.heartbeat("worker", now=17)
    assert scheduler.schedule("recovered", now=18).worker_id == "worker"


def test_expired_leases_release_memory_and_capacity_exactly_once():
    scheduler = DistributedScheduler(lease_timeout_s=5)
    scheduler.register_worker(WorkerDescriptor("worker", capacity=1, memory_bytes=100), now=1)
    lease = scheduler.schedule("slow-task", memory_bytes=80, now=2)

    expired = scheduler.expire_leases(now=7)
    assert expired == (lease,)
    assert scheduler.snapshot(now=7)["active_leases"] == 0
    with pytest.raises(DistributedExecutionError, match="unknown, stale"):
        scheduler.complete(lease)
    assert scheduler.schedule("replacement", memory_bytes=100, now=8).worker_id == "worker"


def test_worker_replacement_is_blocked_while_old_generation_has_leases():
    scheduler = DistributedScheduler()
    scheduler.register_worker(WorkerDescriptor("worker"), now=1)
    lease = scheduler.schedule("active", now=2)
    with pytest.raises(DistributedExecutionError, match="active task leases"):
        scheduler.register_worker(WorkerDescriptor("worker", capacity=2), now=3)
    scheduler.complete(lease)
    assert scheduler.register_worker(WorkerDescriptor("worker", capacity=2), now=4) > lease.worker_generation


def test_concurrent_placement_never_overcommits_worker_capacity():
    scheduler = DistributedScheduler()
    scheduler.register_worker(WorkerDescriptor("single", capacity=3), now=1)
    barrier = threading.Barrier(12)
    leases = []
    failures = []
    lock = threading.Lock()

    def place(index):
        barrier.wait()
        try:
            lease = scheduler.schedule(f"task-{index}", now=2)
            with lock:
                leases.append(lease)
        except NoEligibleWorkerError:
            with lock:
                failures.append(index)

    threads = [threading.Thread(target=place, args=(i,)) for i in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
    assert all(not thread.is_alive() for thread in threads)
    assert len(leases) == 3
    assert len(failures) == 9
    assert scheduler.snapshot(now=2)["workers"][0]["in_flight"] == 3


def test_validation_rejects_invalid_capacity_and_non_finite_clock():
    with pytest.raises(ValueError):
        WorkerDescriptor("bad", capacity=0)
    scheduler = DistributedScheduler()
    with pytest.raises(ValueError):
        scheduler.register_worker(WorkerDescriptor("worker"), now=float("nan"))
