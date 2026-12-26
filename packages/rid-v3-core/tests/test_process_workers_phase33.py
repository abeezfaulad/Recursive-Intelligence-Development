"""Phase 33 local process-worker execution and recovery tests."""
import os
import time

import pytest
from concurrent.futures.process import BrokenProcessPool

from rid_v3.distributed import NoEligibleWorkerError, WorkerDescriptor
from rid_v3.process_workers import ProcessWorkerPool


def _add(left, right):
    return left + right


def _pid():
    return os.getpid()


def _hold():
    time.sleep(0.5)
    return True


def _fail():
    raise ValueError("task failure")


def _crash():
    os._exit(23)


def _wait_until(predicate, timeout=5.0):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_process_worker_executes_picklable_tasks_and_reports_worker():
    with ProcessWorkerPool([WorkerDescriptor("cpu-a",labels=frozenset({"cpu"}))]) as pool:
        task=pool.submit("sum",_add,20,22,required_labels={"cpu"})
        assert task.result(timeout=10) == 42
        assert task.worker_id == "cpu-a"
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.snapshot()["scheduler"]["active_leases"] == 0


def test_task_failure_releases_lease_and_worker_remains_usable():
    with ProcessWorkerPool([WorkerDescriptor("worker")]) as pool:
        failed=pool.submit("bad",_fail)
        with pytest.raises(ValueError,match="task failure"):
            failed.result(timeout=10)
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.submit("good",_add,2,3).result(timeout=10) == 5


def test_worker_capacity_and_label_admission_are_enforced():
    with ProcessWorkerPool([WorkerDescriptor("one",capacity=1,labels=frozenset({"cpu"}))]) as pool:
        first=pool.submit("first",_hold,required_labels={"cpu"})
        with pytest.raises(NoEligibleWorkerError):
            pool.submit("second",_add,2,3,required_labels={"cpu"})
        with pytest.raises(NoEligibleWorkerError):
            pool.submit("wrong-label",_add,2,3,required_labels={"gpu"})
        assert first.result(timeout=10) is True


def test_broken_process_worker_is_replaced_and_accepts_new_tasks():
    with ProcessWorkerPool([WorkerDescriptor("recoverable")]) as pool:
        first_pid=pool.submit("pid-before",_pid).result(timeout=10)
        crashed=pool.submit("crash",_crash)
        with pytest.raises(BrokenProcessPool):
            crashed.result(timeout=10)
        assert _wait_until(lambda: pool.snapshot()["recoveries"]["recoverable"] == 1)
        second_pid=pool.submit("pid-after",_pid).result(timeout=10)
        assert second_pid != first_pid
        assert pool.snapshot()["scheduler"]["active_leases"] == 0


def test_close_is_idempotent_and_rejects_new_submissions():
    pool=ProcessWorkerPool([WorkerDescriptor("worker")])
    pool.close()
    pool.close()
    with pytest.raises(RuntimeError,match="closed"):
        pool.submit("late",_add,1,1)


def test_idle_worker_heartbeat_is_refreshed_before_admission():
    with ProcessWorkerPool([WorkerDescriptor("idle")],heartbeat_timeout_s=0.01) as pool:
        assert pool.submit("first",_add,1,2).result(timeout=10) == 3
        assert _wait_until(lambda: pool.active_tasks == 0)
        time.sleep(0.03)
        assert pool.submit("after-idle",_add,3,4).result(timeout=10) == 7


def test_process_pool_requires_one_slot_per_worker_descriptor():
    with pytest.raises(ValueError,match="capacity=1"):
        ProcessWorkerPool([WorkerDescriptor("multi-slot",capacity=2)])


def test_broken_worker_recovery_is_idempotent_when_submit_races_callback():
    with ProcessWorkerPool([WorkerDescriptor("race-recoverable")]) as pool:
        crashed = pool.submit("race-crash", _crash)
        with pytest.raises(BrokenProcessPool):
            crashed.result(timeout=10)

        # Either the completion callback or submit's BrokenProcessPool path
        # may observe the failed executor first.
        recovered = pool.submit("race-after-crash", _add, 20, 22)
        assert recovered.result(timeout=10) == 42
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.snapshot()["recoveries"]["race-recoverable"] == 1
        assert pool.snapshot()["scheduler"]["active_leases"] == 0


def test_submit_many_dispatches_replica_tasks_to_distinct_process_workers():
    workers = [WorkerDescriptor("replica-a"), WorkerDescriptor("replica-b")]
    with ProcessWorkerPool(workers) as pool:
        tasks = pool.submit_many((
            ("replica-step-a", _pid, (), {}),
            ("replica-step-b", _pid, (), {}),
        ))
        process_ids = {task.result(timeout=10) for task in tasks}
        assert len(process_ids) == 2
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.snapshot()["scheduler"]["active_leases"] == 0


def test_submit_many_rejects_over_capacity_before_dispatching_any_task():
    with ProcessWorkerPool([WorkerDescriptor("only-worker")]) as pool:
        with pytest.raises(NoEligibleWorkerError, match="batch exceeds"):
            pool.submit_many((
                ("replica-step-a", _add, (1, 2), {}),
                ("replica-step-b", _add, (3, 4), {}),
            ))
        assert pool.active_tasks == 0
        assert pool.snapshot()["scheduler"]["active_leases"] == 0


def test_submit_many_validates_duplicate_ids_before_dispatch():
    with ProcessWorkerPool([WorkerDescriptor("worker-a"), WorkerDescriptor("worker-b")]) as pool:
        with pytest.raises(ValueError, match="unique"):
            pool.submit_many((
                ("same-id", _add, (1, 2), {}),
                ("same-id", _add, (3, 4), {}),
            ))
        assert pool.active_tasks == 0



def _crash_once_then_add(marker_path, left, right):
    try:
        descriptor = os.open(marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return left + right
    else:
        os.close(descriptor)
        os._exit(29)


def test_recoverable_task_retries_after_worker_process_loss(tmp_path):
    marker = str(tmp_path / "first-attempt.marker")
    with ProcessWorkerPool([WorkerDescriptor("retry-worker")]) as pool:
        result = pool.run_recoverable(
            "replica-gradient", _crash_once_then_add, marker, 20, 22,
            max_attempts=3, retry_safe=True, timeout=10,
        )
        assert result == 42
        assert pool.snapshot()["recoveries"]["retry-worker"] == 1
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.snapshot()["scheduler"]["active_leases"] == 0


def test_recoverable_task_requires_explicit_retry_safety():
    with ProcessWorkerPool([WorkerDescriptor("worker")]) as pool:
        with pytest.raises(ValueError, match="retry_safe=True"):
            pool.run_recoverable("unsafe", _add, 1, 2)


def test_recoverable_task_does_not_retry_application_exceptions():
    with ProcessWorkerPool([WorkerDescriptor("worker")]) as pool:
        with pytest.raises(ValueError, match="task failure"):
            pool.run_recoverable(
                "application-failure", _fail, max_attempts=3, retry_safe=True,
            )
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.snapshot()["recoveries"]["worker"] == 0



def test_context_exit_uses_nonblocking_shutdown_when_body_fails():
    calls = []

    class PoolStub:
        def close(self, *, wait=True, cancel_pending=False):
            calls.append((wait, cancel_pending))

    error = RuntimeError("sentinel")
    ProcessWorkerPool.__exit__(PoolStub(), RuntimeError, error, None)
    assert calls == [(False, True)]


def test_process_workers_use_explicit_spawn_context():
    pool = ProcessWorkerPool([WorkerDescriptor("spawn-policy")])
    try:
        assert pool._mp_context.get_start_method() == "spawn"
    finally:
        pool.close()


def test_submit_reaps_completed_future_before_immediate_resubmission():
    with ProcessWorkerPool([WorkerDescriptor("immediate-reuse")]) as pool:
        first = pool.submit("first-immediate", _add, 10, 11)
        assert first.result(timeout=10) == 21
        second = pool.submit("second-immediate", _add, 20, 22)
        assert second.result(timeout=10) == 42
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.snapshot()["scheduler"]["active_leases"] == 0


def test_process_worker_rejects_duplicate_active_task_id_without_losing_first_lease():
    with ProcessWorkerPool([WorkerDescriptor("duplicate-id")]) as pool:
        first = pool.submit("same-id", time.sleep, 2.0)
        with pytest.raises(ValueError, match="already active"):
            pool.submit("same-id", _add, 1, 2)
        assert first.result(timeout=10) is None
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.snapshot()["scheduler"]["active_leases"] == 0


@pytest.mark.parametrize("task_id", ["", "   ", "x" * 257, None])
def test_process_worker_rejects_invalid_task_ids(task_id):
    with ProcessWorkerPool([WorkerDescriptor("invalid-id")]) as pool:
        with pytest.raises(ValueError, match="task_id"):
            pool.submit(task_id, _add, 1, 2)


def test_process_worker_batch_preflights_existing_active_ids_before_dispatch():
    workers = [
        WorkerDescriptor("batch-a"),
        WorkerDescriptor("batch-b"),
        WorkerDescriptor("batch-c"),
    ]
    with ProcessWorkerPool(workers) as pool:
        existing = pool.submit("already-running", time.sleep, 2.0)
        with pytest.raises(ValueError, match="already active"):
            pool.submit_many((
                ("would-have-started", _add, (1, 2), {}),
                ("already-running", _add, (3, 4), {}),
            ))
        assert pool.active_tasks == 1
        assert existing.result(timeout=10) is None
        assert _wait_until(lambda: pool.active_tasks == 0)
        assert pool.snapshot()["scheduler"]["active_leases"] == 0
