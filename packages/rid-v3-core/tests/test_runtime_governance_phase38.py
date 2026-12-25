"""Phase 38 execution budget, cancellation, and admission tests."""
import threading
import time
import pytest

from rid_v3 import TensorEngine
from rid_v3.runtime_governance import (
    ExecutionPolicy, ResourceGovernor, ResourceLimitExceeded, execution_checkpoint,
)


def test_tensor_allocations_obey_per_allocation_and_cumulative_budgets():
    engine=TensorEngine(1024*1024)
    policy=ExecutionPolicy(max_tensor_allocation_bytes=32,
        max_cumulative_allocation_bytes=48,max_allocations=4,
        max_wall_time_seconds=2,max_concurrent_executions=1)
    governor=ResourceGovernor(policy)
    with governor.execution() as lease:
        engine.tensor([1.,2.,3.,4.],(4,))
        with pytest.raises(ResourceLimitExceeded,match="single tensor"):
            engine.tensor([1.]*5,(5,))
        engine.tensor([1.,2.],(2,))
        with pytest.raises(ResourceLimitExceeded,match="cumulative"):
            engine.tensor([1.],(1,))
        assert lease.snapshot()["allocations"] == 2
        assert lease.snapshot()["allocated_bytes"] == 48


def test_execution_scope_resets_after_success_and_exception():
    governor=ResourceGovernor(ExecutionPolicy(max_tensor_allocation_bytes=64,
        max_cumulative_allocation_bytes=64,max_allocations=2,
        max_wall_time_seconds=2,max_concurrent_executions=1))
    with governor.execution():
        assert governor.active_executions == 1
    assert governor.active_executions == 0
    with pytest.raises(RuntimeError):
        with governor.execution():
            raise RuntimeError("fault")
    assert governor.active_executions == 0


def test_concurrency_admission_is_bounded_across_threads():
    governor=ResourceGovernor(ExecutionPolicy(max_tensor_allocation_bytes=64,
        max_cumulative_allocation_bytes=64,max_allocations=2,
        max_wall_time_seconds=2,max_concurrent_executions=1))
    entered=threading.Event()
    release=threading.Event()
    def hold():
        with governor.execution():
            entered.set()
            release.wait(1)
    thread=threading.Thread(target=hold)
    thread.start()
    assert entered.wait(1)
    try:
        with pytest.raises(ResourceLimitExceeded,match="concurrent"):
            with governor.execution():
                pass
    finally:
        release.set()
        thread.join(1)
    assert not thread.is_alive()
    assert governor.active_executions == 0


def test_cancellation_and_deadline_are_cooperatively_enforced():
    governor=ResourceGovernor(ExecutionPolicy(max_tensor_allocation_bytes=64,
        max_cumulative_allocation_bytes=64,max_allocations=2,
        max_wall_time_seconds=0.02,max_concurrent_executions=1))
    with governor.execution() as lease:
        lease.cancel()
        with pytest.raises(ResourceLimitExceeded,match="cancelled"):
            execution_checkpoint()
    short=ResourceGovernor(ExecutionPolicy(max_tensor_allocation_bytes=64,
        max_cumulative_allocation_bytes=64,max_allocations=2,
        max_wall_time_seconds=0.01,max_concurrent_executions=1))
    with pytest.raises(ResourceLimitExceeded,match="wall-time"):
        with short.execution():
            time.sleep(0.02)
            execution_checkpoint()


def test_policy_rejects_inconsistent_limits():
    with pytest.raises(ValueError):
        ExecutionPolicy(max_tensor_allocation_bytes=100,
            max_cumulative_allocation_bytes=50)
    with pytest.raises(ValueError):
        ExecutionPolicy(max_allocations=0)
