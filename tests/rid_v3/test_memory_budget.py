"""Tests for RID v3 engine-managed allocation budget primitives."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from prototypes.rid_v3.memory import AllocationCategory, MemoryBudget, Reservation


def test_reservation_is_pending_until_committed():
    budget = MemoryBudget(64)
    token = budget.reserve(24)
    assert budget.snapshot()["pending"] == 24
    with pytest.raises(AttributeError):
        token.size_bytes = 1000
    with pytest.raises(AttributeError, match="managed internally"):
        token._size_bytes = 1000
    with pytest.raises(AttributeError, match="managed internally"):
        token._state = "released"
    with pytest.raises(AttributeError, match="managed internally"):
        token._budget = MemoryBudget(1000)
    token.commit(AllocationCategory.PERSISTENT)
    snapshot = budget.snapshot()
    assert token.state == "committed"
    assert token.category is AllocationCategory.PERSISTENT
    assert snapshot["pending"] == 0
    assert snapshot["persistent"] == 24
    assert snapshot["total"] == 24
    token.release()
    assert budget.snapshot()["total"] == 0


def test_reservations_can_only_be_created_by_the_budget_factory():
    budget = MemoryBudget(10)
    with pytest.raises(TypeError, match="MemoryBudget.reserve"):
        Reservation(budget, 5)
    assert budget.snapshot()["total"] == 0


def test_exact_limit_succeeds_and_over_limit_fails():
    budget = MemoryBudget(32)
    token = budget.reserve(32)
    with pytest.raises(MemoryError):
        budget.reserve(1)
    token.release()
    assert budget.snapshot()["available"] == 32


def test_failed_context_rolls_back_pending_reservation():
    budget = MemoryBudget(16)
    with pytest.raises(RuntimeError):
        with budget.reserve(12):
            raise RuntimeError("injected construction failure")
    snapshot = budget.snapshot()
    assert snapshot["pending"] == 0
    assert snapshot["total"] == 0


def test_commit_inside_context_preserves_committed_allocation():
    budget = MemoryBudget(16)
    with budget.reserve(12) as token:
        token.commit(AllocationCategory.PERSISTENT)
    assert token.state == "committed"
    assert budget.snapshot()["persistent"] == 12
    token.release()
    assert budget.snapshot()["total"] == 0


def test_commit_is_single_use_and_release_is_idempotent():
    budget = MemoryBudget(20)
    token = budget.reserve(8)
    token.commit(AllocationCategory.AUTODIFF)
    with pytest.raises(RuntimeError):
        token.commit(AllocationCategory.PERSISTENT)
    token.release()
    token.release()
    assert token.state == "released"
    assert budget.snapshot()["autodiff"] == 0
    assert budget.snapshot()["total"] == 0


def test_category_transitions_share_one_limit():
    budget = MemoryBudget(30)
    first = budget.reserve(12).commit(AllocationCategory.PERSISTENT)
    second = budget.reserve(10).commit(AllocationCategory.TEMPORARY)
    with pytest.raises(MemoryError):
        budget.reserve(9)
    first.release()
    third = budget.reserve(8).commit(AllocationCategory.AUTODIFF)
    assert budget.snapshot()["total"] == 18
    second.release()
    third.release()
    assert budget.snapshot()["total"] == 0


@pytest.mark.parametrize("value", [True, 1.5, "12", None])
def test_limit_and_reservation_sizes_require_exact_integers(value):
    with pytest.raises(TypeError):
        MemoryBudget(value)
    with pytest.raises(TypeError):
        MemoryBudget(10).reserve(value)


def test_negative_limits_and_reservations_are_rejected():
    with pytest.raises(ValueError):
        MemoryBudget(-1)
    with pytest.raises(ValueError):
        MemoryBudget(10).reserve(-1)


def test_concurrent_reservations_never_exceed_shared_limit():
    budget = MemoryBudget(100)

    def attempt_reservation(_: int) -> bool:
        try:
            token = budget.reserve(10)
        except MemoryError:
            return False
        token.commit(AllocationCategory.PERSISTENT)
        return True

    with ThreadPoolExecutor(max_workers=32) as executor:
        outcomes = list(executor.map(attempt_reservation, range(40)))

    snapshot = budget.snapshot()
    assert sum(outcomes) == 10
    assert snapshot["persistent"] == 100
    assert snapshot["total"] <= snapshot["limit"]
    assert snapshot["peak_reserved_bytes"] == 100


def test_concurrent_commit_and_release_have_one_valid_terminal_state():
    for _ in range(50):
        budget = MemoryBudget(10)
        token = budget.reserve(10)

        def commit():
            try:
                token.commit(AllocationCategory.AUTODIFF)
                return "committed"
            except RuntimeError:
                return "released"

        def release():
            token.release()
            return "released"

        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(lambda fn: fn(), (commit, release)))

        snapshot = budget.snapshot()
        assert token.state == "released"
        assert snapshot["total"] == 0
        assert outcomes.count("committed") + outcomes.count("released") == 2


def test_context_exit_and_commit_race_preserves_one_consistent_lifecycle():
    from threading import Barrier

    for _ in range(50):
        budget = MemoryBudget(10)
        token = budget.reserve(10)
        token.__enter__()
        barrier = Barrier(2)

        def commit():
            barrier.wait()
            try:
                token.commit(AllocationCategory.PERSISTENT)
                return "committed"
            except RuntimeError:
                return "released"

        def exit_context():
            barrier.wait()
            token.__exit__(None, None, None)

        with ThreadPoolExecutor(max_workers=2) as executor:
            commit_result = executor.submit(commit)
            exit_result = executor.submit(exit_context)
            result = commit_result.result()
            exit_result.result()

        snapshot = budget.snapshot()
        if result == "committed":
            assert token.state == "committed"
            assert snapshot["persistent"] == 10
            assert snapshot["pending"] == 0
            token.release()
        else:
            assert token.state == "released"
            assert snapshot["total"] == 0
        assert budget.snapshot()["total"] == 0


def test_reservation_cannot_be_committed_through_another_budget():
    first = MemoryBudget(10)
    second = MemoryBudget(10)
    token = first.reserve(5)
    with pytest.raises(ValueError):
        second._commit(token, AllocationCategory.PERSISTENT)
    assert first.snapshot()["pending"] == 5
    assert second.snapshot()["total"] == 0
    token.release()


def test_zero_byte_budget_and_reservation_are_well_defined():
    budget = MemoryBudget(0)
    token = budget.reserve(0)
    token.commit(AllocationCategory.TEMPORARY)
    assert budget.snapshot()["total"] == 0
    token.release()


def test_snapshot_reports_monotonic_peak_reserved_payload_bytes():
    budget = MemoryBudget(64)
    assert budget.snapshot()["peak_reserved_bytes"] == 0

    first = budget.reserve(24)
    first.commit(AllocationCategory.PERSISTENT)
    assert budget.snapshot()["peak_reserved_bytes"] == 24

    second = budget.reserve(32)
    assert budget.snapshot()["peak_reserved_bytes"] == 56
    second.release()
    first.release()

    snapshot = budget.snapshot()
    assert snapshot["total"] == 0
    assert snapshot["available"] == 64
    assert snapshot["peak_reserved_bytes"] == 56




def test_memory_budget_limit_lock_and_accounting_map_references_are_immutable():
    budget = MemoryBudget(64)
    original_lock = budget._lock
    original_used = budget._used

    with pytest.raises(AttributeError, match="configuration fields are immutable"):
        budget._limit = 128
    with pytest.raises(AttributeError, match="configuration fields are immutable"):
        budget._lock = object()
    with pytest.raises(AttributeError, match="configuration fields are immutable"):
        budget._used = {}

    assert budget.limit_bytes == 64
    assert budget._lock is original_lock
    assert budget._used is original_used

    reservation = budget.reserve(16)
    reservation.commit(AllocationCategory.PERSISTENT)
    assert budget.snapshot()["persistent"] == 16
    assert budget.snapshot()["peak_reserved_bytes"] == 16
