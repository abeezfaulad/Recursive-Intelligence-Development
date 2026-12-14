from collections import Counter
from itertools import combinations
from math import comb

import pytest

from rid.core.flis import compute_flis, compute_low_order_flis


def _all_losses(items):
    return {
        frozenset(members): 20.0 - (
            sum((index + 1) * 0.13 for index, item in enumerate(items) if item in members)
            + sum(
                (left + 1) * (right + 2) * 0.007
                for left, right in combinations(range(len(items)), 2)
                if items[left] in members and items[right] in members
            )
            + sum(
                (left + 1) * (middle + 1) * (right + 1) * 0.0003
                for left, middle, right in combinations(range(len(items)), 3)
                if items[left] in members and items[middle] in members and items[right] in members
            )
        )
        for size in range(len(items) + 1)
        for members in combinations(items, size)
    }


@pytest.mark.parametrize("n_items", range(1, 8))
def test_low_order_interactions_match_full_exact_flis(n_items):
    items = tuple(f"i{index}" for index in range(n_items))
    losses = _all_losses(items)

    full = compute_flis(losses, items)
    low = compute_low_order_flis(losses, items, max_order=3)

    expected_corners = sum(comb(n_items, order) for order in range(4))
    expected_interactions = sum(comb(n_items, order) for order in range(1, 4))
    assert low.coalition_evaluations == expected_corners
    assert len(low.interactions) == expected_interactions
    assert set(low.interactions) == {
        coalition for coalition in full.interactions if len(coalition) <= 3
    }
    for coalition, dividend in low.interactions.items():
        assert dividend == pytest.approx(full.interactions[coalition], abs=1e-12)


def test_evaluator_is_called_once_per_distinct_required_corner():
    items = tuple(f"i{index}" for index in range(20))
    calls = Counter()

    def evaluator(coalition):
        calls[coalition] += 1
        return 100.0 - sum(index + 1 for index, item in enumerate(items) if item in coalition)

    result = compute_low_order_flis(evaluator, items)
    expected = sum(comb(20, order) for order in range(4))

    assert result.coalition_evaluations == expected == 1351
    assert len(calls) == expected
    assert set(calls.values()) == {1}
    assert all(isinstance(coalition, frozenset) for coalition in calls)


def test_max_order_two_uses_only_empty_singleton_and_pair_corners():
    items = ("A", "B", "C", "D")
    all_losses = _all_losses(items)
    required = {
        coalition: loss
        for coalition, loss in all_losses.items()
        if len(coalition) <= 2
    }

    result = compute_low_order_flis(required, items, max_order=2)
    assert result.max_order == 2
    assert result.coalition_evaluations == 1 + 4 + comb(4, 2)
    assert set(result.coalition_losses) == set(required)
    assert all(len(coalition) <= 2 for coalition in result.interactions)


def test_full_exact_mapping_is_accepted_but_higher_order_corners_are_not_copied():
    items = ("A", "B", "C", "D")
    losses = _all_losses(items)

    result = compute_low_order_flis(losses, items, max_order=2)

    assert result.coalition_evaluations == 1 + 4 + comb(4, 2)
    assert len(losses) == 16
    assert all(len(coalition) <= 2 for coalition in result.coalition_losses)


def test_callback_and_mapping_paths_return_the_same_low_order_result():
    items = ("A", "B", "C", "D")
    losses = _all_losses(items)
    mapping_result = compute_low_order_flis(losses, items)
    callback_result = compute_low_order_flis(lambda coalition: losses[coalition], items)

    assert callback_result.coalition_losses == mapping_result.coalition_losses
    assert callback_result.improvements == mapping_result.improvements
    assert callback_result.interactions == mapping_result.interactions


def test_low_order_result_reconstructs_only_coalitions_within_its_order():
    items = ("A", "B", "C", "D")
    losses = _all_losses(items)
    result = compute_low_order_flis(losses, items, max_order=2)

    for coalition, loss in losses.items():
        if len(coalition) <= 2:
            assert result.reconstructed_improvement(coalition) == pytest.approx(
                result.baseline_loss - loss
            )

    with pytest.raises(ValueError, match="above max_order"):
        result.reconstructed_improvement(("A", "B", "C"))


def test_low_order_result_mappings_are_immutable_snapshots():
    items = ("A", "B", "C")
    result = compute_low_order_flis(_all_losses(items), items)

    with pytest.raises(TypeError, match="immutable"):
        result.interactions[frozenset({"A"})] = 100.0
    with pytest.raises(TypeError, match="immutable"):
        result.coalition_losses[frozenset()] = 0.0


@pytest.mark.parametrize("max_order", [0, 4, -1, True, 1.5])
def test_invalid_max_order_is_rejected(max_order):
    with pytest.raises(ValueError, match="max_order"):
        compute_low_order_flis({frozenset(): 1.0}, (), max_order=max_order)


def test_missing_required_mapping_corner_is_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        compute_low_order_flis(
            {
                frozenset(): 10.0,
                frozenset({"A"}): 9.0,
                frozenset({"B"}): 8.0,
            },
            ("A", "B"),
            max_order=2,
        )


def test_unknown_intervention_in_mapping_is_rejected_even_when_corner_is_unused():
    with pytest.raises(ValueError, match="unknown intervention"):
        compute_low_order_flis(
            {
                frozenset(): 10.0,
                frozenset({"A"}): 9.0,
                frozenset({"B"}): 8.0,
                frozenset({"A", "B"}): 7.0,
                frozenset({"A", "B", "X"}): 6.0,
            },
            ("A", "B"),
            max_order=2,
        )


def test_duplicate_members_in_mapping_key_are_rejected():
    class MalformedMapping(dict):
        def items(self):
            return [
                ((), 10.0),
                (("A",), 9.0),
                (("A", "A"), 8.0),
            ]

    with pytest.raises(ValueError, match="duplicate intervention"):
        compute_low_order_flis(MalformedMapping(), ("A",), max_order=1)


def test_non_finite_required_mapping_loss_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        compute_low_order_flis(
            {
                frozenset(): 10.0,
                frozenset({"A"}): float("nan"),
            },
            ("A",),
            max_order=1,
        )


def test_invalid_evaluator_is_rejected():
    with pytest.raises(ValueError, match="mapping or a coalition-loss callable"):
        compute_low_order_flis([10.0, 9.0], ("A",))


def test_duplicate_or_unhashable_interventions_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        compute_low_order_flis(lambda coalition: 1.0, ("A", "A"))
    with pytest.raises(ValueError, match="hashable"):
        compute_low_order_flis(lambda coalition: 1.0, (["A"],))


def test_evaluator_non_finite_loss_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        compute_low_order_flis(lambda coalition: float("inf"), ("A",))
