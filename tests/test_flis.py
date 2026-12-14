from itertools import permutations

import pytest

from rid.core import compute_flis


def test_pairwise_synergy_is_positive():
    result = compute_flis(
        {frozenset(): 10, frozenset({"A"}): 8,
         frozenset({"B"}): 8, frozenset({"A", "B"}): 5},
        ["A", "B"],
    )
    assert result.improvements[frozenset({"A", "B"})] == 5
    assert result.interactions[frozenset({"A", "B"})] == 1


def test_pairwise_antagonism_is_negative():
    result = compute_flis(
        {frozenset(): 10, frozenset({"A"}): 8,
         frozenset({"B"}): 8, frozenset({"A", "B"}): 7},
        ["A", "B"],
    )
    assert result.interactions[frozenset({"A", "B"})] == -1


def test_mobius_interactions_reconstruct_every_coalition():
    items = ["A", "B", "C"]
    losses = {
        frozenset(): 12,
        frozenset({"A"}): 10,
        frozenset({"B"}): 9,
        frozenset({"C"}): 11,
        frozenset({"A", "B"}): 6,
        frozenset({"A", "C"}): 8,
        frozenset({"B", "C"}): 7,
        frozenset(items): 2,
    }
    result = compute_flis(losses, items)
    for coalition in losses:
        assert result.reconstructed_improvement(coalition) == pytest.approx(
            12 - losses[coalition]
        )


def test_order_variance_is_population_variance():
    items = ["A", "B"]
    ordered = {order: loss for order, loss in zip(permutations(items), [3, 5])}
    result = compute_flis(
        {frozenset(): 10, frozenset({"A"}): 8,
         frozenset({"B"}): 8, frozenset(items): 4},
        items,
        ordered_losses=ordered,
    )
    assert result.order_variance == pytest.approx(1.0)




def test_order_variance_requires_every_intervention_permutation():
    items = ("A", "B", "C")
    losses = {
        frozenset(): 10.0,
        frozenset({"A"}): 9.0,
        frozenset({"B"}): 8.0,
        frozenset({"C"}): 7.0,
        frozenset({"A", "B"}): 6.0,
        frozenset({"A", "C"}): 5.0,
        frozenset({"B", "C"}): 4.0,
        frozenset(items): 3.0,
    }
    incomplete_orders = {("A", "B", "C"): 1.0}

    with pytest.raises(ValueError, match="incomplete"):
        compute_flis(losses, items, ordered_losses=incomplete_orders)

    complete_orders = {
        order: float(index)
        for index, order in enumerate(permutations(items))
    }
    result = compute_flis(losses, items, ordered_losses=complete_orders)
    assert result.order_variance == pytest.approx(
        sum((index - 2.5) ** 2 for index in range(6)) / 6
    )

def test_missing_coalition_is_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        compute_flis({frozenset(): 1, frozenset({"A"}): 0}, ["A", "B"])


def test_non_finite_loss_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        compute_flis({frozenset(): float("nan")}, [])


def test_duplicate_intervention_is_rejected():
    with pytest.raises(ValueError, match="unique"):
        compute_flis({frozenset(): 1}, ["A", "A"])


def test_invalid_order_is_rejected():
    with pytest.raises(ValueError, match="invalid order"):
        compute_flis(
            {frozenset(): 2, frozenset({"A"}): 1},
            ["A"],
            ordered_losses={("B",): 1},
        )



def test_flis_result_mappings_are_immutable_snapshots():
    losses = {
        frozenset(): 10.0,
        frozenset({"A"}): 8.0,
        frozenset({"B"}): 9.0,
        frozenset({"A", "B"}): 6.0,
    }
    result = compute_flis(losses, ["A", "B"])
    with pytest.raises(TypeError):
        result.improvements[frozenset({"A"})] = 999.0
    with pytest.raises(TypeError):
        result.interactions[frozenset({"A", "B"})] = -999.0
    assert result.improvements[frozenset({"A"})] == pytest.approx(2.0)
    assert result.interactions[frozenset({"A", "B"})] == pytest.approx(1.0)



def test_immutable_flis_result_remains_deepcopy_and_asdict_compatible():
    from copy import deepcopy
    from dataclasses import asdict
    import pickle

    result = compute_flis(
        {
            frozenset(): 10.0,
            frozenset({"A"}): 8.0,
            frozenset({"B"}): 9.0,
            frozenset({"A", "B"}): 6.0,
        },
        ["A", "B"],
    )
    copied = deepcopy(result)
    assert copied.interactions == result.interactions
    serialized = asdict(result)
    assert serialized["interactions"][frozenset({"A", "B"})] == pytest.approx(1.0)
    restored = pickle.loads(pickle.dumps(result))
    assert restored.interactions == result.interactions
    with pytest.raises(TypeError, match="immutable"):
        copied.interactions[frozenset({"A"})] = 100.0


def test_shapley_allocation_of_mobius_dividends_matches_permutation_definition():
    items = ("A", "B", "C")
    improvements = {
        frozenset(): 0.0,
        frozenset({"A"}): 1.2,
        frozenset({"B"}): -0.3,
        frozenset({"C"}): 0.7,
        frozenset({"A", "B"}): 2.1,
        frozenset({"A", "C"}): 0.4,
        frozenset({"B", "C"}): 1.8,
        frozenset(items): 3.6,
    }
    baseline_loss = 10.0
    losses = {
        coalition: baseline_loss - value
        for coalition, value in improvements.items()
    }
    result = compute_flis(losses, items)

    for item in items:
        dividend_allocation = sum(
            dividend / len(coalition)
            for coalition, dividend in result.interactions.items()
            if item in coalition
        )
        permutation_marginals = []
        for order in permutations(items):
            predecessors = set()
            for current in order:
                if current == item:
                    before = frozenset(predecessors)
                    after = frozenset(predecessors | {item})
                    permutation_marginals.append(
                        result.improvements[after] - result.improvements[before]
                    )
                    break
                predecessors.add(current)
        assert dividend_allocation == pytest.approx(
            sum(permutation_marginals) / len(permutation_marginals)
        )
        assert result.shapley_values[item] == pytest.approx(dividend_allocation)
    assert sum(result.shapley_values.values()) == pytest.approx(
        result.improvements[frozenset(items)]
    )


@pytest.mark.parametrize("n_items", range(7))
def test_fast_mobius_transform_matches_defining_alternating_sum(n_items):
    import random

    rng = random.Random(1000 + n_items)
    items = tuple(f"i{index}" for index in range(n_items))
    coalitions = [
        frozenset(items[index] for index in range(n_items) if mask & (1 << index))
        for mask in range(1 << n_items)
    ]
    losses = {coalition: rng.uniform(-10.0, 10.0) for coalition in coalitions}
    result = compute_flis(losses, items)
    baseline = losses[frozenset()]

    for coalition in coalitions[1:]:
        expected = 0.0
        members = tuple(item for item in items if item in coalition)
        for mask in range(1 << len(members)):
            subset = frozenset(
                members[index] for index in range(len(members)) if mask & (1 << index)
            )
            sign = -1.0 if (len(coalition) - len(subset)) % 2 else 1.0
            expected += sign * (baseline - losses[subset])
        assert result.interactions[coalition] == pytest.approx(expected, abs=1e-10)


def test_duplicate_members_in_raw_coalition_key_are_rejected():
    with pytest.raises(ValueError, match="duplicate intervention"):
        compute_flis(
            {
                (): 10.0,
                ("A",): 8.0,
                ("A", "A"): 7.0,
            },
            ["A"],
        )


def test_finite_losses_that_overflow_improvement_are_rejected():
    with pytest.raises(ValueError, match="coalition improvement"):
        compute_flis(
            {
                (): 1.7e308,
                ("A",): -1.7e308,
            },
            ["A"],
        )


def test_finite_improvements_that_overflow_mobius_transform_are_rejected():
    with pytest.raises(ValueError, match="FLIS interaction"):
        compute_flis(
            {
                (): 0.0,
                ("A",): 1.7e308,
                ("B",): 1.7e308,
                ("A", "B"): -1.7e308,
            },
            ["A", "B"],
        )


def test_string_coalition_keys_are_rejected_instead_of_split_into_characters():
    with pytest.raises(ValueError, match="not strings"):
        compute_flis({"ab": 1.0}, ["a", "b"])


def test_unhashable_intervention_identifier_has_documented_value_error():
    with pytest.raises(ValueError, match="must be hashable"):
        compute_flis({}, [["A"]])


def test_unhashable_coalition_member_has_documented_value_error():
    class MalformedLossMapping:
        def items(self):
            # A normal dict cannot contain this tuple as a key because it is
            # itself unhashable; this mapping exposes malformed input directly.
            return [((), 1.0), ((["A"],), 0.0)]

    with pytest.raises(ValueError, match="members must be hashable"):
        compute_flis(MalformedLossMapping(), ["A"])


def test_string_order_keys_are_rejected_instead_of_split():
    with pytest.raises(ValueError, match="not strings"):
        compute_flis(
            {(): 2.0, ("A",): 1.0},
            ["A"],
            ordered_losses={"A": 1.0},
        )


def test_python_flis_enforces_shared_intervention_cap():
    with pytest.raises(ValueError, match="at most 20"):
        compute_flis({}, tuple(range(21)))


def test_python_flis_shapley_mapping_is_immutable():
    result = compute_flis(
        {
            frozenset(): 10.0,
            frozenset({"A"}): 8.0,
            frozenset({"B"}): 9.0,
            frozenset({"A", "B"}): 6.0,
        },
        ["A", "B"],
    )
    assert result.shapley_values["A"] == pytest.approx(2.5)
    assert result.shapley_values["B"] == pytest.approx(1.5)
    with pytest.raises(TypeError, match="immutable"):
        result.shapley_values["A"] = 0.0
