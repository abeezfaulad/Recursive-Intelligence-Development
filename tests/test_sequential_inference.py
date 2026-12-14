import math
from fractions import Fraction

import pytest

from rid import sequential_hoeffding_bounds


def test_sequential_bounds_match_closed_form_with_separate_sample_counts():
    result = sequential_hoeffding_bounds(
        [0.4, 0.5, 0.6, 0.7],
        [-0.02, 0.01],
        round_index=3,
        familywise_alpha=0.05,
        future_gain_bounds=(-1.0, 1.0),
        old_task_damage_bounds=(-0.1, 0.2),
    )
    round_alpha = 0.05 / (3 * 4)
    per_claim_alpha = round_alpha / 2.0
    gain_radius = 2.0 * math.sqrt(
        math.log(1.0 / per_claim_alpha) / (2.0 * 4)
    )
    damage_radius = 0.3 * math.sqrt(
        math.log(1.0 / per_claim_alpha) / (2.0 * 2)
    )
    assert result["round_alpha"] == pytest.approx(round_alpha)
    assert result["per_claim_alpha"] == pytest.approx(per_claim_alpha)
    assert result["future_gain_mean"] == pytest.approx(0.55)
    assert result["future_gain_lcb"] <= 0.55 - gain_radius
    assert result["future_gain_lcb"] == pytest.approx(0.55 - gain_radius, abs=1e-14)
    assert result["old_task_damage_mean"] == pytest.approx(-0.005)
    assert result["old_task_damage_ucb"] >= -0.005 + damage_radius
    assert result["old_task_damage_ucb"] == pytest.approx(-0.005 + damage_radius, abs=1e-14)
    assert result["future_gain_observations"] == 4
    assert result["old_task_damage_observations"] == 2
    assert result["confidence_method"] == "sequential_hoeffding_alpha_spending_outward_rounded"
    assert result["rounding"].startswith("exact rational")


@pytest.mark.parametrize(("alpha", "round_index"), [(0.05, 1), (0.05, 7), (0.1, 3), (1e-12, 12)])
def test_sequential_claim_alpha_never_exceeds_exact_rational_allocation(alpha, round_index):
    result = sequential_hoeffding_bounds(
        [0.2, 0.3],
        [0.0, 0.0],
        round_index=round_index,
        familywise_alpha=alpha,
    )
    exact_claim_alpha = (
        Fraction.from_float(alpha) / (2 * round_index * (round_index + 1))
    )
    assert Fraction.from_float(result["per_claim_alpha"]) <= exact_claim_alpha


def test_sequential_bounds_have_zero_radius_for_constant_declared_range():
    result = sequential_hoeffding_bounds(
        [0.25],
        [0.0, 0.0, 0.0],
        round_index=1,
        future_gain_bounds=(0.25, 0.25),
        old_task_damage_bounds=(0.0, 0.0),
    )
    assert result["future_gain_lcb"] == pytest.approx(0.25)
    assert result["old_task_damage_ucb"] == pytest.approx(0.0)


@pytest.mark.parametrize("round_index", [0, -1, True, 1.5])
def test_sequential_bounds_reject_invalid_round_index(round_index):
    with pytest.raises(ValueError, match="round_index"):
        sequential_hoeffding_bounds([0.1], [0.0], round_index=round_index)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, float("nan"), True, "bad"])
def test_sequential_bounds_reject_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="familywise_alpha"):
        sequential_hoeffding_bounds(
            [0.1], [0.0], round_index=1, familywise_alpha=alpha
        )


def test_sequential_bounds_reject_empty_nonfinite_and_out_of_range_samples():
    with pytest.raises(ValueError, match="at least one finite"):
        sequential_hoeffding_bounds([], [0.0], round_index=1)
    with pytest.raises(ValueError, match="at least one finite"):
        sequential_hoeffding_bounds([float("nan")], [0.0], round_index=1)
    with pytest.raises(ValueError, match="outside future_gain_bounds"):
        sequential_hoeffding_bounds(
            [1.1], [0.0], round_index=1, future_gain_bounds=(-1.0, 1.0)
        )
    with pytest.raises(ValueError, match="outside old_task_damage_bounds"):
        sequential_hoeffding_bounds(
            [0.1], [0.2], round_index=1, old_task_damage_bounds=(-0.1, 0.1)
        )


def test_sequential_bounds_reject_text_samples_and_boolean_bounds():
    with pytest.raises(ValueError, match="numeric sequence"):
        sequential_hoeffding_bounds("12", [0.0], round_index=1)
    with pytest.raises(ValueError, match="finite ordered pair"):
        sequential_hoeffding_bounds(
            [0.1], [0.0], round_index=1, future_gain_bounds=(False, True)
        )


def test_sequential_bounds_support_subnormal_alpha_without_reciprocal_overflow():
    from rid.core.sequential import sequential_empirical_bernstein_bounds

    alpha = 1e-309
    hoeffding = sequential_hoeffding_bounds(
        [0.1, 0.2, 0.3], [0.0, 0.1, 0.2],
        round_index=1, familywise_alpha=alpha,
    )
    empirical = sequential_empirical_bernstein_bounds(
        [0.1, 0.2, 0.3], [0.0, 0.1, 0.2],
        round_index=1, familywise_alpha=alpha,
    )
    assert math.isfinite(hoeffding["future_gain_lcb"])
    assert math.isfinite(hoeffding["old_task_damage_ucb"])
    assert hoeffding["future_gain_lcb"] <= hoeffding["future_gain_mean"]
    assert hoeffding["old_task_damage_ucb"] >= hoeffding["old_task_damage_mean"]
    assert math.isfinite(empirical["future_gain_lcb"])
    assert math.isfinite(empirical["old_task_damage_ucb"])


def test_sequential_bounds_fail_closed_when_round_alpha_underflows():
    with pytest.raises(ValueError, match="alpha allocation"):
        sequential_hoeffding_bounds(
            [0.1], [0.0], round_index=10**200, familywise_alpha=0.05
        )
