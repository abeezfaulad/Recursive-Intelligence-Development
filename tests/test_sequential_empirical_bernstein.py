import math

import pytest

from rid import sequential_hoeffding_bounds




def test_sequential_empirical_bernstein_bounds_match_formula():
    from rid import sequential_empirical_bernstein_bounds

    gains = [0.4, 0.5, 0.6, 0.7]
    damages = [-0.02, 0.01, 0.02, 0.0]
    result = sequential_empirical_bernstein_bounds(
        gains, damages, round_index=3, familywise_alpha=0.05,
        future_gain_bounds=(-1.0, 1.0),
        old_task_damage_bounds=(-0.1, 0.2),
    )
    round_alpha = 0.05 / (3 * 4)
    per_claim_alpha = round_alpha / 2.0
    log_term = math.log(2.0 / per_claim_alpha)
    gain_mean = sum(gains) / len(gains)
    gain_variance = sum((value - gain_mean) ** 2 for value in gains) / (len(gains) - 1)
    gain_radius = math.sqrt(2.0 * gain_variance * log_term / len(gains)) + (
        7.0 * 2.0 * log_term / (3.0 * (len(gains) - 1))
    )
    assert result["round_alpha"] == pytest.approx(round_alpha)
    assert result["future_gain_mean"] == pytest.approx(gain_mean)
    assert result["future_gain_radius"] == pytest.approx(gain_radius)
    assert result["future_gain_lcb"] == pytest.approx(gain_mean - gain_radius)
    assert result["confidence_method"] == "exploratory_empirical_bernstein"
    assert "not a commit-assurance" in result["coverage_statement"]


def test_empirical_bernstein_can_tighten_low_variance_bounds():
    from rid import sequential_empirical_bernstein_bounds

    gains = [0.1 + (index % 3 - 1) * 0.001 for index in range(1000)]
    damages = [0.0 + (index % 3 - 1) * 0.001 for index in range(1000)]
    hoeffding = sequential_hoeffding_bounds(
        gains, damages, round_index=1,
        future_gain_bounds=(-1.0, 1.0),
        old_task_damage_bounds=(-1.0, 1.0),
    )
    empirical = sequential_empirical_bernstein_bounds(
        gains, damages, round_index=1,
        future_gain_bounds=(-1.0, 1.0),
        old_task_damage_bounds=(-1.0, 1.0),
    )
    assert empirical["future_gain_radius"] < hoeffding["future_gain_radius"]
    assert empirical["old_task_damage_radius"] < hoeffding["old_task_damage_radius"]


def test_empirical_bernstein_requires_two_observations_per_claim():
    from rid import sequential_empirical_bernstein_bounds

    with pytest.raises(ValueError, match="at least two observations"):
        sequential_empirical_bernstein_bounds([0.1], [0.0, 0.0], round_index=1)
