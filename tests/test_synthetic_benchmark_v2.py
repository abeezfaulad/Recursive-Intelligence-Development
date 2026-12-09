from rid.benchmarks.synthetic_v2 import (
    Config, POLICIES, _actions, _hoeffding_radius, _reward, aggregate, run_one,
)


def test_matched_support_validation_query_policy_schema():
    cfg = Config(seeds=2, discovery_tasks=12, validation_tasks=12, query_tasks=20,
                 old_discovery_tasks=12, old_validation_tasks=12)
    rows = run_one("major_shift", 3, cfg)
    assert len(rows) == len(POLICIES)
    assert {r.policy for r in rows} == set(POLICIES)
    assert all(r.admitted in (0, 1) for r in rows)


def test_action_space_includes_empty_singles_and_pairs():
    actions = _actions(3)
    assert len(actions) == 1 + 3 + 3
    assert () in actions and (0,) in actions and (0, 1) in actions


def test_hoeffding_radius_decreases_with_sample_size():
    assert _hoeffding_radius(1.0, 100, 0.05) < _hoeffding_radius(1.0, 25, 0.05)


def test_metrics_use_conditional_false_admission_denominator():
    from rid.benchmarks.synthetic_v2 import RunResult
    rows = [
        RunResult("gaussian", 0, "no_change", "abstain", 0, 0, 0, 0, 0),
        RunResult("gaussian", 1, "no_change", "abstain", 0, 0, 0, 0, 0),
        RunResult("gaussian", 0, "greedy", "0", 1, 0, 0, -0.1, 1),
        RunResult("gaussian", 1, "greedy", "1", 1, 1, 0, 0.5, 0),
    ]
    result = aggregate(rows)
    no_change = next(x for x in result if x["scenario"] == "gaussian" and x["policy"] == "no_change")
    greedy = next(x for x in result if x["scenario"] == "gaussian" and x["policy"] == "greedy")
    assert no_change["coverage"] == 0
    assert no_change["conditional_false_admission_rate"] is None
    assert greedy["coverage"] == 1
    assert greedy["conditional_false_admission_rate"] == 0.5


def test_summary_reports_paired_difference_against_no_change():
    from rid.benchmarks.synthetic_v2 import RunResult
    rows = [
        RunResult("gaussian", 0, "no_change", "abstain", 0, 0, 0, 0, 0),
        RunResult("gaussian", 1, "no_change", "abstain", 0, 0, 0, 0, 0),
        RunResult("gaussian", 0, "greedy", "0", 1, 1, 0, 0.4, 0),
        RunResult("gaussian", 1, "greedy", "1", 1, 1, 0, -0.2, 1),
        RunResult("gaussian", 0, "risk_adjusted_single", "0", 1, 1, 0, 0.1, 0),
        RunResult("gaussian", 1, "risk_adjusted_single", "1", 1, 1, 0, 0.2, 0),
    ]
    result = aggregate(rows)
    greedy = next(x for x in result if x["scenario"] == "gaussian" and x["policy"] == "greedy")
    assert abs(greedy["paired_vs_no_change_mean"] - 0.1) < 1e-12
    assert greedy["paired_vs_no_change_se"] > 0
    assert abs(greedy["paired_vs_risk_adjusted_single_mean"] - (-0.05)) < 1e-12
    assert greedy["paired_vs_risk_adjusted_single_se"] > 0
    assert greedy["paired_vs_risk_adjusted_single_ci95_low"] < greedy["paired_vs_risk_adjusted_single_ci95_high"]
    assert greedy["paired_vs_risk_adjusted_single_win_rate"] == 0.5


def test_flis_pair_dividend_is_the_true_second_order_term():
    import random
    world = (
        [[0.1], [0.15]],
        {(0, 1): [0.2]},
        [0.1, 0.1],
        [0.01, 0.01],
    )
    rng = random.Random(1)
    empty = _reward((), [1.0], world, 0.0, rng)
    first = _reward((0,), [1.0], world, 0.0, rng)
    second = _reward((1,), [1.0], world, 0.0, rng)
    pair = _reward((0, 1), [1.0], world, 0.0, rng)
    dividend = pair - first - second + empty
    assert abs(dividend - 0.2) < 1e-12
