from rid.benchmarks.synthetic import Config, POLICIES, SCENARIOS, run_benchmark, run_one


def test_run_is_reproducible():
    cfg = Config(seeds=2, support_tasks=12, query_tasks=20, candidates=4, dimensions=3)
    first, _ = run_benchmark(cfg, scenarios=["gaussian"])
    second, _ = run_benchmark(cfg, scenarios=["gaussian"])
    assert first == second


def test_all_policies_are_reported_for_each_seed():
    cfg = Config(seeds=2, support_tasks=12, query_tasks=20, candidates=4, dimensions=3)
    rows = run_one("gaussian", 0, cfg)
    assert {row.policy for row in rows} == set(POLICIES)
    assert len(rows) == len(POLICIES)


def test_all_scenarios_are_supported():
    cfg = Config(seeds=2, support_tasks=12, query_tasks=20, candidates=4, dimensions=3)
    rows, summary = run_benchmark(cfg)
    assert {row.scenario for row in rows} == set(SCENARIOS)
    assert len(summary) == len(SCENARIOS) * len(POLICIES)


def test_no_change_has_zero_gain_and_damage():
    cfg = Config(seeds=2, support_tasks=12, query_tasks=20, candidates=4, dimensions=3)
    rows = run_one("gaussian", 0, cfg)
    no_change = next(row for row in rows if row.policy == "no_change")
    assert no_change.mean_future_gain == 0
    assert no_change.mean_old_task_damage == 0
