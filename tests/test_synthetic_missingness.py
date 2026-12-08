from rid.benchmarks.synthetic import Config, run_benchmark


def test_missingness_stress_scenarios_report_coverage_and_conditional_false_admission():
    rows, summary = run_benchmark(
        Config(seeds=2, support_tasks=8, query_tasks=6, candidates=4,
               dimensions=3, output_dir="unused"),
        scenarios=("missing_at_random", "missing_not_at_random"),
    )
    assert len(rows) == 2 * 2 * 6
    assert {row["scenario"] for row in summary} == {
        "missing_at_random", "missing_not_at_random"
    }
    assert all("coverage" in row and "all_abstain" in row for row in summary)
    assert all("false_admission_rate_conditional_on_admission" in row for row in summary)
