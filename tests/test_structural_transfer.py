from rid.benchmarks.structural_transfer import run_one, run_simulation


def test_higher_order_relationship_discovery_is_reproducible():
    kwargs = {
        "discovery_episodes": 6,
        "validation_episodes": 8,
        "support_size": 48,
        "query_size": 64,
        "noise": 0.02,
    }
    first = run_one(12, **kwargs)
    second = run_one(12, **kwargs)
    assert first == second
    exact = next(row for row in first if row["method"] == "exact_flis")
    no_change = next(row for row in first if row["method"] == "no_change")
    assert exact["true_pair_interaction_dividend"] > 0
    assert exact["validation_mse"] < no_change["validation_mse"]


def test_simulation_reports_all_comparison_methods():
    runs, summary = run_simulation(
        seeds=3,
        discovery_episodes=4,
        validation_episodes=5,
        support_size=32,
        query_size=32,
        noise=0.05,
    )
    assert len(runs) == 3 * 11
    assert {row["method"] for row in summary} == {
        "no_change", "random_pair", "greedy_pair", "singleton_only",
        "exact_flis", "shuffled_flis", "all_edges", "polynomial_crossing", "polynomial_tuned",
        "rbf_kernel_tuned", "oracle",
    }
    assert all(row["mean_validation_mse"] >= 0 for row in summary)


def test_shuffled_flis_is_a_distinct_deterministic_negative_control():
    rows = run_one(
        19, discovery_episodes=4, validation_episodes=5,
        support_size=32, query_size=32, noise=0.05,
    )
    shuffled = next(row for row in rows if row["method"] == "shuffled_flis")
    exact = next(row for row in rows if row["method"] == "exact_flis")
    assert shuffled["selected_relationships"] != exact["selected_relationships"]
