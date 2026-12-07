import pytest

from rid.core.evaluation import Candidate
from rid.benchmarks.structural_episode import StructuralEpisode
from rid.benchmarks.goodpcba_study import (
    METHODS,
    analyze_goodpcba_grid,
    holm_adjust,
    run_goodpcba_five_arm_episode,
    run_goodpcba_preregistered_grid,
)


def _episode(with_audit=True, episode_id="synthetic-goodpcba", reverse_query=False):
    identity = {
        role: {
            "graph_ids": [f"{role}-g1", f"{role}-g2"],
            "cluster_ids": [f"{role}-s1", f"{role}-s2"],
        }
        for role in ("support", "discovery", "validation", "query", "retention")
    }
    query_partition = ("query-1", "query-2")
    if reverse_query:
        identity["query"]["graph_ids"].reverse()
        identity["query"]["cluster_ids"].reverse()
        query_partition = tuple(reversed(query_partition))
    return StructuralEpisode(
        episode_id=episode_id,
        support=("support-1", "support-2"),
        discovery=("discovery-1", "discovery-2"),
        validation=("validation-1", "validation-2"),
        query=query_partition,
        retention=("retention-1", "retention-2"),
        partition_identity=identity if with_audit else None,
    )


def _candidates():
    return (
        Candidate("no-change", "baseline"),
        Candidate("add-a", "candidate a", cost=0.01, payload='{"operations":[]}'),
        Candidate("add-b", "candidate b", cost=0.02, payload='{"operations":[]}'),
        Candidate("add-c", "candidate c", cost=0.03, payload='{"operations":[]}'),
    )


def test_five_arm_runner_uses_exact_flis_and_validates_before_query():
    events = []

    def measure(candidate, support, future, retention):
        role = "validation" if future[0].startswith("validation") else "discovery"
        events.append((role, candidate.candidate_id))
        gains = {
            "add-a": (0.40, 0.40),
            "add-b": (0.35, 0.35),
            "add-c": (0.30, 0.30),
        }[candidate.candidate_id]
        return {"future_gains": gains, "old_task_damages": (0.0, 0.0)}

    def coalition_loss(coalition, support, discovery):
        ids = {item.candidate_id for item in coalition}
        value = 1.0
        if "add-a" in ids:
            value -= 0.10
        if "add-b" in ids:
            value -= 0.08
        if "add-c" in ids:
            value -= 0.06
        if {"add-b", "add-c"} <= ids:
            value -= 0.20
        return value

    def query_vector(candidate, support, heldout):
        events.append(("query", candidate.candidate_id))
        value = {"no-change": 0.5, "add-a": 0.4, "add-b": 0.3, "add-c": 0.2}[
            candidate.candidate_id
        ]
        return (value, value + 0.02), ("scaffold-1", "scaffold-2")

    result = run_goodpcba_five_arm_episode(
        _episode(),
        _candidates(),
        no_change_candidate_id="no-change",
        measure_candidate=measure,
        query_loss_vector_evaluator=query_vector,
        coalition_loss_evaluator=coalition_loss,
        random_seed=2026,
        confidence_z=0.0,
        retention_budget=0.01,
    )

    assert tuple(item.method for item in result.outcomes) == METHODS
    assert result.coalition_evaluations == 8
    assert len(result.flis.interactions) == 7
    assert all(not item.abstained for item in result.outcomes)
    last_validation = max(i for i, item in enumerate(events) if item[0] == "validation")
    first_query = min(i for i, item in enumerate(events) if item[0] == "query")
    assert first_query > last_validation
    assert result.outcome("no_change").query_loss == pytest.approx(0.51)
    assert result.outcome("no_change").query_losses == (0.5, 0.52)
    assert result.outcome("no_change").query_cluster_ids == ("scaffold-1", "scaffold-2")
    assert result.outcome("rid_flis").candidate_id == "add-b"
    assert result.outcome("flis_ablation").candidate_id == "add-a"


def test_five_arm_runner_requires_verified_partition_identity():
    with pytest.raises(ValueError, match="partition_identity"):
        run_goodpcba_five_arm_episode(
            _episode(with_audit=False),
            _candidates(),
            no_change_candidate_id="no-change",
            measure_candidate=lambda *args: {},
            query_evaluator=lambda *args: 0.0,
            coalition_loss_evaluator=lambda *args: 1.0,
            random_seed=1,
        )


def test_exact_flis_candidate_pool_is_capped_before_exponential_work():
    candidates = [Candidate("none", "no change")]
    candidates.extend(Candidate(f"c{i}", f"candidate {i}") for i in range(9))
    with pytest.raises(ValueError, match="capped at 8"):
        run_goodpcba_five_arm_episode(
            _episode(),
            candidates,
            no_change_candidate_id="none",
            measure_candidate=lambda *args: {"future_gains": (1, 1), "old_task_damages": (0, 0)},
            query_evaluator=lambda *args: 0.0,
            coalition_loss_evaluator=lambda *args: 1.0,
            random_seed=1,
        )


def test_holm_adjustment_is_monotone_and_order_independent():
    result = holm_adjust({"greedy": 0.04, "random": 0.01, "ablation": 0.03})
    assert result == {"random": pytest.approx(0.03),
                      "ablation": pytest.approx(0.06),
                      "greedy": pytest.approx(0.06)}
    assert holm_adjust({"ablation": 0.03, "random": 0.01, "greedy": 0.04}) == result


@pytest.mark.parametrize("values", [{}, {"x": -0.1}, {"x": 1.1}, {"x": float("nan")}])
def test_holm_rejects_invalid_p_values(values):
    with pytest.raises(ValueError):
        holm_adjust(values)


def test_discovery_coalition_callback_uses_same_adaptation_and_cluster_free_mode():
    pytest.importorskip("torch")
    from rid.benchmarks.goodpcba_episode import make_goodpcba_coalition_loss_callback

    class TinyModel:
        def __init__(self):
            self.steps = 0

    adapted_models = []

    def adapt(model, support):
        model.steps += len(support)
        adapted_models.append(model)
        return model

    def transform(candidate, partition):
        return list(partition) + [candidate.candidate_id]

    def losses(model, discovery):
        return [float(model.steps + len(discovery))] * 2

    callback = make_goodpcba_coalition_loss_callback(
        TinyModel(),
        adapt_fn=adapt,
        evaluate_losses_fn=losses,
        random_seed=5,
        transform_fn=transform,
        cluster_id_fn=None,
    )
    a = Candidate("a", "a")
    b = Candidate("b", "b")
    value = callback((a, b), [1, 2], [3, 4])
    assert value == pytest.approx(8.0)
    assert len(adapted_models) == 1
    assert adapted_models[0].steps == 4


def test_preregistered_grid_runs_all_seed_budget_cells_with_cost_preflight():
    events = []

    def episode_factory(seed, budget):
        assert budget == 2
        return _episode(episode_id=f"episode-{seed}-{budget}")

    def candidate_factory(seed, budget):
        return _candidates()

    def callback_factory(seed, budget):
        def measure(candidate, support, future, retention):
            if future[0].startswith("validation"):
                events.append(("validation", seed, candidate.candidate_id))
            gain = {"add-a": 0.4, "add-b": 0.35, "add-c": 0.3}[candidate.candidate_id]
            return {
                "future_gains": (gain, gain),
                "old_task_damages": (0.0, 0.0),
                "old_task_damage_cluster_ids": ("retention-s1", "retention-s2"),
            }

        def query_vector(candidate, support, query):
            events.append(("query", seed, candidate.candidate_id))
            value = {"no-change": 0.5, "add-a": 0.4, "add-b": 0.3, "add-c": 0.2}[
                candidate.candidate_id
            ]
            return (value, value + 0.01), ("scaffold-a", "scaffold-b")

        def coalition_loss(coalition, support, discovery):
            ids = {item.candidate_id for item in coalition}
            return 1.0 - 0.1 * len(ids)

        return {
            "measure_candidate": measure,
            "query_loss_vector_evaluator": query_vector,
            "coalition_loss_evaluator": coalition_loss,
        }

    result = run_goodpcba_preregistered_grid(
        episode_factory=episode_factory,
        candidate_factory=candidate_factory,
        callback_factory=callback_factory,
        no_change_candidate_id="no-change",
        seeds=(2026, 2027),
        support_budgets=(2,),
        max_total_coalition_evaluations=16,
    )
    assert len(result.cells) == 2
    assert result.total_exact_coalition_evaluations == 16
    last_validation = max(i for i, item in enumerate(events) if item[0] == "validation")
    first_query = min(i for i, item in enumerate(events) if item[0] == "query")
    assert first_query > last_validation
    assert result.cells[0].result.outcome("rid_flis").query_losses is not None
    analysis = analyze_goodpcba_grid(result, n_resamples=200, seed=9)
    assert analysis["primary_hypothesis_passed"] is True
    assert analysis["retention_gate"]["status"] == "complete"
    assert analysis["retention_gate"]["noninferiority_passed"] is True
    assert analysis["statistical_gates_passed"] is True
    assert all(
        comparison["status"] == "complete"
        for comparison in analysis["comparisons"].values()
    )
    assert set(analysis["holm_adjusted_secondary_p_values"]) == {
        "random", "greedy", "flis_ablation"
    }


def test_preregistered_grid_rejects_excessive_exact_flis_cost_before_episode_load():
    called = []

    def episode_factory(seed, budget):
        called.append(True)
        return _episode()

    with pytest.raises(ValueError, match="exceeding"):
        run_goodpcba_preregistered_grid(
            episode_factory=episode_factory,
            candidate_factory=lambda seed, budget: _candidates(),
            callback_factory=lambda *args: {},
            no_change_candidate_id="no-change",
            seeds=(1,),
            support_budgets=(2,),
            max_total_coalition_evaluations=7,
        )
    assert called == []


def test_preregistered_grid_rejects_query_order_change_before_callbacks():
    callbacks_called = []

    def episode_factory(seed, budget):
        return _episode(
            episode_id=f"episode-{seed}-{budget}",
            reverse_query=(seed == 2),
        )

    with pytest.raises(ValueError, match="identities/order"):
        run_goodpcba_preregistered_grid(
            episode_factory=episode_factory,
            candidate_factory=lambda seed, budget: _candidates(),
            callback_factory=lambda *args: callbacks_called.append(True) or {},
            no_change_candidate_id="no-change",
            seeds=(1, 2),
            support_budgets=(2,),
            max_total_coalition_evaluations=16,
        )
    assert callbacks_called == []


def test_model_state_intervention_keeps_molecular_partition_unchanged():
    torch = pytest.importorskip("torch")
    from rid.benchmarks.goodpcba_episode import make_goodpcba_episode_callbacks

    initial_model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        initial_model.weight.fill_(1.0)

    def model_transform(model, candidate):
        with torch.no_grad():
            model.weight.add_(float(candidate.payload))
        return model

    callbacks = make_goodpcba_episode_callbacks(
        initial_model,
        no_change_candidate_id="no-change",
        adapt_fn=lambda model, support: model,
        evaluate_losses_fn=lambda model, graphs: [
            float(model.weight.detach().cpu().item()) for _ in graphs
        ],
        random_seed=7,
        candidate_model_transform_fn=model_transform,
        cluster_id_fn=None,
    )
    support = ["support-1", "support-2"]
    future = ["future-1", "future-2"]
    retention = ["retention-1", "retention-2"]
    before = (list(support), list(future), list(retention))
    samples = callbacks.measure_candidate(
        Candidate("internal-update", "model-state update", payload="1.0"),
        support,
        future,
        retention,
    )
    assert samples["future_gains"] == (-1.0, -1.0)
    assert samples["old_task_damages"] == (1.0, 1.0)
    assert (support, future, retention) == before
    assert float(initial_model.weight.detach().cpu().item()) == pytest.approx(1.0)


def test_exact_flis_coalition_callback_supports_model_state_updates():
    torch = pytest.importorskip("torch")
    from rid.benchmarks.goodpcba_episode import make_goodpcba_coalition_loss_callback

    initial_model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        initial_model.weight.fill_(1.0)

    def model_transform(model, candidate):
        with torch.no_grad():
            model.weight.add_(float(candidate.payload))
        return model

    callback = make_goodpcba_coalition_loss_callback(
        initial_model,
        adapt_fn=lambda model, support: model,
        evaluate_losses_fn=lambda model, graphs: [
            float(model.weight.detach().cpu().item()) for _ in graphs
        ],
        random_seed=11,
        candidate_model_transform_fn=model_transform,
        cluster_id_fn=None,
    )
    candidate = Candidate("internal-update", "model-state update", payload="0.5")
    assert callback((), ["s1", "s2"], ["d1", "d2"]) == pytest.approx(1.0)
    assert callback((candidate,), ["s1", "s2"], ["d1", "d2"]) == pytest.approx(1.5)
    assert float(initial_model.weight.detach().cpu().item()) == pytest.approx(1.0)
