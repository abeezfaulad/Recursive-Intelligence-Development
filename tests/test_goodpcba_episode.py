import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import Data

from rid.benchmarks.goodpcba_episode import make_goodpcba_episode_callbacks
from rid.core.evaluation import Candidate


def graph(value):
    return Data(
        x=torch.tensor([[float(value)], [float(value + 1)]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[1, 0], [1, 0]], dtype=torch.long),
        y=torch.tensor([[1.0]]),
    )


def test_callbacks_clone_initial_model_and_measure_paired_effects():
    initial = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        initial.weight.fill_(0.0)

    def adapt(model, support):
        values = [item.x.mean() for item in support]
        with torch.no_grad():
            model.weight.fill_(torch.stack(values).mean())
        return model

    def losses(model, partition):
        return [
            float((model.weight.detach().item() - item.x.mean().item()) ** 2)
            for item in partition
        ]

    callbacks = make_goodpcba_episode_callbacks(
        initial,
        no_change_candidate_id="no-change",
        adapt_fn=adapt,
        evaluate_losses_fn=losses,
        cluster_id_fn=None,
        random_seed=19,
    )
    candidate = Candidate(
        "edge-add", "add paired edge",
        payload=json.dumps({"operations": [
            {"operation_id": "f", "action": "update", "source": "0",
             "target": "1", "relation": "edge_attr:[1,0]",
             "replacement": {"source": "0", "target": "1",
                             "relation": "edge_attr:[2,0]"}},
            {"operation_id": "r", "action": "update", "source": "1",
             "target": "0", "relation": "edge_attr:[1,0]",
             "replacement": {"source": "1", "target": "0",
                             "relation": "edge_attr:[2,0]"}},
        ]}),
    )
    support = [graph(0), graph(2)]
    future = [graph(1), graph(3)]
    retention = [graph(0), graph(2)]
    result = callbacks.measure_candidate(candidate, support, future, retention)
    assert len(result["future_gains"]) == 2
    assert len(result["old_task_damages"]) == 2
    audit_records = callbacks.get_intervention_audits()
    assert len(audit_records) == 4
    assert {record.partition_role for record in audit_records} == {"support", "future"}
    assert [record.sequence_index for record in audit_records] == list(range(4))
    assert all(record.before_graph_sha256 != record.after_graph_sha256 for record in audit_records)
    assert len({record.intervention_sha256 for record in audit_records}) == 1
    assert np.allclose(result["future_gains"], [0.0, 0.0])
    assert np.allclose(result["old_task_damages"], [0.0, 0.0])
    query_loss = callbacks.query_evaluator(candidate, support, [graph(1), graph(2)])
    assert np.isfinite(query_loss)
    audit_records = callbacks.get_intervention_audits()
    assert len(audit_records) == 8
    assert sum(record.partition_role == "query" for record in audit_records) == 2
    assert initial.weight.item() == 0.0


def test_callbacks_allow_different_future_and_retention_partition_sizes():
    initial = torch.nn.Linear(1, 1, bias=False)

    def adapt(model, support):
        return model

    def losses(model, partition):
        return [0.1 for _ in partition]

    callbacks = make_goodpcba_episode_callbacks(
        initial, no_change_candidate_id="none",
        adapt_fn=adapt, evaluate_losses_fn=losses, cluster_id_fn=None,
    )
    candidate = Candidate("none", "no change")
    result = callbacks.measure_candidate(
        candidate,
        [graph(0)],
        [graph(1), graph(2), graph(3)],
        [graph(0), graph(1)],
    )
    assert len(result["future_gains"]) == 3
    assert len(result["old_task_damages"]) == 2


def test_callbacks_restore_global_random_states():
    initial = torch.nn.Linear(1, 1, bias=False)
    python_before = __import__("random").getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()

    callbacks = make_goodpcba_episode_callbacks(
        initial, no_change_candidate_id="none",
        adapt_fn=lambda model, support: model,
        evaluate_losses_fn=lambda model, partition: [0.2, 0.3],
        cluster_id_fn=None,
    )
    callbacks.query_evaluator(Candidate("none", "no change"), [graph(0)], [graph(1), graph(2)])
    assert __import__("random").getstate() == python_before
    after = np.random.get_state()
    assert all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
               for a, b in zip(numpy_before, after))
    assert torch.equal(torch_before, torch.random.get_rng_state())



def test_default_transform_edits_each_graph_inside_a_pyg_batch():
    from torch_geometric.data import Batch

    initial = torch.nn.Linear(1, 1, bias=False)
    callbacks = make_goodpcba_episode_callbacks(
        initial, no_change_candidate_id="none",
        adapt_fn=lambda model, support: model,
        evaluate_losses_fn=lambda model, partition: [0.2, 0.3],
        cluster_id_fn=None,
    )
    candidate = Candidate(
        "batch-edit", "paired edge",
        payload=json.dumps({"operations": [
            {"operation_id": "f", "action": "update", "source": "0",
             "target": "1", "relation": "edge_attr:[1,0]",
             "replacement": {"source": "0", "target": "1",
                             "relation": "edge_attr:[2,0]"}},
            {"operation_id": "r", "action": "update", "source": "1",
             "target": "0", "relation": "edge_attr:[1,0]",
             "replacement": {"source": "1", "target": "0",
                             "relation": "edge_attr:[2,0]"}},
        ]}),
    )
    # The callback's public query path exercises the default Batch transform.
    batch = Batch.from_data_list([graph(0), graph(2)])
    loss = callbacks.query_evaluator(candidate, [graph(0), graph(2)], batch)
    assert np.isfinite(loss)
    assert batch.edge_index.shape == (2, 4)



def test_goodpcba_callbacks_run_through_matched_episode_runner_without_query_leakage():
    from rid.benchmarks.structural_episode import (
        StructuralEpisode,
        run_matched_structural_episode,
    )

    initial = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        initial.weight.fill_(0.0)
    nonquery_evaluations = 0
    query_evaluations = 0

    def adapt(model, support):
        values = [item.x.mean() for item in support]
        with torch.no_grad():
            model.weight.fill_(torch.stack(values).mean())
        return model

    def losses(model, partition):
        nonlocal nonquery_evaluations, query_evaluations
        is_query = any(bool(getattr(item, "is_query", False)) for item in partition)
        if is_query:
            # Discovery and all selected-method validation must have completed
            # before the runner allows this callback to see query examples.
            assert nonquery_evaluations >= 8
            query_evaluations += 1
        else:
            nonquery_evaluations += 1
        return [
            float((model.weight.detach().item() - item.x.mean().item()) ** 2)
            for item in partition
        ]

    callbacks = make_goodpcba_episode_callbacks(
        initial,
        no_change_candidate_id="no-change",
        adapt_fn=adapt,
        evaluate_losses_fn=losses,
        cluster_id_fn=None,
        random_seed=23,
    )
    no_change = Candidate("no-change", "unchanged graph")
    edit = Candidate(
        "bond-update", "update both directed bond features",
        payload=json.dumps({"operations": [
            {"operation_id": "forward", "action": "update", "source": "0",
             "target": "1", "relation": "edge_attr:[1,0]",
             "replacement": {"source": "0", "target": "1",
                             "relation": "edge_attr:[2,0]"}},
            {"operation_id": "reverse", "action": "update", "source": "1",
             "target": "0", "relation": "edge_attr:[1,0]",
             "replacement": {"source": "1", "target": "0",
                             "relation": "edge_attr:[2,0]"}},
        ]}),
    )

    def make_partition(values, *, query=False):
        items = [graph(value) for value in values]
        if query:
            for item in items:
                item.is_query = True
        return items

    episode = StructuralEpisode(
        episode_id="episode-integration",
        support=make_partition([0, 2]),
        discovery=make_partition([1, 3]),
        validation=make_partition([1, 3]),
        query=make_partition([1, 2], query=True),
        retention=make_partition([0, 2]),
    )
    result = run_matched_structural_episode(
        episode,
        [no_change, edit],
        no_change_candidate_id="no-change",
        measure_candidate=callbacks.measure_candidate,
        query_evaluator=callbacks.query_evaluator,
        random_seed=23,
    )
    assert result.outcome("no_change").abstained is False
    assert result.outcome("random").candidate_id == "bond-update"
    assert result.outcome("greedy").candidate_id == "bond-update"
    assert result.outcome("rid").abstained is True
    assert query_evaluations == 2
    assert nonquery_evaluations >= 8
    assert initial.weight.item() == 0.0



def test_failed_multi_graph_intervention_does_not_commit_partial_audit_records():
    initial = torch.nn.Linear(1, 1, bias=False)
    callbacks = make_goodpcba_episode_callbacks(
        initial,
        no_change_candidate_id="none",
        adapt_fn=lambda model, support: model,
        evaluate_losses_fn=lambda model, partition: [0.1, 0.2],
        cluster_id_fn=None,
    )
    candidate = Candidate(
        "update-bond", "update bond features",
        payload=json.dumps({"operations": [
            {"operation_id": "f", "action": "update", "source": "0",
             "target": "1", "relation": "edge_attr:[1,0]",
             "replacement": {"source": "0", "target": "1",
                             "relation": "edge_attr:[2,0]"}},
            {"operation_id": "r", "action": "update", "source": "1",
             "target": "0", "relation": "edge_attr:[1,0]",
             "replacement": {"source": "1", "target": "0",
                             "relation": "edge_attr:[2,0]"}},
        ]}),
    )
    invalid = graph(2)
    invalid.edge_attr[0, 0] = 3
    with pytest.raises(ValueError, match="cannot update a missing relationship"):
        callbacks.measure_candidate(
            candidate,
            [graph(0)],
            [graph(1), invalid],
            [graph(0), graph(2)],
        )
    records = callbacks.get_intervention_audits()
    # The support edit completed; the two-graph future transform failed on its
    # second graph and must not leave a partial future audit entry behind.
    assert len(records) == 1
    assert records[0].partition_role == "support"



def test_callbacks_aggregate_graph_losses_to_equal_scaffold_cluster_means():
    from rid.benchmarks.goodpcba_episode import goodpcba_scaffold_cluster_ids

    initial = torch.nn.Linear(1, 1, bias=False)

    def molecular_graph(value, cluster, labels=(1.0,)):
        return Data(
            x=torch.tensor([[float(value)], [float(value + 1)]]),
            edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            edge_attr=torch.tensor([[1, 0], [1, 0]], dtype=torch.long),
            y=torch.tensor([list(labels)], dtype=torch.float32),
            domain_id=torch.tensor([cluster], dtype=torch.long),
        )

    callbacks = make_goodpcba_episode_callbacks(
        initial,
        no_change_candidate_id="none",
        adapt_fn=lambda model, support: model,
        evaluate_losses_fn=lambda model, partition: [
            float(item.x.mean()) for item in partition
            if bool(torch.isfinite(item.y).any())
        ],
        cluster_id_fn=goodpcba_scaffold_cluster_ids,
        random_seed=41,
    )
    future = [
        molecular_graph(0, 10),
        molecular_graph(2, 10),
        molecular_graph(4, 11),
        molecular_graph(6, 12),
        molecular_graph(8, 13, labels=(float("nan"),)),
    ]
    retention = [
        molecular_graph(1, 20),
        molecular_graph(3, 20),
        molecular_graph(7, 21),
    ]
    result = callbacks.measure_candidate(
        Candidate("none", "no change"),
        [molecular_graph(0, 1)],
        future,
        retention,
    )
    # Four evaluable future graphs collapse to three scaffold means; three
    # retention graphs collapse to two scaffold means.
    assert len(result["future_gains"]) == 3
    assert len(result["old_task_damages"]) == 2
    assert np.allclose(result["future_gains"], [0.0, 0.0, 0.0])
    assert np.allclose(result["old_task_damages"], [0.0, 0.0])
    query_loss = callbacks.query_evaluator(
        Candidate("none", "no change"),
        [molecular_graph(0, 1)],
        [
            molecular_graph(0, 30),
            molecular_graph(2, 30),
            molecular_graph(6, 31),
        ],
    )
    # Per-graph losses are 0.5, 2.5, 6.5. Equal-scaffold means are 1.5 and
    # 6.5, so the cluster-weighted query loss is 4.0 rather than 3.17.
    assert query_loss == pytest.approx(4.0)


def test_scaffold_cluster_aggregation_rejects_misaligned_cluster_ids():
    initial = torch.nn.Linear(1, 1, bias=False)
    callbacks = make_goodpcba_episode_callbacks(
        initial,
        no_change_candidate_id="none",
        adapt_fn=lambda model, support: model,
        evaluate_losses_fn=lambda model, partition: [0.1, 0.2, 0.3],
        cluster_id_fn=lambda partition: ["one"],
    )
    candidate = Candidate("none", "no change")
    with pytest.raises(ValueError, match="align one-to-one"):
        callbacks.measure_candidate(
            candidate, [graph(0), graph(1)],
            [graph(1), graph(2), graph(3)],
            [graph(0), graph(1), graph(2)],
        )
