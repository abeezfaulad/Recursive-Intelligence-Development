"""Label-preserving internal-state intervention tests for GOOD-PCBA GINE."""
import pytest

from rid.core.evaluation import Candidate
from rid.structure import RIDStructure, Relationship
from rid.benchmarks.gnn_lab.goodpcba_gnn import (
    GoodPCBAGNN,
    make_goodpcba_gine_state_transform,
    propose_goodpcba_gine_state_interventions,
    propose_goodpcba_rid_relationship_gate_interventions,
)


def _small_gine():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    return GoodPCBAGNN(
        atom_feature_cardinalities=(5, 4),
        bond_feature_cardinalities=(4, 3),
        num_tasks=3,
        hidden_channels=8,
        dropout=0.0,
    )


def test_gine_state_transform_changes_only_declared_bond_embedding():
    model = _small_gine()
    import torch

    name = "bond_embeddings.0.weight"
    before = dict(model.named_parameters())[name].detach().clone()
    transform = make_goodpcba_gine_state_transform({
        "attenuate-bond-category": (name, 0.75),
    })
    candidate = Candidate("attenuate-bond-category", "test internal state edit")
    returned = transform(model, candidate)
    after = dict(returned.named_parameters())[name].detach()
    torch.testing.assert_close(after, before * 0.75)


def test_gine_state_transform_changes_message_mlp_parameter():
    model = _small_gine()
    import torch

    name = "conv1.nn.0.weight"
    before = dict(model.named_parameters())[name].detach().clone()
    transform = make_goodpcba_gine_state_transform({
        "message-gain": (name, 1.1),
    })
    transform(model, Candidate("message-gain", "test message-state edit"))
    after = dict(model.named_parameters())[name].detach()
    torch.testing.assert_close(after, before * 1.1)


def test_gine_state_transform_rejects_non_structural_parameter_paths():
    with pytest.raises(ValueError, match="only bond_embeddings"):
        make_goodpcba_gine_state_transform({
            "classifier-change": ("head.weight", 0.9),
        })


def test_gine_state_transform_rejects_identity_and_invalid_scales():
    with pytest.raises(ValueError, match="different from one"):
        make_goodpcba_gine_state_transform({
            "no-op": ("bond_embeddings.0.weight", 1.0),
        })
    with pytest.raises(ValueError, match="finite, positive"):
        make_goodpcba_gine_state_transform({
            "invalid": ("bond_embeddings.0.weight", 0.0),
        })


def test_gine_state_transform_requires_registered_candidate_and_parameter():
    model = _small_gine()
    transform = make_goodpcba_gine_state_transform({
        "known": ("bond_embeddings.0.weight", 0.9),
    })
    with pytest.raises(ValueError, match="no GINE state intervention"):
        transform(model, Candidate("unknown", "unknown"))
    missing = make_goodpcba_gine_state_transform({
        "missing": ("bond_embeddings.99.weight", 0.9),
    })
    with pytest.raises(ValueError, match="no parameter named"):
        missing(model, Candidate("missing", "missing"))


def test_gine_candidate_proposer_returns_bounded_candidates_and_transform():
    model = _small_gine()
    import torch

    candidates, transform = propose_goodpcba_gine_state_interventions(model)
    assert 1 <= len(candidates) <= 8
    assert len({item.candidate_id for item in candidates}) == len(candidates)
    first = candidates[0]
    parameter_name = first.candidate_id.split("gine-state:", 1)[1].rsplit(":scale=", 1)[0]
    before = dict(model.named_parameters())[parameter_name].detach().clone()
    transform(model, first)
    after = dict(model.named_parameters())[parameter_name].detach()
    assert not torch.equal(before, after)


def test_gine_candidate_proposer_enforces_exact_flis_budget():
    model = _small_gine()
    with pytest.raises(ValueError, match="exceeds max_candidates"):
        propose_goodpcba_gine_state_interventions(
            model, scales=(0.8, 0.9, 1.1), max_candidates=8
        )


def test_gine_state_transform_wires_into_matched_callbacks_without_graph_edits():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.goodpcba_episode import make_goodpcba_episode_callbacks

    model = _small_gine()
    candidates, transform = propose_goodpcba_gine_state_interventions(
        model, parameter_names=("bond_embeddings.0.weight",), scales=(0.9,)
    )
    candidate = candidates[0]
    before = dict(model.named_parameters())["bond_embeddings.0.weight"].detach().clone()
    support = ("support-a", "support-b")
    future = ("future-a", "future-b", "future-c")
    retention = ("old-a", "old-b")

    def adapt_fn(copy_model, supplied_support):
        assert supplied_support == support
        return copy_model

    def evaluate_losses_fn(copy_model, partition):
        value = float(
            copy_model.bond_embeddings[0].weight.detach().abs().mean().cpu()
        )
        return [value for _ in partition]

    callbacks = make_goodpcba_episode_callbacks(
        model,
        no_change_candidate_id="no-change",
        adapt_fn=adapt_fn,
        evaluate_losses_fn=evaluate_losses_fn,
        candidate_model_transform_fn=transform,
        cluster_id_fn=lambda partition: tuple(f"cluster-{i}" for i in range(len(partition))),
    )
    samples = callbacks.measure_candidate(candidate, support, future, retention)
    assert len(samples["future_gains"]) == 3
    assert len(samples["old_task_damages"]) == 2
    assert callbacks.query_evaluator(candidate, support, future) >= 0
    torch = pytest.importorskip("torch")
    torch.testing.assert_close(
        dict(model.named_parameters())["bond_embeddings.0.weight"].detach(), before
    )
    assert support == ("support-a", "support-b")
    assert future == ("future-a", "future-b", "future-c")
    assert retention == ("old-a", "old-b")



def test_gine_edge_perturbation_certificate_bounds_actual_logits():
    torch = pytest.importorskip("torch")
    pyg = pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch, Data
    from rid.benchmarks.gnn_lab.goodpcba_gnn import (
        goodpcba_gine_edge_stability_bound,
    )

    structure = RIDStructure(
        tuple(f"h{i}" for i in range(8)),
        (
            Relationship("h0", "h1", "r0", 0.7),
            Relationship("h2", "h3", "r1", 1.1),
        ),
    )
    model = GoodPCBAGNN(
        atom_feature_cardinalities=(6, 5),
        bond_feature_cardinalities=(5, 4),
        num_tasks=2,
        hidden_channels=8,
        dropout=0.0,
        rid_structure=structure,
        rid_relationship_gates=(0.8, 1.2),
        include_relationship_interactions=True,
    )
    model.eval()

    common_edges = [[0, 1], [1, 0], [2, 3], [3, 2]]
    removed_edges = [[1, 2], [2, 1]]
    edge_a = common_edges + removed_edges
    edge_b = common_edges
    common_attr = [[1, 1], [1, 1], [2, 1], [2, 1]]
    removed_attr = [[3, 2], [3, 2]]

    def make_batch(edges, attrs):
        edge_index = torch.tensor(edges, dtype=torch.long).T.contiguous()
        edge_attr = torch.tensor(attrs, dtype=torch.long)
        data = Data(
            x=torch.tensor(
                [[1, 1], [2, 1], [3, 2], [4, 2]], dtype=torch.long
            ),
            edge_index=edge_index,
            edge_attr=edge_attr,
        )
        return Batch.from_data_list([data])

    graph_a = make_batch(edge_a, common_attr + removed_attr)
    graph_b = make_batch(edge_b, common_attr)
    certificate = goodpcba_gine_edge_stability_bound(
        model, graph_a, graph_b
    )
    with torch.no_grad():
        logits_a = model(graph_a)
        logits_b = model(graph_b)
        observed = float(torch.linalg.vector_norm(logits_a - logits_b).cpu())
    assert observed <= certificate["logit_l2_difference_bound"] + 1e-6
    assert certificate["changed_directed_edges"] == 2
    assert certificate["max_changed_in_edges_per_node"] == 1
    assert len(certificate["layer_certificates"]) == 2
    assert certificate["logit_l2_difference_bound"] >= 0.0

def test_gine_state_intervention_runs_through_real_gine_forward_and_coalition():
    torch = pytest.importorskip("torch")
    pyg = pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    from rid.benchmarks.goodpcba_episode import (
        make_goodpcba_episode_callbacks,
        make_goodpcba_coalition_loss_callback,
    )
    from rid.benchmarks.gnn_lab.goodpcba_gnn import (
        adapt_goodpcba_gnn,
        goodpcba_per_graph_losses,
    )

    structure = RIDStructure(
        tuple(f"h{index}" for index in range(8)),
        (
            Relationship("h0", "h1", "latent-coupling", 0.7),
            Relationship("h2", "h3", "latent-support", 1.2),
        ),
    )
    model = GoodPCBAGNN(
        atom_feature_cardinalities=(5, 4),
        bond_feature_cardinalities=(4, 3),
        num_tasks=3,
        hidden_channels=8,
        dropout=0.0,
        rid_structure=structure,
        rid_relationship_gates=(0.0, 0.0),
    )

    def graph(index):
        return Data(
            x=torch.tensor([[1, 1], [2, 1], [3, 2]], dtype=torch.long),
            edge_index=torch.tensor(
                [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long
            ),
            edge_attr=torch.tensor(
                [[1, 1], [1, 1], [2, 2], [2, 2]], dtype=torch.long
            ),
            y=torch.tensor(
                [[float(index % 2), float((index + 1) % 2), 1.0]],
                dtype=torch.float32,
            ),
        )

    support = [graph(i) for i in range(4)]
    discovery = [graph(i + 4) for i in range(4)]
    future = [graph(i + 8) for i in range(4)]
    retention = [graph(i + 12) for i in range(4)]
    query = [graph(i + 16) for i in range(4)]
    candidates, transform = propose_goodpcba_rid_relationship_gate_interventions(
        model, max_candidates=8
    )
    candidate = candidates[0]

    def adapt_fn(copy_model, fixed_support):
        return adapt_goodpcba_gnn(
            copy_model,
            fixed_support,
            steps=1,
            batch_size=2,
            learning_rate=1e-3,
            weight_decay=1e-5,
        )

    callbacks = make_goodpcba_episode_callbacks(
        model,
        no_change_candidate_id="no-change",
        adapt_fn=adapt_fn,
        evaluate_losses_fn=goodpcba_per_graph_losses,
        candidate_model_transform_fn=transform,
        random_seed=2026,
        cluster_id_fn=lambda partition: tuple(
            f"scaffold-{index}" for index in range(len(partition))
        ),
    )
    samples = callbacks.measure_candidate(candidate, support, future, retention)
    assert len(samples["future_gains"]) == 4
    assert len(samples["old_task_damages"]) == 4
    assert all(torch.isfinite(torch.tensor(value)) for value in samples["future_gains"])
    assert all(torch.isfinite(torch.tensor(value)) for value in samples["old_task_damages"])
    assert torch.isfinite(torch.tensor(callbacks.query_evaluator(candidate, support, query)))

    coalition_loss = make_goodpcba_coalition_loss_callback(
        model,
        adapt_fn=adapt_fn,
        evaluate_losses_fn=goodpcba_per_graph_losses,
        candidate_model_transform_fn=transform,
        random_seed=2026,
        cluster_id_fn=lambda partition: tuple(
            f"scaffold-{index}" for index in range(len(partition))
        ),
    )
    value = coalition_loss((candidate,), support, discovery)
    assert torch.isfinite(torch.tensor(value))


def test_goodpcba_gine_integrates_rid_relationship_map_differentiably():
    torch = pytest.importorskip("torch")
    pyg = pytest.importorskip("torch_geometric")
    from torch_geometric.data import Batch, Data

    structure = RIDStructure(
        tuple(f"h{index}" for index in range(8)),
        (
            Relationship("h0", "h1", "latent-coupling", 0.7),
            Relationship("h2", "h3", "latent-support", 1.2),
        ),
    )
    model = GoodPCBAGNN(
        atom_feature_cardinalities=(5, 4),
        bond_feature_cardinalities=(4, 3),
        num_tasks=3,
        hidden_channels=8,
        dropout=0.0,
        rid_structure=structure,
    )
    graphs = [
        Data(
            x=torch.tensor([[1, 1], [2, 1], [3, 2]], dtype=torch.long),
            edge_index=torch.tensor(
                [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long
            ),
            edge_attr=torch.tensor(
                [[1, 1], [1, 1], [2, 2], [2, 2]], dtype=torch.long
            ),
            y=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
        )
        for _ in range(2)
    ]
    batch = Batch.from_data_list(graphs)
    logits = model(batch)
    assert logits.shape == (2, 3)
    assert model.rid_structural_feature_dim == 8 + 2 + 1
    assert model.head.in_features == 11
    pooled = torch.linspace(-0.5, 0.5, 16).reshape(2, 8)
    mapped = model.apply_rid_structure_features(pooled)
    expected = torch.tensor(
        [structure.transform((row.tolist(),))[0] for row in pooled],
        dtype=pooled.dtype,
    )
    torch.testing.assert_close(mapped, expected)
    assert "rid_relationship_indices" in model.state_dict()
    assert "rid_relationship_weights" in model.state_dict()
    logits.square().mean().backward()
    gradient = model.conv1.nn[0].weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()

    without_pair_interactions = GoodPCBAGNN(
        atom_feature_cardinalities=(5, 4),
        bond_feature_cardinalities=(4, 3),
        num_tasks=3,
        hidden_channels=8,
        dropout=0.0,
        rid_structure=structure,
        include_relationship_interactions=False,
    )
    assert without_pair_interactions.rid_structural_feature_dim == 8 + 2
    assert without_pair_interactions(batch).shape == (2, 3)


def test_goodpcba_gine_rejects_latent_structure_width_mismatch():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    structure = RIDStructure(
        ("h0", "h1"),
        (Relationship("h0", "h1", "coupled"),),
    )
    with pytest.raises(ValueError, match="node count must equal hidden_channels"):
        GoodPCBAGNN(
            atom_feature_cardinalities=(5, 4),
            bond_feature_cardinalities=(4, 3),
            num_tasks=3,
            hidden_channels=8,
            rid_structure=structure,
        )


def test_rid_relationship_gate_candidates_activate_features_and_interactions():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    import copy
    import torch

    structure = RIDStructure(
        tuple(f"h{index}" for index in range(8)),
        (
            Relationship("h0", "h1", "latent-a", 0.7),
            Relationship("h2", "h3", "latent-b", 1.2),
        ),
    )
    model = GoodPCBAGNN(
        atom_feature_cardinalities=(5, 4),
        bond_feature_cardinalities=(4, 3),
        num_tasks=3,
        hidden_channels=8,
        dropout=0.0,
        rid_structure=structure,
        rid_relationship_gates=(0.0, 0.0),
    )
    candidates, transform = propose_goodpcba_rid_relationship_gate_interventions(model)
    assert len(candidates) == 2
    assert "rid_relationship_gates" in model.state_dict()

    pooled = torch.ones((1, 8))
    baseline_features = model.apply_rid_structure_features(pooled)
    assert baseline_features.shape == (1, 11)
    assert torch.equal(baseline_features[:, 8:], torch.zeros((1, 3)))

    one_edge_model = copy.deepcopy(model)
    transform(one_edge_model, candidates[0])
    one_edge_features = one_edge_model.apply_rid_structure_features(pooled)
    torch.testing.assert_close(one_edge_features[0, 8], torch.tensor(0.7))
    assert one_edge_features[0, 9].item() == 0.0
    assert one_edge_features[0, 10].item() == 0.0

    two_edge_model = copy.deepcopy(model)
    for candidate in candidates:
        transform(two_edge_model, candidate)
    two_edge_features = two_edge_model.apply_rid_structure_features(pooled)
    torch.testing.assert_close(
        two_edge_features[0, 10], torch.tensor(0.7 * 1.2)
    )
    assert tuple(float(x) for x in model.rid_relationship_gates.tolist()) == (0.0, 0.0)


def test_rid_relationship_gate_proposer_rejects_no_inactive_edges_and_bad_pool():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    structure = RIDStructure(
        tuple(f"h{index}" for index in range(8)),
        (
            Relationship("h0", "h1", "latent-a"),
            Relationship("h2", "h3", "latent-b"),
        ),
    )
    active_model = GoodPCBAGNN(
        (5, 4), (4, 3), 3, hidden_channels=8, rid_structure=structure
    )
    with pytest.raises(ValueError, match="no inactive relationship"):
        propose_goodpcba_rid_relationship_gate_interventions(active_model)

    oversized = RIDStructure(
        tuple(f"h{index}" for index in range(8)),
        tuple(
            Relationship(source, target, f"latent-{index}")
            for index, (source, target) in enumerate(
                (("h0", "h1"), ("h1", "h2"), ("h2", "h3"),
                 ("h3", "h4"), ("h4", "h5"), ("h5", "h6"),
                 ("h6", "h7"), ("h7", "h0"), ("h0", "h2"))
            )
        ),
    )
    oversized_model = GoodPCBAGNN(
        (5, 4), (4, 3), 3, hidden_channels=8,
        rid_structure=oversized, rid_relationship_gates=(0.0,) * 9,
    )
    with pytest.raises(ValueError, match="exceeds max_candidates"):
        propose_goodpcba_rid_relationship_gate_interventions(
            oversized_model, max_candidates=8
        )


def test_goodpcba_gine_bounds_structural_feature_expansion_before_model_creation():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    structure = RIDStructure(
        tuple(f"h{index}" for index in range(8)),
        (
            Relationship("h0", "h1", "edge-a"),
            Relationship("h2", "h3", "edge-b"),
            Relationship("h4", "h5", "edge-c"),
        ),
    )
    with pytest.raises(ValueError, match="structural feature count 14 exceeds"):
        GoodPCBAGNN(
            atom_feature_cardinalities=(5, 4),
            bond_feature_cardinalities=(4, 3),
            num_tasks=3,
            hidden_channels=8,
            rid_structure=structure,
            max_structural_features=13,
        )
    model = GoodPCBAGNN(
        atom_feature_cardinalities=(5, 4),
        bond_feature_cardinalities=(4, 3),
        num_tasks=3,
        hidden_channels=8,
        rid_structure=structure,
        max_structural_features=14,
    )
    assert model.rid_structural_feature_dim == 14


def test_rid_relationship_gate_transform_rejects_weight_mismatch():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    base_structure = RIDStructure(
        tuple(f"h{index}" for index in range(8)),
        (Relationship("h0", "h1", "latent-a", 0.7),),
    )
    changed_structure = RIDStructure(
        tuple(f"h{index}" for index in range(8)),
        (Relationship("h0", "h1", "latent-a", 0.8),),
    )
    base_model = GoodPCBAGNN(
        (5, 4), (4, 3), 3, hidden_channels=8,
        rid_structure=base_structure, rid_relationship_gates=(0.0,),
    )
    changed_model = GoodPCBAGNN(
        (5, 4), (4, 3), 3, hidden_channels=8,
        rid_structure=changed_structure, rid_relationship_gates=(0.0,),
    )
    candidates, transform = propose_goodpcba_rid_relationship_gate_interventions(base_model)
    with pytest.raises(ValueError, match="ordering/weights"):
        transform(changed_model, candidates[0])
