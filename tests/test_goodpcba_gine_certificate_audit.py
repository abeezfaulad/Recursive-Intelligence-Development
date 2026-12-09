import pytest


def test_one_bond_deletion_is_deterministic_and_preserves_bidirected_edges():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    from rid.benchmarks.gnn_lab.goodpcba_gine_certificate_audit import (
        _delete_one_bond,
        _edge_pairs,
    )

    graph = Data(
        x=torch.tensor([[1, 1], [2, 1], [3, 2]], dtype=torch.long),
        edge_index=torch.tensor(
            [[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long
        ),
        edge_attr=torch.tensor([[1, 1], [1, 1], [2, 1], [2, 1]], dtype=torch.long),
        domain_id=torch.tensor([7], dtype=torch.long),
    )
    assert len(_edge_pairs(graph)) == 2
    first = _delete_one_bond(graph, seed=2026, graph_index=4)
    second = _delete_one_bond(graph, seed=2026, graph_index=4)
    assert first is not None and second is not None
    edited_a, chosen_a = first
    edited_b, chosen_b = second
    assert chosen_a == chosen_b
    assert torch.equal(edited_a.edge_index, edited_b.edge_index)
    assert edited_a.edge_index.shape[1] == 2
    assert edited_a.edge_attr.shape[0] == 2
    assert graph.edge_index.shape[1] == 4


def test_one_bond_deletion_rejects_unpaired_or_mismatched_reverse_edges():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    from rid.benchmarks.gnn_lab.goodpcba_gine_certificate_audit import _edge_pairs

    graph = Data(
        x=torch.tensor([[1], [2]], dtype=torch.long),
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        edge_attr=torch.tensor([[1]], dtype=torch.long),
    )
    with pytest.raises(ValueError, match="bidirected"):
        _edge_pairs(graph)
