"""Optional PyG smoke tests; skipped in the lightweight core CI environment."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.data import Batch
from rid.benchmarks.gnn_lab.synthetic import make_graphs
from rid.benchmarks.gnn_lab.models import GraphClassifier


def test_synthetic_graph_splits_are_well_formed():
    a = make_graphs(4, seed=101)
    b = make_graphs(4, seed=202)
    assert len(a) == len(b) == 4
    assert a[0].x.shape[1] == 8
    assert a[0].edge_index.shape[0] == 2
    assert not (a[0].x == b[0].x).all()


def test_gcn_and_gat_forward_shapes():
    batch = Batch.from_data_list(make_graphs(3, seed=303))
    for kind in ("gcn", "gat"):
        model = GraphClassifier(kind, in_channels=8)
        assert model(batch).shape == (3, 2)
