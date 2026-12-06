import json

import pytest


def test_loader_requires_a_recognized_pinned_preflight(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.gnn_lab.goodpcba_loader import build_goodpcba_loaders

    (tmp_path / "preflight-summary.json").write_text(json.dumps({
        "status": "metadata_preflight_passed_not_an_experiment",
        "archive_sha256": "wrong",
        "selected_processed_files": {},
    }))
    (tmp_path / "discovery-validation-groups.json").write_text(json.dumps({
        "source_split": "GOODPCBA scaffold covariate OOD validation",
        "discovery_graph_indices": [0],
        "validation_graph_indices": [1],
    }))
    with pytest.raises(ValueError, match="pinned dataset"):
        build_goodpcba_loaders(tmp_path)


def test_loader_rejects_overlapping_discovery_and_validation_indices(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.gnn_lab.goodpcba_loader import build_goodpcba_loaders
    from rid.benchmarks.gnn_lab.goodpcba_preflight import ARCHIVE_SHA256

    (tmp_path / "preflight-summary.json").write_text(json.dumps({
        "status": "metadata_preflight_passed_not_an_experiment",
        "archive_sha256": ARCHIVE_SHA256,
        "selected_processed_files": {},
    }))
    (tmp_path / "discovery-validation-groups.json").write_text(json.dumps({
        "source_split": "GOODPCBA scaffold covariate OOD validation",
        "discovery_graph_indices": [0, 1],
        "validation_graph_indices": [1, 2],
    }))
    with pytest.raises(ValueError, match="overlap"):
        build_goodpcba_loaders(tmp_path)


def test_collated_loader_wraps_pyg_dataset_correctly(tmp_path):
    torch = pytest.importorskip("torch")
    from torch_geometric.data import Data, InMemoryDataset
    from rid.benchmarks.gnn_lab.goodpcba_loader import _load_collated_dataset

    items = [
        Data(x=torch.ones((2, 3)), edge_index=torch.tensor([[0, 1], [1, 0]]),
             y=torch.tensor([[1.0, 0.0]])),
        Data(x=torch.ones((3, 3)), edge_index=torch.tensor([[0, 1], [1, 2]]),
             y=torch.tensor([[0.0, 1.0]])),
    ]
    data, slices = InMemoryDataset.collate(items)
    path = tmp_path / "tiny.pt"
    torch.save((data, slices), path)
    dataset = _load_collated_dataset(path)
    assert len(dataset) == 2
    assert dataset[0].x.shape == (2, 3)
    assert dataset[1].x.shape == (3, 3)
