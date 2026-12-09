import pytest


def test_retired_goodpcba_loader_fails_closed(tmp_path):
    from rid.benchmarks.gnn_lab.goodpcba_loader import build_goodpcba_loaders

    with pytest.raises(RuntimeError, match="GOOD-PCBA is retired"):
        build_goodpcba_loaders(tmp_path)


def test_collated_loader_never_uses_unrestricted_pickle(monkeypatch, tmp_path):
    import rid.benchmarks.gnn_lab.goodpcba_loader as loader

    calls = {}

    class RestrictedTorch:
        @staticmethod
        def load(path, **kwargs):
            calls.update(kwargs)
            raise RuntimeError("restricted deserialization rejected payload")

    monkeypatch.setattr(
        loader, "_torch_stack", lambda: (RestrictedTorch, object, None, None)
    )
    with pytest.raises(RuntimeError, match="restricted deserialization"):
        loader._load_collated_dataset(tmp_path / "untrusted.pt")

    assert calls == {"map_location": "cpu", "weights_only": True}


def test_loader_rechecks_scaffold_group_separation():
    from rid.benchmarks.gnn_lab.goodpcba_loader import _validate_scaffold_partitions

    result = _validate_scaffold_partitions(
        train_group_ids=[1, 2],
        validation_group_ids=[3, 3, 4, 4],
        discovery_indices=[0, 1],
        validation_indices=[2, 3],
        declared_discovery_groups=[3],
        declared_validation_groups=[4],
    )
    assert result["train_scaffold_groups"] == 2
    assert result["discovery_scaffold_groups"] == 1
    assert result["validation_scaffold_groups"] == 1


def test_loader_rejects_training_validation_scaffold_leakage():
    from rid.benchmarks.gnn_lab.goodpcba_loader import _validate_scaffold_partitions

    with pytest.raises(ValueError, match="training and OOD-validation"):
        _validate_scaffold_partitions(
            train_group_ids=[1, 2],
            validation_group_ids=[2, 3],
            discovery_indices=[0],
            validation_indices=[1],
            declared_discovery_groups=[2],
            declared_validation_groups=[3],
        )


def test_loader_rejects_declared_group_indices_mismatch():
    from rid.benchmarks.gnn_lab.goodpcba_loader import _validate_scaffold_partitions

    with pytest.raises(ValueError, match="do not match declared"):
        _validate_scaffold_partitions(
            train_group_ids=[1],
            validation_group_ids=[2, 3],
            discovery_indices=[0],
            validation_indices=[1],
            declared_discovery_groups=[3],
            declared_validation_groups=[2],
        )


def test_loader_requires_complete_non_overlapping_validation_partition():
    from rid.benchmarks.gnn_lab.goodpcba_loader import _validate_scaffold_partitions

    with pytest.raises(ValueError, match="do not partition"):
        _validate_scaffold_partitions(
            train_group_ids=[1],
            validation_group_ids=[2, 3, 4],
            discovery_indices=[0],
            validation_indices=[1],
            declared_discovery_groups=[2],
            declared_validation_groups=[3],
        )
