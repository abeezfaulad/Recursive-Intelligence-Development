"""Label-preserving internal-state intervention tests for GOOD-PCBA GINE."""
import pytest

from rid.core.evaluation import Candidate
from rid.benchmarks.gnn_lab.goodpcba_gnn import (
    GoodPCBAGNN,
    make_goodpcba_gine_state_transform,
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
