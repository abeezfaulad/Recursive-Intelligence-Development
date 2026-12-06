import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import Data

from rid.core.evaluation import Candidate
from rid.benchmarks.goodpcba_interventions import (
    apply_goodpcba_candidate,
    apply_goodpcba_intervention,
    edge_relation,
    goodpcba_data_to_structural_graph,
)
from rid.benchmarks.structural_intervention import (
    Relationship,
    RelationshipOperation,
    StructuralIntervention,
)


def sample_data():
    return Data(
        x=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[1, 0], [1, 0]], dtype=torch.long),
        y=torch.tensor([[1.0, float("nan")]]),
    )


def test_goodpcba_adapter_applies_intervention_to_clone_and_preserves_features():
    data = sample_data()
    before_x = data.x.clone()
    before_y = data.y.clone()
    relation = edge_relation(torch.tensor([2, 0]))
    intervention = StructuralIntervention("add-bond", (
        RelationshipOperation("add-forward", "add", Relationship("1", "2", relation)),
        RelationshipOperation("add-reverse", "add", Relationship("2", "1", relation)),
    ))
    edited, audit = apply_goodpcba_intervention(data, intervention)
    assert edited is not data
    assert edited.edge_index.shape == (2, 4)
    assert torch.equal(edited.x, before_x)
    assert torch.allclose(edited.y, before_y, equal_nan=True)
    assert data.edge_index.shape == (2, 2)
    assert audit.added == 2
    assert audit.before_hash == goodpcba_data_to_structural_graph(data).canonical_hash()


def test_goodpcba_adapter_removes_bidirectional_bond():
    data = sample_data()
    relation = edge_relation(torch.tensor([1, 0]))
    intervention = StructuralIntervention("remove-bond", (
        RelationshipOperation("remove-forward", "remove", Relationship("0", "1", relation)),
        RelationshipOperation("remove-reverse", "remove", Relationship("1", "0", relation)),
    ))
    edited, audit = apply_goodpcba_intervention(data, intervention)
    assert edited.edge_index.shape == (2, 0)
    assert edited.edge_attr.shape == (0, 2)
    assert audit.removed == 2


def test_goodpcba_adapter_rejects_attribute_width_mismatch():
    data = sample_data()
    relation = edge_relation(torch.tensor([1, 0, 1]))
    intervention = StructuralIntervention("bad-width", (
        RelationshipOperation("add-forward", "add", Relationship("1", "2", relation)),
        RelationshipOperation("add-reverse", "add", Relationship("2", "1", relation)),
    ))
    with pytest.raises(ValueError, match="width"):
        apply_goodpcba_intervention(data, intervention)
    assert data.edge_index.shape == (2, 2)


def test_goodpcba_adapter_fails_closed_on_other_edge_aligned_metadata():
    data = sample_data()
    data.edge_weight = torch.tensor([0.5, 0.5])
    intervention = StructuralIntervention("remove-edge", (
        RelationshipOperation(
            "remove", "remove", Relationship("0", "1", edge_relation(torch.tensor([1, 0])))
        ),
    ))
    with pytest.raises(ValueError, match="additional edge-level attribute"):
        apply_goodpcba_intervention(data, intervention)
    assert data.edge_index.shape == (2, 2)
    assert torch.equal(data.edge_weight, torch.tensor([0.5, 0.5]))



def test_candidate_payload_executes_through_goodpcba_adapter():
    data = sample_data()
    relation = edge_relation(torch.tensor([2, 0]))
    payload = json.dumps({"operations": [
        {"operation_id": "forward", "action": "add", "source": "1",
         "target": "2", "relation": relation},
        {"operation_id": "reverse", "action": "add", "source": "2",
         "target": "1", "relation": relation},
    ]})
    candidate = Candidate("candidate-json", "add a paired bond", payload=payload)
    edited, audit = apply_goodpcba_candidate(data, candidate)
    assert edited.edge_index.shape == (2, 4)
    assert audit.candidate_id == candidate.candidate_id


def test_candidate_payload_rejects_unknown_fields():
    data = sample_data()
    candidate = Candidate(
        "invalid-json", "invalid",
        payload=json.dumps({"operations": [], "execute_query": True}),
    )
    with pytest.raises(ValueError, match="only an operations array"):
        apply_goodpcba_candidate(data, candidate)


def test_goodpcba_adapter_rejects_asymmetric_bond_intervention():
    data = sample_data()
    relation = edge_relation(torch.tensor([1, 0]))
    intervention = StructuralIntervention("one-sided-edit", (
        RelationshipOperation(
            "remove-forward", "remove", Relationship("0", "1", relation)
        ),
    ))
    with pytest.raises(ValueError, match="reverse edge"):
        apply_goodpcba_intervention(data, intervention)
    assert data.edge_index.shape == (2, 2)
