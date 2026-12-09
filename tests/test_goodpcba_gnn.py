import numpy as np
import pytest

def test_per_task_ap_ignores_missing_and_marks_single_class_tasks():
    pytest.importorskip("sklearn")
    from rid.benchmarks.gnn_lab.goodpcba_gnn import per_task_average_precision
    y=np.array([[1,0,np.nan],[0,0,1],[1,0,np.nan],[0,0,1]],dtype=float)
    p=np.array([[.9,.8,.2],[.1,.7,.9],[.8,.6,.3],[.2,.5,.1]])
    result=per_task_average_precision(y,p)
    assert result[0] == pytest.approx(1.0)
    assert np.isnan(result[1]) and np.isnan(result[2])

def test_masked_loss_is_finite_and_backpropagates():
    torch=pytest.importorskip("torch"); pytest.importorskip("torch_geometric")
    from rid.benchmarks.gnn_lab.goodpcba_gnn import masked_bce_with_logits
    logits=torch.tensor([[0.,1.],[2.,-1.]],requires_grad=True)
    targets=torch.tensor([[1.,float("nan")],[0.,1.]])
    loss=masked_bce_with_logits(logits,targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad[0,1].item() == pytest.approx(0.)

def test_all_missing_batch_has_differentiable_zero_loss():
    torch=pytest.importorskip("torch"); pytest.importorskip("torch_geometric")
    from rid.benchmarks.gnn_lab.goodpcba_gnn import masked_bce_with_logits
    logits=torch.randn(2,3,requires_grad=True)
    loss=masked_bce_with_logits(logits,torch.full((2,3),float("nan")))
    assert loss.item() == 0.
    loss.backward()
    assert torch.equal(logits.grad,torch.zeros_like(logits))

def test_masked_loss_rejects_non_binary_observed_labels():
    torch=pytest.importorskip("torch"); pytest.importorskip("torch_geometric")
    from rid.benchmarks.gnn_lab.goodpcba_gnn import masked_bce_with_logits
    with pytest.raises(ValueError,match="binary"):
        masked_bce_with_logits(torch.zeros(1,1),torch.tensor([[2.]]))


def test_train_epoch_skips_all_missing_batches_without_weight_decay():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.gnn_lab.goodpcba_gnn import train_epoch

    class Batch:
        y = torch.full((2, 1), float("nan"))
        def to(self, device):
            return self

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([2.0]))
        def forward(self, batch):
            return self.weight.expand_as(batch.y)

    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1, weight_decay=0.5)
    before = model.weight.detach().clone()
    with pytest.raises(ValueError, match="observed labels"):
        train_epoch(model, [Batch()], optimizer)
    assert torch.equal(model.weight.detach(), before)


def test_categorical_bond_aware_gine_forward_and_unknown_categories():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data, Batch
    from rid.benchmarks.gnn_lab.goodpcba_gnn import GoodPCBAGNN

    graph = Data(
        x=torch.tensor([[0, 1], [2, 3]], dtype=torch.float),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
        y=torch.tensor([[1.0, float("nan")]]),
    )
    batch = Batch.from_data_list([graph])
    model = GoodPCBAGNN([4, 5], [3, 4], num_tasks=2, hidden_channels=8)
    output = model(batch)
    assert output.shape == (1, 2)
    assert torch.isfinite(output).all()

    # Validation-only IDs outside the train-fitted vocabulary map to UNK.
    graph.x[0, 0] = 99
    assert torch.isfinite(model(Batch.from_data_list([graph]))).all()


def test_categorical_gine_rejects_non_integer_features():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data, Batch
    from rid.benchmarks.gnn_lab.goodpcba_gnn import GoodPCBAGNN

    graph = Data(
        x=torch.tensor([[0.5], [1.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.tensor([[0], [0]], dtype=torch.long),
        y=torch.tensor([[1.0]]),
    )
    model = GoodPCBAGNN([4], [3], num_tasks=1, hidden_channels=8)
    with pytest.raises(ValueError, match="finite integers"):
        model(Batch.from_data_list([graph]))


def test_training_feature_vocabularies_reserve_unknown_and_reject_continuous():
    torch = pytest.importorskip("torch")
    from rid.benchmarks.gnn_lab.goodpcba_loader import _training_feature_cardinalities

    values = torch.tensor([[0, 1], [3, 2], [1, 0]], dtype=torch.float)
    assert _training_feature_cardinalities(values, "atoms") == [5, 4]
    with pytest.raises(ValueError, match="non-integer"):
        _training_feature_cardinalities(torch.tensor([[0.25], [1.0]]), "atoms")


def _fewshot_toy_graph(torch, labels):
    from torch_geometric.data import Data
    return Data(
        x=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        y=torch.tensor([labels], dtype=torch.float32),
    )


def test_fewshot_adaptation_and_per_graph_losses_work_with_current_gine_api():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.nn import global_mean_pool
    from rid.benchmarks.gnn_lab.goodpcba_gnn import (
        adapt_goodpcba_gnn, goodpcba_per_graph_losses,
    )

    class TinyGraphModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(2, 2)

        def forward(self, batch):
            return self.head(global_mean_pool(batch.x.float(), batch.batch))

    torch.manual_seed(19)
    model = TinyGraphModel()
    before = [p.detach().clone() for p in model.parameters()]
    support = [
        _fewshot_toy_graph(torch, [1.0, 0.0]),
        _fewshot_toy_graph(torch, [0.0, 1.0]),
    ]
    adapted = adapt_goodpcba_gnn(
        model, support, steps=3, learning_rate=1e-2, weight_decay=0.0
    )
    assert adapted is model
    assert any(not torch.equal(a, b.detach())
               for a, b in zip(before, model.parameters()))
    losses = goodpcba_per_graph_losses(model, support)
    assert losses.shape == (2,)
    assert np.isfinite(losses).all()


def test_fewshot_adaptation_rejects_missing_labels_and_invalid_budget():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.nn import global_mean_pool
    from rid.benchmarks.gnn_lab.goodpcba_gnn import adapt_goodpcba_gnn

    class TinyGraphModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(2, 1)

        def forward(self, batch):
            return self.head(global_mean_pool(batch.x.float(), batch.batch))

    model = TinyGraphModel()
    missing = [_fewshot_toy_graph(torch, [float("nan")])]
    with pytest.raises(ValueError, match="no observed assay labels"):
        adapt_goodpcba_gnn(model, missing, steps=1)
    with pytest.raises(ValueError, match="positive integer"):
        adapt_goodpcba_gnn(model, missing, steps=0)


def test_fewshot_adaptation_and_losses_integrate_with_real_goodpcba_gine():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    from rid.benchmarks.gnn_lab.goodpcba_gnn import (
        GoodPCBAGNN, adapt_goodpcba_gnn, goodpcba_per_graph_losses,
    )

    graphs = [
        Data(
            x=torch.tensor([[0, 1], [2, 3]], dtype=torch.float32),
            edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            edge_attr=torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
            y=torch.tensor([[1.0, 0.0]]),
        ),
        Data(
            x=torch.tensor([[1, 2], [3, 4]], dtype=torch.float32),
            edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            edge_attr=torch.tensor([[1, 2], [1, 2]], dtype=torch.long),
            y=torch.tensor([[0.0, 1.0]]),
        ),
    ]
    model = GoodPCBAGNN(
        atom_feature_cardinalities=[5, 6],
        bond_feature_cardinalities=[4, 5],
        num_tasks=2,
        hidden_channels=8,
        dropout=0.0,
    )
    adapted = adapt_goodpcba_gnn(
        model, graphs, steps=2, learning_rate=1e-2, weight_decay=0.0
    )
    assert adapted is model
    losses = goodpcba_per_graph_losses(model, graphs)
    assert losses.shape == (2,)
    assert np.isfinite(losses).all()


def test_fewshot_adaptation_supports_deterministic_minibatches():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data
    from rid.benchmarks.gnn_lab.goodpcba_gnn import (
        GoodPCBAGNN, adapt_goodpcba_gnn, goodpcba_per_graph_losses,
    )

    graphs = [
        Data(
            x=torch.tensor([[i % 3, 1], [2, i % 4]], dtype=torch.float32),
            edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            edge_attr=torch.tensor([[0, 1], [0, 1]], dtype=torch.long),
            y=torch.tensor([[float(i % 2), float((i + 1) % 2)]]),
        )
        for i in range(4)
    ]
    model = GoodPCBAGNN(
        atom_feature_cardinalities=[4, 5],
        bond_feature_cardinalities=[3, 4],
        num_tasks=2,
        hidden_channels=8,
        dropout=0.0,
    )
    adapted = adapt_goodpcba_gnn(
        model, graphs, steps=2, batch_size=2, learning_rate=1e-2,
        weight_decay=0.0,
    )
    assert adapted is model
    losses = goodpcba_per_graph_losses(model, graphs)
    assert losses.shape == (4,)
    assert np.isfinite(losses).all()


def test_clipped_bce_per_graph_losses_obey_declared_range_and_drop_empty_graphs():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.gnn_lab.goodpcba_gnn import clipped_bce_per_graph_losses

    logits = torch.tensor([[100.0, -100.0], [-100.0, 100.0], [0.0, 0.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0], [float("nan"), float("nan")]])
    clip = 2.5
    losses = clipped_bce_per_graph_losses(logits, targets, logit_clip=clip)
    bound = float(np.logaddexp(0.0, clip))
    assert losses.shape == (2,)
    assert torch.isfinite(losses).all()
    assert bool((losses >= 0.0).all())
    assert float(losses.max()) <= bound + 1e-6


def test_clipped_bce_rejects_invalid_clip_or_nonbinary_labels():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.gnn_lab.goodpcba_gnn import clipped_bce_per_graph_losses

    with pytest.raises(ValueError, match="positive"):
        clipped_bce_per_graph_losses(
            torch.zeros(1, 1), torch.ones(1, 1), logit_clip=0.0
        )
    with pytest.raises(ValueError, match="binary"):
        clipped_bce_per_graph_losses(
            torch.zeros(1, 1), torch.tensor([[2.0]]), logit_clip=2.0
        )
