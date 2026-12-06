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
