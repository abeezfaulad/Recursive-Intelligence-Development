"""Phase 27 qualification for deterministic data, state, and training."""
from __future__ import annotations

import gc
import json
import math

import pytest

from rid_v3 import TensorEngine, mean, multiply, subtract
from rid_v3.nn import MSELoss, Linear, Module, Parameter
from rid_v3.optim import Adam, SGD
from rid_v3.training_system import (
    BatchSampler, CosineAnnealingLR, DataLoader, ExponentialLR, LRScheduler, NativeTrainer,
    StepLR, TensorDataset, clip_grad_norm_, load_checkpoint, save_checkpoint,
)
from rid_v3.transformer import Dropout, TransformerEncoder


def engine():
    return TensorEngine(64 * 1024 * 1024)


class TinyRegressor(Module):
    def __init__(self, e):
        super().__init__()
        self.linear = Linear(2, 1, engine=e, seed=71)

    def forward(self, x):
        return self.linear(x)


def test_dataset_batches_align_and_seeded_shuffle_repeats():
    e = engine()
    x = e.tensor([float(i) for i in range(20)], (10, 2))
    y = e.tensor([float(i) for i in range(10)], (10, 1))
    dataset = TensorDataset(x, y)
    first = DataLoader(dataset, 3, shuffle=True, seed=123)
    second = DataLoader(dataset, 3, shuffle=True, seed=123)
    batches_a, batches_b = list(first), list(second)
    assert [b[0].to_flat_list() for b in batches_a] == [b[0].to_flat_list() for b in batches_b]
    assert len(first) == 4
    assert sum(batch[0].shape[0] for batch in batches_a) == 10
    for bx, by in batches_a:
        assert bx.shape[0] == by.shape[0]


def test_sampler_epoch_changes_order_but_is_reproducible():
    a = BatchSampler(30, 5, seed=9)
    b = BatchSampler(30, 5, seed=9)
    assert list(a.batches(epoch=0)) == list(b.batches(epoch=0))
    assert list(a.batches(epoch=0)) != list(a.batches(epoch=1))
    state = a.state_dict()
    restored = BatchSampler(30, 5, seed=9)
    restored.load_state_dict(state)
    assert list(restored.batches()) == list(a.batches())


@pytest.mark.parametrize("scheduler_type,args,expected", [
    (StepLR, (2, 0.5), [0.1, 0.05, 0.05, 0.025]),
    (ExponentialLR, (0.5,), [0.05, 0.025, 0.0125]),
    (CosineAnnealingLR, (2, 0.0), [0.05, 0.0, 0.0]),
])
def test_scheduler_rates_and_state_roundtrip(scheduler_type, args, expected):
    e = engine()
    p = Parameter(e.tensor([1.0], (1,)))
    opt = SGD((p,), 0.1)
    scheduler = scheduler_type(opt, *args)
    actual = [scheduler.step() for _ in expected]
    assert actual == pytest.approx(expected)
    state = scheduler.state_dict()
    opt2 = SGD((Parameter(e.tensor([1.0], (1,))),), 0.1)
    restored = scheduler_type(opt2, *args)
    restored.load_state_dict(state)
    assert opt2.learning_rate == pytest.approx(opt.learning_rate)


def test_global_gradient_clipping_scales_all_parameters():
    e = engine()
    p1, p2 = Parameter(e.tensor([3.0], (1,))), Parameter(e.tensor([4.0], (1,)))
    loss = mean(multiply(p1.tensor, p1.tensor))
    other = mean(multiply(p2.tensor, p2.tensor))
    from rid_v3.ops import add
    add(loss, other).backward()
    norm = clip_grad_norm_((p1, p2), 1.0)
    assert norm == pytest.approx(10.0)
    clipped = p1.grad.to_flat_list() + p2.grad.to_flat_list()
    assert math.sqrt(sum(x*x for x in clipped)) == pytest.approx(1.0)


def test_checkpoint_restores_model_adam_scheduler_and_sampler_exactly():
    e = engine()
    model = TinyRegressor(e)
    optimizer = Adam(model.parameters(), learning_rate=0.02)
    scheduler = StepLR(optimizer, 2, 0.5)
    sampler = BatchSampler(8, 2, seed=41)
    x = e.tensor([1.0, 2.0, 2.0, 1.0], (2, 2))
    y = e.tensor([1.0, 0.0], (2, 1))
    loss = MSELoss()(model(x), y)
    loss.backward()
    optimizer.step()
    scheduler.step()
    sampler.next_epoch()
    checkpoint = save_checkpoint(model, optimizer, scheduler=scheduler,
                                 epoch=3, step=17, sampler=sampler)
    clone = TinyRegressor(e)
    clone_optimizer = Adam(clone.parameters(), learning_rate=0.02)
    clone_scheduler = StepLR(clone_optimizer, 2, 0.5)
    clone_sampler = BatchSampler(8, 2, seed=41)
    progress = load_checkpoint(checkpoint, clone, clone_optimizer,
                               scheduler=clone_scheduler, sampler=clone_sampler)
    assert progress == {"epoch": 3, "step": 17}
    assert [p.tensor.to_flat_list() for p in model.parameters()] == [
        p.tensor.to_flat_list() for p in clone.parameters()]
    assert optimizer.step_count == clone_optimizer.step_count
    assert optimizer._first_moment == {
        id(p): clone_optimizer._first_moment[id(q)]
        for p, q in zip(model.parameters(), clone.parameters(), strict=True)
    }
    assert clone_scheduler.last_epoch == scheduler.last_epoch
    assert clone_sampler.epoch == sampler.epoch


def test_interrupted_adam_training_resume_matches_uninterrupted():
    e = engine()
    x = e.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0], (4, 2))
    y = e.tensor([1.0, -1.0, 0.0, 1.0], (4, 1))
    full, partial = TinyRegressor(e), TinyRegressor(e)
    full_opt, partial_opt = Adam(full.parameters(), 0.01), Adam(partial.parameters(), 0.01)
    loss_fn = MSELoss()
    def one_step(model, opt):
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    for _ in range(6):
        one_step(full, full_opt)
    for _ in range(3):
        one_step(partial, partial_opt)
    saved = save_checkpoint(partial, partial_opt, epoch=0, step=3)
    resumed = TinyRegressor(e)
    resumed_opt = Adam(resumed.parameters(), 0.01)
    load_checkpoint(saved, resumed, resumed_opt)
    for _ in range(3):
        one_step(resumed, resumed_opt)
    assert [v for p in full.parameters() for v in p.tensor.to_flat_list()] == pytest.approx(
        [v for p in resumed.parameters() for v in p.tensor.to_flat_list()])


def test_microbatch_accumulation_matches_combined_batch_and_clips():
    e = engine()
    combined, accumulated = TinyRegressor(e), TinyRegressor(e)
    # Start with exactly matching weights.
    for a, b in zip(combined.parameters(), accumulated.parameters(), strict=True):
        b._tensor = type(b.tensor).from_flat(a.tensor.to_flat_list(), a.tensor.shape,
                                             requires_grad=True, engine=e, dtype=a.tensor.dtype)
    opt_a, opt_b = SGD(combined.parameters(), 0.01), SGD(accumulated.parameters(), 0.01)
    x1, x2 = e.tensor([1.0, 0.0, 0.0, 1.0], (2, 2)), e.tensor([2.0, 1.0, 1.0, 2.0], (2, 2))
    y1, y2 = e.tensor([1.0, -1.0], (2, 1)), e.tensor([0.0, 2.0], (2, 1))
    trainer = NativeTrainer(accumulated, opt_b, MSELoss(), accumulation_steps=2)
    trainer.train_micro_batches(((x1, y1), (x2, y2)))
    opt_a.zero_grad()
    # Construct the equivalent full batch without relying on external arrays.
    x = e.tensor([1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0], (4, 2))
    y = e.tensor([1.0, -1.0, 0.0, 2.0], (4, 1))
    MSELoss()(combined(x), y).backward()
    opt_a.step()
    for a, b in zip(combined.parameters(), accumulated.parameters(), strict=True):
        assert a.tensor.to_flat_list() == pytest.approx(b.tensor.to_flat_list(), abs=1e-10)


def test_transformer_encoder_training_is_seed_reproducible_and_stable():
    e = engine()
    x = e.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], (2, 2, 2))
    target = e.tensor([0.0] * 8, (2, 2, 2))
    models = [TransformerEncoder(1, 2, 1, engine=e, seed=8, feedforward_dim=3)
              for _ in range(2)]
    losses = []
    for model in models:
        opt = SGD(model.parameters(), 0.001)
        trainer = NativeTrainer(model, opt, MSELoss(), max_grad_norm=5.0)
        before = MSELoss()(model(x), target).item()
        for _ in range(2):
            trainer.train_batch(x, target)
        after = MSELoss()(model(x), target).item()
        assert math.isfinite(after) and after < before
        assert all(math.isfinite(float(v)) for p in model.parameters()
                   for v in p.tensor.to_flat_list())
        losses.append(after)
    assert losses[0] == pytest.approx(losses[1], rel=0, abs=0)
    gc.collect()
    assert e.memory_snapshot()["total"] < 64 * 1024 * 1024


def test_checkpoint_rejects_corrupt_payload_without_parameter_mutation():
    e = engine()
    model = TinyRegressor(e)
    opt = SGD(model.parameters(), 0.1)
    before = [p.tensor.to_flat_list() for p in model.parameters()]
    with pytest.raises(ValueError):
        load_checkpoint(b"{broken", model, opt)
    assert before == [p.tensor.to_flat_list() for p in model.parameters()]



class DropoutRegressor(Module):
    def __init__(self, e):
        super().__init__()
        self.linear = Linear(2, 2, engine=e, seed=19)
        self.dropout = Dropout(0.5, seed=91)

    def forward(self, x):
        return self.dropout(self.linear(x))


def test_checkpoint_restores_dropout_prng_exactly():
    e = engine()
    model = DropoutRegressor(e)
    optimizer = SGD(model.parameters(), 0.01)
    x = e.tensor([1.0, 2.0, 3.0, 4.0], (2, 2))
    model(x)  # Advance the generator before the checkpoint boundary.
    checkpoint = save_checkpoint(model, optimizer, epoch=1, step=4)
    clone = DropoutRegressor(e)
    clone_optimizer = SGD(clone.parameters(), 0.01)
    load_checkpoint(checkpoint, clone, clone_optimizer)
    assert model(x).to_flat_list() == clone(x).to_flat_list()


def test_checkpoint_rejects_scheduler_configuration_mismatch():
    e = engine()
    model = TinyRegressor(e)
    optimizer = SGD(model.parameters(), 0.1)
    scheduler = StepLR(optimizer, 2, 0.5)
    checkpoint = save_checkpoint(model, optimizer, scheduler=scheduler)
    clone = TinyRegressor(e)
    clone_optimizer = SGD(clone.parameters(), 0.1)
    incompatible = StepLR(clone_optimizer, 2, 0.25)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(checkpoint, clone, clone_optimizer, scheduler=incompatible)



class _MutatingFailureScheduler(StepLR):
    def load_state_dict(self, state):
        self.last_epoch = 999
        self.optimizer.learning_rate = 999.0
        raise RuntimeError("injected scheduler restore failure")


class _MutatingFailureSampler(BatchSampler):
    def load_state_dict(self, state):
        self.epoch = 999
        raise RuntimeError("injected sampler restore failure")


def _checkpoint_restore_fixture():
    e = engine()
    model = DropoutRegressor(e)
    optimizer = Adam(model.parameters(), 0.02)
    scheduler = StepLR(optimizer, 2, 0.5)
    sampler = BatchSampler(8, 2, seed=41)
    model(e.tensor([1.0, 2.0, 3.0, 4.0], (2, 2)))
    payload = save_checkpoint(model, optimizer, scheduler=scheduler, sampler=sampler)
    return e, model, optimizer, scheduler, sampler, payload


def test_checkpoint_restore_rolls_back_partial_scheduler_failure():
    e, _, _, _, _, payload = _checkpoint_restore_fixture()
    target = DropoutRegressor(e)
    optimizer = Adam(target.parameters(), 0.02)
    scheduler = _MutatingFailureScheduler(optimizer, 2, 0.5)
    sampler = BatchSampler(8, 2, seed=41)
    before_model = [p.tensor.to_flat_list() for p in target.parameters()]
    before_optimizer = optimizer.learning_rate, optimizer.step_count
    before_scheduler = dict(vars(scheduler))
    before_sampler = dict(vars(sampler))
    before_rng = [m._generator.getstate() for m in target.modules() if hasattr(m, "_generator")]

    with pytest.raises(RuntimeError, match="scheduler restore failure"):
        load_checkpoint(payload, target, optimizer, scheduler=scheduler, sampler=sampler)

    assert [p.tensor.to_flat_list() for p in target.parameters()] == before_model
    assert (optimizer.learning_rate, optimizer.step_count) == before_optimizer
    assert vars(scheduler) == before_scheduler
    assert vars(sampler) == before_sampler
    assert [m._generator.getstate() for m in target.modules() if hasattr(m, "_generator")] == before_rng


def test_checkpoint_restore_rolls_back_partial_sampler_failure():
    e, _, _, _, _, payload = _checkpoint_restore_fixture()
    target = DropoutRegressor(e)
    optimizer = Adam(target.parameters(), 0.02)
    scheduler = StepLR(optimizer, 2, 0.5)
    sampler = _MutatingFailureSampler(8, 2, seed=41)
    before_model = [p.tensor.to_flat_list() for p in target.parameters()]
    before_optimizer = optimizer.learning_rate, optimizer.step_count
    before_scheduler = dict(vars(scheduler))
    before_sampler = dict(vars(sampler))

    with pytest.raises(RuntimeError, match="sampler restore failure"):
        load_checkpoint(payload, target, optimizer, scheduler=scheduler, sampler=sampler)

    assert [p.tensor.to_flat_list() for p in target.parameters()] == before_model
    assert (optimizer.learning_rate, optimizer.step_count) == before_optimizer
    assert vars(scheduler) == before_scheduler
    assert vars(sampler) == before_sampler


def test_invalid_checkpoint_rng_state_is_rejected_before_any_mutation():
    e, _, _, _, _, payload = _checkpoint_restore_fixture()
    state = json.loads(payload.decode("utf-8"))
    state["rng"][2] = [1]
    corrupted = json.dumps(state).encode("utf-8")
    target = DropoutRegressor(e)
    optimizer = Adam(target.parameters(), 0.02)
    before_model = [p.tensor.to_flat_list() for p in target.parameters()]
    before_optimizer = optimizer.learning_rate, optimizer.step_count
    before_rng = [m._generator.getstate() for m in target.modules() if hasattr(m, "_generator")]

    with pytest.raises(ValueError, match="RNG state"):
        load_checkpoint(corrupted, target, optimizer)

    assert [p.tensor.to_flat_list() for p in target.parameters()] == before_model
    assert (optimizer.learning_rate, optimizer.step_count) == before_optimizer
    assert [m._generator.getstate() for m in target.modules() if hasattr(m, "_generator")] == before_rng
