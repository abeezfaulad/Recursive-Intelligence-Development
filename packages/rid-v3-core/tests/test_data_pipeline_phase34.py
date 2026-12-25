"""Phase 34 native data pipeline, transforms and sharding qualification."""
import pytest

from rid_v3 import TensorEngine
from rid_v3.data import (
    Compose, ConcatTensorDataset, DistributedBatchSampler, Normalize,
    SubsetTensorDataset, TransformTensorDataset, WeightedRandomSampler, random_split,
)
from rid_v3.training_system import TensorDataset


def make_dataset():
    engine = TensorEngine(8 * 1024 * 1024)
    features = engine.tensor([float(i) for i in range(20)], (10, 2))
    labels = engine.tensor([float(i) for i in range(10)], (10, 1))
    return TensorDataset(features, labels)


def test_random_split_is_seeded_disjoint_and_exact():
    dataset = make_dataset()
    first = random_split(dataset, (6, 2, 2), seed=42)
    second = random_split(dataset, (6, 2, 2), seed=42)
    assert [part.indices for part in first] == [part.indices for part in second]
    flattened = [index for part in first for index in part.indices]
    assert len(flattened) == len(set(flattened)) == len(dataset)
    assert set(flattened) == set(range(len(dataset)))


def test_subset_and_concat_preserve_alignment_and_bounds():
    dataset = make_dataset()
    subset = SubsetTensorDataset(dataset, (8, 1, 4))
    assert subset[0][0].to_flat_list() == [16.0, 17.0]
    joined = ConcatTensorDataset(dataset, dataset)
    assert len(joined) == 20
    assert joined[10][1].to_flat_list() == [0.0]
    with pytest.raises(IndexError):
        subset[3]
    with pytest.raises(ValueError):
        ConcatTensorDataset(dataset, TensorDataset(
            dataset.tensors[0].engine.tensor([1.0], (1, 1)),
            dataset.tensors[1].engine.tensor([1.0], (1, 1)),
        ))


def test_lazy_transform_composition_normalizes_final_feature_axis():
    dataset = make_dataset()
    normalize = Normalize((1.0, 2.0), (2.0, 4.0))
    transform = Compose((normalize,))
    wrapped = TransformTensorDataset(dataset, (transform, None))
    features, labels = wrapped[1]
    assert features.shape == (1, 2)
    assert features.to_flat_list() == pytest.approx((0.5, 0.25))
    assert labels.to_flat_list() == [1.0]


def test_normalize_validates_shape_and_numeric_configuration():
    with pytest.raises(ValueError):
        Normalize((0.0,), (0.0,))
    with pytest.raises(ValueError):
        Normalize((0.0, 1.0), (1.0,))
    with pytest.raises(ValueError):
        Normalize((0.0,), (1.0,))(make_dataset().tensors[0])


def test_weighted_sampler_reproducibility_state_and_epoch():
    a = WeightedRandomSampler((0.0, 1.0, 3.0), 50, seed=7)
    b = WeightedRandomSampler((0.0, 1.0, 3.0), 50, seed=7)
    first = list(a)
    assert first == list(b)
    assert set(first) <= {1, 2}
    assert first.count(2) > first.count(1)
    state = a.state_dict()
    a.set_epoch(1)
    assert list(a) != first
    restored = WeightedRandomSampler((0.0, 1.0, 3.0), 50, seed=7)
    restored.load_state_dict(state)
    assert list(restored) == first


def test_distributed_sampler_partitions_without_overlap_and_pads_deterministically():
    samplers = [
        DistributedBatchSampler(11, 2, rank=rank, world_size=3, shuffle=False)
        for rank in range(3)
    ]
    shards = [sampler.indices() for sampler in samplers]
    assert [len(shard) for shard in shards] == [4, 4, 3]
    assert set(shards[0]).isdisjoint(shards[1])
    assert set(shards[0]).isdisjoint(shards[2])
    assert set(shards[1]).isdisjoint(shards[2])
    assert sorted(index for shard in shards for index in shard) == list(range(11))
    assert samplers[0].batches() == ((0, 3), (6, 9))


def test_distributed_sampler_drop_last_and_epoch_state():
    sampler = DistributedBatchSampler(
        10, 2, rank=1, world_size=3, shuffle=True, seed=19, drop_last=True
    )
    epoch_zero = sampler.indices()
    state = sampler.state_dict()
    sampler.set_epoch(1)
    assert sampler.indices() != epoch_zero
    restored = DistributedBatchSampler(
        10, 2, rank=1, world_size=3, shuffle=True, seed=19, drop_last=True
    )
    restored.load_state_dict(state)
    assert restored.indices() == epoch_zero
    assert len(epoch_zero) == 3


def test_invalid_dataset_and_sampler_inputs_are_rejected():
    dataset = make_dataset()
    with pytest.raises(IndexError):
        SubsetTensorDataset(dataset, (0, 10))
    with pytest.raises(ValueError):
        random_split(dataset, (3, 3), seed=0)
    with pytest.raises(ValueError):
        WeightedRandomSampler((0.0, 0.0), 4)
    with pytest.raises(ValueError):
        DistributedBatchSampler(4, 2, rank=2, world_size=2)
