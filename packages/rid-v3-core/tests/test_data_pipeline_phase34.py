"""Phase 34 native data pipeline, transforms and sharding qualification."""
import pytest

from rid_v3 import TensorEngine
from rid_v3.data import (
    Compose, ConcatTensorDataset, DistributedBatchSampler, Normalize,
    SubsetTensorDataset, TransformTensorDataset, WeightedRandomSampler, random_split,
    StreamingTensorDataset, StreamingDataLoader, StreamingReplicaGroup,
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


def test_distributed_sampler_partitions_without_overlap_and_preserves_coverage():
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


def test_streaming_loader_batches_reiterates_and_bounds_source():
    engine=TensorEngine(8*1024*1024)
    def source():
        for index in range(10):
            yield (engine.tensor([float(index),float(index+1)],(2,)),
                   engine.tensor([float(index%2)],(1,)))
    dataset=StreamingTensorDataset(source,2,max_samples=7)
    loader=StreamingDataLoader(dataset,batch_size=3)
    batches=list(loader)
    assert [batch[0].shape for batch in batches] == [(3,2),(3,2),(1,2)]
    assert [batch[1].shape for batch in batches] == [(3,1),(3,1),(1,1)]
    assert len(loader) == 3
    assert len(list(loader)) == 3
    assert sum(batch[0].shape[0] for batch in batches) == 7


def test_streaming_loader_shards_without_duplicates_and_serializes_epoch():
    engine=TensorEngine(8*1024*1024)
    def source():
        for index in range(9):
            yield (engine.tensor([float(index)],(1,)),)
    dataset=StreamingTensorDataset(source,1,max_samples=9)
    rank0=StreamingDataLoader(dataset,2,rank=0,world_size=2)
    rank1=StreamingDataLoader(dataset,2,rank=1,world_size=2)
    values0=[v for batch in rank0 for v in batch[0].to_flat_list()]
    values1=[v for batch in rank1 for v in batch[0].to_flat_list()]
    assert values0 == [0.,2.,4.,6.,8.]
    assert values1 == [1.,3.,5.,7.]
    assert set(values0).isdisjoint(values1)
    rank0.set_epoch(4)
    state=rank0.sampler.state_dict()
    clone=StreamingDataLoader(dataset,2,rank=0,world_size=2)
    clone.sampler.load_state_dict(state)
    assert clone.sampler.epoch == 4


def test_streaming_loader_integrates_with_native_evaluation_loop():
    from rid_v3.nn import Linear, MSELoss
    from rid_v3.optim import SGD
    from rid_v3.training_system import NativeTrainer
    from rid_v3.training_orchestration import ExperimentConfig, NativeTrainingLoop, evaluate
    engine=TensorEngine(8*1024*1024)
    model=Linear(1,1,engine=engine,seed=11)
    def source():
        for index in range(4):
            yield (engine.tensor([float(index)],(1,)),
                   engine.tensor([float(index)],(1,)))
    loader=StreamingDataLoader(StreamingTensorDataset(source,2,max_samples=4),2)
    result=evaluate(model,loader,MSELoss())
    assert result["loss"] >= 0
    trainer=NativeTrainer(model,SGD(model.parameters(),learning_rate=0.01),MSELoss())
    loop=NativeTrainingLoop(trainer,ExperimentConfig(epochs=1,monitor="train_loss"))
    history=loop.fit(loader)
    assert len(history.epochs) == 1
    assert history.epochs[0]["train_loss"] >= 0


def test_streaming_dataset_rejects_bad_sources_and_unknown_length_is_explicit():
    with pytest.raises(TypeError):
        StreamingTensorDataset([],1)
    dataset=StreamingTensorDataset(lambda: iter(()),1)
    with pytest.raises(TypeError,match="unknown"):
        len(dataset)
    engine=TensorEngine(4*1024*1024)
    bad=StreamingTensorDataset(lambda: iter(((engine.tensor([1.],(1,)),),)),2)
    with pytest.raises(ValueError,match="field count"):
        list(bad)


def test_streaming_dataset_rejects_mixed_engine_fields():
    first=TensorEngine(4*1024*1024)
    second=TensorEngine(4*1024*1024)
    dataset=StreamingTensorDataset(
        lambda: iter(((first.tensor([1.],(1,)),second.tensor([2.],(1,))),)),2
    )
    with pytest.raises(ValueError,match="share one TensorEngine"):
        list(dataset)


def test_streaming_loader_resumes_from_last_acknowledged_batch():
    engine = TensorEngine(8 *  1024 * 1024)

    def source():
        for index in range(8):
            yield (engine.tensor([float(index)], (1,)),)

    dataset = StreamingTensorDataset(source, 1, max_samples=8, source_id="fixture-v1")
    loader = StreamingDataLoader(dataset, batch_size=2)
    iterator = loader.iter_indexed()
    first_index, first_batch = next(iterator)
    assert first_index == 0
    assert first_batch[0].to_flat_list() == [0.0, 1.0]

    # A yielded batch is not committed until the caller confirms its update.
    state_before_ack = loader.sampler.state_dict()
    assert state_before_ack["committed_batches"] == 0
    loader.acknowledge_batch(first_index)
    state = loader.sampler.state_dict()
    assert state["committed_batches"] == 1
    assert state["source_id"] == "fixture-v1"

    restored = StreamingDataLoader(dataset, batch_size=2)
    restored.sampler.load_state_dict(state)
    remaining = list(restored.iter_indexed())
    assert [index for index, _batch in remaining] == [1, 2, 3]
    assert [value for _index, batch in remaining
            for value in batch[0].to_flat_list()] == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


def test_streaming_resume_rejects_source_contract_mismatch_and_bad_ack():
    engine = TensorEngine(4 * 1024 * 1024)

    def source():
        for index in range(4):
            yield (engine.tensor([float(index)], (1,)),)

    original = StreamingDataLoader(
        StreamingTensorDataset(source, 1, max_samples=4, source_id="dataset-a"),
        batch_size=2,
    )
    state = original.sampler.state_dict()
    incompatible = StreamingDataLoader(
        StreamingTensorDataset(source, 1, max_samples=4, source_id="dataset-b"),
        batch_size=2,
    )
    with pytest.raises(ValueError, match="source_id"):
        incompatible.sampler.load_state_dict(state)
    with pytest.raises(ValueError, match="expected acknowledgement"):
        original.acknowledge_batch(1)
    original.acknowledge_batch(0)
    with pytest.raises(ValueError, match="expected acknowledgement"):
        original.acknowledge_batch(0)



def test_streaming_replica_group_commits_and_restores_all_shard_cursors():
    engine = TensorEngine(8 * 1024 * 1024)

    def source():
        for index in range(8):
            yield (engine.tensor([float(index)], (1,)),)

    dataset = StreamingTensorDataset(
        source, 1, max_samples=8, source_id="distributed-stream-v1",
    )
    loaders = tuple(
        StreamingDataLoader(dataset, 2, rank=rank, world_size=2)
        for rank in range(2)
    )
    group = StreamingReplicaGroup(loaders)
    indexed = iter(group.iter_indexed())
    first_index, first_batches = next(indexed)
    assert first_index == 0
    assert [batch[0].to_flat_list() for batch in first_batches] == [
        [0.0, 2.0], [1.0, 3.0],
    ]
    group.acknowledge_batch(first_index)
    state = group.state_dict()
    assert [item["committed_batches"] for item in state["loaders"]] == [1, 1]

    restored = StreamingReplicaGroup(tuple(
        StreamingDataLoader(dataset, 2, rank=rank, world_size=2)
        for rank in range(2)
    ))
    restored.load_state_dict(state)
    remaining = list(restored.iter_indexed())
    assert [index for index, _batches in remaining] == [1]
    assert [batch[0].to_flat_list() for batch in remaining[0][1]] == [
        [4.0, 6.0], [5.0, 7.0],
    ]


def test_streaming_replica_group_rejects_uneven_or_divergent_shards():
    engine = TensorEngine(8 * 1024 * 1024)

    def source():
        for index in range(7):
            yield (engine.tensor([float(index)], (1,)),)

    dataset = StreamingTensorDataset(source, 1, max_samples=5, source_id="uneven-v1")
    loaders = tuple(
        StreamingDataLoader(dataset, 2, rank=rank, world_size=2)
        for rank in range(2)
    )
    with pytest.raises(ValueError, match="equal batch counts"):
        StreamingReplicaGroup(loaders)
