"""Composable, deterministic tensor datasets and sharding for RID v3.

The data layer owns indexing, transforms, reproducible sampling and rank-based
partitioning. Numerical transforms return RID tensors and require no third-party
array runtime.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from .tensor import Tensor
from .training_system import DataLoader, TensorDataset


def _validate_indices(indices: Iterable[int], size: int) -> tuple[int, ...]:
    try:
        result = tuple(indices)
    except TypeError as exc:
        raise TypeError("indices must be iterable") from exc
    if any(type(index) is not int or not 0 <= index < size for index in result):
        raise IndexError("dataset index out of range")
    return result


class SubsetTensorDataset:
    """Immutable indexed view over a tensor dataset; source storage is not copied."""

    def __init__(self, dataset: Any, indices: Iterable[int]) -> None:
        if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
            raise TypeError("dataset must support indexed access")
        self.dataset = dataset
        self.indices = _validate_indices(indices, len(dataset))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("subset index out of range")
        return self.dataset[self.indices[index]]


class ConcatTensorDataset:
    """Concatenate aligned tensor datasets without copying their backing tensors."""

    def __init__(self, *datasets: TensorDataset) -> None:
        if not datasets or any(not isinstance(item, TensorDataset) for item in datasets):
            raise TypeError("ConcatTensorDataset requires one or more TensorDataset instances")
        field_count = len(datasets[0].tensors)
        engine = datasets[0].tensors[0].engine
        trailing_shapes = tuple(tensor.shape[1:] for tensor in datasets[0].tensors)
        dtypes = tuple(tensor.dtype for tensor in datasets[0].tensors)
        for dataset in datasets[1:]:
            if len(dataset.tensors) != field_count:
                raise ValueError("all concatenated datasets must have the same tensor field count")
            if dataset.tensors[0].engine is not engine:
                raise ValueError("all concatenated datasets must share one TensorEngine")
            if tuple(t.shape[1:] for t in dataset.tensors) != trailing_shapes:
                raise ValueError("all concatenated tensor fields must have matching sample shapes")
            if tuple(t.dtype for t in dataset.tensors) != dtypes:
                raise ValueError("all concatenated tensor fields must have matching dtypes")
        self.datasets = tuple(datasets)
        self._ends: list[int] = []
        total = 0
        for dataset in datasets:
            total += len(dataset)
            self._ends.append(total)
        self.size = total

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        if type(index) is not int or not 0 <= index < self.size:
            raise IndexError("concatenated dataset index out of range")
        start = 0
        for dataset, end in zip(self.datasets, self._ends, strict=True):
            if index < end:
                return dataset[index - start]
            start = end
        raise IndexError("concatenated dataset index out of range")


class TransformTensorDataset:
    """Lazy field-wise transforms over any indexed dataset returning tensor tuples."""

    def __init__(self, dataset: Any, transforms: Sequence[Callable[[Tensor], Tensor] | None]) -> None:
        if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
            raise TypeError("dataset must support indexed access")
        if not isinstance(transforms, (tuple, list)) or not transforms:
            raise TypeError("transforms must be a non-empty tuple or list")
        if any(transform is not None and not callable(transform) for transform in transforms):
            raise TypeError("each transform must be callable or None")
        self.dataset = dataset
        self.transforms = tuple(transforms)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        sample = self.dataset[index]
        if not isinstance(sample, (tuple, list)) or len(sample) != len(self.transforms):
            raise ValueError("dataset sample field count does not match transforms")
        output = []
        for value, transform in zip(sample, self.transforms, strict=True):
            if not isinstance(value, Tensor):
                raise TypeError("transform datasets require Tensor sample fields")
            transformed = value if transform is None else transform(value)
            if not isinstance(transformed, Tensor):
                raise TypeError("tensor transforms must return a Tensor")
            if transformed.engine is not value.engine:
                raise ValueError("tensor transforms must preserve the TensorEngine")
            output.append(transformed)
        return tuple(output)


class Normalize:
    """Per-feature affine normalization on the final tensor axis."""

    def __init__(self, mean: Sequence[float], std: Sequence[float], *, epsilon: float = 0.0) -> None:
        if not isinstance(mean, (tuple, list)) or not isinstance(std, (tuple, list)):
            raise TypeError("mean and std must be finite numeric sequences")
        if not mean or len(mean) != len(std):
            raise ValueError("mean and std must have the same non-zero length")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in mean):
            raise ValueError("mean values must be finite numbers")
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in std):
            raise ValueError("standard deviations must be positive finite numbers")
        if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and non-negative")
        if any(value + epsilon <= 0 for value in std):
            raise ValueError("std + epsilon must be positive")
        self.mean = tuple(float(value) for value in mean)
        self.std = tuple(float(value) + float(epsilon) for value in std)

    def __call__(self, tensor: Tensor) -> Tensor:
        if not isinstance(tensor, Tensor) or tensor.rank < 1:
            raise TypeError("Normalize requires a non-scalar Tensor")
        width = tensor.shape[-1]
        if width != len(self.mean):
            raise ValueError("normalization feature count does not match final tensor dimension")
        values = [
            (float(tensor._read_flat(index)) - self.mean[index % width]) /
            self.std[index % width]
            for index in range(tensor.numel)
        ]
        return Tensor.from_flat(values, tensor.shape, engine=tensor.engine, dtype=tensor.dtype)


class Compose:
    """Apply a validated sequence of tensor transforms in order."""

    def __init__(self, transforms: Sequence[Callable[[Tensor], Tensor]]) -> None:
        if not isinstance(transforms, (tuple, list)) or any(not callable(item) for item in transforms):
            raise TypeError("transforms must be a sequence of callables")
        self.transforms = tuple(transforms)

    def __call__(self, tensor: Tensor) -> Tensor:
        result = tensor
        for transform in self.transforms:
            result = transform(result)
            if not isinstance(result, Tensor):
                raise TypeError("each composed transform must return a Tensor")
            if result.engine is not tensor.engine:
                raise ValueError("composed transforms must preserve the TensorEngine")
        return result


def random_split(dataset: Any, lengths: Sequence[int], *, seed: int = 0) -> tuple[SubsetTensorDataset, ...]:
    """Return deterministic disjoint subsets whose lengths exactly cover a dataset."""
    if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
        raise TypeError("dataset must support indexed access")
    if not isinstance(lengths, (tuple, list)) or not lengths:
        raise TypeError("lengths must be a non-empty sequence")
    if any(type(length) is not int or length < 0 for length in lengths):
        raise ValueError("split lengths must be non-negative integers")
    if sum(lengths) != len(dataset):
        raise ValueError("split lengths must sum to the dataset size")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    result = []
    offset = 0
    for length in lengths:
        result.append(SubsetTensorDataset(dataset, indices[offset:offset + length]))
        offset += length
    return tuple(result)


class WeightedRandomSampler:
    """Deterministic weighted sampling with replacement and explicit epoch state."""

    def __init__(self, weights: Sequence[float], num_samples: int, *, seed: int = 0) -> None:
        if not isinstance(weights, (tuple, list)) or not weights:
            raise TypeError("weights must be a non-empty sequence")
        if any(type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("weights must be finite non-negative numbers")
        if not any(weight > 0 for weight in weights):
            raise ValueError("at least one weight must be positive")
        if type(num_samples) is not int or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        self.weights = tuple(float(weight) for weight in weights)
        self.num_samples = num_samples
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        generator = random.Random(self.seed + self.epoch)
        return iter(generator.choices(range(len(self.weights)), weights=self.weights, k=self.num_samples))

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def state_dict(self) -> dict:
        return {"weights": self.weights, "num_samples": self.num_samples, "seed": self.seed, "epoch": self.epoch}

    def load_state_dict(self, state: dict) -> None:
        if (state.get("weights") != self.weights or state.get("num_samples") != self.num_samples
                or state.get("seed") != self.seed):
            raise ValueError("weighted sampler checkpoint configuration mismatch")
        epoch = state.get("epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("invalid weighted sampler epoch")
        self.epoch = epoch


class DistributedBatchSampler:
    """Deterministic non-overlapping rank shard of an epoch's global sample order."""

    def __init__(self, size: int, batch_size: int, *, rank: int, world_size: int,
                 shuffle: bool = True, seed: int = 0, drop_last: bool = False) -> None:
        for name, value in (("size", size), ("batch_size", batch_size), ("world_size", world_size)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        if type(shuffle) is not bool or type(drop_last) is not bool or type(seed) is not int:
            raise TypeError("shuffle, drop_last, and seed have invalid types")
        self.size, self.batch_size = size, batch_size
        self.rank, self.world_size = rank, world_size
        self.shuffle, self.seed, self.drop_last = shuffle, seed, drop_last
        self.epoch = 0

    def indices(self) -> tuple[int, ...]:
        order = list(range(self.size))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)
        if self.drop_last:
            total = (len(order) // self.world_size) * self.world_size
            order = order[:total]
        return tuple(order[self.rank:len(order):self.world_size])

    def batches(self) -> tuple[tuple[int, ...], ...]:
        indices = self.indices()
        result = []
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start:start + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                break
            result.append(batch)
        return tuple(result)

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def state_dict(self) -> dict:
        return {"size": self.size, "batch_size": self.batch_size, "rank": self.rank,
                "world_size": self.world_size, "shuffle": self.shuffle,
                "seed": self.seed, "drop_last": self.drop_last, "epoch": self.epoch}

    def load_state_dict(self, state: dict) -> None:
        expected = self.state_dict()
        for key in ("size", "batch_size", "rank", "world_size", "shuffle", "seed", "drop_last"):
            if state.get(key) != expected[key]:
                raise ValueError(f"distributed sampler checkpoint mismatch for {key}")
        epoch = state.get("epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("invalid distributed sampler epoch")
        self.epoch = epoch


class StreamingTensorDataset:
    """Re-iterable bounded-memory source of tensor sample tuples."""

    def __init__(self, source_factory: Callable[[], Iterable], field_count: int, *,
                 max_samples: int | None = None, source_id: str | None = None) -> None:
        if not callable(source_factory):
            raise TypeError("source_factory must be callable")
        if type(field_count) is not int or field_count <= 0:
            raise ValueError("field_count must be a positive integer")
        if max_samples is not None and (type(max_samples) is not int or max_samples <= 0):
            raise ValueError("max_samples must be a positive integer or None")
        if source_id is not None and (
            not isinstance(source_id, str) or not source_id.strip() or len(source_id) > 256
        ):
            raise ValueError("source_id must be a non-empty stable identifier of at most 256 characters")
        self.source_factory, self.field_count = source_factory, field_count
        self.max_samples = max_samples
        # Durable resume requires callers to identify an immutable source contract.
        self.source_id = source_id

    def __iter__(self):
        source = self.source_factory()
        try:
            iterator = iter(source)
        except TypeError as exc:
            raise TypeError("source_factory must return an iterable") from exc
        for index, sample in enumerate(iterator):
            if self.max_samples is not None and index >= self.max_samples:
                break
            if not isinstance(sample, (tuple, list)) or len(sample) != self.field_count:
                raise ValueError("stream sample field count does not match field_count")
            values = tuple(sample)
            if any(not isinstance(value, Tensor) or value.engine is None for value in values):
                raise TypeError("stream samples must contain engine-owned RID Tensors")
            if len({id(value.engine) for value in values}) != 1:
                raise ValueError("all fields in a stream sample must share one TensorEngine")
            yield values

    def __len__(self) -> int:
        if self.max_samples is None:
            raise TypeError("stream length is unknown; configure max_samples to make it finite")
        return self.max_samples


class _StreamingSamplerState:
    """Serializable epoch and rank state for streaming loader checkpointing."""

    def __init__(self, *, batch_size: int, rank: int, world_size: int,
                 drop_last: bool, max_samples: int | None, source_id: str | None) -> None:
        self.batch_size, self.rank, self.world_size = batch_size, rank, world_size
        self.drop_last, self.max_samples = drop_last, max_samples
        self.source_id = source_id
        self.epoch = 0
        # Counts batches whose optimizer updates have been durably committed.
        # Merely yielding a batch never advances this cursor.
        self.committed_batches = 0

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if epoch != self.epoch:
            self.epoch = epoch
            self.committed_batches = 0

    def acknowledge_batch(self, batch_index: int) -> None:
        """Commit exactly the next batch after its training update succeeds."""
        if type(batch_index) is not int or batch_index < 0:
            raise ValueError("batch_index must be a non-negative integer")
        if batch_index != self.committed_batches:
            raise ValueError(
                f"expected acknowledgement for batch {self.committed_batches}; received {batch_index}"
            )
        self.committed_batches += 1

    def state_dict(self) -> dict:
        return {"batch_size": self.batch_size, "rank": self.rank,
                "world_size": self.world_size, "drop_last": self.drop_last,
                "max_samples": self.max_samples, "source_id": self.source_id,
                "epoch": self.epoch, "committed_batches": self.committed_batches}

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise TypeError("streaming sampler state must be a dictionary")
        expected = self.state_dict()
        for key in ("batch_size", "rank", "world_size", "drop_last",
                    "max_samples", "source_id"):
            if state.get(key) != expected[key]:
                raise ValueError(f"streaming sampler checkpoint mismatch for {key}")
        epoch = state.get("epoch")
        committed = state.get("committed_batches")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("invalid streaming sampler epoch")
        if type(committed) is not int or committed < 0:
            raise ValueError("invalid committed streaming batch cursor")
        if self.max_samples is not None:
            local_count = max(
                0, (self.max_samples - self.rank + self.world_size - 1) // self.world_size
            )
            batch_count = (
                local_count // self.batch_size if self.drop_last
                else math.ceil(local_count / self.batch_size)
            )
            if committed > batch_count:
                raise ValueError("committed streaming batch cursor exceeds the epoch length")
        self.epoch = epoch
        self.committed_batches = committed


def _collate_stream_samples(samples: list[tuple[Tensor, ...]]) -> tuple[Tensor, ...]:
    if not samples:
        raise ValueError("cannot collate an empty streaming batch")
    field_count = len(samples[0])
    if any(len(sample) != field_count for sample in samples):
        raise ValueError("stream batch field counts do not match")
    result = []
    for field in range(field_count):
        values = [sample[field] for sample in samples]
        first = values[0]
        if any(value.engine is not first.engine or value.shape != first.shape
               or value.dtype != first.dtype for value in values):
            raise ValueError("stream batch tensors must share engine, shape, and dtype per field")
        flat = []
        for value in values:
            flat.extend(value.to_flat_list())
        result.append(Tensor.from_flat(
            flat, (len(values),) + first.shape, engine=first.engine, dtype=first.dtype
        ))
    return tuple(result)


class StreamingDataLoader(DataLoader):
    """Bounded-memory streaming loader compatible with RID training/evaluation loops.

    Samples are sharded by source index modulo world_size. This guarantees
    disjoint rank ownership without padding or duplicating stream samples.
    """

    def __init__(self, dataset: StreamingTensorDataset, batch_size: int, *,
                 drop_last: bool = False, rank: int = 0, world_size: int = 1) -> None:
        if not isinstance(dataset, StreamingTensorDataset):
            raise TypeError("dataset must be a StreamingTensorDataset")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(world_size) is not int or world_size <= 0:
            raise ValueError("world_size must be a positive integer")
        if type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        if type(drop_last) is not bool:
            raise TypeError("drop_last must be a boolean")
        self.dataset = dataset
        self.batch_size, self.drop_last = batch_size, drop_last
        self.rank, self.world_size = rank, world_size
        self.sampler = _StreamingSamplerState(
            batch_size=batch_size, rank=rank, world_size=world_size,
            drop_last=drop_last, max_samples=dataset.max_samples,
            source_id=dataset.source_id,
        )

    def iter_indexed(self):
        """Yield (batch_index, batch) beginning at the last committed batch.

        Replays the deterministic source from its beginning and discards committed
        batches. This is bounded-memory and deliberately avoids persisting source
        iterators or Python generator internals in checkpoints.
        """
        pending: list[tuple[Tensor, ...]] = []
        batch_index = 0
        for index, sample in enumerate(self.dataset):
            if index % self.world_size != self.rank:
                continue
            pending.append(sample)
            if len(pending) == self.batch_size:
                if batch_index >= self.sampler.committed_batches:
                    yield batch_index, _collate_stream_samples(pending)
                batch_index += 1
                pending = []
        if pending and not self.drop_last:
            if batch_index >= self.sampler.committed_batches:
                yield batch_index, _collate_stream_samples(pending)

    def __iter__(self):
        for _batch_index, batch in self.iter_indexed():
            yield batch

    def acknowledge_batch(self, batch_index: int) -> None:
        """Acknowledge a batch only after its model/optimizer update succeeds."""
        self.sampler.acknowledge_batch(batch_index)

    def state_dict(self) -> dict:
        """Return the stream contract and last committed batch cursor."""
        return self.sampler.state_dict()

    def load_state_dict(self, state: dict) -> None:
        """Restore a compatible stream contract before iterating."""
        self.sampler.load_state_dict(state)

    def __len__(self) -> int:
        if self.dataset.max_samples is None:
            raise TypeError("stream length is unknown; configure max_samples")
        local_count = max(0, (self.dataset.max_samples - self.rank + self.world_size - 1)
                          // self.world_size)
        if self.drop_last:
            return local_count // self.batch_size
        return math.ceil(local_count / self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        self.sampler.set_epoch(epoch)


class StreamingReplicaGroup:
    """Lockstep sharded streaming loaders with one durable distributed cursor."""

    def __init__(self, loaders) -> None:
        loaders = tuple(loaders)
        if len(loaders) < 2 or any(not isinstance(item, StreamingDataLoader) for item in loaders):
            raise ValueError("StreamingReplicaGroup requires at least two StreamingDataLoader instances")
        first = loaders[0]
        if not first.dataset.source_id:
            raise ValueError("distributed streaming recovery requires a stable dataset source_id")
        if len(loaders) != first.sampler.world_size:
            raise ValueError("loader count must equal the configured streaming world_size")
        if tuple(sorted(item.sampler.rank for item in loaders)) != tuple(range(len(loaders))):
            raise ValueError("streaming replica loaders must provide each rank exactly once")
        for item in loaders:
            if (
                item.dataset.source_id != first.dataset.source_id
                or item.dataset.max_samples != first.dataset.max_samples
                or item.dataset.field_count != first.dataset.field_count
                or item.sampler.batch_size != first.sampler.batch_size
                or item.sampler.world_size != first.sampler.world_size
                or item.sampler.drop_last != first.sampler.drop_last
            ):
                raise ValueError("streaming replica loaders must share one source and batching contract")
        cursors = {item.sampler.committed_batches for item in loaders}
        epochs = {item.sampler.epoch for item in loaders}
        if len(cursors) != 1 or len(epochs) != 1:
            raise ValueError("streaming replica loaders must begin at a consistent cursor and epoch")
        self.loaders = tuple(sorted(loaders, key=lambda item: item.sampler.rank))
        if len({len(item) for item in self.loaders}) != 1:
            raise ValueError("streaming replica loaders must produce equal batch counts")

    def state_dict(self) -> dict:
        return {
            "format": "RIDV3-STREAM-REPLICAS-1",
            "loaders": [loader.state_dict() for loader in self.loaders],
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("format") != "RIDV3-STREAM-REPLICAS-1":
            raise ValueError("invalid streaming replica group checkpoint")
        states = state.get("loaders")
        if not isinstance(states, list) or len(states) != len(self.loaders):
            raise ValueError("streaming replica group checkpoint loader count mismatch")
        snapshots = [loader.state_dict() for loader in self.loaders]
        try:
            for loader, loader_state in zip(self.loaders, states, strict=True):
                loader.load_state_dict(loader_state)
            cursors = {loader.sampler.committed_batches for loader in self.loaders}
            epochs = {loader.sampler.epoch for loader in self.loaders}
            if len(cursors) != 1 or len(epochs) != 1:
                raise ValueError("streaming replica checkpoint cursors or epochs diverge")
        except BaseException:
            for loader, snapshot in zip(self.loaders, snapshots, strict=True):
                loader.load_state_dict(snapshot)
            raise

    def acknowledge_batch(self, batch_index: int) -> None:
        cursors = {loader.sampler.committed_batches for loader in self.loaders}
        if len(cursors) != 1 or batch_index not in cursors:
            raise ValueError("streaming replica acknowledgement is out of order or cursors diverged")
        for loader in self.loaders:
            loader.acknowledge_batch(batch_index)

    def iter_indexed(self):
        iterators = [iter(loader.iter_indexed()) for loader in self.loaders]
        for replica_batches in zip(*iterators, strict=True):
            indices = tuple(item[0] for item in replica_batches)
            if len(set(indices)) != 1:
                raise ValueError("streaming replica batch indices diverged")
            yield indices[0], tuple(item[1] for item in replica_batches)

    def __iter__(self):
        for _index, batches in self.iter_indexed():
            yield batches

    def __len__(self) -> int:
        lengths = {len(loader) for loader in self.loaders}
        if len(lengths) != 1:
            raise ValueError("streaming replica loaders have different batch counts")
        return next(iter(lengths))

    def set_epoch(self, epoch: int) -> None:
        for loader in self.loaders:
            loader.set_epoch(epoch)





__all__ = (
    "SubsetTensorDataset", "ConcatTensorDataset", "TransformTensorDataset",
    "Normalize", "Compose", "random_split", "WeightedRandomSampler",
    "DistributedBatchSampler", "StreamingTensorDataset", "StreamingDataLoader", "StreamingReplicaGroup",
)
