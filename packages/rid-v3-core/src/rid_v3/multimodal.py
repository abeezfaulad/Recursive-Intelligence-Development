"""Native tensor containers and masked fusion foundations for multimodal RID models.

This layer defines modality contracts and padded batch semantics. Tokenizers,
image/audio/video codecs, pretrained encoders, and cross-modal attention remain
separate components and are not implied by these generic tensor containers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .dtype import DType, dtype_info
from .tensor import Tensor


_ALLOWED_KINDS = frozenset({"text", "image", "audio", "video", "tabular", "other"})


@dataclass(frozen=True)
class ModalitySpec:
    name: str
    kind: str
    dtype: DType | str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 64:
            raise ValueError("modality name must be a non-empty string of at most 64 characters")
        if self.kind not in _ALLOWED_KINDS:
            raise ValueError(f"modality kind must be one of {sorted(_ALLOWED_KINDS)}")
        if self.dtype is not None:
            object.__setattr__(self, "dtype", dtype_info(self.dtype).dtype)


class MultimodalSample:
    """One aligned sample containing one or more named modality tensors."""

    def __init__(self, modalities: Mapping[str, Tensor], *, sample_id: str | None = None) -> None:
        if not isinstance(modalities, Mapping) or not modalities:
            raise ValueError("a multimodal sample requires a non-empty modality mapping")
        if any(not isinstance(name, str) or not name.strip() for name in modalities):
            raise ValueError("modality names must be non-empty strings")
        if any(not isinstance(tensor, Tensor) or tensor.rank < 1 for tensor in modalities.values()):
            raise TypeError("each modality value must be a non-scalar Tensor")
        if any(tensor.engine is None for tensor in modalities.values()):
            raise ValueError("multimodal tensors must be owned by a TensorEngine")
        engines = {id(tensor.engine) for tensor in modalities.values()}
        if len(engines) != 1:
            raise ValueError("all modalities in one sample must share a TensorEngine")
        if sample_id is not None and (
            not isinstance(sample_id, str) or not sample_id.strip() or len(sample_id) > 256
        ):
            raise ValueError("sample_id must be a non-empty string of at most 256 characters")
        self.modalities = dict(modalities)
        self.sample_id = sample_id


class MultimodalBatch:
    """Padded batch with per-modality boolean masks and deterministic field order."""

    def __init__(self, specs: Sequence[ModalitySpec], tensors: Mapping[str, Tensor],
                 masks: Mapping[str, Tensor], sample_ids: tuple[str | None, ...]) -> None:
        self.specs = tuple(specs)
        self.tensors = dict(tensors)
        self.masks = dict(masks)
        self.sample_ids = sample_ids

    @classmethod
    def collate(cls, samples: Sequence[MultimodalSample],
                specs: Sequence[ModalitySpec]) -> "MultimodalBatch":
        if not isinstance(samples, (tuple, list)) or not samples:
            raise ValueError("collate requires a non-empty sample sequence")
        if not isinstance(specs, (tuple, list)) or not specs or any(
            not isinstance(spec, ModalitySpec) for spec in specs
        ):
            raise TypeError("specs must be a non-empty sequence of ModalitySpec")
        names = tuple(spec.name for spec in specs)
        if len(set(names)) != len(names):
            raise ValueError("modality spec names must be unique")
        if any(not isinstance(sample, MultimodalSample) for sample in samples):
            raise TypeError("samples must contain only MultimodalSample instances")
        expected = set(names)
        for sample in samples:
            if set(sample.modalities) != expected:
                raise ValueError("every sample must provide exactly the declared modalities")
        engine = next(iter(samples[0].modalities.values())).engine
        tensors, masks = {}, {}
        for spec in specs:
            values = [sample.modalities[spec.name] for sample in samples]
            if any(value.engine is not engine for value in values):
                raise ValueError("all batch modalities must share one TensorEngine")
            if any(value.rank != values[0].rank or value.shape[1:] != values[0].shape[1:]
                   for value in values):
                raise ValueError("modality tensors must have equal rank and trailing dimensions")
            if any(value.dtype != values[0].dtype for value in values):
                raise ValueError("modality tensors must have equal dtypes")
            if spec.dtype is not None and any(value.dtype != spec.dtype for value in values):
                raise TypeError(f"modality {spec.name!r} does not match its declared dtype")
            max_length = max(value.shape[0] for value in values)
            if max_length <= 0:
                raise ValueError("modality sequence dimensions must be non-empty")
            sample_width = values[0].numel // values[0].shape[0]
            packed, mask = [], []
            for value in values:
                length = value.shape[0]
                packed.extend(value.to_flat_list())
                pad_value = False if value.dtype is DType.BOOL else 0
                packed.extend([pad_value] * ((max_length - length) * sample_width))
                mask.extend([True] * length + [False] * (max_length - length))
            tensors[spec.name] = Tensor.from_flat(
                packed, (len(values), max_length) + values[0].shape[1:],
                engine=engine, dtype=values[0].dtype,
            )
            masks[spec.name] = Tensor.from_flat(
                mask, (len(values), max_length), engine=engine, dtype=DType.BOOL,
            )
        return cls(specs, tensors, masks, tuple(sample.sample_id for sample in samples))

    def fuse_mean(self, modalities: Sequence[str] | None = None) -> Tensor:
        """Masked mean-pool each selected modality then concatenate feature vectors."""
        names = tuple(modalities) if modalities is not None else tuple(
            spec.name for spec in self.specs
        )
        if not names or len(set(names)) != len(names) or any(name not in self.tensors for name in names):
            raise ValueError("fusion modalities must be unique declared names")
        first = self.tensors[names[0]]
        engine, batch_size = first.engine, first.shape[0]
        fused: list[float] = []
        prepared = []
        for name in names:
            tensor, mask = self.tensors[name], self.masks[name]
            if tensor.engine is not engine or tensor.shape[0] != batch_size:
                raise ValueError("fusion inputs must share engine and batch size")
            length = tensor.shape[1]
            width = tensor.numel // (batch_size * length)
            prepared.append((tensor.to_flat_list(), mask.to_flat_list(), length, width))
        # Keep each sample's modality vectors adjacent: [sample0 modalities..., sample1...].
        for batch_index in range(batch_size):
            for values, mask_values, length, width in prepared:
                valid = [index for index in range(length)
                         if mask_values[batch_index * length + index]]
                if not valid:
                    raise ValueError("each modality sample must contain at least one valid sequence element")
                for feature in range(width):
                    fused.append(sum(
                        float(values[(batch_index * length + index) * width + feature])
                        for index in valid
                    ) / len(valid))
        feature_count = len(fused) // batch_size
        output_dtype = first.dtype if (
            all(self.tensors[n].dtype == first.dtype for n in names)
            and first.dtype in (DType.FLOAT32, DType.FLOAT64)
        ) else DType.FLOAT64
        return Tensor.from_flat(fused, (batch_size, feature_count), engine=engine,
                                dtype=output_dtype)


__all__ = ("ModalitySpec", "MultimodalSample", "MultimodalBatch")
