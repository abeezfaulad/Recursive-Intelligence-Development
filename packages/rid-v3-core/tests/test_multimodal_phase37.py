"""Phase 37 multimodal tensor contract and masked fusion tests."""
import pytest
from rid_v3 import DType, TensorEngine
from rid_v3.multimodal import ModalitySpec, MultimodalBatch, MultimodalSample


def test_collate_pads_variable_sequence_lengths_and_builds_boolean_masks():
    e=TensorEngine(8*1024*1024)
    specs=(ModalitySpec("tokens","text"),ModalitySpec("frames","video"))
    samples=(
        MultimodalSample({"tokens":e.tensor([1.,2.],(2,1)),
                          "frames":e.tensor([10.,11.,12.,13.],(2,2))},sample_id="a"),
        MultimodalSample({"tokens":e.tensor([3.],(1,1)),
                          "frames":e.tensor([20.,21.],(1,2))},sample_id="b"),
    )
    batch=MultimodalBatch.collate(samples,specs)
    assert batch.tensors["tokens"].shape == (2,2,1)
    assert batch.masks["tokens"].dtype == DType.BOOL
    assert batch.masks["tokens"].to_flat_list() == [True,True,True,False]
    assert batch.tensors["tokens"].to_flat_list() == [1.,2.,3.,0.]
    assert batch.sample_ids == ("a","b")


def test_masked_mean_fusion_excludes_padding_and_preserves_alignment():
    e=TensorEngine(8*1024*1024)
    specs=(ModalitySpec("text","text"),ModalitySpec("audio","audio"))
    samples=(
        MultimodalSample({"text":e.tensor([2.,4.],(2,1)),
                          "audio":e.tensor([10.,20.,30.],(3,1))}),
        MultimodalSample({"text":e.tensor([6.],(1,1)),
                          "audio":e.tensor([40.],(1,1))}),
    )
    fused=MultimodalBatch.collate(samples,specs).fuse_mean()
    assert fused.shape == (2,2)
    assert fused.to_flat_list() == pytest.approx([3.,20.,6.,40.])


def test_fusion_can_select_subset_and_reject_unknown_modalities():
    e=TensorEngine(4*1024*1024)
    sample=MultimodalSample({"image":e.tensor([1.,3.],(2,1)),
                             "text":e.tensor([5.],(1,1))})
    batch=MultimodalBatch.collate((sample,),
        (ModalitySpec("image","image"),ModalitySpec("text","text")))
    assert batch.fuse_mean(("text",)).to_flat_list() == [5.]
    with pytest.raises(ValueError):
        batch.fuse_mean(("audio",))


def test_collate_rejects_missing_mismatched_and_invalid_modalities():
    e=TensorEngine(4*1024*1024)
    with pytest.raises(ValueError):
        ModalitySpec("","text")
    with pytest.raises(ValueError):
        ModalitySpec("x","spatial")
    with pytest.raises(ValueError):
        MultimodalBatch.collate((),(ModalitySpec("text","text"),))
    sample=MultimodalSample({"text":e.tensor([1.],(1,1))})
    with pytest.raises(ValueError):
        MultimodalBatch.collate((sample,),(ModalitySpec("text","text"),ModalitySpec("image","image")))
    other=TensorEngine(4*1024*1024)
    mismatched=MultimodalSample({"text":other.tensor([2.],(1,1))})
    with pytest.raises(ValueError):
        MultimodalBatch.collate((sample,mismatched),(ModalitySpec("text","text"),))


def test_dtype_contract_is_enforced():
    e=TensorEngine(4*1024*1024)
    sample=MultimodalSample({"text":e.tensor([1.],(1,1))})
    with pytest.raises(TypeError):
        MultimodalBatch.collate((sample,),(ModalitySpec("text","text",dtype=DType.INT64),))


def test_boolean_modality_padding_uses_boolean_storage_values():
    e=TensorEngine(4*1024*1024)
    samples=(
        MultimodalSample({"mask":e.tensor([True,False],(2,),dtype=DType.BOOL)}),
        MultimodalSample({"mask":e.tensor([True],(1,),dtype=DType.BOOL)}),
    )
    batch=MultimodalBatch.collate(samples,(ModalitySpec("mask","other",dtype=DType.BOOL),))
    assert batch.tensors["mask"].to_flat_list() == [True,False,True,False]
    assert batch.masks["mask"].to_flat_list() == [True,True,True,False]


def test_samples_reject_unmanaged_tensor_storage():
    from rid_v3.tensor import Tensor
    with pytest.raises(ValueError,match="TensorEngine"):
        MultimodalSample({"text":Tensor.from_flat([1.0],(1,))})
