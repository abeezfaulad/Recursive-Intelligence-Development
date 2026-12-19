import importlib.metadata
import rid_v3
from rid_v3 import DType, Tensor, TensorEngine, add, batched_matmul, deserialize_tensor, jvp, serialize_tensor, sum

def test_public_api_and_distribution_metadata():
    assert importlib.metadata.version("rid-v3-core") == "0.1.0"
    assert "Tensor" in rid_v3.__all__
    assert "batched_matmul" in rid_v3.__all__

def test_typed_tensor_and_elementwise_operations():
    engine=TensorEngine(4096)
    left=engine.tensor([1,2,3,4],(2,2),dtype=DType.INT32)
    right=engine.tensor([2,3,4,5],(2,2),dtype=DType.INT32)
    assert add(left,right).to_flat_list()==[3,5,7,9]

def test_reverse_mode_and_forward_mode_autodiff():
    engine=TensorEngine(4096)
    x=engine.tensor([2.0,3.0],(2,),requires_grad=True)
    y=add(x,x)
    sum(y).backward()
    assert x.grad.to_flat_list()==[2.0,2.0]
    tangent=engine.tensor([5.0,7.0],(2,))
    result=jvp(y,(x,),(tangent,))
    assert result.to_flat_list()==[10.0,14.0]

def test_batched_matmul_and_serialization():
    engine=TensorEngine(4096)
    left=engine.tensor([1.0,2.0,3.0,4.0],(2,2),dtype=DType.FLOAT64)
    right=engine.tensor([5.0,6.0,7.0,8.0],(2,2),dtype=DType.FLOAT64)
    result=batched_matmul(left,right)
    assert result.to_flat_list()==[19.0,22.0,43.0,50.0]
    assert deserialize_tensor(serialize_tensor(result)).to_flat_list()==result.to_flat_list()

def test_no_external_framework_is_loaded_by_importing_package():
    import sys
    assert not ({"numpy","torch","tensorflow","jax","scipy"} & set(sys.modules))
