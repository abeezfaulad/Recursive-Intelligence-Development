import pytest

from rid_v3 import DType, TensorEngine
from rid_v3.custom import custom_op


def test_custom_vjp_rejects_gradient_dtype_mismatch():
    engine = TensorEngine(100_000)

    @custom_op(
        vjp=lambda upstream, inputs, output: (
            engine.tensor([1.0], (), dtype=DType.FLOAT64),
        ),
        name="bad_dtype_identity",
    )
    def identity(value):
        return value.copy()

    value = engine.tensor([2.0], (), requires_grad=True, dtype=DType.FLOAT32)
    result = identity(value)
    with pytest.raises(RuntimeError, match="invalid shape or engine"):
        result.backward()
