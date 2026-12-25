"""Import-surface and compatibility tests for the RID v3 package facade."""

import prototypes.rid_v3 as rid
from prototypes.rid_v3 import (
    AllocationCategory,
    DType,
    MemoryBudget,
    Reservation,
    SerializationError,
    Tensor,
    TensorEngine,
    UnsupportedFormatError,
    add,
    batched_matmul,
    broadcast_to,
    broadcast_to_view,
    deserialize_tensor,
    divide,
    dot,
    exp,
    flatten,
    gather,
    jvp,
    log,
    matmul,
    mean,
    multiply,
    negate,
    permute,
    permute_view,
    reshape,
    serialize_tensor,
    slice_tensor,
    slice_view,
    squeeze,
    sqrt,
    subtract,
    sum,
    transpose,
    unsqueeze,
)
from prototypes.rid_v3 import ops
from prototypes.rid_v3.autograd import jvp as module_jvp
from prototypes.rid_v3.dtype import DType as ModuleDType
from prototypes.rid_v3.linalg import matmul as module_batched_matmul
from prototypes.rid_v3.memory import (
    AllocationCategory as ModuleAllocationCategory,
    MemoryBudget as ModuleMemoryBudget,
    Reservation as ModuleReservation,
)
from prototypes.rid_v3.serialization import (
    SerializationError as ModuleSerializationError,
    UnsupportedFormatError as ModuleUnsupportedFormatError,
)
from prototypes.rid_v3.tensor import Tensor as ModuleTensor
from prototypes.rid_v3.tensor import TensorEngine as ModuleTensorEngine


EXPECTED_PUBLIC_EXPORTS = (
    "DType",
    "AllocationCategory",
    "MemoryBudget",
    "Reservation",
    "Tensor",
    "TensorEngine",
    "add",
    "subtract",
    "multiply",
    "divide",
    "negate",
    "exp",
    "log",
    "sqrt",
    "sum",
    "mean",
    "dot",
    "matmul",
    "batched_matmul",
    "reshape",
    "flatten",
    "permute",
    "transpose",
    "squeeze",
    "unsqueeze",
    "broadcast_to",
    "slice_tensor",
    "gather",
    "permute_view",
    "slice_view",
    "broadcast_to_view",
    "jvp",
    "serialize_tensor",
    "deserialize_tensor",
    "SerializationError",
    "UnsupportedFormatError",
)


EXPECTED_PACKAGE_EXPORTS = (
    "DType", "SynchronousGradientReducer", "SynchronousDataParallelTrainer",
    "ProcessBackedSynchronousTrainer", "save_distributed_checkpoint",
    "load_distributed_checkpoint", "MetricComparison", "PromotionPolicy",
    "CandidatePromotionGate", "GovernanceLedger", "CandidateTrainingLifecycle",
    "AllocationCategory", "MemoryBudget", "Reservation", "Tensor", "TensorEngine",
    "add", "subtract", "multiply", "divide", "negate", "exp", "log", "sqrt",
    "sum", "mean", "dot", "matmul", "batched_matmul", "reshape", "flatten",
    "permute", "transpose", "squeeze", "unsqueeze", "broadcast_to",
    "slice_tensor", "gather", "permute_view", "slice_view", "broadcast_to_view",
    "jvp", "serialize_tensor", "deserialize_tensor", "SerializationError",
    "UnsupportedFormatError",
)


def test_public_exports_are_explicit_unique_and_importable():
    expected = EXPECTED_PACKAGE_EXPORTS if rid.__name__ == "rid_v3" else EXPECTED_PUBLIC_EXPORTS
    assert rid.__all__ == expected
    assert len(rid.__all__) == len(set(rid.__all__))

    for name in rid.__all__:
        assert hasattr(rid, name), name


def test_facade_exports_are_the_canonical_module_objects():
    assert DType is ModuleDType
    assert AllocationCategory is ModuleAllocationCategory
    assert MemoryBudget is ModuleMemoryBudget
    assert Reservation is ModuleReservation
    assert Tensor is ModuleTensor
    assert TensorEngine is ModuleTensorEngine

    assert add is ops.add
    assert subtract is ops.subtract
    assert multiply is ops.multiply
    assert divide is ops.divide
    assert negate is ops.negate
    assert exp is ops.exp
    assert log is ops.log
    assert sqrt is ops.sqrt
    assert sum is ops.sum
    assert mean is ops.mean
    assert dot is ops.dot
    assert matmul is ops.matmul

    assert batched_matmul is module_batched_matmul
    assert jvp is module_jvp
    assert serialize_tensor is rid.serialization.serialize_tensor
    assert deserialize_tensor is rid.serialization.deserialize_tensor
    assert SerializationError is ModuleSerializationError
    assert UnsupportedFormatError is ModuleUnsupportedFormatError


def test_public_facade_operations_and_serialization_round_trip():
    source = Tensor.from_flat(
        [1.0, 2.0, 3.0, 4.0],
        (2, 2),
        dtype=DType.FLOAT32,
    )

    doubled = add(source, source)
    assert doubled.dtype is DType.FLOAT32
    assert doubled.to_flat_list() == [2.0, 4.0, 6.0, 8.0]
    assert sum(doubled).item() == 20.0

    product = matmul(source, source)
    assert product.to_flat_list() == [7.0, 10.0, 15.0, 22.0]

    encoded = serialize_tensor(product)
    restored = deserialize_tensor(encoded)
    assert restored.dtype is product.dtype
    assert restored.shape == product.shape
    assert restored.to_flat_list() == product.to_flat_list()


def test_rank_generalized_matmul_has_a_distinct_explicit_facade_name():
    left = Tensor.from_flat([1.0, 2.0], (2,))
    right = Tensor.from_flat([3.0, 4.0], (2,))

    result = batched_matmul(left, right)

    assert result.shape == ()
    assert result.item() == 11.0


def test_engine_memory_budget_is_an_advanced_public_api():
    engine = TensorEngine(memory_limit_bytes=64)
    tensor = engine.tensor([1.0, 2.0], (2,), dtype=DType.FLOAT64)

    assert tensor.engine is engine
    assert engine.memory_snapshot()["persistent"] == 16
    assert engine.memory_budget.limit_bytes == 64
    reservation = engine.memory_budget.reserve(8)
    assert reservation.commit(AllocationCategory.TEMPORARY) is reservation
    assert engine.memory_snapshot()["temporary"] == 8
    reservation.release()
    assert engine.memory_snapshot()["temporary"] == 0
    assert "_Float64Workspace" not in rid.__all__
    assert "KernelBackend" not in rid.__all__
