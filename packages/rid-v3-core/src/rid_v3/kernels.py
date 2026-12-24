"""RID-owned CPU kernel dispatch and scalar reference backend.

The reference backend is the deterministic semantic implementation for typed
RID tensors. It supports arbitrary validated tensor strides in logical order.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock
from typing import Protocol

from rid_v3.dtype import DType, accumulation_dtype, promote_types
from rid_v3.tensor import Tensor


Scalar = bool | int | float
_MATMUL_COLUMN_TILE = 256
BinaryScalar = Callable[[Scalar, Scalar], Scalar]
UnaryScalar = Callable[[Scalar], Scalar]


@dataclass(frozen=True, slots=True)
class KernelCapabilities:
    device: str
    supports_strided_reads: bool
    supports_all_rid_dtypes: bool
    deterministic: bool


class KernelBackend(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def capabilities(self) -> KernelCapabilities: ...
    def binary(self, left: Tensor, right: Tensor, function: BinaryScalar) -> Iterator[Scalar]: ...
    def unary(self, tensor: Tensor, function: UnaryScalar) -> Iterator[Scalar]: ...
    def reduce_sum(self, tensor: Tensor, index_groups: Iterable[Iterable[int]]) -> Iterator[Scalar]: ...
    def contract(self, left: Tensor, right: Tensor, pair_groups: Iterable[Iterable[tuple[int, int]]]) -> Iterator[Scalar]: ...
    def dot(self, left: Tensor, right: Tensor) -> Scalar: ...
    def matmul(self, left: Tensor, right: Tensor, rows: int, inner: int, columns: int) -> Iterator[Scalar]: ...


class ReferenceCPUBackend:
    """Deterministic scalar CPU backend used as the semantic reference."""
    __slots__ = ()

    @property
    def name(self) -> str:
        return "rid-cpu-reference"

    @property
    def capabilities(self) -> KernelCapabilities:
        return KernelCapabilities("cpu", True, True, True)

    @staticmethod
    def _validate_tensor(tensor: Tensor) -> None:
        if not isinstance(tensor, Tensor):
            raise TypeError("kernel operand must be a Tensor")
        if tensor.device != "cpu":
            raise ValueError("reference CPU backend only accepts CPU tensors")

    @staticmethod
    def _contiguous_values(tensor: Tensor) -> Iterator[Scalar]:
        """Read a contiguous logical span without per-element coordinate decoding."""
        storage = tensor._allocation.storage
        values = storage._values
        start = tensor.storage_offset
        stop = start + tensor.numel
        if tensor.dtype is DType.BOOL:
            return (bool(values[index]) for index in range(start, stop))
        return (values[index] for index in range(start, stop))

    def binary(self, left: Tensor, right: Tensor, function: BinaryScalar) -> Iterator[Scalar]:
        self._validate_tensor(left)
        self._validate_tensor(right)
        if left.shape != right.shape:
            raise ValueError("binary kernel operands must have equal logical shapes")
        if left.engine is not right.engine:
            raise ValueError("binary kernel operands must share a TensorEngine")
        if left.is_contiguous and right.is_contiguous:
            left_values = self._contiguous_values(left)
            right_values = self._contiguous_values(right)
            return (function(a, b) for a, b in zip(left_values, right_values, strict=True))
        return (function(left._read_flat(i), right._read_flat(i)) for i in range(left.numel))

    def unary(self, tensor: Tensor, function: UnaryScalar) -> Iterator[Scalar]:
        self._validate_tensor(tensor)
        if tensor.is_contiguous:
            return (function(value) for value in self._contiguous_values(tensor))
        return (function(tensor._read_flat(i)) for i in range(tensor.numel))

    def reduce_sum(self, tensor: Tensor, index_groups: Iterable[Iterable[int]]) -> Iterator[Scalar]:
        """Reduce each group of logical flat indices in its supplied order."""
        self._validate_tensor(tensor)
        zero: Scalar = 0.0 if accumulation_dtype(tensor.dtype) is DType.FLOAT64 else 0
        def values():
            for group in index_groups:
                total = zero
                if isinstance(group, range) and group.step == 1 and tensor.is_contiguous:
                    if group.start < 0 or group.stop > tensor.numel:
                        raise IndexError("reduction kernel range is out of bounds")
                    storage_values = tensor._allocation.storage._values
                    start = tensor.storage_offset + group.start
                    stop = tensor.storage_offset + group.stop
                    for storage_index in range(start, stop):
                        value = storage_values[storage_index]
                        total += bool(value) if tensor.dtype is DType.BOOL else value
                else:
                    for index in group:
                        if type(index) is not int or index < 0 or index >= tensor.numel:
                            raise IndexError(f"reduction kernel index {index!r} is out of range")
                        total += tensor._read_flat(index)
                yield total
        return values()

    def contract(self, left: Tensor, right: Tensor, pair_groups: Iterable[Iterable[tuple[int, int]]]) -> Iterator[Scalar]:
        """Evaluate ordered groups of logical-index products with typed accumulation."""
        self._validate_tensor(left)
        self._validate_tensor(right)
        if left.engine is not right.engine:
            raise ValueError("contraction operands must share a TensorEngine")
        accumulator = accumulation_dtype(promote_types(left.dtype, right.dtype))
        zero: Scalar = 0.0 if accumulator is DType.FLOAT64 else 0
        def values():
            for group in pair_groups:
                total = zero
                for pair in group:
                    if not isinstance(pair, tuple) or len(pair) != 2:
                        raise TypeError("contraction pairs must be (left_index, right_index) tuples")
                    li, ri = pair
                    if type(li) is not int or type(ri) is not int:
                        raise TypeError("contraction indices must be integers")
                    if li < 0 or li >= left.numel or ri < 0 or ri >= right.numel:
                        raise IndexError("contraction index is outside an operand")
                    total += left._read_flat(li) * right._read_flat(ri)
                yield total
        return values()

    def dot(self, left: Tensor, right: Tensor) -> Scalar:
        """Left-to-right dot product over equal-length logical vectors."""
        self._validate_tensor(left)
        self._validate_tensor(right)
        if left.rank != 1 or right.rank != 1 or left.shape != right.shape:
            raise ValueError("dot kernel requires equal-length rank-one tensors")
        if left.engine is not right.engine:
            raise ValueError("contraction operands must share a TensorEngine")
        if left.is_contiguous and right.is_contiguous:
            left_values = self._contiguous_values(left)
            right_values = self._contiguous_values(right)
            accumulator = accumulation_dtype(promote_types(left.dtype, right.dtype))
            total: Scalar = 0.0 if accumulator is DType.FLOAT64 else 0
            for a, b in zip(left_values, right_values, strict=True):
                total += a * b
            return total
        return next(self.contract(left, right, (
            ((index, index) for index in range(left.numel)),
        )))

    def matmul(self, left: Tensor, right: Tensor, rows: int, inner: int, columns: int) -> Iterator[Scalar]:
        """Rank-two row-major logical matmul; tensor reads honor arbitrary strides."""
        self._validate_tensor(left)
        self._validate_tensor(right)
        if left.engine is not right.engine:
            raise ValueError("contraction operands must share a TensorEngine")
        if left.rank != 2 or right.rank != 2:
            raise ValueError("matmul kernel requires rank-two tensors")
        if left.shape != (rows, inner) or right.shape != (inner, columns):
            raise ValueError("matmul kernel dimensions do not match operand shapes")
        if left.is_contiguous and right.is_contiguous:
            def contiguous_values():
                left_values = left._allocation.storage._values
                right_values = right._allocation.storage._values
                left_start = left.storage_offset
                right_start = right.storage_offset
                accumulator = accumulation_dtype(promote_types(left.dtype, right.dtype))
                zero: Scalar = 0.0 if accumulator is DType.FLOAT64 else 0
                left_is_bool = left.dtype is DType.BOOL
                right_is_bool = right.dtype is DType.BOOL
                # Keep each contraction index ascending while traversing
                # right-hand rows contiguously. Tile columns so scratch stays
                # bounded even when the output has a very wide final axis.
                for row in range(rows):
                    left_row_start = left_start + row * inner
                    for tile_start in range(0, columns, _MATMUL_COLUMN_TILE):
                        tile_width = min(_MATMUL_COLUMN_TILE, columns - tile_start)
                        row_totals = [zero] * tile_width
                        for inner_index in range(inner):
                            a = left_values[left_row_start + inner_index]
                            if left_is_bool:
                                a = bool(a)
                            right_row_start = right_start + inner_index * columns + tile_start
                            for tile_column in range(tile_width):
                                b = right_values[right_row_start + tile_column]
                                if right_is_bool:
                                    b = bool(b)
                                row_totals[tile_column] += a * b
                        yield from row_totals
            return contiguous_values()

        def groups():
            for row in range(rows):
                for column in range(columns):
                    yield (
                        (row * inner + k, k * columns + column)
                        for k in range(inner)
                    )
        return self.contract(left, right, groups())


class NativeCPUBackend(ReferenceCPUBackend):
    """Optional RID-owned C kernels for dense floating-point dot and matmul."""

    __slots__ = ("_native",)

    def __init__(self, native_module) -> None:
        if not callable(getattr(native_module, "dot", None)) or not callable(
            getattr(native_module, "matmul", None)
        ):
            raise TypeError("native CPU extension does not expose dot and matmul")
        self._native = native_module

    @property
    def name(self) -> str:
        return "native"

    @property
    def capabilities(self) -> KernelCapabilities:
        return KernelCapabilities("cpu", True, True, True)

    @staticmethod
    def _float_values(tensor: Tensor) -> list[float]:
        return [float(tensor._read_flat(index)) for index in range(tensor.numel)]

    def dot(self, left: Tensor, right: Tensor) -> Scalar:
        self._validate_tensor(left)
        self._validate_tensor(right)
        if left.rank != 1 or right.rank != 1 or left.shape != right.shape:
            raise ValueError("dot kernel requires equal-length rank-one tensors")
        if left.engine is not right.engine:
            raise ValueError("contraction operands must share a TensorEngine")
        if left.dtype not in (DType.FLOAT32, DType.FLOAT64) or right.dtype not in (
            DType.FLOAT32, DType.FLOAT64
        ):
            return super().dot(left, right)
        return self._native.dot(
            self._float_values(left), self._float_values(right),
        )

    def matmul(
        self, left: Tensor, right: Tensor, rows: int, inner: int, columns: int,
    ) -> Iterator[Scalar]:
        self._validate_tensor(left)
        self._validate_tensor(right)
        if left.engine is not right.engine:
            raise ValueError("contraction operands must share a TensorEngine")
        if left.rank != 2 or right.rank != 2:
            raise ValueError("matmul kernel requires rank-two tensors")
        if left.shape != (rows, inner) or right.shape != (inner, columns):
            raise ValueError("matmul kernel dimensions do not match operand shapes")
        if left.dtype not in (DType.FLOAT32, DType.FLOAT64) or right.dtype not in (
            DType.FLOAT32, DType.FLOAT64
        ):
            return super().matmul(left, right, rows, inner, columns)
        values = self._native.matmul(
            self._float_values(left), self._float_values(right),
            rows, inner, columns,
        )
        return iter(values)


def enable_native_backend(*, select: bool = True) -> str:
    """Register the optional compiled RID CPU backend without mandatory dependencies."""
    try:
        from . import _native_cpu
    except ImportError as exc:
        raise RuntimeError(
            "the optional RID native CPU extension is not available in this build"
        ) from exc
    with _BACKEND_LOCK:
        if "native" not in _BACKENDS:
            register_backend("native", NativeCPUBackend(_native_cpu))
    if select:
        return select_backend("native")
    return _ACTIVE_CPU_BACKEND.get()


_REFERENCE_CPU = ReferenceCPUBackend()
_BACKENDS: dict[str, KernelBackend] = {"reference": _REFERENCE_CPU}
_BACKEND_LOCK = RLock()
_ACTIVE_CPU_BACKEND: ContextVar[str] = ContextVar(
    "rid_v3_active_cpu_backend", default="reference",
)


def register_backend(name: str, backend: KernelBackend, *, replace: bool = False) -> None:
    """Register a CPU backend by stable name without changing the active backend."""
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError("backend name must be a non-empty trimmed string")
    if name == "reference":
        raise ValueError("the reference backend cannot be replaced")
    required = ("binary", "unary", "reduce_sum", "contract", "dot", "matmul")
    if any(not callable(getattr(backend, method, None)) for method in required):
        raise TypeError("backend does not implement the RID KernelBackend protocol")
    backend_name = getattr(backend, "name", None)
    if backend_name != name:
        raise ValueError("registered backend name must match backend.name")
    capabilities = backend.capabilities
    if not isinstance(capabilities, KernelCapabilities):
        raise TypeError("backend.capabilities must be KernelCapabilities")
    if capabilities.device != "cpu":
        raise ValueError("only CPU backends can be registered by this API")
    with _BACKEND_LOCK:
        if name in _BACKENDS and not replace:
            raise ValueError(f"kernel backend {name!r} is already registered")
        _BACKENDS[name] = backend


def select_backend(name: str) -> str:
    """Select a registered CPU backend in this execution context."""
    with _BACKEND_LOCK:
        if not isinstance(name, str) or name not in _BACKENDS:
            raise ValueError(f"unknown RID CPU backend {name!r}")
    previous = _ACTIVE_CPU_BACKEND.get()
    _ACTIVE_CPU_BACKEND.set(name)
    return previous


@contextmanager
def use_backend(name: str):
    """Temporarily select a CPU backend; nested and async contexts restore safely."""
    with _BACKEND_LOCK:
        if not isinstance(name, str) or name not in _BACKENDS:
            raise ValueError(f"unknown RID CPU backend {name!r}")
    token = _ACTIVE_CPU_BACKEND.set(name)
    try:
        yield _BACKENDS[name]
    finally:
        _ACTIVE_CPU_BACKEND.reset(token)


def available_backends() -> tuple[str, ...]:
    """Return registered backend names in registration order."""
    with _BACKEND_LOCK:
        return tuple(_BACKENDS)


def get_backend(device: str = "cpu") -> KernelBackend:
    if device != "cpu":
        raise ValueError(f"no RID kernel backend is registered for device {device!r}")
    with _BACKEND_LOCK:
        return _BACKENDS[_ACTIVE_CPU_BACKEND.get()]


def execute_binary(left: Tensor, right: Tensor, function: BinaryScalar) -> Iterator[Scalar]:
    if not isinstance(left, Tensor) or not isinstance(right, Tensor):
        raise TypeError("binary kernel operands must be Tensors")
    if left.device != right.device:
        raise ValueError("kernel operands must reside on the same device")
    return get_backend(left.device).binary(left, right, function)


def execute_unary(tensor: Tensor, function: UnaryScalar) -> Iterator[Scalar]:
    if not isinstance(tensor, Tensor):
        raise TypeError("unary kernel operand must be a Tensor")
    return get_backend(tensor.device).unary(tensor, function)


def execute_reduce_sum(tensor: Tensor, index_groups: Iterable[Iterable[int]]) -> Iterator[Scalar]:
    return get_backend(tensor.device).reduce_sum(tensor, index_groups)


def execute_contract(left: Tensor, right: Tensor, pair_groups: Iterable[Iterable[tuple[int, int]]]) -> Iterator[Scalar]:
    if left.device != right.device:
        raise ValueError("kernel operands must reside on the same device")
    return get_backend(left.device).contract(left, right, pair_groups)


def execute_dot(left: Tensor, right: Tensor) -> Scalar:
    if left.device != right.device:
        raise ValueError("kernel operands must reside on the same device")
    return get_backend(left.device).dot(left, right)


def execute_matmul(left: Tensor, right: Tensor, rows: int, inner: int, columns: int) -> Iterator[Scalar]:
    if left.device != right.device:
        raise ValueError("kernel operands must reside on the same device")
    return get_backend(left.device).matmul(left, right, rows, inner, columns)


def backend_info(device: str = "cpu") -> dict[str, object]:
    backend = get_backend(device)
    caps = backend.capabilities
    return {
        "name": backend.name,
        "device": caps.device,
        "supports_strided_reads": caps.supports_strided_reads,
        "supports_all_rid_dtypes": caps.supports_all_rid_dtypes,
        "deterministic": caps.deterministic,
    }
