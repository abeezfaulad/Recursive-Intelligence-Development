"""RID-owned CPU kernel dispatch and scalar reference backend.

This is the first execution-backend boundary for the RID v3 tensor engine.
The reference backend is deliberately dependency-free and supports arbitrary
read-only tensor strides through the public internal flat-read contract.
Optimized backends can implement the same protocol without changing tensor
semantics or autodiff rules.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol

from prototypes.rid_v3.tensor import Tensor


Scalar = bool | int | float
BinaryScalar = Callable[[Scalar, Scalar], Scalar]
UnaryScalar = Callable[[Scalar], Scalar]


@dataclass(frozen=True, slots=True)
class KernelCapabilities:
    """Declared execution properties of a kernel backend."""

    device: str
    supports_strided_reads: bool
    supports_all_rid_dtypes: bool
    deterministic: bool


class KernelBackend(Protocol):
    """Minimal contract for RID tensor execution backends."""

    @property
    def name(self) -> str: ...

    @property
    def capabilities(self) -> KernelCapabilities: ...

    def binary(
        self, left: Tensor, right: Tensor, function: BinaryScalar
    ) -> Iterator[Scalar]: ...

    def unary(self, tensor: Tensor, function: UnaryScalar) -> Iterator[Scalar]: ...


class ReferenceCPUBackend:
    """Deterministic scalar CPU backend used as the semantic reference."""

    __slots__ = ()

    @property
    def name(self) -> str:
        return "rid-cpu-reference"

    @property
    def capabilities(self) -> KernelCapabilities:
        return KernelCapabilities(
            device="cpu",
            supports_strided_reads=True,
            supports_all_rid_dtypes=True,
            deterministic=True,
        )

    def binary(
        self, left: Tensor, right: Tensor, function: BinaryScalar
    ) -> Iterator[Scalar]:
        if not isinstance(left, Tensor) or not isinstance(right, Tensor):
            raise TypeError("binary kernels require Tensor operands")
        if left.device != "cpu" or right.device != "cpu":
            raise ValueError("reference CPU backend only accepts CPU tensors")
        if left.shape != right.shape:
            raise ValueError("binary kernel operands must have equal logical shapes")
        if left.engine is not right.engine:
            raise ValueError("binary kernel operands must share a TensorEngine")
        return (
            function(left._read_flat(index), right._read_flat(index))
            for index in range(left.numel)
        )

    def unary(self, tensor: Tensor, function: UnaryScalar) -> Iterator[Scalar]:
        if not isinstance(tensor, Tensor):
            raise TypeError("unary kernels require a Tensor operand")
        if tensor.device != "cpu":
            raise ValueError("reference CPU backend only accepts CPU tensors")
        return (
            function(tensor._read_flat(index))
            for index in range(tensor.numel)
        )


_REFERENCE_CPU = ReferenceCPUBackend()


def get_backend(device: str = "cpu") -> KernelBackend:
    """Resolve the RID-owned backend for a tensor device."""
    if device != "cpu":
        raise ValueError(f"no RID kernel backend is registered for device {device!r}")
    return _REFERENCE_CPU


def execute_binary(
    left: Tensor,
    right: Tensor,
    function: BinaryScalar,
) -> Iterator[Scalar]:
    """Dispatch a binary elementwise kernel using the operands' device."""
    if not isinstance(left, Tensor) or not isinstance(right, Tensor):
        raise TypeError("binary kernel operands must be Tensors")
    if left.device != right.device:
        raise ValueError("kernel operands must reside on the same device")
    return get_backend(left.device).binary(left, right, function)


def execute_unary(tensor: Tensor, function: UnaryScalar) -> Iterator[Scalar]:
    """Dispatch a unary elementwise kernel using the operand's device."""
    if not isinstance(tensor, Tensor):
        raise TypeError("unary kernel operand must be a Tensor")
    return get_backend(tensor.device).unary(tensor, function)


def backend_info(device: str = "cpu") -> dict[str, object]:
    """Return stable, serializable information about the selected backend."""
    backend = get_backend(device)
    caps = backend.capabilities
    return {
        "name": backend.name,
        "device": caps.device,
        "supports_strided_reads": caps.supports_strided_reads,
        "supports_all_rid_dtypes": caps.supports_all_rid_dtypes,
        "deterministic": caps.deterministic,
    }
