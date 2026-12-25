"""RID v3 CPU tensor descriptors and engine-managed storage ownership.

Research-only: this module is not part of the RIDPy 2.0.0 public API.
Owning tensors retain their typed CPU allocation; read-only views retain that
same allocation through validated shape, stride, and storage-offset metadata.
Elementwise execution is provided by a RID-owned scalar CPU reference backend.
"""

from __future__ import annotations

import array
import sys
from collections.abc import Iterable
from itertools import islice
from threading import RLock

from rid_v3.dtype import DType, dtype_info, gradient_dtype, validate_storage_abi
from rid_v3.memory import AllocationCategory, MemoryBudget, Reservation
from rid_v3.storage_comparison import ArrayStorage


# Prototype safety ceiling: bound a single owning allocation before consuming
# caller iterables. This is a documented resource policy, not an OS guarantee.
MAX_TENSOR_BYTES = 256 * 1024 * 1024
MAX_TENSOR_RANK = 64
_FLOAT64_BYTES = 8


def _normalize_shape(shape: Iterable[int]) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)):
        raise TypeError("shape must be an iterable of integer dimensions")
    try:
        iterator = iter(shape)
        dimensions = tuple(islice(iterator, MAX_TENSOR_RANK + 1))
    except TypeError as exc:
        raise TypeError("shape must be an iterable of integer dimensions") from exc
    if len(dimensions) > MAX_TENSOR_RANK:
        raise ValueError(f"tensor rank exceeds the {MAX_TENSOR_RANK}-dimension prototype limit")

    for dimension in dimensions:
        if type(dimension) is not int:
            raise TypeError("shape dimensions must be integers, not booleans")
        if dimension < 0:
            raise ValueError("shape dimensions must be non-negative")
    return dimensions


def _element_count(shape: tuple[int, ...]) -> int:
    if not shape:
        return 1
    if any(dimension == 0 for dimension in shape):
        return 0

    count = 1
    for dimension in shape:
        if count > sys.maxsize // dimension:
            raise OverflowError("tensor element count exceeds platform index limit")
        count *= dimension
    return count


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if any(dimension == 0 for dimension in shape):
        return (0,) * len(shape)
    strides = [0] * len(shape)
    running = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = running
        running *= shape[axis]
    return tuple(strides)


def _coerce_float64(value: object, index: int) -> float:
    """Accept Python ints/floats, but reject bools and implicit string coercion."""
    if type(value) not in (int, float):
        raise TypeError(
            f"tensor value at flat index {index} must be a Python int or float; "
            f"received {type(value).__name__}"
        )
    try:
        return float(value)
    except (OverflowError, ValueError) as exc:
        raise OverflowError(
            f"tensor value at flat index {index} cannot be represented as float64"
        ) from exc


class TensorEngine:
    """Explicit owner for tensors and their aggregate engine-managed payload budget."""

    __slots__ = ("_memory_budget", "_autograd_lock")

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("TensorEngine ownership fields are immutable")
        object.__setattr__(self, name, value)

    def __init__(self, memory_limit_bytes: int) -> None:
        self._memory_budget = MemoryBudget(memory_limit_bytes)
        # Serializes graph/gradient mutations for this engine while allowing
        # unrelated engines to run backward concurrently.
        self._autograd_lock = RLock()

    @property
    def memory_budget(self) -> MemoryBudget:
        return self._memory_budget

    def memory_snapshot(self) -> dict[str, int]:
        """Return a synchronized snapshot of this engine's managed payload budget."""
        return self._memory_budget.snapshot()

    def tensor(
        self,
        values: Iterable[bool | int | float],
        shape: Iterable[int],
        *,
        requires_grad: bool = False,
        dtype: DType | str = DType.FLOAT64,
    ) -> Tensor:
        """Construct an owning tensor under this engine's shared memory budget."""
        return Tensor.from_flat(values, shape, requires_grad=requires_grad, engine=self, dtype=dtype)


class _Float64Workspace:
    """Internal packed float64 scratch buffer with temporary-budget ownership."""

    __slots__ = ("_values", "_engine", "_reservation", "_released")

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("workspace ownership fields are immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        engine: TensorEngine | None,
        size: int,
        *,
        values: Iterable[float] | None = None,
        fill: float = 0.0,
    ) -> None:
        if engine is not None and not isinstance(engine, TensorEngine):
            raise TypeError("workspace engine must be a TensorEngine or None")
        info = sys.float_info
        if (
            array.array("d").itemsize != _FLOAT64_BYTES
            or info.radix != 2
            or info.mant_dig != 53
            or info.max_exp != 1024
            or info.min_exp != -1021
        ):
            raise RuntimeError(
                "workspace array('d') and Python float must satisfy IEEE-754 binary64"
            )
        if type(size) is not int:
            raise TypeError("workspace size must be an integer")
        if size < 0:
            raise ValueError("workspace size must be non-negative")
        if values is not None and fill != 0.0:
            raise ValueError("workspace values and a non-zero fill are mutually exclusive")

        self._engine = engine
        self._values = array.array("d")
        self._reservation = None
        self._released = False
        reservation = engine.memory_budget.reserve(size * _FLOAT64_BYTES) if engine else None
        object.__setattr__(self, "_reservation", reservation)
        packed = None
        try:
            if values is None:
                if type(fill) not in (int, float):
                    raise TypeError("workspace fill must be a Python int or float")
                packed = array.array("d", [float(fill)]) * size if size else array.array("d")
            else:
                try:
                    iterator = iter(values)
                except TypeError as exc:
                    raise TypeError("workspace values must be iterable") from exc

                def checked_values():
                    for index, value in enumerate(islice(iterator, size)):
                        if type(value) not in (int, float):
                            raise TypeError(
                                f"workspace value at index {index} must be a Python int or float"
                            )
                        yield float(value)

                packed = array.array("d", checked_values())
                if len(packed) != size:
                    raise ValueError(
                        f"workspace requires {size} values; received {len(packed)}"
                    )
                sentinel = object()
                if next(iterator, sentinel) is not sentinel:
                    raise ValueError(
                        f"workspace requires {size} values; received at least one extra value"
                    )

            if reservation is not None:
                reservation.commit(AllocationCategory.TEMPORARY)
            object.__setattr__(self, "_values", packed)
        except BaseException:
            # A length mismatch may be detected after the packed payload is
            # built. Drop both references before releasing its reservation.
            object.__setattr__(self, "_values", None)
            packed = None
            if reservation is not None:
                reservation.release()
            object.__setattr__(self, "_reservation", None)
            raise

    @classmethod
    def zeros(cls, engine: TensorEngine | None, size: int) -> _Float64Workspace:
        return cls(engine, size, fill=0.0)

    @classmethod
    def from_values(
        cls,
        engine: TensorEngine | None,
        size: int,
        values: Iterable[bool | int | float],
    ) -> _Float64Workspace:
        return cls(engine, size, values=values)

    def _ensure_open(self) -> None:
        if getattr(self, "_released", True):
            raise RuntimeError("workspace has been released")

    def copy(self) -> _Float64Workspace:
        self._ensure_open()
        return type(self).from_values(self._engine, len(self), self._values)

    def release(self) -> None:
        """Release payload and accounting immediately; repeated calls are safe."""
        if getattr(self, "_released", True):
            return
        reservation = self._reservation
        # Drop the packed payload before releasing its logical-byte reservation.
        object.__setattr__(self, "_values", None)
        if reservation is not None:
            reservation.release()
        object.__setattr__(self, "_reservation", None)
        object.__setattr__(self, "_released", True)

    def __len__(self) -> int:
        self._ensure_open()
        return len(self._values)

    def __iter__(self):
        self._ensure_open()
        for index in range(len(self._values)):
            # Resolve each element through __getitem__ so an iterator created
            # before release cannot keep reading the old packed payload.
            yield self[index]

    def __getitem__(self, index):
        self._ensure_open()
        return self._values[index]

    def __setitem__(self, index, value) -> None:
        self._ensure_open()
        self._values[index] = value

    def __del__(self) -> None:
        self.release()


class _TensorAllocation:
    """Storage owner that releases its reservation when the storage becomes unreachable."""

    __slots__ = ("storage", "engine", "reservation")

    def __init__(
        self,
        storage: ArrayStorage,
        engine: TensorEngine | None,
        reservation: Reservation | None,
    ) -> None:
        self.storage = storage
        self.engine = engine
        self.reservation = reservation

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("tensor allocation ownership fields are immutable")
        object.__setattr__(self, name, value)

    def __del__(self) -> None:
        # Drop the payload before making its budget available to another thread.
        # No Tensor can still reference this allocation once its owner is finalizing.
        object.__setattr__(self, "storage", None)
        reservation = getattr(self, "reservation", None)
        if reservation is not None:
            reservation.release()


class Tensor:
    """Immutable metadata and privately owned contiguous dtype-selected CPU storage."""

    __slots__ = (
        "_shape",
        "_strides",
        "_numel",
        "_storage_offset",
        "_requires_grad",
        "_dtype",
        "_allocation",
        "__weakref__",
    )

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("use Tensor.from_flat() to construct an owning tensor")

    def __setattr__(self, _name: str, _value: object) -> None:
        raise AttributeError("Tensor metadata is immutable")

    @classmethod
    def from_flat(
        cls,
        values: Iterable[float],
        shape: Iterable[int],
        *,
        requires_grad: bool = False,
        engine: TensorEngine | None = None,
        dtype: DType | str = DType.FLOAT64,
        _allocation_category: AllocationCategory = AllocationCategory.PERSISTENT,
    ) -> Tensor:
        """Copy exactly the required values into a new owning tensor.

        Values are checked and converted according to dtype. bool is accepted
        only for bool tensors; integer and floating tensors reject bool. Extra
        values are rejected after reading at most one item beyond the shape's
        element count, so infinite or adversarial iterables cannot be fully
        consumed just to discover a length mismatch.
        """
        normalized_shape = _normalize_shape(shape)
        expected = _element_count(normalized_shape)
        dtype = dtype_info(dtype).dtype
        itemsize = dtype_info(dtype).itemsize
        from .runtime_governance import check_tensor_allocation
        check_tensor_allocation(expected * itemsize)
        if expected > MAX_TENSOR_BYTES // itemsize:
            raise MemoryError(
                f"tensor allocation exceeds the {MAX_TENSOR_BYTES}-byte prototype limit"
            )
        if requires_grad:
            gradient_dtype(dtype)
        if type(requires_grad) is not bool:
            raise TypeError("requires_grad must be a boolean")
        if engine is not None and not isinstance(engine, TensorEngine):
            raise TypeError("engine must be a TensorEngine or None")
        if not isinstance(_allocation_category, AllocationCategory):
            raise TypeError("_allocation_category must be an AllocationCategory")
        if engine is None and _allocation_category is not AllocationCategory.PERSISTENT:
            raise ValueError("non-persistent allocation categories require a TensorEngine")

        reservation = (
            engine.memory_budget.reserve(expected * itemsize)
            if engine is not None
            else None
        )
        storage = None
        allocation = None
        tensor = None
        try:
            try:
                iterator = iter(values)
            except TypeError as exc:
                raise TypeError("values must be an iterable of Python numbers") from exc

            validate_storage_abi()
            storage = ArrayStorage(islice(iterator, expected), dtype=dtype)
            if len(storage) != expected:
                raise ValueError(
                    f"shape {normalized_shape} requires {expected} values; "
                    f"received {len(storage)}"
                )
            sentinel = object()
            if next(iterator, sentinel) is not sentinel:
                raise ValueError(
                    f"shape {normalized_shape} requires {expected} values; "
                    "received at least one extra value"
                )

            tensor = object.__new__(cls)
            object.__setattr__(tensor, "_shape", normalized_shape)
            object.__setattr__(tensor, "_strides", _contiguous_strides(normalized_shape))
            object.__setattr__(tensor, "_numel", expected)
            object.__setattr__(tensor, "_storage_offset", 0)
            object.__setattr__(tensor, "_requires_grad", requires_grad)
            object.__setattr__(tensor, "_dtype", dtype)
            allocation = _TensorAllocation(storage, engine, reservation)
            if reservation is not None:
                reservation.commit(_allocation_category)
            object.__setattr__(tensor, "_allocation", allocation)
            return tensor
        except BaseException:
            # Roll back payload ownership before making the reservation
            # available to another thread. Length validation can fail after
            # ArrayStorage has already allocated the complete payload.
            if tensor is not None:
                object.__setattr__(tensor, "_allocation", None)
            if allocation is not None:
                object.__setattr__(allocation, "storage", None)
            storage = None
            if reservation is not None:
                reservation.release()
            raise

    @classmethod
    def _from_view(
        cls,
        owner: Tensor,
        shape: Iterable[int],
        strides: Iterable[int],
        storage_offset: int,
    ) -> Tensor:
        """Create a read-only alias after proving every reachable storage address."""
        if not isinstance(owner, Tensor):
            raise TypeError("view owner must be a Tensor")
        normalized_shape = _normalize_shape(shape)
        try:
            normalized_strides = tuple(strides)
        except TypeError as exc:
            raise TypeError("view strides must be iterable integers") from exc
        if len(normalized_strides) != len(normalized_shape):
            raise ValueError("view shape and strides must have equal rank")
        if any(type(stride) is not int for stride in normalized_strides):
            raise TypeError("view strides must be integers, not booleans")
        if type(storage_offset) is not int:
            raise TypeError("view storage offset must be an integer")
        count = _element_count(normalized_shape)
        storage_size = len(owner._allocation.storage)
        if count == 0:
            if storage_offset < 0 or storage_offset > storage_size:
                raise ValueError("empty view storage offset is outside its owner")
        else:
            minimum = storage_offset
            maximum = storage_offset
            for dimension, stride in zip(normalized_shape, normalized_strides, strict=True):
                extent = (dimension - 1) * stride
                minimum += min(0, extent)
                maximum += max(0, extent)
            if minimum < 0 or maximum >= storage_size:
                raise ValueError(
                    "view reachable storage span exceeds its retained owner allocation"
                )
        view = object.__new__(cls)
        object.__setattr__(view, "_shape", normalized_shape)
        object.__setattr__(view, "_strides", normalized_strides)
        object.__setattr__(view, "_numel", count)
        object.__setattr__(view, "_storage_offset", storage_offset)
        object.__setattr__(view, "_requires_grad", owner.requires_grad)
        object.__setattr__(view, "_dtype", owner.dtype)
        object.__setattr__(view, "_allocation", owner._allocation)
        return view

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def strides(self) -> tuple[int, ...]:
        return self._strides

    @property
    def rank(self) -> int:
        return len(self._shape)

    @property
    def numel(self) -> int:
        return self._numel

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    @property
    def engine(self) -> TensorEngine | None:
        """Return the explicit owner, or None for unbudgeted compatibility tensors."""
        return self._allocation.engine

    @property
    def grad(self) -> Tensor | None:
        from rid_v3.autograd import gradient

        return gradient(self)

    def backward(
        self, gradient: Tensor | None = None, *, retain_graph: bool = False
    ) -> None:
        from rid_v3.autograd import backward

        backward(self, gradient, retain_graph=retain_graph)

    def zero_grad(self) -> None:
        from rid_v3.autograd import zero_grad

        zero_grad(self)

    @property
    def dtype(self) -> DType:
        return self._dtype

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def storage_offset(self) -> int:
        return self._storage_offset

    @property
    def is_contiguous(self) -> bool:
        """Whether logical row-major iteration matches a contiguous storage span."""
        if self._numel == 0:
            return True
        expected = 1
        for dimension, stride in zip(
            reversed(self._shape), reversed(self._strides), strict=True
        ):
            if dimension > 1 and stride != expected:
                return False
            expected *= dimension
        return True

    def _read_flat(self, index: int) -> bool | int | float:
        """Read one checked contiguous payload element for RID internal kernels."""
        if type(index) is not int:
            raise TypeError("flat storage index must be an integer")
        if index < 0 or index >= self._numel:
            raise IndexError("flat storage index out of range")
        remainder = index
        offset = self._storage_offset
        for axis in range(self.rank - 1, -1, -1):
            dimension = self._shape[axis]
            coordinate = remainder % dimension
            remainder //= dimension
            offset += coordinate * self._strides[axis]
        return self._allocation.storage.read(offset)

    def at(self, *indices: int) -> bool | int | float:
        """Read one element using a checked row-major multi-index."""
        if len(indices) != self.rank:
            raise IndexError(
                f"expected {self.rank} indices for rank-{self.rank} tensor; "
                f"received {len(indices)}"
            )

        offset = self.storage_offset
        for axis, (index, dimension, stride) in enumerate(
            zip(indices, self._shape, self._strides, strict=True)
        ):
            if type(index) is not int:
                raise TypeError(f"index at axis {axis} must be an integer")
            if index < 0 or index >= dimension:
                raise IndexError(
                    f"index {index} is out of bounds for axis {axis} "
                    f"with size {dimension}"
                )
            offset += index * stride
        return self._allocation.storage.read(offset)

    def item(self) -> bool | int | float:
        """Return the value of a rank-zero scalar tensor."""
        if self.rank != 0:
            raise ValueError("item() is only valid for a scalar tensor")
        return self._read_flat(0)

    def to_flat_list(self) -> list[bool | int | float]:
        """Return a detached Python list in logical row-major order."""
        return [self._read_flat(index) for index in range(self._numel)]

    def copy(self) -> Tensor:
        """Create an independent owning tensor with identical metadata/values."""
        copied = type(self).from_flat(
            (self._read_flat(index) for index in range(self._numel)),
            self._shape,
            requires_grad=self._requires_grad,
            engine=self.engine,
            dtype=self.dtype,
        )
        if self._requires_grad:
            from rid_v3.autograd import record_operation

            record_operation(
                copied, (self,), lambda upstream: (upstream.copy(),),
                lambda tangents: (
                    _Float64Workspace.zeros(self.engine, self.numel)
                    if tangents[0] is None else tangents[0].copy()
                ),
            )
        return copied

    def __getitem__(self, key) -> Tensor:
        """Return a read-only basic-indexing view; use at() for a Python scalar."""
        from rid_v3.ops import slice_view

        return slice_view(self, key)

    def __len__(self) -> int:
        if self.rank == 0:
            raise TypeError("len() of a scalar tensor is undefined")
        return self._shape[0]

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self._shape!r}, dtype={self._dtype.value!r}, "
            f"device='cpu', numel={self._numel})"
        )

