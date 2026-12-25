"""Optional CUDA Driver API vector kernels.

This module uses only Python's standard library. It does not import NumPy,
PyTorch, TensorFlow, CuPy, or a CUDA Python package. The CUDA driver and a
compatible NVIDIA device are runtime requirements only.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
import threading
from collections.abc import Sequence


class CudaUnavailableError(RuntimeError):
    """Raised when the optional CUDA driver/device cannot be initialized."""


_PTX = r"""
.version 6.0
.target sm_50
.address_size 64

.visible .entry rid_add_f64(
    .param .u64 a_ptr, .param .u64 b_ptr, .param .u64 out_ptr, .param .u32 n
) {
    .reg .pred %p;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f64 %fd<3>;
    ld.param.u64 %rd1, [a_ptr];
    ld.param.u64 %rd2, [b_ptr];
    ld.param.u64 %rd3, [out_ptr];
    ld.param.u32 %r3, [n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mul.lo.u32 %r1, %r1, %r2;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p, %r1, %r3;
    @%p bra DONE;
    mul.wide.u32 %rd4, %r1, 8;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f64 %fd1, [%rd5];
    ld.global.f64 %fd2, [%rd6];
    add.f64 %fd1, %fd1, %fd2;
    add.u64 %rd5, %rd3, %rd4;
    st.global.f64 [%rd5], %fd1;
DONE:
    ret;
}

.visible .entry rid_mul_f64(
    .param .u64 a_ptr, .param .u64 b_ptr, .param .u64 out_ptr, .param .u32 n
) {
    .reg .pred %p;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f64 %fd<3>;
    ld.param.u64 %rd1, [a_ptr];
    ld.param.u64 %rd2, [b_ptr];
    ld.param.u64 %rd3, [out_ptr];
    ld.param.u32 %r3, [n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mul.lo.u32 %r1, %r1, %r2;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p, %r1, %r3;
    @%p bra DONE;
    mul.wide.u32 %rd4, %r1, 8;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f64 %fd1, [%rd5];
    ld.global.f64 %fd2, [%rd6];
    mul.f64 %fd1, %fd1, %fd2;
    add.u64 %rd5, %rd3, %rd4;
    st.global.f64 [%rd5], %fd1;
DONE:
    ret;
}
"""


class CudaBackend:
    """Small explicit CUDA backend for contiguous float64 elementwise kernels.

    This is an optional low-level accelerator primitive, not a replacement for
    TensorEngine storage or a claim that all RID operators dispatch to a GPU.
    Inputs and outputs cross the host/device boundary on every call.
    """

    _lock = threading.RLock()

    def __init__(self, device_index: int = 0, *, block_size: int = 256) -> None:
        if type(device_index) is not int or device_index < 0:
            raise ValueError("device_index must be a non-negative integer")
        if type(block_size) is not int or not 1 <= block_size <= 1024:
            raise ValueError("block_size must be an integer between 1 and 1024")
        self.device_index = device_index
        self.block_size = block_size
        self._driver = self._load_driver()
        self._bind_driver()
        self._context = ctypes.c_void_p()
        self._module = ctypes.c_void_p()
        self._functions: dict[str, ctypes.c_void_p] = {}
        self._closed = False
        self._owner_thread_id = threading.get_ident()
        self._initialize()

    @staticmethod
    def _load_driver():
        candidates = []
        found = ctypes.util.find_library("cuda")
        if found:
            candidates.append(found)
        candidates.extend(("libcuda.so.1", "libcuda.so"))
        for candidate in candidates:
            try:
                return ctypes.CDLL(candidate)
            except OSError:
                continue
        raise CudaUnavailableError(
            "NVIDIA CUDA driver library was not found; CPU RID remains available"
        )

    @classmethod
    def is_available(cls) -> bool:
        try:
            driver = cls._load_driver()
            init = driver.cuInit
            init.argtypes = [ctypes.c_uint]
            init.restype = ctypes.c_int
            if init(0) != 0:
                return False
            count = ctypes.c_int()
            get_count = driver.cuDeviceGetCount
            get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
            get_count.restype = ctypes.c_int
            return get_count(ctypes.byref(count)) == 0 and count.value > 0
        except (OSError, AttributeError, CudaUnavailableError):
            return False

    def _bind(self, name, argtypes):
        function = getattr(self._driver, name)
        function.argtypes = argtypes
        function.restype = ctypes.c_int
        return function

    def _bind_driver(self):
        u = ctypes.c_uint
        i = ctypes.c_int
        p = ctypes.c_void_p
        pp = ctypes.POINTER(p)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        self._cu_init = self._bind("cuInit", [u])
        self._device_get = self._bind("cuDeviceGet", [ctypes.POINTER(i), i])
        self._ctx_create = self._bind("cuCtxCreate_v2", [pp, u, i])
        self._ctx_destroy = self._bind("cuCtxDestroy_v2", [p])
        self._module_load = self._bind("cuModuleLoadData", [pp, p])
        self._module_unload = self._bind("cuModuleUnload", [p])
        self._module_function = self._bind("cuModuleGetFunction", [pp, p, ctypes.c_char_p])
        self._mem_alloc = self._bind("cuMemAlloc_v2", [u64p, ctypes.c_size_t])
        self._mem_free = self._bind("cuMemFree_v2", [ctypes.c_uint64])
        self._copy_htod = self._bind("cuMemcpyHtoD_v2", [ctypes.c_uint64, p, ctypes.c_size_t])
        self._copy_dtoh = self._bind("cuMemcpyDtoH_v2", [p, ctypes.c_uint64, ctypes.c_size_t])
        self._launch = self._bind(
            "cuLaunchKernel",
            [p, u, u, u, u, u, u, u, p, pp, pp],
        )
        self._synchronize = self._bind("cuCtxSynchronize", [])

    def _check(self, result: int, operation: str) -> None:
        if result != 0:
            raise RuntimeError(f"CUDA driver operation {operation} failed with CUresult={result}")

    def _initialize(self):
        self._check(self._cu_init(0), "cuInit")
        device = ctypes.c_int()
        self._check(self._device_get(ctypes.byref(device), self.device_index), "cuDeviceGet")
        self._check(self._ctx_create(ctypes.byref(self._context), 0, device.value), "cuCtxCreate")
        ptx = ctypes.create_string_buffer(_PTX.encode("ascii"))
        try:
            self._check(
                self._module_load(ctypes.byref(self._module), ctypes.cast(ptx, ctypes.c_void_p)),
                "cuModuleLoadData",
            )
            for name in ("rid_add_f64", "rid_mul_f64"):
                function = ctypes.c_void_p()
                self._check(
                    self._module_function(
                        ctypes.byref(function), self._module, name.encode("ascii")
                    ),
                    f"cuModuleGetFunction({name})",
                )
                self._functions[name] = function
        except BaseException:
            if self._module.value:
                self._module_unload(self._module)
            self._ctx_destroy(self._context)
            self._context = ctypes.c_void_p()
            raise

    @staticmethod
    def _values(values: Sequence[float], name: str) -> tuple[float, ...]:
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise TypeError(f"{name} must be a finite numeric sequence")
        result = tuple(values)
        if len(result) > 0xFFFFFFFF:
            raise ValueError("CUDA vector length exceeds the kernel index range")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in result):
            raise ValueError(f"{name} must contain only finite numbers")
        return tuple(float(value) for value in result)

    def _allocate(self, count: int) -> ctypes.c_uint64:
        pointer = ctypes.c_uint64()
        self._check(self._mem_alloc(ctypes.byref(pointer), count * ctypes.sizeof(ctypes.c_double)), "cuMemAlloc")
        return pointer

    def _binary(self, kernel: str, left: Sequence[float], right: Sequence[float]) -> list[float]:
        if threading.get_ident() != self._owner_thread_id:
            raise RuntimeError("CUDA backend operations must run on the thread that created the backend")
        if self._closed:
            raise RuntimeError("CUDA backend is closed")
        a = self._values(left, "left")
        b = self._values(right, "right")
        if len(a) != len(b):
            raise ValueError("CUDA vector operands must have equal lengths")
        if not a:
            return []
        count = len(a)
        host_a = (ctypes.c_double * count)(*a)
        host_b = (ctypes.c_double * count)(*b)
        host_out = (ctypes.c_double * count)()
        allocated: list[ctypes.c_uint64] = []
        with self._lock:
            # close() uses the same lock. Recheck after acquiring it so a
            # concurrent close cannot destroy the context between the initial
            # fast-path check and the first driver call.
            if self._closed:
                raise RuntimeError("CUDA backend is closed")
            try:
                ptr_a = self._allocate(count); allocated.append(ptr_a)
                ptr_b = self._allocate(count); allocated.append(ptr_b)
                ptr_out = self._allocate(count); allocated.append(ptr_out)
                size = count * ctypes.sizeof(ctypes.c_double)
                self._check(self._copy_htod(ptr_a.value, ctypes.cast(host_a, ctypes.c_void_p), size), "cuMemcpyHtoD(a)")
                self._check(self._copy_htod(ptr_b.value, ctypes.cast(host_b, ctypes.c_void_p), size), "cuMemcpyHtoD(b)")
                a_arg = ctypes.c_uint64(ptr_a.value)
                b_arg = ctypes.c_uint64(ptr_b.value)
                out_arg = ctypes.c_uint64(ptr_out.value)
                n_arg = ctypes.c_uint(count)
                args = (ctypes.c_void_p * 4)(
                    ctypes.cast(ctypes.byref(a_arg), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(b_arg), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(out_arg), ctypes.c_void_p),
                    ctypes.cast(ctypes.byref(n_arg), ctypes.c_void_p),
                )
                grid = (count + self.block_size - 1) // self.block_size
                self._check(
                    self._launch(
                        self._functions[kernel], grid, 1, 1,
                        self.block_size, 1, 1, 0, None, args, None,
                    ),
                    f"cuLaunchKernel({kernel})",
                )
                self._check(self._synchronize(), "cuCtxSynchronize")
                self._check(
                    self._copy_dtoh(ctypes.cast(host_out, ctypes.c_void_p), ptr_out.value, size),
                    "cuMemcpyDtoH",
                )
                return list(host_out)
            finally:
                for pointer in reversed(allocated):
                    self._mem_free(pointer.value)

    def add(self, left: Sequence[float], right: Sequence[float]) -> list[float]:
        """Compute contiguous float64 elementwise addition on the CUDA device."""
        return self._binary("rid_add_f64", left, right)

    def multiply(self, left: Sequence[float], right: Sequence[float]) -> list[float]:
        """Compute contiguous float64 elementwise multiplication on the CUDA device."""
        return self._binary("rid_mul_f64", left, right)

    def close(self) -> None:
        if threading.get_ident() != self._owner_thread_id:
            raise RuntimeError("CUDA backend must be closed on the thread that created the backend")
        if self._closed:
            return
        with self._lock:
            if self._module.value:
                self._check(self._module_unload(self._module), "cuModuleUnload")
                self._module = ctypes.c_void_p()
            if self._context.value:
                self._check(self._ctx_destroy(self._context), "cuCtxDestroy")
                self._context = ctypes.c_void_p()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("CUDA backend is closed")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = ("CudaBackend", "CudaUnavailableError")
