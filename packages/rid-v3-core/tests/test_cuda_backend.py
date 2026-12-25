"""Optional CUDA backend qualification; hardware execution is conditional."""
import threading
import pytest

from rid_v3.backends.cuda import CudaBackend, CudaUnavailableError


def test_cuda_backend_input_contract_is_dependency_free():
    assert CudaBackend._values([1, 2.5], "values") == (1.0, 2.5)
    with pytest.raises(ValueError, match="finite"):
        CudaBackend._values([1.0, float("nan")], "values")
    with pytest.raises(TypeError, match="sequence"):
        CudaBackend._values(iter([1.0]), "values")
    with pytest.raises(ValueError, match="device_index"):
        CudaBackend(device_index=-1)
    with pytest.raises(ValueError, match="block_size"):
        CudaBackend(block_size=0)


def test_cuda_backend_runs_real_device_kernels_when_available():
    if not CudaBackend.is_available():
        with pytest.raises(CudaUnavailableError):
            CudaBackend()
        pytest.skip("CUDA driver/device is not available on this runner")
    with CudaBackend() as backend:
        with pytest.raises(ValueError, match="equal lengths"):
            backend.add([1.0], [1.0, 2.0])
        assert backend.add([1.0, -2.0, 3.5], [4.0, 5.0, -1.5]) == pytest.approx(
            [5.0, 3.0, 2.0],
        )
        assert backend.multiply([1.0, -2.0, 3.5], [4.0, 5.0, -1.5]) == pytest.approx(
            [4.0, -10.0, -5.25],
        )
        assert backend.add([], []) == []


def test_cuda_backend_rejects_cross_thread_use_and_close():
    backend = object.__new__(CudaBackend)
    backend._closed = False
    backend._owner_thread_id = threading.get_ident()
    errors = []

    def misuse():
        for operation in (lambda: backend.add([1.0], [2.0]), backend.close):
            try:
                operation()
            except RuntimeError as exc:
                errors.append(str(exc))

    worker = threading.Thread(target=misuse)
    worker.start()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert len(errors) == 2
    assert all("thread that created the backend" in error for error in errors)
