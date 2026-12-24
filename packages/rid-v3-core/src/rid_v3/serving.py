"""Bounded, thread-safe native RID v3 inference serving runtime."""
from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import dataclass, field

from .autograd import no_grad
from .model_lifecycle import ModelMetadata, load_inference_bundle
from .nn import Module
from .tensor import Tensor, TensorEngine


class ServingError(RuntimeError):
    """Base class for inference serving failures."""


class RequestValidationError(ServingError, ValueError):
    """An inference request violates the configured tensor contract."""


class ModelNotFoundError(ServingError, LookupError):
    """A requested model or pinned version is not registered."""


class ServerClosedError(ServingError):
    """The serving runtime has been closed."""


@dataclass(frozen=True)
class TensorSchema:
    """Strict per-request sample shape; batching is managed by the server."""
    shape: tuple[int, ...]
    dtype: str = "float64"
    output_shape: tuple[int, ...] | None = None
    max_elements: int = 1_000_000

    def __post_init__(self):
        if not isinstance(self.shape, tuple) or not self.shape:
            raise ValueError("schema shape must be a non-empty tuple")
        if any(type(dim) is not int or dim <= 0 for dim in self.shape):
            raise ValueError("schema dimensions must be positive integers")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("serving supports float32 and float64 schemas")
        if self.output_shape is not None and (
            not isinstance(self.output_shape, tuple) or not self.output_shape
            or any(type(dim) is not int or dim <= 0 for dim in self.output_shape)
        ):
            raise ValueError("output_shape must be a tuple of positive dimensions")
        if type(self.max_elements) is not int or self.max_elements <= 0:
            raise ValueError("max_elements must be a positive integer")
        if math.prod(self.shape) > self.max_elements:
            raise ValueError("input schema exceeds max_elements")
        if self.output_shape is not None and math.prod(self.output_shape) > self.max_elements:
            raise ValueError("output schema exceeds max_elements")


@dataclass(frozen=True)
class ModelSnapshot:
    name: str
    metadata: ModelMetadata
    model: Module
    engine: TensorEngine
    schema: TensorSchema
    generation: int
    lock: threading.RLock = field(default_factory=threading.RLock, compare=False)


@dataclass(frozen=True)
class RequestContext:
    request_id: str
    model_name: str
    model_version: str
    submitted_at: float
    deadline: float | None


@dataclass
class _Request:
    context: RequestContext
    snapshot: ModelSnapshot
    inputs: Tensor
    future: Future


class ModelRegistry:
    """Atomic model/version registry with immutable request-time snapshots."""

    def __init__(self):
        self._lock = threading.RLock()
        self._models: dict[str, dict[str, ModelSnapshot]] = {}
        self._active: dict[str, str] = {}
        self._generation = 0

    def register_bundle(self, name: str, bundle: bytes, engine: TensorEngine,
                        schema: TensorSchema, *, activate: bool = True) -> ModelSnapshot:
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError("model name must be a non-empty string of at most 128 characters")
        if not isinstance(schema, TensorSchema):
            raise TypeError("schema must be a TensorSchema")
        model, metadata = load_inference_bundle(bundle, engine)
        return self.register(name, model, metadata, engine, schema, activate=activate)

    def register(self, name: str, model: Module, metadata: ModelMetadata,
                 engine: TensorEngine, schema: TensorSchema,
                 *, activate: bool = True) -> ModelSnapshot:
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError("model name must be a non-empty string of at most 128 characters")
        if not isinstance(model, Module) or not isinstance(metadata, ModelMetadata):
            raise TypeError("model and ModelMetadata are required")
        if not isinstance(engine, TensorEngine) or not isinstance(schema, TensorSchema):
            raise TypeError("engine and TensorSchema are required")
        if any(p.tensor.engine is not engine for p in model.parameters()):
            raise ValueError("registered model parameters must belong to the supplied engine")
        if type(activate) is not bool:
            raise TypeError("activate must be a boolean")
        model.eval()
        with self._lock:
            versions = self._models.setdefault(name, {})
            if metadata.version in versions:
                raise ValueError(f"model version already registered: {name}@{metadata.version}")
            self._generation += 1
            snapshot = ModelSnapshot(name, metadata, model, engine, schema, self._generation)
            versions[metadata.version] = snapshot
            if activate or name not in self._active:
                self._active[name] = metadata.version
            return snapshot

    def resolve(self, name: str, version: str | None = None) -> ModelSnapshot:
        with self._lock:
            selected = version if version is not None else self._active.get(name)
            if selected is None or selected not in self._models.get(name, {}):
                raise ModelNotFoundError(f"model version not found: {name}@{version or 'active'}")
            return self._models[name][selected]

    def activate(self, name: str, version: str) -> ModelSnapshot:
        with self._lock:
            snapshot = self._models.get(name, {}).get(version)
            if snapshot is None:
                raise ModelNotFoundError(f"model version not found: {name}@{version}")
            self._active[name] = version
            return snapshot

    def active_version(self, name: str) -> str:
        with self._lock:
            try:
                return self._active[name]
            except KeyError as exc:
                raise ModelNotFoundError(f"model not found: {name}") from exc

    def versions(self, name: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._models.get(name, {})))


class InferenceServer:
    """Bounded inference queue with static/dynamic micro-batching and worker isolation.

    Static batching waits for the target size or a bounded flush interval.
    Dynamic batching coalesces arrivals during batch_window_ms and dispatches
    early when max_batch_size is reached. Requests are version-pinned at submit.
    """

    def __init__(self, registry: ModelRegistry, *, max_queue_size: int = 256,
                 max_batch_size: int = 16, batching: str = "dynamic",
                 batch_window_ms: float = 2.0, workers: int = 1):
        if not isinstance(registry, ModelRegistry):
            raise TypeError("registry must be a ModelRegistry")
        if type(max_queue_size) is not int or max_queue_size <= 0:
            raise ValueError("max_queue_size must be a positive integer")
        if type(max_batch_size) is not int or max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer")
        if batching not in ("static", "dynamic"):
            raise ValueError("batching must be 'static' or 'dynamic'")
        if not isinstance(batch_window_ms, (int, float)) or not math.isfinite(batch_window_ms) or batch_window_ms < 0:
            raise ValueError("batch_window_ms must be finite and non-negative")
        if type(workers) is not int or not 1 <= workers <= 64:
            raise ValueError("workers must be an integer from 1 to 64")
        self.registry = registry
        self.max_batch_size = max_batch_size
        self.batching = batching
        self.batch_window = float(batch_window_ms) / 1000.0
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._closed = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._counter_lock = threading.Lock()
        self._counter = 0
        self._threads = [
            threading.Thread(target=self._worker, name=f"rid-v3-inference-{i}", daemon=True)
            for i in range(workers)
        ]
        for thread in self._threads:
            thread.start()

    def _next_id(self) -> str:
        with self._counter_lock:
            self._counter += 1
            return f"rid-request-{self._counter:016d}"

    def submit(self, model_name: str, inputs: Tensor, *, version: str | None = None,
               timeout_ms: float | None = None) -> Future:
        # Serialize admission with close(): no accepted request can be stranded
        # behind workers that have already observed the shutdown state.
        with self._lifecycle_lock:
            if self._closed.is_set():
                raise ServerClosedError("inference server is closed")
            if timeout_ms is not None and (
                not isinstance(timeout_ms, (int, float)) or not math.isfinite(timeout_ms)
                or timeout_ms <= 0
            ):
                raise ValueError("timeout_ms must be a positive finite number")
            snapshot = self.registry.resolve(model_name, version)
            self._validate_input(snapshot, inputs)
            now = time.monotonic()
            deadline = None if timeout_ms is None else now + float(timeout_ms) / 1000.0
            context = RequestContext(self._next_id(), model_name, snapshot.metadata.version, now, deadline)
            future = Future()
            try:
                self._queue.put_nowait(_Request(context, snapshot, inputs, future))
            except queue.Full as exc:
                raise ServingError("inference request queue is full") from exc
            return future

    def predict(self, model_name: str, inputs: Tensor, *, version: str | None = None,
                timeout_ms: float | None = None) -> Tensor:
        future = self.submit(model_name, inputs, version=version, timeout_ms=timeout_ms)
        try:
            return future.result(None if timeout_ms is None else float(timeout_ms) / 1000.0)
        except FutureTimeout:
            future.cancel()
            raise TimeoutError("inference request timed out") from None

    @staticmethod
    def _validate_input(snapshot: ModelSnapshot, inputs: Tensor) -> None:
        if not isinstance(inputs, Tensor):
            raise RequestValidationError("input must be a RID Tensor")
        if inputs.engine is not snapshot.engine:
            raise RequestValidationError("input and model must share one TensorEngine")
        if inputs.shape != snapshot.schema.shape:
            raise RequestValidationError(
                f"input shape mismatch: expected {snapshot.schema.shape}, got {inputs.shape}"
            )
        if inputs.dtype.value != snapshot.schema.dtype:
            raise RequestValidationError(
                f"input dtype mismatch: expected {snapshot.schema.dtype}, got {inputs.dtype.value}"
            )
        values = inputs.to_flat_list()
        if len(values) > snapshot.schema.max_elements or any(
            not math.isfinite(float(value)) for value in values
        ):
            raise RequestValidationError("input contains non-finite values or exceeds schema limits")

    def _take_batch(self, first: _Request, pending: deque) -> list[_Request]:
        batch = [first]
        end = time.monotonic() + self.batch_window
        while len(batch) < self.max_batch_size:
            remaining = end - time.monotonic()
            if self.batching == "static":
                deadlines = [r.context.deadline for r in batch if r.context.deadline is not None]
                if deadlines:
                    remaining = min(remaining, max(0.0, min(deadlines) - time.monotonic()))
                else:
                    remaining = max(0.05, remaining)
            if self.batching == "dynamic" and remaining <= 0:
                break
            if self.batching == "static" and remaining <= 0 and time.monotonic() >= end:
                break
            try:
                candidate = self._queue.get(timeout=max(0.001, remaining))
            except queue.Empty:
                break
            if candidate is None:
                pending.appendleft(None)
                break
            if candidate.snapshot is not first.snapshot:
                pending.append(candidate)
                break
            batch.append(candidate)
            if self.batching == "dynamic" and self.batch_window == 0:
                break
        return batch

    @staticmethod
    def _fail(request: _Request, error: BaseException) -> None:
        if not request.future.done():
            request.future.set_exception(error)

    def _validate_output(self, snapshot: ModelSnapshot, output: Tensor, count: int) -> None:
        if not isinstance(output, Tensor) or output.rank < 1 or output.shape[0] != count:
            raise RequestValidationError("model output must be a Tensor with matching batch dimension")
        if output.engine is not snapshot.engine or output.requires_grad:
            raise RequestValidationError("model output must be engine-owned and graph-free")
        if output.numel > snapshot.schema.max_elements * count:
            raise RequestValidationError("model output exceeds configured schema limits")
        if snapshot.schema.output_shape is not None and output.shape[1:] != snapshot.schema.output_shape:
            raise RequestValidationError("model output shape violates configured output schema")
        if any(not math.isfinite(float(value)) for value in output.to_flat_list()):
            raise RequestValidationError("model output contains non-finite values")

    @staticmethod
    def _split_output(snapshot: ModelSnapshot, output: Tensor, count: int) -> tuple[Tensor, ...]:
        sample_shape = output.shape[1:]
        width = math.prod(sample_shape)
        values = output.to_flat_list()
        return tuple(
            Tensor.from_flat(values[i * width:(i + 1) * width], sample_shape,
                             engine=snapshot.engine, dtype=output.dtype)
            for i in range(count)
        )

    def _run_model(self, snapshot: ModelSnapshot, batched: Tensor) -> Tensor:
        with snapshot.lock:
            previous = tuple((module, module.training) for module in snapshot.model.modules())
            try:
                snapshot.model.eval()
                with no_grad():
                    return snapshot.model(batched)
            finally:
                for module, training in previous:
                    module.training = training

    def _execute(self, batch: list[_Request]) -> None:
        now = time.monotonic()
        active = []
        for request in batch:
            if request.future.cancelled():
                continue
            if request.context.deadline is not None and now >= request.context.deadline:
                self._fail(request, TimeoutError("inference request expired before execution"))
            elif request.future.set_running_or_notify_cancel():
                # Transition queued futures to RUNNING before touching model state.
                # This makes cancellation race-free once execution has begun.
                active.append(request)
        if not active:
            return
        snapshot = active[0].snapshot
        sample_shape = snapshot.schema.shape
        try:
            values = []
            for request in active:
                values.extend(request.inputs.to_flat_list())
            batched = Tensor.from_flat(values, (len(active),) + sample_shape,
                                       engine=snapshot.engine, dtype=snapshot.schema.dtype)
            output = self._run_model(snapshot, batched)
            self._validate_output(snapshot, output, len(active))
            results = self._split_output(snapshot, output, len(active))
            for request, result in zip(active, results, strict=True):
                if not request.future.done():
                    request.future.set_result(result)
        except Exception:
            # Isolate data-dependent failures: retry each request independently.
            for request in active:
                if request.future.done():
                    continue
                try:
                    single = Tensor.from_flat(
                        request.inputs.to_flat_list(), (1,) + sample_shape,
                        engine=snapshot.engine, dtype=snapshot.schema.dtype,
                    )
                    output = self._run_model(snapshot, single)
                    self._validate_output(snapshot, output, 1)
                    result = self._split_output(snapshot, output, 1)[0]
                    if not request.future.done():
                        request.future.set_result(result)
                except Exception as exc:
                    self._fail(request, ServingError(f"request inference failed: {exc}"))

    def _worker(self) -> None:
        pending: deque = deque()
        while True:
            if pending:
                first = pending.popleft()
            else:
                try:
                    first = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._closed.is_set():
                        return
                    continue
            if first is None:
                return
            self._execute(self._take_batch(first, pending))

    def close(self, *, wait: bool = True) -> None:
        with self._lifecycle_lock:
            if not self._closed.is_set():
                self._closed.set()
                for _ in self._threads:
                    try:
                        self._queue.put_nowait(None)
                    except queue.Full:
                        # Workers drain accepted requests before exiting on closed+empty.
                        pass
        # A later close(wait=True) must still join after an earlier non-blocking close.
        if wait:
            for thread in self._threads:
                thread.join()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
