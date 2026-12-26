# RID V3 Core — isolated research distribution

This subproject builds a separately installable experimental Python distribution named rid-v3-core, imported as rid_v3. It is deliberately separate from RIDPy V2 (distribution ridpy, import namespace rid). The root V2 manifest, namespace, optional PyTorch support, and publication workflow are not part of this package.

## Install from a repository checkout

This research distribution is not published to PyPI. From the repository root, install it locally with:

```bash
python -m pip install ./packages/rid-v3-core
```

Then import the isolated namespace:

```python
from rid_v3 import DType, TensorEngine, add, sum

engine = TensorEngine(memory_limit_bytes=1024 * 1024)
x = engine.tensor([1.0, 2.0], (2,), dtype=DType.FLOAT64, requires_grad=True)
loss = sum(add(x, x))
loss.backward()
print(x.grad.to_flat_list())
```

The [tensor API contract](../../docs/rid-v3/TENSOR_API_CONTRACT.md) documents the current research API and its limitations. It is not a stability or compatibility promise.

## Included research scope

- RID-owned CPU tensor storage and typed scalar semantics.
- Native elementwise operations, reductions, views, indexing, and batched linear algebra.
- RID-owned reverse-mode autodiff, forward-mode JVP, and an explicit higher-order graph-building VJP subset (including dot products, rank-two and batched matrix products and supported view/indexing transforms).
- Native `Parameter`, `Module`, deterministic `Linear`, `ReLU`, `Tanh`, `Sigmoid`, `LeakyReLU`, `GELU`, `Flatten`, `Sequential`, MSE loss, softmax/log-softmax, layer normalization, embedding, sinusoidal positional encoding, seeded dropout, masked/causal multi-head self-attention, transformer encoder, decoder, and cross-attention primitives.
- Custom VJP/JVP registration with optional differentiable custom VJPs, atomic SGD/Adam updates, and an explicit single-batch training helper.
- Portable tensor serialization and engine-managed logical memory accounting.

This is a research-stage core, not a complete RID V3 AI runtime or a stable public API. Transformer blocks are native CPU reference implementations with boolean attention masks, causal and key-padding masking, sinusoidal positions, and seeded dropout. They do not yet include fused kernels, distributed execution, or accelerator support. Higher-order autodiff, Adam, and no-grad inference are implemented research APIs, not production guarantees. Custom operations may provide Tensor-composed differentiable VJP and JVP rules. `jvp(..., create_graph=True)` builds a forward-derivative graph when every traversed operation supplies an explicit differentiable JVP rule; unsupported nodes fail closed.

## CPU kernel backend extension point

The scalar reference backend remains the default and defines deterministic RID
semantics. Experimental CPU backends can be registered through
`rid_v3.kernels.register_backend(name, backend)` and selected with
`use_backend(name)`. Selection is context-local (including nested async/task
contexts), and the context manager restores the previous backend on exceptions.
The registry does not import or require NumPy, PyTorch, or another numerical
runtime. No accelerator is wired into TensorEngine dispatch. A separate optional
low-level CUDA Driver API adapter is bundled, but it does not replace tensor
storage or automatically accelerate RID operators.

```python
from rid_v3.kernels import available_backends, use_backend

print(available_backends())  # ('reference',)
with use_backend("reference"):
    ...
```

## Optional native CPU kernels

The source distribution includes a small RID-owned CPython C extension for
float32/float64 dot products and rank-two matrix multiplication. Setuptools
builds it as an optional extension: if a C compiler is unavailable, installation
falls back to the pure-Python reference backend. No external numerical runtime
is imported or required.

When the extension is present, opt in explicitly:

```python
from rid_v3.kernels import enable_native_backend, use_backend

enable_native_backend()  # raises RuntimeError if this build has no native module
# Or scope it safely:
with use_backend("native"):
    ...
```

The native backend currently accelerates only floating-point dot and rank-two
matmul. Integer and other operations use the reference implementation.
It accepts logical strided views by staging their values before entering C.
Performance is workload- and platform-dependent; benchmark before selecting it.
The scalar reference backend remains the default.

## Runtime dependency boundary

The intended runtime dependency set is empty. The package must use only the Python standard library and must not import RIDPy V2, NumPy, PyTorch, TensorFlow, JAX, SciPy, or other external numerical/autodiff runtimes. Build tooling is isolated from runtime dependencies and pinned in CI.

## Local qualification

From this directory:

```bash
python -m pip install --disable-pip-version-check build==1.2.2.post1 setuptools==75.8.0 pytest==9.2.0 tomli==2.2.1
python tools/check_source_parity.py
python tools/audit_dependencies.py
python -m build
python tools/audit_artifacts.py dist
python tools/build_sbom.py dist
python tools/verify_sbom.py dist
```

CI builds wheel and sdist on Python 3.10–3.14, installs both artifacts into clean environments, runs direct package checks and the existing V3 qualification suite against the installed rid_v3 namespace, and emits an artifact-hash-bound CycloneDX SBOM and license inventory. It also records five-repeat managed-memory measurements for 100,000-element storage, forward-operation, and forward-plus-backward workloads. Source parity is checked against the frozen manifest and Git object identifiers. Per-version evidence artifacts are retained by GitHub Actions.

## Memory accounting limitation

Engine accounting measures logical RID-owned payload reservations. It does not measure process RSS, Python object/graph overhead, allocator capacity or metadata, or interpreter memory. The no-engine construction path is not covered by engine budgets. These limitations must remain explicit in any release documentation.

No publishing workflow or release credentials are configured by this subproject.

## Experimental extension APIs

The additions are imported from their submodules so the frozen core facade and its original provenance contract remain unchanged:

```python
from rid_v3.autograd import grad, jvp, no_grad
from rid_v3.nn import Linear, MSELoss, ReLU, Sequential, Tanh
from rid_v3.optim import Adam, SGD
from rid_v3.training import train_step
from rid_v3.transformer import (
    Embedding, LayerNorm, MultiHeadSelfAttention, Softmax,
    TransformerEncoder, TransformerEncoderLayer,
)
from rid_v3.custom import custom_op
```

The grad function is scalar-output only. Its differentiable VJP subset and graph-building JVP subset are explicit and fail-closed; unsupported nodes raise rather than silently claiming higher-order correctness. Graph-building JVP is available for custom operations with an explicit differentiable JVP and for the registered built-in subset: elementwise arithmetic and negation, exp/log/sqrt, sum/mean reductions, dot, rank-two and batched matmul, reshape/flatten/permute/transpose/squeeze/unsqueeze, basic slicing and gather, materialized/strided broadcasting and views, ReLU/Tanh, and the composed Softmax/LogSoftmax, LayerNorm, Embedding, masked/causal MultiHeadSelfAttention, TransformerEncoderLayer and TransformerEncoder paths. Transformer support is composition-based and applies where each traversed RID Tensor operation has an explicit differentiable rule. The packed first-order JVP remains the default; unsupported graph-building paths fail closed. Custom operations can opt into higher-order differentiation by supplying a Tensor-composed differentiable_vjp; otherwise they remain first-order-only. no_grad is context-local and exception-safe.


### Trainable transformer parameter differentiation (Phase 25)

Graph-preserving JVP may use trainable parameter leaf tensors as primals, not only model inputs. This applies compositionally to Linear weights/biases, LayerNorm scale/shift, Embedding weights, and the projections in multi-head attention and TransformerEncoder stacks when all traversed operations expose differentiable rules. Parameter-space directions are checked against central finite differences. Reverse-over-forward and forward-over-reverse are qualified on supported paths. Training-mode dropout differentiation holds one sampled inverted-dropout mask fixed for the derivative; it does not differentiate the discrete random draw. Boolean attention and key-padding masks likewise remain fixed discrete selections. Repeated higher-order graph construction is covered for finite-gradient and graph-isolation behavior; this is not a claim of bounded memory for arbitrary retained graphs.


### Differentiable optimizer updates (Phase 26)

The native SGD and Adam optimizers expose `differentiable_step(loss)` for explicitly unrolled training. The scalar loss is differentiated with RID's graph-building reverse-mode path; SGD parameter updates and Adam first/second-moment updates are composed from RID Tensor operations and remain connected to the preceding update graph. This enables higher-order derivatives through a finite sequence of training steps where every traversed operation has a differentiable VJP rule.

The ordinary `step()` methods remain eager, validate-before-publish updates. Eager and graph-preserving update modes cannot be mixed on one optimizer instance. `detach_graph()` deliberately truncates the unrolled history while preserving parameter values (and Adam's moment values); it is the explicit boundary for bounded training windows. Differentiable unrolling retains the graph by design and is not claimed to have bounded memory for an unbounded number of steps. No external numerical or autodiff runtime is required.


### Native data and training system (Phase 27)

The experimental `rid_v3.training_system` module adds deterministic `TensorDataset` and `DataLoader` batching, epoch-addressable seeded `BatchSampler`, `StepLR`, `ExponentialLR`, and `CosineAnnealingLR`, global gradient-norm clipping, eager micro-batch gradient accumulation, and bounded JSON training checkpoints. Checkpoints restore model parameter values, module train/eval flags, native dropout PRNG states, eager SGD/Adam state (including Adam moments and step), scheduler state, sampler epoch, and progress counters. Checkpoints are data-only (never pickle) and validate model/optimizer/scheduler/sampler topology before publishing restored parameters.

Example imports:

```python
from rid_v3.training_system import (
    TensorDataset, DataLoader, NativeTrainer, StepLR,
    clip_grad_norm_, save_checkpoint, load_checkpoint,
)
```

Use `NativeTrainer.train_micro_batches` when `accumulation_steps > 1`; each supplied micro-batch loss is normalized before backward so the accumulated gradient matches the mean micro-batch objective. `train_batch` is the single-batch path. Graph-preserving differentiable optimizer unrolls are intentionally not checkpointed: call `detach_graph()` and use eager optimizer state before saving. Checkpointing is bounded to 64 MiB and restores only into an already-constructed model with an exactly matching parameter layout. No third-party numerical or autodiff runtime is required.


### Native fit, evaluation, and resume orchestration (Phase 28)

The experimental `rid_v3.training_orchestration` module adds a validated `ExperimentConfig`, epoch-level `NativeTrainingLoop.fit`, weighted validation metrics and serializable `MetricHistory`, deterministic ordered callback events, patience/min-delta early stopping, and best-model-weight restoration without rewinding the final optimizer or scheduler. `evaluate` temporarily switches every module to evaluation mode, disables graph recording with RID's `no_grad` context, rejects non-finite metrics, and restores every module's prior train/eval flag even if evaluation raises.

Example:

```python
from rid_v3.training_orchestration import (
    ExperimentConfig, NativeTrainingLoop, evaluate,
    save_training_checkpoint, load_training_checkpoint,
)

loop = NativeTrainingLoop(
    trainer,
    ExperimentConfig(epochs=20, monitor="val_loss", patience=4),
    scheduler=scheduler,
)
history = loop.fit(train_loader, validation_loader)
```

Epoch-boundary resume uses `save_training_checkpoint(loop, train_loader)` and `load_training_checkpoint(payload, loop, train_loader)`. It restores the model, eager optimizer, scheduler, seeded sampler epoch, metric history, early-stopping counters, best-model snapshot, and global progress; the experiment configuration must match exactly. Resume is guaranteed at completed epoch boundaries, not in the middle of a batch/epoch. Callback execution order is registration order for each event; callbacks are synchronous and exceptions stop the fit rather than being silently swallowed. Metric functions must return finite scalar-like values. No third-party numerical/autodiff runtime is required.


### Native model lifecycle and deployment bundles (Phase 29)

The experimental \`rid_v3.model_lifecycle\` module adds model-only, canonical JSON export/import that is independent of optimizer and training checkpoints. RIDT tensor payloads are embedded as base64 data, with SHA-256 integrity checks, bounded artifact sizes, duplicate-key rejection, finite-weight validation, architecture/topology fingerprints, and semantic model version metadata. Deserialization never imports a class or executes a payload from the artifact.

Architecture reconstruction currently allow-lists native \`Linear\`, \`ReLU\`, \`Tanh\`, and nested \`Sequential\` modules. Other module families (including transformer modules and user-defined modules) are intentionally rejected until they have explicit reviewed architecture adapters; no arbitrary Python object reconstruction is attempted.

\`\`\`python
from rid_v3.model_lifecycle import (
    ModelMetadata, export_model, load_model,
    create_inference_bundle, load_inference_bundle, predict_batches,
)

artifact = export_model(model, ModelMetadata("my-model", "1.0.0"))
bundle = create_inference_bundle(artifact)
deployed, metadata = load_inference_bundle(bundle, engine)
batch_outputs = predict_batches(deployed, inputs, batch_size=128)
\`\`\`

Prediction uses bounded deterministic batches, RID \`no_grad\`, evaluation mode, and restores each module's prior train/eval flag. Outputs are returned as a tuple of batch tensors; callers retain control over output assembly and serving transport. The model artifact contains architecture, weights, compatibility fingerprint, and metadata only—no optimizer, scheduler, sampler, callbacks, or training progress. These deployment APIs remain experimental and do not imply a stable cross-version serving ABI.


### Native inference serving runtime (Phase 30)

The experimental `rid_v3.serving` module adds a transport-neutral in-process serving engine. `ModelRegistry` stores immutable versioned snapshots, supports explicit version pinning, and atomically changes the active version for new requests. Requests already submitted retain the exact model snapshot selected at submission time.

`InferenceServer` provides a bounded non-blocking request queue, configurable worker count, static or dynamic micro-batching, per-model execution locks, request deadlines, cancellation before execution, input/output tensor schemas, finite-value checks, and per-request fallback when a batched forward fails. Each request supplies one sample tensor and receives one output sample tensor.

```python
from rid_v3.serving import InferenceServer, ModelRegistry, TensorSchema

registry = ModelRegistry()
registry.register_bundle("classifier", inference_bundle, engine,
                         TensorSchema((32,), output_shape=(4,)))
with InferenceServer(registry, max_queue_size=256, max_batch_size=16,
                     batching="dynamic", workers=2) as server:
    prediction = server.predict("classifier", sample, timeout_ms=1000)
```

Timeouts/cancellation are cooperative: requests cancelled or expired before execution are skipped. Python cannot safely interrupt an already-running native tensor operation; a caller timeout does not terminate a kernel already in progress. Queue overload fails immediately with `ServingError`. A hot swap affects new submissions only; version-pinned and already queued requests continue on their original snapshot. The module provides no network listener, authentication, or external transport.

The serving API remains experimental. Static batching waits up to a bounded flush interval for the target batch; dynamic batching coalesces arrivals during the configured batch window. Both may dispatch a partial batch at the end of that interval to preserve bounded latency.


### Native serving observability and reliability (Phase 31)

The experimental `rid_v3.serving_reliability` module layers bounded structured request traces and operational controls over the Phase 30 in-process server. It exposes request completion/error/shed counters, queue depth and high-watermark, batch efficiency, latency aggregates, bounded per-request trace records, health/readiness snapshots, and graceful draining with a deadline.

`ReliableInferenceServer` supports configurable queue-watermark shedding, RID engine-managed memory-pressure shedding, a consecutive-failure circuit breaker with explicit reset, and replacement of unexpectedly terminated worker threads when admission is attempted. The memory guard measures only the engine's `MemoryBudget`; it is not a process-RSS monitor. Traces are retained in a bounded ring buffer and all metrics are in-process; no telemetry exporter or external dependency is introduced.

```python
from rid_v3.serving_reliability import ReliableInferenceServer

server = ReliableInferenceServer(
    registry, workers=2, max_queue_size=256,
    max_queue_fraction=0.8, max_consecutive_failures=5,
    min_memory_available_fraction=0.05,
)
try:
    prediction = server.predict("classifier", sample, timeout_ms=1000)
    metrics = server.metrics_snapshot()
    health = server.health()
finally:
    server.drain(timeout=5)
```

The failure budget is intentionally a simple consecutive-failure circuit breaker, not a statistically inferred SLO. Draining stops admission and waits for accepted work; timeout returns `False` rather than terminating an in-progress Python tensor operation. Soak and deterministic fault-injection tests run in the Phase 31 CI workflow.


### Rolling-window serving SLO evaluation (Phase 32)

The optional `rid_v3.serving_slo` module evaluates recent serving traces against explicit latency, error-rate, throughput, and minimum-sample thresholds. It consumes the in-process snapshot from `ReliableInferenceServer.metrics_snapshot()`; repeated snapshots are deduplicated by request ID, and the retained sample buffer is bounded.

```python
from rid_v3.serving_slo import SLOMonitor, SLOPolicy

monitor = SLOMonitor(SLOPolicy(
    window_seconds=60,
    max_p95_latency_ms=250,
    max_error_rate=0.01,
    min_samples=20,
))
health = monitor.observe(server.metrics_snapshot())
if health["status"] == "degraded":
    print("Serving SLO violations:", health["violations"])
```

The monitor is advisory: it does not shed traffic, restart workers, or claim process-wide telemetry. Throughput is computed over the timestamp span represented by retained successful and failed traces. Insufficient samples are reported explicitly rather than treated as a healthy SLO.


### Serving metrics and SLO ingestion hardening (Phase 32)

Serving admission timestamps are captured before queue publication so a fast
worker cannot produce a completion timestamp earlier than the metrics start
window. Completion aggregation is monotonic across out-of-order worker finishes.
The rolling SLO monitor validates a complete trace snapshot before ingesting
any of it and rejects future monotonic timestamps, preventing partial updates
from malformed telemetry.

### Serving overload control and worker lifecycle hardening (Phase 32 follow-up)

`ReliableInferenceServer` supports explicit overload policies at its queue
watermark: immediate shedding (the default), immediate rejection without
counting a shed, or bounded backpressure waiting with a configurable deadline.
The bounded wait allows queue consumers to make progress and sheds when its
deadline expires. Worker threads that exit unexpectedly are replaced
automatically while the server is accepting work; explicit recovery remains
available for workers that were already dead before supervision could run.

Graceful `drain(timeout=...)` closes admission, allows accepted requests to
finish, and joins workers within the supplied deadline. A timeout returns
`False`; it never claims to interrupt a running tensor kernel. Queue capacity
remains finite, and overload decisions are made before accepting new work.

### Distributed execution control-plane foundation (Phase 33)

The experimental `rid_v3.distributed` module provides transport-agnostic worker
capability registration, deterministic least-normalized-load placement, label
and memory eligibility checks, heartbeat health gating, generation-pinned task
leases, bounded lease expiry, and atomic capacity/memory reservation. It is a
control-plane foundation only: it does not provide network transport, remote
process execution, device collectives, or distributed training. Those require
separate protocol and runtime qualification before any distributed capability
is described as production-ready.


### Native data pipeline (Phase 34)

The experimental `rid_v3.data` module adds deterministic dataset composition,
subsets and seeded splits, lazy field transforms, feature normalization,
weighted sampling, and deterministic rank-based batch partitioning. The existing
`TensorDataset` / `DataLoader` remain the tensor-backed batching primitives.
Distributed sharding here partitions sample indices only; it does not claim
remote data transport or synchronized distributed training.


### Advanced optimization (Phase 35)

The native training stack adds decoupled AdamW weight decay, Adagrad adaptive
accumulation, and a serializable linear-warmup/cosine-decay learning-rate
schedule. Eager optimizer updates validate complete candidate state before
publishing parameters. AdamW and Adagrad currently do not support graph-preserving
unrolled optimizer steps; their supported execution mode is explicit eager
training.


### Evaluation and reliability intelligence (Phase 36)

The `rid_v3.evaluation` module provides regression and classification metrics, paired bootstrap model comparison with explicit inconclusive outcomes, per-feature population-stability drift reports, and a fail-closed configurable reliability policy. These are decision-support primitives; they do not automatically deploy candidates or replace workload-specific validation.


### Multimodal foundations (Phase 37)

The experimental `rid_v3.multimodal` module defines named modality contracts,
validated per-sample tensor bundles, variable-length padded batches with boolean
masks, and masked mean fusion into a shared feature vector. It is an architecture
foundation only: tokenizers, image/audio/video codecs, pretrained encoders, and
cross-modal attention are not included or implied by these containers.


### Cooperative runtime governance (Phase 38)

The native runtime adds explicit execution policies for per-allocation and
cumulative tensor allocation bytes, allocation counts, wall-time deadlines,
and concurrent execution admission. Tensor construction checks the active
execution lease before allocating. Long-running custom loops can call
`execution_checkpoint()` for cooperative cancellation/deadline enforcement.
This is not an OS process sandbox: it cannot forcibly interrupt arbitrary
Python code or a running kernel that does not reach a checkpoint.


### Integration and release governance (Phase 39)

The `tools/release_readiness.py` audit checks the isolated V3 package identity,
experimental version and Python floor, absence of mandatory runtime dependencies,
exact Python module inventory, required package documents, phase qualification
registration, and preservation of the released RIDPy 2.0.0 root distribution and
manifest boundary. A passing result means the tree is ready for a release-candidate
review, not that it is stable, merged, published, or production-ready.


### Local process-worker execution (Phase 33 follow-up)

`rid_v3.process_workers.ProcessWorkerPool` executes picklable callables in
bounded local worker processes (one in-flight slot per descriptor), uses the deterministic scheduler for placement,
releases leases on completion/failure/cancellation, drains on close, and replaces
a broken process pool. This is process-based local execution, not a network
transport or OS security sandbox.


### Authenticated remote worker transport (Phase 33 follow-up)

`rid_v3.remote_workers` adds bounded TCP JSON-RPC for explicitly registered
callables, HMAC request authentication, strict JSON framing and size limits,
concurrency admission, bounded socket read/TLS-handshake deadlines, task error
envelopes, and optional TLS contexts. It never unpickles remote input or accepts
arbitrary remote code. HMAC alone does not encrypt traffic; use TLS or a trusted
network. This transport is independent of the local process-worker backend.


### Streaming data path (Phase 34 follow-up)

`StreamingTensorDataset` and `StreamingDataLoader` provide re-iterable bounded-memory
sample ingestion, finite epoch caps, partial-batch handling, rank-index sharding
without duplicate padding, and sampler epoch checkpoint state. The loader subclasses
the native DataLoader interface and can be consumed by existing evaluation/training
loops. Source factories are responsible for reopening their underlying stream each epoch.


### Process-backed synchronous training and recovery (Phases 45–56)

`rid_v3.process_training.ProcessBackedSynchronousTrainer` runs replica-gradient
work in bounded local processes while keeping live TensorEngines, Modules,
optimizers, and autodiff graphs in the coordinator process. It validates worker
and job contracts, combines per-example mean gradients by sample count, applies
the optimizer update centrally, broadcasts replica parameters, and persists a
checkpoint only at the committed-step boundary. Interrupted pending work can
be replayed only when the caller explicitly opts into retry-safe execution.
Streaming cursors and distributed updates can share one checkpoint transaction.
Streaming replay requires a configured checkpoint path and an immutable,
non-empty source identity; it cannot safely acknowledge a cursor without both.
The pool uses an explicit `spawn` process context to avoid forking a
multithreaded coordinator and to keep startup behavior consistent across
supported Python versions. This is local process execution, not a fault-tolerant
cluster or a security sandbox; application side effects still require
caller-managed idempotency.

### Expanded neural-network and transformer components (Phases 57–58)

The native NN module includes Sigmoid, LeakyReLU, the tanh-approximation GELU,
and Flatten alongside the earlier layers. The transformer reference stack now
includes multi-head cross-attention and causal decoder layers/stacks as well as
the encoder. These are RID Tensor-composed CPU research implementations; they
do not claim PyTorch parity, fused attention, KV caching, or production
throughput. Numerical and gradient qualification is required for every
supported path.

### Optional CUDA Driver API adapter (Phase 59)

`rid_v3.backends.cuda.CudaBackend` is an optional standard-library-only CUDA
Driver API adapter for contiguous float64 vector addition and multiplication.
It copies data between host and device on each call. A backend instance is
thread-affine and must be created, used, and closed on the same thread. It is
not integrated into TensorEngine storage or general operator dispatch, and no
GPU speedup is claimed. See [CUDA backend scope](../../docs/rid-v3/CUDA_BACKEND.md). Real
hardware qualification on a compatible NVIDIA device remains a separate
release gate.

### Release status

RID v3 remains experimental at version `0.1.0`. Do not treat this package as
stable or production-ready. The [Phase 60 evidence ledger](../../docs/rid-v3/RELEASE_READINESS_PHASE60.md)
records the required exact-head CI, artifact, recovery, dependency, and hardware
gates. The [Phase 61 security and reliability audit](../../docs/rid-v3/SECURITY_AND_RELIABILITY_AUDIT_PHASE61.md)
records source-review findings and the corrections awaiting exact-head verification. A completed CPU CI matrix does not substitute for CUDA hardware evidence.


CI qualification uses a 45-second per-test timeout for package and worker regression tests. Process-worker context-manager teardown is non-blocking when the body raises, so failures are reported without waiting indefinitely for a broken worker.
