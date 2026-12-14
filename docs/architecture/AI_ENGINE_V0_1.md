# RID AI Engine v0.1

## Purpose

RIDPy adds a trainable model API and a backend contract that lets RID grow
without binding its public API to one tensor library.

## Create and train models

The same factory selects the backend while keeping the training interface
consistent:

```python
from rid import create_model

model = create_model(
    backend="torch",  # or "numpy"
    input_dim=10,
    output_dim=2,
    hidden_dims=(64, 32),
)
model.fit(X_train, y_train, epochs=40, batch_size=32, learning_rate=0.01)
metrics = model.evaluate(X_test, y_test)
predictions = model.predict(X_test)
model.save("classifier.rid")
```

Install only the NumPy implementation with `pip install "ridpy[nn]"`, or
install the PyTorch backend with `pip install "ridpy[torch]"`. The base package
does not require either framework. The direct class imports are also available:
`from rid import RIDModel` and `from rid import RIDTorchModel`.

## Backend contract

The registry exposes `ModelBackend`, `BackendCapabilities`,
`register_backend`, `get_backend`, `available_backends`, and
`create_model`. A backend supplies a stable name, declared capabilities, and
a `create_model(**kwargs)` factory. Third-party backends can register without
changing the public model-creation call.

The built-in `numpy` backend is a CPU MLP with explicit backpropagation. The
built-in `torch` backend is an MLP using PyTorch autograd and supports CPU or
CUDA device selection (`device="auto"`, `"cpu"`, or `"cuda"`). CUDA works
only when the installed PyTorch build and machine provide it. Capability flags
are declarations of backend support, not evidence that a particular device is
available or that performance is competitive.

Both built-in implementations provide classification and regression, SGD
training, prediction, evaluation, and model persistence. PyTorch checkpoints
store configuration and state dictionaries; loading requests PyTorch's
restricted `weights_only` loader.

## Portable model state

Both built-in MLPs implement `export_state()` and `load_state(state)`. The
`ModelState` snapshot stores the architecture and canonical dense-layer
parameters as immutable shape/dtype/byte records, with a SHA-256 fingerprint.
Weights use a common (input width, output width) layout, so a compatible NumPy
model can transfer its parameters to a PyTorch model and back without relying
on either backend's native checkpoint format. Loading validates the complete
architecture and parameter shapes before mutating the destination model.
This is a parameter-transfer primitive, not yet a general optimizer-state,
arbitrary-layer, or graph-structure interchange format.

## FLIS over model-state interventions

`compute_state_flis(base_state, interventions, loss_evaluator)` evaluates every
coalition from the same immutable starting snapshot, applies transformations
in mapping insertion order, and returns the existing exact Möbius FLIS result.
The insertion order is part of the operational definition of a coalition:
non-commuting interventions can produce different final states and different
coalition losses when the mapping order is reversed. Callers must therefore
keep and record the order used; the set-valued Möbius calculation does not make
state transformations commutative or order-independent.

The default limit is eight interventions (256 coalition evaluations); callers
must deliberately raise the cap to request a larger exponential run. The loss
callback must use the same fixed evaluation set and metric for every coalition.
This utility measures interactions for the supplied model-state changes; it
does not establish future-task transfer or guarantee that the chosen changes
are beneficial.

Order sensitivity is a separate measurement. The exact `compute_flis` API
accepts `ordered_losses` only when a loss is supplied for every permutation
of all interventions (`n!` measurements); an incomplete mapping is rejected.
That population variance describes the supplied complete permutation set. It
is not inferred from mapping insertion order, sampled from a subset of
permutations, or evidence of a causal mechanism.

## Deliberate boundaries

This is an early, correctness-oriented MLP engine, not a replacement for
PyTorch or TensorFlow. It does not yet provide RID-native tensor/autodiff
primitives, convolution, recurrent/attention layers, distributed training,
mixed precision, data loaders as a public API, graph compilers, or runtime
optimizations. The PyTorch adapter is a backend implementation, not a claim
that RID has recreated PyTorch.

Neither MLP currently implements RID's proposed structural-learning advantage.
Integration with RID's candidate/validation/retention loop is subsequent work
and must preserve independent held-out validation and rollback guarantees.

## Next milestones

1. Test backend parity, determinism, numerical behavior, and persistence over
   supported Python/PyTorch versions and CPU/CUDA environments.
2. Define a backend-neutral model-state/parameter interface for structural
   interventions.
3. Connect parameter, architecture, and knowledge interventions to RID
   candidate evaluation with independent discovery and validation data.
4. Benchmark adaptation, retention, memory, and runtime against matched
   baselines; publish negative as well as positive results.
5. Add RID-native tensor and scalable execution layers only after interfaces
   and benchmarks are stable.

No performance or superiority claim follows from this implementation alone.
