# RID AI Engine v0.1

## Purpose

RIDPy 1.0.0 provides research coordination, structural candidate evaluation,
FLIS analysis, and knowledge-versioning APIs. The AI Engine adds a first
trainable model and a backend contract that lets RID grow without binding its
public API to one tensor library.

## Create and train a model

```python
from rid import create_model

model = create_model(backend="numpy", input_dim=2, output_dim=2, hidden_dims=(32, 16), seed=7)
model.fit(X_train, y_train, epochs=40, batch_size=32, learning_rate=0.03)
metrics = model.evaluate(X_test, y_test)
predictions = model.predict(X_test)
model.save("classifier.rid")
```

The direct class import also remains available: `from rid import RIDModel` or
`from rid.nn import RIDModel`.

## Backend contract

The registry exposes `ModelBackend`, `BackendCapabilities`,
`register_backend`, `get_backend`, `available_backends`, and `create_model`.
A backend supplies a stable name, declared capabilities, and a
`create_model(**kwargs)` factory. Third-party backends can be registered
without changing the public model-creation call.

Capability flags are declarations, not proof of performance or correctness.
Backends must test device support, numerical behavior, persistence, and
determinism independently.

The built-in `numpy` backend is a CPU multilayer perceptron with dense hidden
layers and ReLU activations; softmax cross-entropy classification; mean
squared-error regression; mini-batch SGD; explicit backpropagation; and
pickle-free parameter persistence. NumPy remains optional and is imported
only when a model is instantiated.

Install it with `python -m pip install "ridpy[nn]"`.

## Deliberate boundaries

This is a correctness-oriented CPU reference implementation, not a
replacement for PyTorch or TensorFlow. It does not yet provide GPU kernels,
automatic differentiation, convolution, recurrent/attention layers,
distributed training, mixed precision, data loaders, or compiler/runtime
optimizations. The registry is an extension point; a PyTorch adapter is not
included yet.

The model still learns by ordinary gradient-based optimization. It is not
yet an implementation of RID's proposed structural-learning advantage.
Integration with RID's candidate/validation/retention loop must preserve
held-out validation and rollback guarantees.

## Required next milestones

1. Add and validate a PyTorch adapter using the backend contract.
2. Define a common model-state/parameter interface for structural interventions.
3. Connect parameter, architecture, and knowledge interventions to RID
   candidate evaluation with independent discovery and validation data.
4. Benchmark adaptation, retention, memory, and runtime against matched
   baselines; publish negative as well as positive results.
5. Add GPU and scalable tensor execution only after the backend contract and
   benchmark requirements are stable.

No performance or superiority claim follows from this implementation alone.