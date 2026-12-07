# RID AI Engine v0.1

## Purpose

RIDPy 1.0.0 provides research coordination, structural candidate evaluation,
FLIS analysis, and knowledge-versioning APIs. It does not yet provide a
general-purpose neural-network training API. This document specifies the first
end-to-end model capability added alongside those existing research APIs.

## Implemented reference backend

```python
from rid.nn import RIDModel

model = RIDModel(input_dim=2, output_dim=2, hidden_dims=(32, 16), seed=7)
model.fit(X_train, y_train, epochs=40, batch_size=32, learning_rate=0.03)
metrics = model.evaluate(X_test, y_test)
predictions = model.predict(X_test)
model.save("classifier.rid")
```

The v0.1 backend is a NumPy multilayer perceptron with configurable dense
hidden layers and ReLU activations; classification with softmax cross-entropy;
regression with mean squared error; mini-batch SGD and explicit
backpropagation; deterministic initialization and shuffling; prediction,
evaluation, and pickle-free parameter persistence.

Install it with:

```bash
python -m pip install "ridpy[nn]"
```

## Deliberate boundaries

This is a correctness-oriented CPU reference implementation. It is not a
replacement for PyTorch or TensorFlow: it does not yet provide GPU kernels,
automatic differentiation, convolution, recurrent/attention layers,
distributed training, mixed precision, data loaders, or compiler/runtime
optimizations.

It is also not yet an implementation of RID's proposed structural-learning
advantage. The model currently learns by ordinary gradient-based optimization.
Integration with RID's candidate/validation/retention loop is a subsequent
milestone and must preserve held-out validation and rollback guarantees.

## Required next milestones

1. Validate gradients against finite differences and broaden numerical tests.
2. Add an extensible backend contract and PyTorch adapter without making
   PyTorch a mandatory dependency.
3. Connect parameter/architecture/knowledge interventions to RID candidate
   evaluation, with independent discovery and validation data.
4. Benchmark adaptation, retention, memory, and runtime against matched
   baselines; publish negative as well as positive results.
5. Add GPU and scalable tensor execution only after the backend contract and
   benchmark requirements are stable.

No performance or superiority claim follows from this implementation alone.
