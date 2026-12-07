## Public Python API

### Train a first RID neural network

The backend-neutral factory is available as `from rid import create_model`; built-in backends are `numpy` and optional `torch` (registered when PyTorch is installed). Third-party backends can register through `rid.nn.register_backend`.

The optional `ridpy[nn]` extra provides a NumPy MLP; `ridpy[torch]` provides a PyTorch MLP using autograd and CPU/CUDA when available. Both support classification, regression, mini-batch SGD, prediction, evaluation, persistence, portable model-state transfer, and exact FLIS analysis over model-state interventions. Install either backend with:

```bash
python -m pip install "ridpy[nn]"  # NumPy backend
python -m pip install "ridpy[torch]"  # PyTorch backend
```

See the [RID AI Engine v0.1 scope and limitations](docs/architecture/AI_ENGINE_V0_1.md) and run `python examples/rid_mlp_quickstart.py` for a working example. These are early MLP backends, not a PyTorch/TensorFlow replacement and not yet evidence of RID-specific learning advantages.

# RID — Structural Intelligence Framework

**Understand relationships. Evolve intelligence.**

RID is an experimental research framework exploring whether structured knowledge
representations can be evaluated and reorganized to improve learning on future,
previously unseen tasks while controlling retention risk, uncertainty, and cost.

> **Current status: RIDPy 1.0.0 software release.** The `v1.0.0` GitHub Release is published with wheel and source distribution, and the tag-triggered workflow completed its build, test, optional-extra, and PyPI Trusted Publishing jobs successfully. A fresh public-PyPI install check is a separate verification item. RID remains an experimental research framework: it is not a production autonomous intelligence system and has not been shown to outperform established AI frameworks.
