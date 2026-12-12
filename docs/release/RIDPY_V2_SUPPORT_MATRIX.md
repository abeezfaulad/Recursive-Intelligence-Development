# RIDPy V2 supported runtime and feature matrix

**Status:** Declaration inventory only; no platform is qualified by this file  
**Gate:** RAF-2  
**Source of package declarations:** `pyproject.toml` on the candidate being reviewed

## 1. Python declaration

The current project metadata declares `requires-python = ">=3.10"` and classifiers for Python 3.10, 3.11, 3.12, and 3.13.

| Runtime | Metadata declaration | RAF qualification status | Evidence required |
|---|---|---|---|
| Python 3.10 | Included in classifiers and >=3.10 | PENDING | Clean build/install, import, required core tests, supported optional-feature tests on exact candidate |
| Python 3.11 | Included in classifiers and >=3.10 | PENDING | Same |
| Python 3.12 | Included in classifiers and >=3.10 | PENDING | Same |
| Python 3.13 | Included in classifiers and >=3.10 | PENDING | Same |
| Other Python versions | Included by broad >=3.10 metadata unless metadata is narrowed | NOT QUALIFIED | Either test and support explicitly or narrow metadata so it does not imply unsupported versions |

A classifier or `requires-python` declaration is not test evidence. A successful workflow on a previous SHA is not evidence for a later candidate. The declared lower-bound range must not imply compatibility with untested future Python versions without an explicit policy.

## 2. Operating systems and architectures

No operating-system or CPU-architecture support claim is established by this declaration inventory.

| Platform dimension | Current status | Qualification rule |
|---|---|---|
| Linux distributions | NOT DECLARED / NOT QUALIFIED | Name exact distributions/versions and architectures only after clean install and required tests |
| macOS | NOT DECLARED / NOT QUALIFIED | Same |
| Windows | NOT DECLARED / NOT QUALIFIED | Same |
| x86_64 / AMD64 | NOT DECLARED / NOT QUALIFIED | Same |
| ARM64 / aarch64 | NOT DECLARED / NOT QUALIFIED | Same |
| GPU / accelerator execution | NOT A GENERAL PACKAGE GUARANTEE | Qualify exact backend, driver/runtime, and hardware scope separately |

Do not infer platform support from a CI runner image alone. The published matrix must list exact environments actually exercised.

## 3. Optional dependency and feature declaration inventory

The current project metadata lists these extras:

| Extra | Declared dependencies | Qualification status |
|---|---|---|
| `dev` | pytest, ruff, numpy, build, twine, conditional tomli | Development tooling; not a user runtime profile |
| `structural` | numpy | PENDING |
| `gnn` | numpy, torch, torch-geometric, scikit-learn | PENDING; optional GCN/GAT workflow is evidence only for its exact tested candidate/configuration |
| `nn` | numpy | PENDING |
| `torch` | numpy, torch | PENDING |

Every extra must be tested in a clean environment if it is part of the advertised supported scope. Optional dependency absence must produce documented, safe behavior rather than a broken import or misleading capability claim.

## 4. Cross-language scope

Rust and TypeScript work must be described only as the finite-set FLIS kernels and conformance surfaces actually implemented. Do not describe them as full RID, full RIDPy, or five-module language ports unless that scope is independently implemented and verified.

## 5. Required release-candidate matrix

Before RAF-2 can pass, fill a release-candidate matrix with:

- Exact Python patch version.
- OS distribution/version and architecture.
- Required and optional dependency lock/digest.
- Backend/feature profile.
- Build/install command.
- Required test command and workflow run ID.
- Artifact digest used for installation.
- Result, logs/artifact digest, and reviewer.
- Explicit exclusions and proof that excluded functionality is unavailable.

No row is PASS until tested on the exact candidate artifact. Do not infer missing rows from similar environments.
