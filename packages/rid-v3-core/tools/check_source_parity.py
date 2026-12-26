from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[1]
MANIFEST_PATH = ROOT / "SOURCE_MANIFEST.json"
EXPECTED_MODULES = {
    f"prototypes/rid_v3/{name}.py": f"packages/rid-v3-core/src/rid_v3/{name}.py"
    for name in (
        "__init__", "autograd", "dtype", "kernels", "linalg",
        "memory", "ops", "serialization", "storage_comparison", "tensor",
    )
}
NAMESPACE_REWRITE = "replace all prototypes.rid_v3 import prefixes with rid_v3"
EXTENSION_TRANSFORMATIONS = {
    "prototypes/rid_v3/__init__.py": "namespace rewrite plus additive package facade exports; preserve all frozen definitions",
    "prototypes/rid_v3/autograd.py": "namespace rewrite plus additive higher-order VJP/JVP extensions; preserve all frozen definitions",
    "prototypes/rid_v3/kernels.py": "namespace rewrite plus additive context-local CPU backend registry; preserve all frozen definitions",
    "prototypes/rid_v3/ops.py": "namespace rewrite plus additive differentiable VJP/JVP rules; preserve all frozen definitions",
    "prototypes/rid_v3/linalg.py": "namespace rewrite plus additive differentiable batched-matmul VJP/JVP rules; preserve all frozen definitions",
    "prototypes/rid_v3/tensor.py": "namespace rewrite plus additive cooperative runtime allocation governance hook; preserve all frozen definitions",
    "prototypes/rid_v3/memory.py": "namespace rewrite plus package-only reentrant allocation-finalizer safety fix; preserve all frozen definitions",
}


def _git(*args: str) -> bytes:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=REPOSITORY,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", b"")
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace").strip()
        raise SystemExit(f"git provenance check failed: {detail or exc}") from exc


def _safe_repo_path(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise SystemExit(f"invalid {label} path in source manifest")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise SystemExit(f"unsafe {label} path in source manifest: {value!r}")
    if "\\" in value:
        raise SystemExit(f"non-portable {label} path in source manifest: {value!r}")
    return value


def _rewrite_namespace_imports(source: str) -> str:
    """Rewrite only Python import prefixes, never arbitrary strings or comments."""
    return re.sub(
        r"(?m)^(\s*(?:from|import)\s+)prototypes\.rid_v3(?=\.|\s)",
        r"\1rid_v3",
        source,
    )


def _git_blob_sha256(raw: bytes) -> str:
    header = b"blob " + str(len(raw)).encode("ascii") + b"\0"
    return hashlib.sha256(header + raw).hexdigest()


def main() -> None:
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read source manifest: {exc}") from exc

    if not isinstance(manifest, dict):
        raise SystemExit("source manifest root must be an object")
    expected_header = {
        "schema_version": 1,
        "distribution": "rid-v3-core",
        "version": "0.1.0",
        "import_package": "rid_v3",
        "strategy": "reviewed-copy; internal namespace rewrite with additive, provenance-checked package extensions",
    }
    for key, expected in expected_header.items():
        if manifest.get(key) != expected:
            raise SystemExit(f"source manifest {key!r} must equal {expected!r}")

    source_commit = manifest.get("source_commit")
    if not isinstance(source_commit, str) or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", source_commit):
        raise SystemExit("source manifest must identify a full Git commit hash")
    _git("cat-file", "-e", f"{source_commit}^{{commit}}")
    _git("merge-base", "--is-ancestor", source_commit, "HEAD")

    files = manifest.get("files")
    if not isinstance(files, list) or len(files) != len(EXPECTED_MODULES):
        raise SystemExit(f"source manifest must contain exactly {len(EXPECTED_MODULES)} modules")

    seen_sources: set[str] = set()
    seen_destinations: set[str] = set()
    errors: list[str] = []
    for item in files:
        if not isinstance(item, dict):
            errors.append("source manifest contains a non-object file entry")
            continue
        source_name = _safe_repo_path(item.get("source"), "source")
        destination_name = _safe_repo_path(item.get("destination"), "destination")
        if source_name in seen_sources or destination_name in seen_destinations:
            errors.append(f"duplicate source or destination entry: {source_name} / {destination_name}")
            continue
        seen_sources.add(source_name)
        seen_destinations.add(destination_name)

        expected_destination = EXPECTED_MODULES.get(source_name)
        if expected_destination is None or destination_name != expected_destination:
            errors.append(f"unexpected source-to-package mapping: {source_name} -> {destination_name}")
            continue
        expected_transformation = EXTENSION_TRANSFORMATIONS.get(
            source_name, NAMESPACE_REWRITE
        )
        if item.get("transformation") != expected_transformation:
            errors.append(f"unexpected source transformation declaration: {source_name}")

        expected_digest = item.get("source_git_blob_sha256")
        if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
            errors.append(f"invalid frozen source digest: {source_name}")
            continue

        try:
            committed = _git("show", f"{source_commit}:{source_name}")
        except SystemExit:
            errors.append(f"source missing from declared provenance commit: {source_name}")
            continue
        committed_digest = _git_blob_sha256(committed)
        if committed_digest != expected_digest:
            errors.append(f"manifest digest does not match declared source commit: {source_name}")
            continue

        source_path = REPOSITORY / source_name
        target_path = REPOSITORY / destination_name
        if not source_path.is_file() or not target_path.is_file():
            errors.append(f"missing source or package file: {source_name} / {destination_name}")
            continue
        current_source = source_path.read_bytes()
        if current_source != committed:
            errors.append(f"prototype source differs from the declared provenance commit: {source_name}")
            continue
        expected_package = _rewrite_namespace_imports(committed.decode("utf-8"))
        actual_package = target_path.read_text(encoding="utf-8")
        if source_name in EXTENSION_TRANSFORMATIONS:
            expected_tree = ast.parse(expected_package)
            actual_tree = ast.parse(actual_package)
            expected_definitions = {
                (type(node).__name__, node.name)
                for node in ast.walk(expected_tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            actual_definitions = {
                (type(node).__name__, node.name)
                for node in ast.walk(actual_tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            if not expected_definitions <= actual_definitions:
                errors.append(
                    f"extended package module removed frozen definitions: {destination_name}"
                )
            expected_imports = {
                (type(node).__name__, getattr(node, "module", None),
                 tuple(alias.name for alias in getattr(node, "names", ())))
                for node in ast.walk(expected_tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
            }
            if source_name == "prototypes/rid_v3/memory.py":
                # The package-only deadlock fix replaces the non-reentrant
                # threading.Lock with threading.RLock. This is the sole
                # frozen-import substitution permitted for memory.py.
                expected_imports.discard(("ImportFrom", "threading", ("Lock",)))
            actual_imports = {
                (type(node).__name__, getattr(node, "module", None),
                 tuple(alias.name for alias in getattr(node, "names", ())))
                for node in ast.walk(actual_tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
            }
            if not expected_imports <= actual_imports:
                errors.append(
                    f"extended package module removed frozen imports: {destination_name}"
                )
        elif actual_package != expected_package:
            errors.append(f"packaged source differs after the one permitted namespace rewrite: {destination_name}")

    if seen_sources != set(EXPECTED_MODULES):
        errors.append("source manifest source inventory is incomplete or contains unexpected modules")
    if seen_destinations != set(EXPECTED_MODULES.values()):
        errors.append("source manifest destination inventory is incomplete or contains unexpected modules")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"source provenance and parity passed: {len(files)} frozen modules at {source_commit}")


if __name__ == "__main__":
    main()
