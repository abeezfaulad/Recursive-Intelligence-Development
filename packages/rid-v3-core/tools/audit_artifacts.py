from __future__ import annotations

import stat
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

PACKAGE_FILES = {
    "rid_v3/backends/__init__.py",
    "rid_v3/backends/cuda.py",
    *(f"rid_v3/{name}" for name in (
        "__init__.py", "autograd.py", "candidate_lifecycle.py", "data.py", "distributed.py", "distributed_checkpoint.py", "governance.py", "process_training.py", "process_workers.py", "remote_workers.py", "dtype.py", "evaluation.py", "multimodal.py", "runtime_governance.py", "kernels.py", "linalg.py",
        "memory.py", "ops.py", "serialization.py", "storage_comparison.py",
        "tensor.py", "custom.py", "nn.py", "optim.py", "training.py", "training_system.py", "training_orchestration.py", "model_lifecycle.py", "serving.py", "serving_reliability.py", "serving_slo.py", "transformer.py",
    )),
}


def _safe_member_name(name: str) -> str:
    """Return a normalized archive path or reject unsafe/non-portable names."""
    if not name or "\\" in name or name.startswith("/"):
        raise ValueError(f"unsafe archive member path: {name!r}")
    raw = name[:-1] if name.endswith("/") else name
    parts = raw.split("/")
    if not raw or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe archive member path: {name!r}")
    path = PurePosixPath(raw)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise ValueError(f"unsafe archive member path: {name!r}")
    return raw


def _unique_names(names: list[str], archive_name: str) -> set[str]:
    normalized = [_safe_member_name(name) for name in names]
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{archive_name} contains duplicate member names")
    return set(normalized)


def audit_wheel(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = _unique_names([item.filename for item in infos], "wheel")
        files: set[str] = set()
        for item in infos:
            name = _safe_member_name(item.filename)
            mode = item.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"wheel contains symbolic link: {name}")
            if not item.is_dir():
                file_type = stat.S_IFMT(mode)
                if file_type not in (0, stat.S_IFREG):
                    raise ValueError(f"wheel contains non-regular file: {name}")
                files.add(name)

        package = {name for name in files if name.startswith("rid_v3/")}
        native_extensions = {
            name for name in package
            if name.startswith("rid_v3/_native_cpu.")
            and name.endswith((".so", ".pyd", ".dylib"))
        }
        if len(native_extensions) > 1 or package - native_extensions != PACKAGE_FILES:
            raise ValueError(f"wheel package boundary mismatch: {sorted(package)}")
        info_dirs = {
            name.split("/", 1)[0]
            for name in files
            if ".dist-info/" in name
        }
        if len(info_dirs) != 1:
            raise ValueError(f"wheel package metadata boundary mismatch: {sorted(info_dirs)}")
        info = next(iter(info_dirs))
        if not info.endswith(".dist-info"):
            raise ValueError("wheel has an invalid dist-info directory")
        required = {f"{info}/METADATA", f"{info}/WHEEL", f"{info}/RECORD"}
        if not required <= files:
            raise ValueError(f"wheel missing required metadata: {sorted(required - files)}")
        metadata = archive.read(f"{info}/METADATA").decode("utf-8")
        if any(line.startswith("Requires-Dist:") for line in metadata.splitlines()):
            raise ValueError("wheel declares runtime dependencies")
        if not any(
            name.endswith("/licenses/LICENSE") or name.endswith("/LICENSE")
            for name in files
        ):
            raise ValueError("wheel missing Apache-2.0 license text")
        allowed_roots = {"rid_v3", info}
        if {name.split("/", 1)[0] for name in files} != allowed_roots:
            raise ValueError("wheel contains unexpected top-level files")
        if any("prototypes/" in name or name.startswith("rid/") for name in names):
            raise ValueError("prototype or V2 files leaked into wheel")


def audit_sdist(path: Path) -> None:
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        names = _unique_names([member.name for member in members], "sdist")
        files: set[str] = set()
        roots: set[str] = set()
        for member in members:
            name = _safe_member_name(member.name)
            roots.add(name.split("/", 1)[0])
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"sdist contains link or special member: {name}")
            files.add(name)
        if len(roots) != 1:
            raise ValueError(f"sdist must contain one top-level root, found: {sorted(roots)}")
        root = next(iter(roots))
        prefix = root + "/"
        required = {
            f"{root}/pyproject.toml",
            f"{root}/LICENSE",
            f"{root}/README.md",
            f"{root}/PKG-INFO",
            f"{root}/MANIFEST.in",
            f"{root}/setup.py",
            f"{root}/src/rid_v3/_native_cpu.c",
        }
        if not required <= files:
            raise ValueError(f"sdist missing required files: {sorted(required - files)}")
        expected_package = {
            *(prefix + "src/" + item for item in PACKAGE_FILES),
            prefix + "src/rid_v3/_native_cpu.c",
        }
        actual_package = {name for name in files if name.startswith(prefix + "src/rid_v3/")}
        if actual_package != expected_package:
            raise ValueError(
                "sdist package inventory mismatch; "
                f"missing={sorted(expected_package - actual_package)}, "
                f"unexpected={sorted(actual_package - expected_package)}"
            )
        if any("/prototypes/" in name or "/src/rid/" in name for name in files):
            raise ValueError("prototype or V2 files leaked into sdist")


def main() -> None:
    dist = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    wheels = list(dist.glob("*.whl"))
    sdists = list(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit("expected exactly one wheel and one source distribution")
    try:
        audit_wheel(wheels[0])
        audit_sdist(sdists[0])
    except (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"artifact audit failed: {exc}") from exc
    print("wheel/sdist audit passed: safe unique members, exact V3 module inventory, required metadata, no V2/prototype leakage")


if __name__ == "__main__":
    main()
