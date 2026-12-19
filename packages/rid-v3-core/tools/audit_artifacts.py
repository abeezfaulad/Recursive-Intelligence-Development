from __future__ import annotations
import sys
import tarfile
import zipfile
from pathlib import Path

PACKAGE_FILES = {f"rid_v3/{name}" for name in ("__init__.py", "autograd.py", "dtype.py", "kernels.py", "linalg.py", "memory.py", "ops.py", "serialization.py", "storage_comparison.py", "tensor.py")}

def main():
    dist = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    wheels, sdists = list(dist.glob("*.whl")), list(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit("expected exactly one wheel and one source distribution")
    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        package = {name for name in names if name.startswith("rid_v3/")}
        info_dirs = {name.split("/", 1)[0] for name in names if ".dist-info/" in name}
        if package != PACKAGE_FILES or len(info_dirs) != 1:
            raise SystemExit(f"wheel package boundary mismatch: {sorted(package)}")
        info = next(iter(info_dirs))
        metadata = archive.read(f"{info}/METADATA").decode("utf-8")
        if any(line.startswith("Requires-Dist:") for line in metadata.splitlines()):
            raise SystemExit("wheel declares runtime dependencies")
        if not any(name == f"{info}/RECORD" for name in names):
            raise SystemExit("wheel RECORD missing")
        if not any(name.endswith("/licenses/LICENSE") or name.endswith("/LICENSE") for name in names):
            raise SystemExit("wheel missing Apache-2.0 license text")
        if any("prototypes/" in name or name.startswith("rid/") for name in names):
            raise SystemExit("prototype or V2 files leaked into wheel")
    with tarfile.open(sdists[0], "r:gz") as archive:
        names = {member.name for member in archive.getmembers() if member.isfile()}
        if not any(name.endswith("/pyproject.toml") for name in names):
            raise SystemExit("sdist missing pyproject.toml")
        if not any(name.endswith("/LICENSE") for name in names):
            raise SystemExit("sdist missing LICENSE")
        if not any(name.endswith("/README.md") for name in names):
            raise SystemExit("sdist missing README.md")
        if not all(any(name.endswith("/src/" + item) for name in names) for item in PACKAGE_FILES):
            raise SystemExit("sdist missing one or more package modules")
        if any("/prototypes/" in name or "/src/rid/" in name for name in names):
            raise SystemExit("prototype or V2 files leaked into sdist")
    print("wheel/sdist boundary passed; all ten modules present and no prototype/V2 package leakage")

if __name__ == "__main__":
    main()
