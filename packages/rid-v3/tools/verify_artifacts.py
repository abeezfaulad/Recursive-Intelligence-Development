"""Verify the exact allowed wheel and source-distribution file sets."""
from __future__ import annotations

import pathlib
import sys
import tarfile
import zipfile

PACKAGE_FILES = {
    "rid_v3/__init__.py", "rid_v3/tensor.py", "rid_v3/ops.py",
    "rid_v3/autograd.py", "rid_v3/storage.py", "rid_v3/memory.py",
}
SDIST_FILES = {
    "LICENSE", "PKG-INFO", "README.md", "pyproject.toml", "setup.cfg",
    "src/rid_v3/__init__.py", "src/rid_v3/tensor.py", "src/rid_v3/ops.py",
    "src/rid_v3/autograd.py", "src/rid_v3/storage.py", "src/rid_v3/memory.py",
    "src/rid_v3_core.egg-info/PKG-INFO",
    "src/rid_v3_core.egg-info/SOURCES.txt",
    "src/rid_v3_core.egg-info/dependency_links.txt",
    "src/rid_v3_core.egg-info/top_level.txt",
}


def main() -> None:
    dist = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    wheels = list(dist.glob("*.whl"))
    sdists = list(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit("expected exactly one wheel and one sdist")
    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        package_files = {name for name in names if name.startswith("rid_v3/")}
        info_dirs = {name.split("/", 1)[0] for name in names if ".dist-info/" in name}
        if len(info_dirs) != 1:
            raise SystemExit(f"expected one wheel dist-info directory: {sorted(info_dirs)}")
        info = next(iter(info_dirs))
        expected = PACKAGE_FILES | {
            f"{info}/LICENSE", f"{info}/METADATA", f"{info}/WHEEL",
            f"{info}/top_level.txt", f"{info}/RECORD",
        }
        if names != expected or package_files != PACKAGE_FILES:
            raise SystemExit(f"unexpected wheel contents; missing={sorted(expected - names)}, extra={sorted(names - expected)}")
        metadata_text = archive.read(f"{info}/METADATA").decode("utf-8")
        if any(line.startswith("Requires-Dist:") for line in metadata_text.splitlines()):
            raise SystemExit("wheel declares unexpected runtime dependencies")
    with tarfile.open(sdists[0], "r:gz") as archive:
        members = [m for m in archive.getmembers() if m.isfile()]
        roots = {m.name.split("/", 1)[0] for m in members}
        if len(roots) != 1:
            raise SystemExit(f"expected one sdist root directory: {sorted(roots)}")
        root = next(iter(roots))
        names = {m.name[len(root) + 1:] for m in members if m.name.startswith(root + "/")}
        if names != SDIST_FILES:
            raise SystemExit(f"unexpected sdist contents; missing={sorted(SDIST_FILES - names)}, extra={sorted(names - SDIST_FILES)}")
    print("Exact V3 wheel and sdist file sets verified; no V2, prototype, test, or tooling leakage.")


if __name__ == "__main__":
    main()
