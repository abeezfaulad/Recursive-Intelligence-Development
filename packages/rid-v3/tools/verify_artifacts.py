"""Verify that V3 wheel and sdist contain only the intended distribution."""
from __future__ import annotations

import pathlib
import sys
import tarfile
import zipfile

EXPECTED = {
    "rid_v3/__init__.py", "rid_v3/tensor.py", "rid_v3/ops.py",
    "rid_v3/autograd.py", "rid_v3/storage.py",
}


def main() -> None:
    dist = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    wheels = list(dist.glob("*.whl"))
    sdists = list(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit("expected exactly one wheel and one sdist")
    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        package_files = {n for n in names if n.startswith("rid_v3/")}
        metadata = [n for n in names if ".dist-info/" in n]
        if package_files != EXPECTED or len(metadata) < 3:
            raise SystemExit(f"unexpected wheel contents: {sorted(names)}")
        forbidden = [n for n in names if n.startswith(("rid/", "prototypes/", "tests/"))]
        if forbidden:
            raise SystemExit(f"V2/prototype/test leakage in wheel: {forbidden}")
        metadata_text = next(
            archive.read(n).decode("utf-8")
            for n in names if n.endswith(".dist-info/METADATA")
        )
        if "Requires-Dist:" in metadata_text:
            raise SystemExit("wheel declares unexpected runtime dependencies")
    with tarfile.open(sdists[0], "r:gz") as archive:
        names = {m.name.split("/", 1)[1] for m in archive.getmembers()
                 if m.isfile() and "/" in m.name}
        forbidden = [n for n in names if n.startswith(("src/rid/", "prototypes/", "tests/"))]
        if forbidden:
            raise SystemExit(f"V2/prototype/test leakage in sdist: {forbidden}")
        expected_sources = {f"src/{p}" for p in EXPECTED}
        if not expected_sources.issubset(names):
            raise SystemExit(f"sdist missing package sources: {expected_sources - names}")
    print("V3 wheel/sdist contents verified; no V2, prototype, or test leakage.")


if __name__ == "__main__":
    main()
