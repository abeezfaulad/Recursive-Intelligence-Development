"""Ensure the installable V3 package mirrors the integrated prototype sources."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[1]
PROTOTYPE = REPOSITORY / "prototypes" / "rid_v3"
PACKAGE = ROOT / "src" / "rid_v3"

MODULES = ("autograd.py", "memory.py", "tensor.py", "ops.py")
IMPORT_REWRITES = (
    ("from prototypes.rid_v3.memory import", "from .memory import"),
    ("from prototypes.rid_v3.tensor import", "from .tensor import"),
    ("from prototypes.rid_v3.autograd import", "from .autograd import"),
    (
        "from prototypes.rid_v3.storage_comparison import ArrayStorage",
        "from .storage import ArrayStorage",
    ),
)


def main() -> None:
    failures = []
    for filename in MODULES:
        source_path = PROTOTYPE / filename
        package_path = PACKAGE / filename
        if not source_path.is_file() or not package_path.is_file():
            failures.append(f"missing source: {source_path} or {package_path}")
            continue
        expected = source_path.read_text(encoding="utf-8")
        for old, new in IMPORT_REWRITES:
            expected = expected.replace(old, new)
        actual = package_path.read_text(encoding="utf-8")
        if actual != expected:
            failures.append(
                f"{filename} differs from the integrated prototype after "
                "the documented package-relative import rewrites"
            )
    if failures:
        raise SystemExit("\n".join(failures))
    print("V3 distribution sources match the integrated prototype sources.")


if __name__ == "__main__":
    main()
