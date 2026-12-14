"""Ensure the installable V3 package mirrors the integrated prototype sources."""
from __future__ import annotations

import ast
import pathlib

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
    # The installable storage module intentionally contains only the
    # ArrayStorage implementation, not the prototype's benchmark harness.
    prototype_storage = ast.parse(
        (PROTOTYPE / "storage_comparison.py").read_text(encoding="utf-8")
    )
    package_storage = ast.parse(
        (PACKAGE / "storage.py").read_text(encoding="utf-8")
    )
    declarations = {"_validate_index", "ArrayStorage"}

    def selected_nodes(tree):
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name in declarations
        }

    if selected_nodes(prototype_storage) != selected_nodes(package_storage):
        failures.append(
            "storage.py _validate_index/ArrayStorage declarations differ "
            "from the prototype storage implementation"
        )

    package_init = ast.parse(
        (PACKAGE / "__init__.py").read_text(encoding="utf-8")
    )
    public_exports = None
    for node in package_init.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        ):
            public_exports = ast.literal_eval(node.value)
            break
    expected_exports = {
        "AllocationCategory", "DType", "MemoryBudget", "Reservation",
        "Tensor", "TensorEngine", "add", "backward", "divide", "dot",
        "gradient", "matmul", "mean", "multiply", "negate", "subtract",
        "sum", "zero_grad",
    }
    if public_exports is None or set(public_exports) != expected_exports:
        failures.append("V3 package public exports differ from the reviewed allowlist")

    if failures:
        raise SystemExit("\n".join(failures))
    print("V3 distribution sources, storage implementation, and public exports match their reviewed boundaries.")


if __name__ == "__main__":
    main()
