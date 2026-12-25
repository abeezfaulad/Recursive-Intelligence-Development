"""Enforce RID v3 core independence from external numerical/ML runtimes."""

import ast
from pathlib import Path

V3_SOURCE = Path(__file__).parents[2] / "prototypes" / "rid_v3"
FORBIDDEN_ROOTS = {
    "numpy",
    "torch",
    "tensorflow",
    "jax",
    "autograd",
    "keras",
    "scipy",
    "sklearn",
    "torch_geometric",
    "rid",  # V3 prototypes must not import the legacy V2 package.
}


def _is_forbidden_module(name: str) -> bool:
    root = name.split(".", 1)[0]
    return root in FORBIDDEN_ROOTS


def test_rid_v3_prototype_has_no_forbidden_runtime_imports():
    violations = []
    for path in sorted(V3_SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_module(alias.name):
                        violations.append((path, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                if _is_forbidden_module(node.module):
                    violations.append((path, node.lineno, node.module))
            elif isinstance(node, ast.Call):
                function = node.func
                is_dynamic_import = (
                    isinstance(function, ast.Name) and function.id == "__import__"
                ) or (
                    isinstance(function, ast.Attribute)
                    and function.attr == "import_module"
                    and isinstance(function.value, ast.Name)
                    and function.value.id == "importlib"
                )
                if is_dynamic_import and node.args:
                    argument = node.args[0]
                    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                        if _is_forbidden_module(argument.value):
                            violations.append((path, node.lineno, argument.value))

    assert not violations, (
        "RID v3 core must not import external numerical/ML runtimes: "
        + "; ".join(f"{path}:{line}: {name}" for path, line, name in violations)
    )


def test_rid_v3_source_is_present_and_nonempty():
    source_files = list(V3_SOURCE.rglob("*.py"))
    assert source_files
    assert all(path.read_text(encoding="utf-8").strip() for path in source_files)



def test_v3_core_import_and_execution_without_external_ml_frameworks():
    import subprocess
    import sys

    script = r'''
import builtins
blocked = {"numpy", "torch", "tensorflow", "jax", "scipy", "keras", "autograd", "sklearn", "torch_geometric", "rid"}
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    level = args[4] if len(args) > 4 else kwargs.get("level", 0)\n    if level == 0 and name.split(".", 1)[0] in blocked:
        raise AssertionError("forbidden runtime import attempted: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import

from prototypes.rid_v3.tensor import Tensor
from prototypes.rid_v3.ops import multiply, sum
x = Tensor.from_flat([2.0, 3.0], (2,), requires_grad=True)
loss = sum(multiply(x, x))
loss.backward()
assert x.grad.to_flat_list() == [4.0, 6.0]
'''
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
