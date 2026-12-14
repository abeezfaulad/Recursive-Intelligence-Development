"""Static runtime import and metadata audit for the isolated RID V3 package."""
from __future__ import annotations

import ast
import json
import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "rid_v3"
FORBIDDEN = {
    "numpy", "torch", "tensorflow", "jax", "scipy", "sklearn",
    "keras", "autograd", "torch_geometric", "rid",
}


def main() -> None:
    if not SOURCE.is_dir():
        raise SystemExit("V3 source directory is missing")
    violations: list[str] = []
    imports: set[str] = set()
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imports.add(node.module.split(".", 1)[0])
            elif isinstance(node, ast.Call):
                fn = node.func
                dynamic = (
                    isinstance(fn, ast.Name) and fn.id == "__import__"
                ) or (
                    isinstance(fn, ast.Attribute) and fn.attr == "import_module"
                )
                if dynamic:
                    arg = node.args[0] if node.args else None
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        imports.add(arg.value.split(".", 1)[0])
                    else:
                        violations.append(f"{path}:{node.lineno}: non-literal dynamic import")
    for name in sorted(imports):
        if name in FORBIDDEN:
            violations.append(f"forbidden runtime import: {name}")
        elif name not in sys.stdlib_module_names and name != "rid_v3":
            violations.append(f"undeclared non-stdlib runtime import: {name}")

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]
    runtime = project.get("dependencies", [])
    optional = project.get("optional-dependencies", {})
    if runtime or optional:
        violations.append(f"runtime dependencies/extras must be reviewed explicitly: {runtime!r}, {optional!r}")
    build = config["build-system"]["requires"]
    report = {
        "runtime_dependencies": runtime,
        "optional_dependencies": optional,
        "build_dependencies": build,
        "imports": sorted(imports),
        "forbidden_imports": sorted(FORBIDDEN),
        "violations": violations,
        "scope": "static source audit; not a proof against arbitrary code execution",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if violations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
