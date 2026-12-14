"""Static runtime import and dependency-manifest audit for RID V3."""
from __future__ import annotations

import ast
import json
import pathlib
import re
import sys
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 build-tool compatibility
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "rid_v3"
FORBIDDEN = {
    "numpy", "torch", "tensorflow", "jax", "scipy", "sklearn",
    "keras", "autograd", "torch_geometric", "rid",
}


def _pinned_requirements(path: pathlib.Path) -> list[str]:
    rows = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    invalid = [row for row in rows if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", row)]
    if invalid:
        raise ValueError(f"build requirements must be exactly pinned with ==: {invalid}")
    return rows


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
    backend = config["build-system"]["requires"]
    frontend = _pinned_requirements(ROOT / "tools" / "build-requirements.txt")
    if any("==" not in requirement for requirement in backend):
        violations.append("build-system backend requirements must be exactly pinned")
    report = {
        "runtime_dependencies": runtime,
        "optional_dependencies": optional,
        "build_backend_requirements": backend,
        "build_frontend_and_tool_requirements": frontend,
        "imports": sorted(imports),
        "forbidden_imports": sorted(FORBIDDEN),
        "violations": violations,
        "scope": "static AST/manifest audit plus separate runtime import-hook CI; not a proof against arbitrary code execution",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if violations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
