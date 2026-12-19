from __future__ import annotations
import ast
import json
import sys
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "rid_v3"
FORBIDDEN = {"rid", "numpy", "torch", "tensorflow", "jax", "scipy", "sklearn", "keras", "autograd", "torch_geometric"}

class ImportAudit(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.imports = set()
        self.violations = []
        self.dynamic_aliases = {"__import__"}
        self.importlib_aliases = {"importlib"}

    def visit_Import(self, node):
        for alias in node.names:
            self.imports.add(alias.name.split(".")[0])
            if alias.name == "importlib":
                self.importlib_aliases.add(alias.asname or "importlib")

    def visit_ImportFrom(self, node):
        if node.level:
            return
        if node.module:
            self.imports.add(node.module.split(".")[0])
            if node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        self.dynamic_aliases.add(alias.asname or alias.name)

    def visit_Call(self, node):
        function = node.func
        dynamic = isinstance(function, ast.Name) and function.id in self.dynamic_aliases
        dynamic |= isinstance(function, ast.Attribute) and function.attr == "import_module" and isinstance(function.value, ast.Name) and function.value.id in self.importlib_aliases
        if dynamic:
            arg = node.args[0] if node.args else None
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                self.violations.append(f"{self.path}:{node.lineno}: non-literal dynamic import")
            else:
                self.imports.add(arg.value.split(".")[0])
        self.generic_visit(node)

def main():
    imports, violations = set(), []
    for path in sorted(SOURCE.rglob("*.py")):
        visitor = ImportAudit(path.relative_to(ROOT))
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        imports.update(visitor.imports)
        violations.extend(visitor.violations)
    for name in sorted(imports):
        if name in FORBIDDEN:
            violations.append(f"forbidden runtime import: {name}")
        elif name not in sys.stdlib_module_names and name != "rid_v3":
            violations.append(f"undeclared non-standard-library runtime import: {name}")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    runtime = project.get("dependencies", [])
    optional = project.get("optional-dependencies", {})
    if runtime or optional:
        violations.append("runtime dependencies and optional extras must remain empty")
    report = {"imports": sorted(imports), "runtime_dependencies": runtime, "optional_dependencies": optional, "forbidden_imports": sorted(FORBIDDEN), "violations": violations}
    print(json.dumps(report, indent=2, sort_keys=True))
    if violations:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
