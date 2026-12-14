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


class _RuntimeImportVisitor(ast.NodeVisitor):
    """Collect imports and fail closed on recognized dynamic-import aliases.

    This is a conservative source audit, not a sandbox or proof against
    arbitrary code execution. It recognizes direct imports, imported aliases,
    module aliases, and simple assignment aliases for import functions.
    """

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.imports: set[str] = set()
        self.violations: list[str] = []
        self.importlib_modules: set[str] = set()
        self.builtins_modules: set[str] = set()
        self.dynamic_functions: set[str] = {"__import__"}

    @staticmethod
    def _assigned_names(target: ast.expr) -> set[str]:
        if isinstance(target, ast.Name):
            return {target.id}
        if isinstance(target, (ast.Tuple, ast.List)):
            names: set[str] = set()
            for element in target.elts:
                names.update(_RuntimeImportVisitor._assigned_names(element))
            return names
        return set()

    def _import_module_kind(self, expression: ast.expr) -> str | None:
        if isinstance(expression, ast.Name):
            if expression.id in self.importlib_modules:
                return "importlib"
            if expression.id in self.builtins_modules:
                return "builtins"
        if isinstance(expression, ast.Call) and self._is_dynamic_callable(expression.func):
            argument = self._dynamic_import_argument(expression)
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                root = argument.value.split(".", 1)[0]
                if root in {"importlib", "builtins"}:
                    return root
        return None

    def _is_dynamic_callable(self, expression: ast.expr) -> bool:
        if isinstance(expression, ast.Name):
            return expression.id in self.dynamic_functions
        if isinstance(expression, ast.Attribute):
            kind = self._import_module_kind(expression.value)
            return (
                expression.attr == "import_module" and kind == "importlib"
            ) or (
                expression.attr == "__import__" and kind == "builtins"
            )
        if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name):
            # getattr(importlib_alias, "import_module") and aliases obtained
            # through __import__("importlib") are recognized as import functions.
            if expression.func.id == "getattr" and len(expression.args) >= 2:
                owner, attribute = expression.args[:2]
                kind = self._import_module_kind(owner)
                if isinstance(attribute, ast.Constant):
                    return (
                        attribute.value == "import_module" and kind == "importlib"
                    ) or (
                        attribute.value == "__import__" and kind == "builtins"
                    )
        return False

    @staticmethod
    def _dynamic_import_argument(node: ast.Call) -> ast.expr | None:
        if node.args:
            return node.args[0]
        for keyword in node.keywords:
            if keyword.arg in {"name", "module"}:
                return keyword.value
        return None

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            self.imports.add(root)
            if alias.name == "importlib":
                self.importlib_modules.add(alias.asname or "importlib")
            elif alias.name == "builtins":
                self.builtins_modules.add(alias.asname or "builtins")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0 or not node.module:
            return
        self.imports.add(node.module.split(".", 1)[0])
        for alias in node.names:
            bound_name = alias.asname or alias.name
            if node.module == "importlib" and alias.name == "import_module":
                self.dynamic_functions.add(bound_name)
            elif node.module == "builtins" and alias.name == "__import__":
                self.dynamic_functions.add(bound_name)

    def visit_Assign(self, node: ast.Assign) -> None:
        # Visit the value first so calls within it are audited before aliases
        # are added to the local symbol set.
        self.visit(node.value)
        if self._is_dynamic_callable(node.value):
            for target in node.targets:
                self.dynamic_functions.update(self._assigned_names(target))
        for target in node.targets:
            if not isinstance(target, ast.Name):
                self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            if self._is_dynamic_callable(node.value):
                self.dynamic_functions.update(self._assigned_names(node.target))
        self.visit(node.annotation)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        if self._is_dynamic_callable(node.value):
            self.dynamic_functions.update(self._assigned_names(node.target))

    def visit_Call(self, node: ast.Call) -> None:
        if self._is_dynamic_callable(node.func):
            argument = self._dynamic_import_argument(node)
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                self.imports.add(argument.value.split(".", 1)[0])
            else:
                self.violations.append(
                    f"{self.filename}:{node.lineno}: non-literal dynamic import"
                )
        self.generic_visit(node)



def _prime_aliases(visitor: _RuntimeImportVisitor, tree: ast.AST) -> None:
    """Resolve aliases independent of source order, including later imports."""
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    visitor.importlib_modules.add(alias.asname or "importlib")
                elif alias.name == "builtins":
                    visitor.builtins_modules.add(alias.asname or "builtins")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for alias in node.names:
                bound = alias.asname or alias.name
                if node.module == "importlib" and alias.name == "import_module":
                    visitor.dynamic_functions.add(bound)
                elif node.module == "builtins" and alias.name == "__import__":
                    visitor.dynamic_functions.add(bound)

    changed = True
    while changed:
        changed = False
        for node in nodes:
            if isinstance(node, ast.Assign):
                value = node.value
                targets = node.targets
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
                value = node.value
                targets = [node.target]
            else:
                continue
            if value is None:
                continue
            for target in targets:
                names = visitor._assigned_names(target)
                if not names:
                    continue
                module_kind = visitor._import_module_kind(value)
                if module_kind == "importlib":
                    before = len(visitor.importlib_modules)
                    visitor.importlib_modules.update(names)
                    changed |= len(visitor.importlib_modules) != before
                elif module_kind == "builtins":
                    before = len(visitor.builtins_modules)
                    visitor.builtins_modules.update(names)
                    changed |= len(visitor.builtins_modules) != before
                elif visitor._is_dynamic_callable(value):
                    before = len(visitor.dynamic_functions)
                    visitor.dynamic_functions.update(names)
                    changed |= len(visitor.dynamic_functions) != before


def _scan_source(source: str, filename: str = "<source>") -> tuple[set[str], list[str]]:
    tree = ast.parse(source, filename=filename)
    visitor = _RuntimeImportVisitor(filename)
    _prime_aliases(visitor, tree)
    visitor.visit(tree)
    return visitor.imports, visitor.violations


def _pinned_requirements(path: pathlib.Path) -> list[str]:
    rows = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    invalid = [
        row for row in rows
        if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", row)
    ]
    if invalid:
        raise ValueError(f"build requirements must be exactly pinned with ==: {invalid}")
    return rows


def main() -> None:
    if not SOURCE.is_dir():
        raise SystemExit("V3 source directory is missing")
    violations: list[str] = []
    imports: set[str] = set()
    for path in sorted(SOURCE.rglob("*.py")):
        found, source_violations = _scan_source(
            path.read_text(encoding="utf-8"), str(path)
        )
        imports.update(found)
        violations.extend(source_violations)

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
        violations.append(
            f"runtime dependencies/extras must be reviewed explicitly: {runtime!r}, {optional!r}"
        )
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
        "scope": (
            "static AST/manifest audit plus separate runtime import-hook CI; "
            "not a proof against arbitrary code execution"
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if violations:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
