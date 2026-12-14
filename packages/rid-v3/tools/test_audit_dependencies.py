"""Regression tests for V3 runtime import-auditor alias resolution."""
from __future__ import annotations

import unittest

from audit_dependencies import _scan_source


class RuntimeImportAliasTests(unittest.TestCase):
    def assert_import_detected(self, source: str, expected: str) -> None:
        imports, violations = _scan_source(source, "fixture.py")
        self.assertIn(expected, imports)
        self.assertEqual(violations, [])

    def test_direct_importlib_call(self) -> None:
        self.assert_import_detected(
            'import importlib\nmodule = importlib.import_module("numpy")\n',
            "numpy",
        )

    def test_aliased_importlib_module(self) -> None:
        self.assert_import_detected(
            'import importlib as il\nmodule = il.import_module("torch")\n',
            "torch",
        )

    def test_imported_function_alias(self) -> None:
        self.assert_import_detected(
            'from importlib import import_module as load_module\n'
            'module = load_module("scipy.linalg")\n',
            "scipy",
        )

    def test_imported_function_without_alias(self) -> None:
        self.assert_import_detected(
            'from importlib import import_module\nmodule = import_module("jax")\n',
            "jax",
        )

    def test_builtin_import_alias(self) -> None:
        self.assert_import_detected(
            'from builtins import __import__ as load\nmodule = load("numpy")\n',
            "numpy",
        )

    def test_builtin_module_alias(self) -> None:
        self.assert_import_detected(
            'import builtins as bi\nmodule = bi.__import__("torch")\n',
            "torch",
        )

    def test_assignment_alias(self) -> None:
        self.assert_import_detected(
            'from importlib import import_module as load\n'
            'other = load\nmodule = other("tensorflow")\n',
            "tensorflow",
        )

    def test_getattr_alias(self) -> None:
        self.assert_import_detected(
            'import importlib as il\n'
            'loader = getattr(il, "import_module")\nmodule = loader("sklearn")\n',
            "sklearn",
        )

    def test_non_literal_dynamic_import_fails_closed(self) -> None:
        imports, violations = _scan_source(
            'from importlib import import_module as load_module\n'
            'module = load_module(module_name)\n',
            "fixture.py",
        )
        self.assertEqual(imports, {"importlib"})
        self.assertEqual(len(violations), 1)
        self.assertIn("non-literal dynamic import", violations[0])

    def test_alias_import_declared_after_function_is_resolved(self) -> None:
        self.assert_import_detected(
            'def load():\n    return load_module("numpy")\n'
            'from importlib import import_module as load_module\n'
            'module = load()\n',
            "numpy",
        )

    def test_unrelated_object_method_is_not_misclassified(self) -> None:
        imports, violations = _scan_source(
            'module = loader.import_module("application.plugin")\n',
            "fixture.py",
        )
        self.assertEqual(imports, set())
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()


def test_reflective_alias_from_builtin_import_is_detected():
    imports, violations = _scan_source(
        'module = __import__("importlib")\n'
        'loader = getattr(module, "import_module")\n'
        'loaded = loader("torch")\n',
        "fixture.py",
    )
    assert imports == {"importlib", "torch"}
    assert violations == []
