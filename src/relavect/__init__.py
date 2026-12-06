"""Canonical RELAVECT import namespace.

The implementation is shared with the historical rid package during the
namespace migration. This keeps old imports working and prevents duplicate
class identities for the stable public API.
"""
from importlib import import_module
import sys

import rid as _legacy

__version__ = _legacy.__version__
__all__ = list(_legacy.__all__)

for _name in __all__:
    if _name != "__version__":
        globals()[_name] = getattr(_legacy, _name)

# Expose the implementation package tree for submodule imports.
__path__ = _legacy.__path__

# Alias stable modules so relavect.api / relavect.engine share module objects.
_MODULES = (
    "api", "asse", "asse.selection", "ckee", "ckee.comparison",
    "core", "core.evaluation", "core.flis", "engine", "lkr",
    "lkr.sqlite_store", "lkr.store", "pipeline", "sdpe",
    "sdpe.registry", "sfs", "sfs.evaluator", "benchmarks",
)
for _module_name in _MODULES:
    _module = import_module(f"rid.{_module_name}")
    sys.modules[f"{__name__}.{_module_name}"] = _module

del _name, _module_name, _module, _legacy, _MODULES, import_module, sys
