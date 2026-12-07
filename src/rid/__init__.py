"""RID — Recursive Intelligence Development framework."""
__version__ = "1.0.0"

from .api import *  # noqa: F401,F403
from .api import __all__ as _api_exports

__all__ = ["__version__", *_api_exports]
