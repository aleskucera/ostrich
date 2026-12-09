"""Deprecated: renamed to ostrich.contact_processing. This alias keeps
`from ostrich.collision import ...` and `from ostrich.collision.<module>
import ...` working for code that still uses the old name (other branches,
scripts outside this repo)."""
import importlib
import sys
import warnings

from ostrich.contact_processing import *  # noqa: F401,F403
from ostrich.contact_processing import __all__  # noqa: F401

for _module in ("base", "cluster", "config", "fps", "top_k", "warm_start"):
    sys.modules[f"{__name__}.{_module}"] = importlib.import_module(f"ostrich.contact_processing.{_module}")

warnings.warn(
    "ostrich.collision was renamed to ostrich.contact_processing",
    DeprecationWarning,
    stacklevel=2,
)
