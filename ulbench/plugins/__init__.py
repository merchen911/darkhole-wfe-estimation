"""Plugin auto-discovery.

Importing this package imports every non-underscore ``*.py`` module in this
folder so that their ``@REGISTRY.register(...)`` decorators run. To add a new
swappable component, just drop a new file here -- no edits needed anywhere else.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

_loaded = False


def discover() -> None:
    """Import all plugin modules (idempotent)."""
    global _loaded
    if _loaded:
        return
    pkg_dir = Path(__file__).parent
    for mod in pkgutil.iter_modules([str(pkg_dir)]):
        if mod.name.startswith("_"):
            continue
        importlib.import_module(f"{__name__}.{mod.name}")
    _loaded = True


discover()
