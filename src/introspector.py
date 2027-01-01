"""Backward-compatible alias shim forwarding to `drivers.python.introspector`."""
from __future__ import annotations

import sys

try:
    from .drivers.python import introspector as _impl
except (ImportError, ValueError):
    from drivers.python import introspector as _impl

sys.modules[__name__] = _impl
