"""Backward-compatible alias shim forwarding to `drivers.python.gevr_sandbox`."""
from __future__ import annotations

import sys

try:
    from .drivers.python import gevr_sandbox as _impl
except (ImportError, ValueError):
    from drivers.python import gevr_sandbox as _impl

sys.modules[__name__] = _impl
