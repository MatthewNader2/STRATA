"""Backward-compatible alias shim forwarding to `drivers.python.security_policy`."""
from __future__ import annotations

import sys

try:
    from .drivers.python import security_policy as _impl
except (ImportError, ValueError):
    from drivers.python import security_policy as _impl

sys.modules[__name__] = _impl
