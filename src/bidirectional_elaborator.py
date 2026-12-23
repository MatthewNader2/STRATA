"""Backward-compatible alias shim forwarding to `drivers.python.bidirectional_elaborator`."""
from __future__ import annotations

import sys

try:
    from .drivers.python import bidirectional_elaborator as _impl
except (ImportError, ValueError):
    from drivers.python import bidirectional_elaborator as _impl

sys.modules[__name__] = _impl
