"""
src/telemetry_hooks.py — Structured degradation telemetry for non-fatal error paths.

Replaces silent `except Exception: pass` swallows across STRATA so optional-layer
fallbacks and degraded subsystems are always logged and recorded in certificates.
"""
from __future__ import annotations

import logging
import threading
from typing import List, Optional, Tuple


class DegradationTracker:
    """Thread-safe append-only deduplicated recorder for degraded subsystems."""

    def __init__(self, *, max_entries: int = 32) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: List[str] = []
        self._lock = threading.Lock()

    def record(self, component: str, exc: BaseException, detail: str = "") -> None:
        comp = str(component or "unknown").strip()
        exc_nm = type(exc).__name__
        msg = " ".join(str(detail or exc or "").split())[:120]
        entry = f"{comp}:{exc_nm}" + (f":{msg}" if msg else "")
        with self._lock:
            if entry not in self._entries and len(self._entries) < self._max_entries:
                self._entries.append(entry)

    def extend(self, items: Tuple[str, ...]) -> None:
        with self._lock:
            for item in items:
                s = str(item or "").strip()
                if s and s not in self._entries and len(self._entries) < self._max_entries:
                    self._entries.append(s)

    def as_tuple(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def log_swallowed_exception(
    logger: Optional[logging.Logger],
    component: str,
    exc: BaseException,
    *,
    tracker: Optional[DegradationTracker] = None,
    detail: str = "",
) -> None:
    """Log an exception at DEBUG level and record it into an optional DegradationTracker."""
    if logger is not None:
        if detail:
            logger.debug("[%s] %s (%s: %s)", component, detail, type(exc).__name__, exc)
        else:
            logger.debug("[%s] %s: %s", component, type(exc).__name__, exc)
    if tracker is not None:
        tracker.record(component, exc, detail=detail)


__all__ = ["DegradationTracker", "log_swallowed_exception"]
