"""
src/drivers/__init__.py — Target-language LanguageDriver factory resolved from `LanguageSpec`.
"""
from __future__ import annotations

from typing import Any, Optional

try:
    from .base import ElaborationOutcome, LanguageDriver
    from .external_driver import ExternalCommandDriver
except (ImportError, ValueError):
    from drivers.base import ElaborationOutcome, LanguageDriver
    from drivers.external_driver import ExternalCommandDriver


def get_language_driver(spec: Optional[Any] = None) -> LanguageDriver:
    """
    Instantiate the LanguageDriver declared by a core module's `LanguageSpec`.
    Non-Python manifests (`rust`, `html`, `cpp`, etc.) resolve strictly to
    `ExternalCommandDriver` without importing Python AST/sandbox machinery.
    """
    if spec is None:
        try:
            from .python_driver import PythonLanguageDriver
        except (ImportError, ValueError):
            from drivers.python_driver import PythonLanguageDriver
        return PythonLanguageDriver(None)

    drv_name = str(getattr(spec, "driver", "") or "").strip().lower()
    ast_be = str(getattr(spec, "ast_backend", "") or "").strip().lower()
    if drv_name == "python" or ast_be == "python_ast":
        try:
            from .python_driver import PythonLanguageDriver
        except (ImportError, ValueError):
            from drivers.python_driver import PythonLanguageDriver
        return PythonLanguageDriver(spec)

    return ExternalCommandDriver(spec)


__all__ = [
    "ElaborationOutcome",
    "ExternalCommandDriver",
    "LanguageDriver",
    "get_language_driver",
]
