"""
src/drivers/__init__.py — Target-language LanguageDriver factory resolved from `LanguageSpec`.
"""
from __future__ import annotations

from typing import Any, Optional

try:
    from .base import ArtifactDriver, ElaborationOutcome, LanguageDriver
    from .declarative_driver import DeclarativeArtifactDriver
    from .external_driver import ExternalCommandDriver
    from ..language_backend import (
        active_language_context,
        get_active_language_backend,
        get_language_backend,
    )
except (ImportError, ValueError):
    from drivers.base import ArtifactDriver, ElaborationOutcome, LanguageDriver
    from drivers.declarative_driver import DeclarativeArtifactDriver
    from drivers.external_driver import ExternalCommandDriver
    from language_backend import (
        active_language_context,
        get_active_language_backend,
        get_language_backend,
    )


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
    art_kind = str(getattr(spec, "artifact_kind", "") or "").strip().lower()
    if drv_name == "declarative" or art_kind in ("declarative_tree", "protocol"):
        return DeclarativeArtifactDriver(spec)
    if drv_name == "python" or ast_be == "python_ast":
        try:
            from .python_driver import PythonLanguageDriver
        except (ImportError, ValueError):
            from drivers.python_driver import PythonLanguageDriver
        return PythonLanguageDriver(spec)

    return ExternalCommandDriver(spec)


__all__ = [
    "ArtifactDriver",
    "DeclarativeArtifactDriver",
    "ElaborationOutcome",
    "ExternalCommandDriver",
    "LanguageDriver",
    "active_language_context",
    "get_active_language_backend",
    "get_language_backend",
    "get_language_driver",
]
