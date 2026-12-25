"""
strata — Public package facade for STRATA (Symbolic Topological Routing Architecture for Typed Automata).
"""
from __future__ import annotations

from pathlib import Path
import sys

__version__ = "0.1.0-alpha"

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from src.certificates import (  # noqa: E402
    CERTIFICATE_SCHEMA_VERSION,
    CertificateVerificationResult,
    build_derivation_certificate,
    compute_universe_digest,
    verify_certificate,
)
from src.strata_pipeline import PipelineRunResult, StrataPipeline  # noqa: E402

__all__ = [
    "CERTIFICATE_SCHEMA_VERSION",
    "CertificateVerificationResult",
    "PipelineRunResult",
    "StrataPipeline",
    "__version__",
    "build_derivation_certificate",
    "compute_universe_digest",
    "verify_certificate",
]
