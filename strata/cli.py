"""strata.cli — Public CLI entry point forwarding to src.cli."""
from __future__ import annotations

from src.cli import build_parser, main

__all__ = ["build_parser", "main"]
