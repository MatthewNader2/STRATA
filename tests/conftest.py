"""Shared pytest configuration and deterministic session fixtures for STRATA."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
MEDIA_FIXTURES_DIR = ROOT_DIR / "benchmarks" / "fixtures" / "media"

for _p in (str(SRC_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# Spawned sandbox/zygote children resolve modules via the environment, not the parent's sys.path.
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(SRC_DIR), str(ROOT_DIR)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
)

from gevr_sandbox import GEVRSandbox  # noqa: E402
from strata_pipeline import StrataPipeline  # noqa: E402
from universe_db import ensure_universe_compiled, load_compiled_universe  # noqa: E402


@pytest.fixture(scope="session")
def compiled_universe():
    """Compile (if needed) and load the canonical SQLite v7 compiled universe."""
    db_path = ROOT_DIR / "modules" / "universe.db"
    ensure_universe_compiled(modules_dir=str(ROOT_DIR / "modules"), db_path=str(db_path))
    return load_compiled_universe(db_path)


@pytest.fixture(scope="session")
def sandbox():
    """Return a headless GEVRSandbox configured with tracked media fixtures."""
    return GEVRSandbox(
        default_timeout=30.0,
        allowed_capabilities=set(),
        asset_dirs=[MEDIA_FIXTURES_DIR],
    )


@pytest.fixture(scope="session")
def profile0_pipeline(compiled_universe, sandbox):
    """Return a pure-symbolic Profile 0 pipeline wired to the headless sandbox."""
    return StrataPipeline.from_compiled_universe(
        compiled_universe,
        sandbox_exec_fn=lambda code, **kw: sandbox.execute(code, **kw),
    )
