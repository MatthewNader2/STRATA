"""
tests/test_track2_micro_universe.py — Micro-tests for Layer U (Live Contract-Probed Micro-Universe).
"""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivers.python_driver import PythonLanguageDriver
from micro_universe import (
    SESSION_PROVENANCE_TAG,
    merge_session_overlay,
    probe_and_synthesize_micro_universe,
)
from strata_pipeline import StrataPipeline
from type_system import CarrierLattice


def _make_basic_lattice() -> CarrierLattice:
    return CarrierLattice(
        type_parents={
            "int": {"numeric"},
            "float": {"numeric"},
            "numeric": {"any"},
            "str": {"any"},
            "list": {"any"},
        },
        state_parents={"ready": set()},
        top_types=["any"],
    )


def _exec_capture(code: str, **kw: Any) -> Dict[str, Any]:
    buf = io.StringIO()
    ns: Dict[str, Any] = {}
    try:
        with redirect_stdout(buf):
            exec(code, ns)
        return {"success": True, "results": ns, "stdout": buf.getvalue()}
    except Exception as exc:
        return {"success": False, "error": f"{type(exc).__name__}: {exc}", "stdout": buf.getvalue()}


def test_micro_universe_admits_verified_local_helper_without_mutating_base() -> None:
    lat = _make_basic_lattice()
    drv = PythonLanguageDriver()
    src = (
        "def scale_and_sum(xs, factor=2):\n"
        "    \"\"\"Scale elements by factor and return their sum.\"\"\"\n"
        "    return sum(x * factor for x in xs)\n"
    )
    overlay = probe_and_synthesize_micro_universe(
        driver=drv,
        lattice=lat,
        context_code=src,
        sandbox_exec_fn=_exec_capture,
    )
    assert not overlay.is_empty(), overlay.rejected_symbols
    assert overlay.provenance == SESSION_PROVENANCE_TAG
    morph = overlay.morphisms[0]
    assert morph.provenance == SESSION_PROVENANCE_TAG
    assert morph.codomain["result"].carrier == "int"
    assert morph.mutation_type == "pure"

    base: list = []
    merged = merge_session_overlay(base, overlay)
    assert len(base) == 0
    assert len(merged) == 1


def test_micro_universe_rejects_lying_return_carrier_and_purity_claims() -> None:
    lat = _make_basic_lattice()
    drv = PythonLanguageDriver()

    # 1. Lying return_carrier: function returns int, SLM claims str
    src_pure = "def add_one(x: int):\n    return x + 1\n"
    overlay_bad_ret = probe_and_synthesize_micro_universe(
        driver=drv,
        lattice=lat,
        context_code=src_pure,
        generate_fn=lambda *_a, **_kw: json.dumps({
            "return_carrier": "str",
            "mutation_type": "pure",
            "effect_rows": [],
            "docstring": "Returns string.",
        }),
        sandbox_exec_fn=_exec_capture,
    )
    assert overlay_bad_ret.is_empty()
    assert any("lying_return_carrier" in r for _, r in overlay_bad_ret.rejected_symbols)

    # 2. Lying purity claim: function mutates xs in place, SLM claims pure
    src_mut = "def bad_append(xs: list):\n    xs.append(99)\n    return len(xs)\n"
    overlay_bad_pure = probe_and_synthesize_micro_universe(
        driver=drv,
        lattice=lat,
        context_code=src_mut,
        generate_fn=lambda *_a, **_kw: json.dumps({
            "return_carrier": "int",
            "mutation_type": "pure",
            "effect_rows": [],
            "docstring": "Pure length.",
        }),
        sandbox_exec_fn=_exec_capture,
    )
    assert overlay_bad_pure.is_empty()
    assert any("lying_purity_claim" in r for _, r in overlay_bad_pure.rejected_symbols)

    # 3. Honest mutation claim succeeds and marks borrow_mut + Write(xs)
    overlay_honest = probe_and_synthesize_micro_universe(
        driver=drv,
        lattice=lat,
        context_code=src_mut,
        generate_fn=lambda *_a, **_kw: json.dumps({
            "return_carrier": "int",
            "mutation_type": "mutating",
            "effect_rows": [],
            "docstring": "Mutates xs and returns length.",
        }),
        sandbox_exec_fn=_exec_capture,
    )
    assert len(overlay_honest.morphisms) == 1
    m = overlay_honest.morphisms[0]
    assert m.mutation_type == "mutating"
    assert m.domain["xs"].resource_mode == "borrow_mut"
    assert "Write(xs)" in m.effect_rows


def test_micro_universe_off_by_default_in_closed_verified_mode() -> None:
    lat = _make_basic_lattice()
    pipe = StrataPipeline([], lat, sandbox_exec_fn=_exec_capture)
    src = "def helper(x: int):\n    return x * 2\n"
    ov_closed = pipe.inject_micro_universe(
        context_code=src,
        synthesis_mode="closed_verified",
    )
    assert ov_closed.is_empty()
