"""
tests/test_track1_structured_exceptions_and_witnesses.py — Micro-tests for Track 1 Phase 1.3:
Structured Sandbox Exception Taxonomy & Constraint-Driven Witness Synthesis.
"""
from __future__ import annotations

import errno
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivers.python.gevr_sandbox import GEVRSandbox
from drivers.python_driver import PythonLanguageDriver
from hole_synthesizer import _extract_prompt_small_ints
from type_system import RefinementAlgebra
from witness_synthesizer import synthesize_value_from_refinement


def test_gevr_sandbox_emits_structured_exception_meta() -> None:
    sb = GEVRSandbox(default_timeout=5.0)

    r_name = sb.execute("z = unknown_var_xyz + 1")
    assert not r_name["success"]
    meta_n = r_name["exception_meta"]
    assert meta_n["type_name"] == "NameError"
    assert "NameError" in meta_n["mro"]
    assert meta_n["origin_frame"] == "user_code"
    assert meta_n["is_security_policy"] is False

    r_binop = sb.execute("z = 'abc' + 123")
    assert not r_binop["success"]
    meta_b = r_binop["exception_meta"]
    assert meta_b["type_name"] == "TypeError"
    assert meta_b["origin_frame"] == "user_code"
    assert meta_b["ast_node_kind"] == "BinOp"

    r_call = sb.execute("def f(a):\n    return a\nz = f(bad_kw=1)")
    assert not r_call["success"]
    meta_c = r_call["exception_meta"]
    assert meta_c["type_name"] == "TypeError"
    assert meta_c["origin_frame"] == "user_code"
    assert meta_c["ast_node_kind"] == "Call"
    assert meta_c["call_signature_valid"] is False

    r_len = sb.execute("z = len(1.0)")
    assert not r_len["success"]
    meta_l = r_len["exception_meta"]
    assert meta_l["type_name"] == "TypeError"
    assert meta_l["origin_frame"] == "user_code"
    assert meta_l["ast_node_kind"] == "Call"
    assert meta_l["call_signature_valid"] is True

    r_fnf = sb.execute("open('nonexistent_file_strata_12345.bin', 'r')")
    assert not r_fnf["success"]
    meta_f = r_fnf["exception_meta"]
    assert meta_f["is_security_policy"] is True or meta_f["errno"] == errno.ENOENT
    assert r_fnf["extrinsic"] or meta_f["is_security_policy"]


def test_classify_witness_failure_is_message_independent() -> None:
    drv = PythonLanguageDriver()

    # Security policy denial with empty / non-English message
    inapp_sec, reason_sec = drv.classify_witness_failure(
        {
            "error": "",
            "error_kind": "security",
            "exception_meta": {
                "type_name": "SecurityViolationError",
                "mro": ["SecurityViolationError", "Exception", "BaseException"],
                "origin_frame": "harness",
                "ast_node_kind": None,
                "is_security_policy": True,
                "errno": None,
            },
        },
        is_synthetic_witness=False,
    )
    assert inapp_sec and reason_sec == "WITNESS_INAPPLICABLE"

    # Missing file via errno.ENOENT with localized message
    inapp_os, reason_os = drv.classify_witness_failure(
        {
            "error": "ファイルが見つかりません",
            "error_kind": "runtime",
            "exception_meta": {
                "type_name": "FileNotFoundError",
                "mro": ["FileNotFoundError", "OSError", "Exception", "BaseException"],
                "origin_frame": "user_code",
                "ast_node_kind": "Call",
                "is_security_policy": False,
                "errno": errno.ENOENT,
            },
        },
        is_synthetic_witness=False,
    )
    assert inapp_os and reason_os == "WITNESS_INAPPLICABLE"

    # Synthetic TypeError on Call in user_code -> REAL bug (even with empty message)
    real_call, _ = drv.classify_witness_failure(
        {
            "error": "",
            "error_kind": "runtime",
            "exception_meta": {
                "type_name": "TypeError",
                "mro": ["TypeError", "Exception", "BaseException"],
                "origin_frame": "user_code",
                "ast_node_kind": "Call",
                "is_security_policy": False,
                "errno": None,
            },
        },
        is_synthetic_witness=True,
    )
    assert not real_call

    # Synthetic TypeError on BinOp / Subscript / external_lib -> WITNESS_INAPPLICABLE
    for frame, kind in (("user_code", "BinOp"), ("user_code", "Subscript"), ("external_lib", "Call")):
        inapp_t, reason_t = drv.classify_witness_failure(
            {
                "error": "Fehler im Typ",
                "error_kind": "runtime",
                "exception_meta": {
                    "type_name": "TypeError",
                    "mro": ["TypeError", "Exception", "BaseException"],
                    "origin_frame": frame,
                    "ast_node_kind": kind,
                    "is_security_policy": False,
                    "errno": None,
                },
            },
            is_synthetic_witness=True,
        )
        assert inapp_t and reason_t == "WITNESS_INAPPLICABLE"

    # LookupError subclass (KeyError) on synthetic witness -> WITNESS_INAPPLICABLE
    inapp_k, reason_k = drv.classify_witness_failure(
        {
            "error": "clé absente",
            "error_kind": "runtime",
            "exception_meta": {
                "type_name": "KeyError",
                "mro": ["KeyError", "LookupError", "Exception", "BaseException"],
                "origin_frame": "user_code",
                "ast_node_kind": "Subscript",
                "is_security_policy": False,
                "errno": None,
            },
        },
        is_synthetic_witness=True,
    )
    assert inapp_k and reason_k == "WITNESS_INAPPLICABLE"


def test_constraint_driven_witness_synthesis_satisfies_refinements() -> None:
    v_gt100 = synthesize_value_from_refinement("int", RefinementAlgebra.from_invariants(["> 100"]))
    assert isinstance(v_gt100, int) and v_gt100 > 100

    v_even = synthesize_value_from_refinement("int", RefinementAlgebra.from_invariants([">= 10", "even"]))
    assert isinstance(v_even, int) and v_even >= 10 and v_even % 2 == 0

    v_prob = synthesize_value_from_refinement("float", RefinementAlgebra.from_invariants(["> 0", "< 1"]))
    assert isinstance(v_prob, float) and 0.0 < v_prob < 1.0

    v_list4 = synthesize_value_from_refinement("List[int]", RefinementAlgebra.from_invariants(["len_min=4"]))
    assert isinstance(v_list4, list) and len(v_list4) >= 4 and all(isinstance(x, int) for x in v_list4)

    v_nested = synthesize_value_from_refinement("Dict[str, List[int]]")
    assert isinstance(v_nested, dict) and v_nested
    for k, val in v_nested.items():
        assert isinstance(k, str)
        assert isinstance(val, list) and all(isinstance(x, int) for x in val)

    v_cols = synthesize_value_from_refinement("dict", properties={"columns": ["alpha", "beta"]})
    assert isinstance(v_cols, dict) and set(v_cols.keys()) == {"alpha", "beta"}


def test_hole_synthesizer_extracts_large_prompt_integers() -> None:
    vals = _extract_prompt_small_ints("compute threshold at 100, 250, -42, 7, 9, and 1000")
    assert 100 in vals and 250 in vals and -42 in vals and 1000 in vals
    assert len(vals) == 6
