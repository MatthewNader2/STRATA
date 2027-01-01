"""
tests/test_track2_smt_contracts.py — Micro-tests for Layer S (Dynamic Contracts & SMT Engine).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from contract_ir import (
    FormalContractSpec,
    FrameClause,
    PostconditionClause,
    ShapeContract,
    synthesize_formal_contract,
)
from drivers.python_driver import PythonLanguageDriver
from smt_refinement import SMTRefinementEngine
from strata_pipeline import StrataPipeline
from type_system import CarrierLattice, RefinementAlgebra


def _make_basic_lattice() -> CarrierLattice:
    return CarrierLattice(
        type_parents={"int": {"numeric"}, "float": {"numeric"}, "numeric": {"any"}, "list": {"any"}},
        state_parents={"ready": set()},
        top_types=["any"],
    )


def test_lra_relational_entailment_and_counterexample() -> None:
    eng = SMTRefinementEngine()

    # Valid multi-variable entailment: a + b == 1 & b >= 0 |= a <= 1
    v_ok = eng.entails(["a + b == 1", "b >= 0"], "a <= 1")
    assert v_ok.entailed is True, v_ok

    # Invalid entailment: a + b == 1 & b >= 0 |/= a < 0 (must produce concrete counterexample)
    v_bad = eng.entails(["a + b == 1", "b >= 0"], "a < 0")
    assert v_bad.entailed is False, v_bad
    assert v_bad.counterexample is not None
    assert v_bad.counterexample["a"] >= 0.0 - 1e-6

    # Strict vs non-strict boundary: x > 0 & x <= 0 is UNSAT
    v_strict = eng.check_satisfiable(["x > 0", "x <= 0"])
    assert v_strict.status == "UNSAT", v_strict

    # Tight non-strict inside strict check: 0 < x < 1 is SAT with midpoint witness
    v_open = eng.check_satisfiable(["x > 0", "x < 1"])
    assert v_open.status == "SAT", v_open
    assert v_open.model is not None
    assert 0.0 < v_open.model["x"] < 1.0


def test_refinement_algebra_relational_hook() -> None:
    src = RefinementAlgebra(lo=0.0, hi=1.0)
    tgt_ok = RefinementAlgebra(relational_predicates=("x >= 0",))
    tgt_bad = RefinementAlgebra(relational_predicates=("x > 2",))
    assert src.entails_relational(tgt_ok, var_name="x") is True
    assert src.entails_relational(tgt_bad, var_name="x") is False
    assert src.entails(tgt_ok) is True


def test_symbolic_shape_compatibility() -> None:
    eng = SMTRefinementEngine()

    assert eng.check_shape_compatibility([("N", "M")], ("N * M",), op_kind="reshape").status == "SAT"
    assert eng.check_shape_compatibility([("N", "M")], ("N + M",), op_kind="reshape").status == "UNSAT"

    # Batched N-D matmul: (B, N, D) @ (B, D, K) -> (B, N, K)
    assert (
        eng.check_shape_compatibility(
            [("B", "N", "D"), ("B", "D", "K")],
            ("B", "N", "K"),
            op_kind="matmul",
        ).status
        == "SAT"
    )
    assert (
        eng.check_shape_compatibility(
            [("B", "N", "D"), ("B", "K", "M")],
            ("B", "N", "M"),
            op_kind="matmul",
        ).status
        == "UNSAT"
    )

    # N-D broadcast
    assert (
        eng.check_shape_compatibility(
            [("N", "1", "C"), ("1", "H", "C")],
            ("N", "H", "C"),
            op_kind="broadcast",
        ).status
        == "SAT"
    )
    assert (
        eng.check_shape_compatibility(
            [("N", "2", "C"), ("1", "3", "C")],
            ("N", "3", "C"),
            op_kind="broadcast",
        ).status
        == "UNSAT"
    )


def test_unsound_spec_guard_discards_unsat_and_witness_contradictions() -> None:
    eng = SMTRefinementEngine()
    raw = FormalContractSpec(
        preconditions=(PostconditionClause("len(xs) >= 1"),),
        postconditions=(
            PostconditionClause("aux > 10"),
            PostconditionClause("aux < 5"),  # contradicts aux > 10
            PostconditionClause("result >= 0"),  # falsified by doctest sample (-3)
            PostconditionClause("len(result) == len(xs)"),  # valid relational clause
        ),
        frames=(FrameClause("xs", mode="unmodified"),),
        shape_contracts=(
            ShapeContract(input_shapes=(("x", ("N", "M")),), output_shape=("N * M",), op_kind="reshape"),
            ShapeContract(input_shapes=(("x", ("N", "M")),), output_shape=("N + M",), op_kind="reshape"),
        ),
        provenance="slm_contract",
    )
    filtered = eng.filter_sound_contract(
        raw,
        witness_io_samples=[({"xs": [1, 2, 3]}, -3)],
        result_var="result",
    )
    kept_exprs = [c.expr for c in filtered.postconditions]
    assert "result >= 0" not in kept_exprs
    assert "len(result) == len(xs)" in kept_exprs
    assert len(filtered.shape_contracts) == 1
    assert filtered.shape_contracts[0].output_shape == ("N * M",)
    reasons = {r[1] for r in filtered.rejected_clauses}
    assert "falsified_by_explicit_witness" in reasons
    assert "contradicts_prior_postcondition" in reasons
    assert any(r.startswith("unsat_shape:") for r in reasons)


def test_contract_synthesis_is_stub_safe() -> None:
    spec_none = synthesize_formal_contract("Sort xs", generate_fn=None)
    assert spec_none.is_empty()

    spec_code = synthesize_formal_contract(
        "Sort xs",
        generate_fn=lambda *_a, **_kw: "```python\ndef f(xs):\n    return sorted(xs)\n```",
    )
    assert spec_code.is_empty()

    spec_unrelated = synthesize_formal_contract(
        "Sort xs",
        generate_fn=lambda *_a, **_kw: json.dumps({"terms": []}),
    )
    assert spec_unrelated.is_empty()


def test_j2_frame_condition_catches_in_place_mutation_and_repairs() -> None:
    lat = _make_basic_lattice()
    drv = PythonLanguageDriver()

    # Verify doctest extraction works cleanly
    prompt = (
        "Return a sorted copy of xs without modifying xs.\n"
        ">>> sort_copy([3, 1, 2])\n"
        "[1, 2, 3]\n"
    )
    samples = drv.extract_doctest_io_samples(prompt, "sort_copy", ["xs"])
    assert samples == [({"xs": [3, 1, 2]}, [1, 2, 3])]

    attempts: List[str] = []

    def _code_gen(user_msg: str, schema: Any, sys_msg: str = "", **kw: Any) -> str:
        attempts.append(user_msg)
        if len(attempts) == 1:
            # Mutates xs in place! Passes doctest output equality, fails frame contract.
            return "```python\ndef sort_copy(xs):\n    xs.sort()\n    return xs\n```"
        return "```python\ndef sort_copy(xs):\n    return sorted(xs)\n```"

    def _contract_gen(_u: str, _s: Any, _sys: str = "", **_kw: Any) -> str:
        return json.dumps({
            "preconditions": [],
            "postconditions": ["len(result) == len(xs)"],
            "unmodified_inputs": ["xs"],
            "shape_equations": [],
        })

    def _sandbox(code: str, **kw: Any) -> Dict[str, Any]:
        ns: Dict[str, Any] = {}
        try:
            exec(code, ns)
            return {"success": True, "results": ns}
        except Exception as exc:
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"}

    pipe = StrataPipeline(
        [],
        lat,
        has_llm=True,
        generate_fn=_code_gen,
        contract_generate_fn=_contract_gen,
        enable_dynamic_contract_synthesis=True,
        enable_behavioral_oracle=False,
        sandbox_exec_fn=_sandbox,
        enable_bidirectional_elaboration=True,
        max_elaboration_repairs=2,
    )
    res = pipe.run(
        prompt,
        synthesis_mode="open_assisted",
        function_name="sort_copy",
        function_params=("xs",),
        execute=False,
    )
    assert res.ok, res.error
    assert len(attempts) >= 2
    assert "Contract frame violation" in attempts[1]
    assert "sorted(xs)" in res.code
