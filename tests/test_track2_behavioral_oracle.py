"""
tests/test_track2_behavioral_oracle.py — Micro-tests for Layer M (Metamorphic & Boundary Oracle).
"""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from behavioral_oracle import (
    BehavioralOracleSpec,
    MetamorphicRelation,
    OracleEvaluationResult,
    filter_behavioral_oracle,
    rank_candidates_with_oracle,
    synthesize_behavioral_oracle,
)
from config import settings
from contract_ir import FormalContractSpec, PostconditionClause
from strata_pipeline import StrataPipeline
from type_system import CarrierLattice


def _make_basic_lattice() -> CarrierLattice:
    return CarrierLattice(
        type_parents={"int": {"numeric"}, "float": {"numeric"}, "numeric": {"any"}, "list": {"any"}},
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


def test_anti_hallucination_gate_discards_contradicted_laws() -> None:
    # Hallucinated scaling_invariance on f(x) = x + 1 contradicted by doctests
    raw = BehavioralOracleSpec(
        relations=(
            MetamorphicRelation(kind="scaling_invariance", param_name="x", scale_factor=2.0),
            MetamorphicRelation(kind="monotonicity", param_name="x", shift_delta=1.0),
        ),
        provenance="slm_proposed",
    )
    # 1 single pair must NOT promote an SLM-proposed law to hard=True (prevents false promotion)
    filtered_one = filter_behavioral_oracle(
        raw,
        function_params=("x",),
        witness_io_samples=[({"x": 1}, 2), ({"x": 2}, 3)],
    )
    kinds = [r.kind for r in filtered_one.relations]
    assert "scaling_invariance" not in kinds
    assert "monotonicity" in kinds
    mono_one = next(r for r in filtered_one.relations if r.kind == "monotonicity")
    assert mono_one.hard is False
    assert any(reason == "contradicts_doctest_witness" for _, reason in filtered_one.rejected)

    # >= 2 corroborated witness pairs promote monotonicity to hard=True
    filtered = filter_behavioral_oracle(
        raw,
        function_params=("x",),
        witness_io_samples=[({"x": 1}, 2), ({"x": 2}, 3), ({"x": 3}, 4)],
    )
    mono = next(r for r in filtered.relations if r.kind == "monotonicity")
    assert mono.hard is True

    # Also test symbolic contract contradiction: result == x + 1 refutes scaling_invariance
    contract = FormalContractSpec(postconditions=(PostconditionClause("result == x + 1"),))
    filtered_sym = filter_behavioral_oracle(
        BehavioralOracleSpec(
            relations=(
                MetamorphicRelation(kind="scaling_invariance", param_name="x", scale_factor=2.0),
            ),
            provenance="slm_proposed",
        ),
        function_params=("x",),
        contract=contract,
    )
    assert not filtered_sym.relations
    assert any(reason == "contradicts_formal_contract" for _, reason in filtered_sym.rejected)


def test_oracle_synthesis_is_stub_safe_and_starts_soft() -> None:
    assert synthesize_behavioral_oracle("f(x)", generate_fn=None).is_empty()
    assert synthesize_behavioral_oracle("f(x)", generate_fn=lambda *_a, **_kw: "not json").is_empty()

    spec = synthesize_behavioral_oracle(
        "Compute average of xs",
        generate_fn=lambda *_a, **_kw: json.dumps({
            "relations": [{"kind": "permutation_invariance", "param_name": "xs", "hard": True}],
            "boundaries": [],
        }),
        function_name="avg",
        function_params=("xs",),
    )
    assert len(spec.relations) == 1
    assert spec.relations[0].hard is False  # Always starts soft until corroborated


def test_hard_corroborated_metamorphic_law_catches_bug_and_repairs() -> None:
    lat = _make_basic_lattice()
    # Doctest pairs (>=2 pairs) corroborate permutation_invariance -> promoted to hard=True!
    prompt = (
        "Return the mean of numeric list xs.\n"
        ">>> mean_val([1, 2, 3])\n"
        "2.0\n"
        ">>> mean_val([1, 3, 2])\n"
        "2.0\n"
        ">>> mean_val([1, 2, 3])\n"
        "2.0\n"
    )
    attempts: List[str] = []

    def _code_gen(user_msg: str, schema: Any, sys_msg: str = "", **kw: Any) -> str:
        attempts.append(user_msg)
        if len(attempts) == 1:
            # Sneaky bug: passes both doctests ([1,2,3] and [1,3,2] start with 1),
            # but fails permutation_invariance when reversed to [3,2,1]!
            return "```python\ndef mean_val(xs):\n    return 2.0 if xs[0] == 1 else float(xs[0])\n```"
        return "```python\ndef mean_val(xs):\n    return sum(xs) / len(xs)\n```"

    def _oracle_gen(_u: str, _s: Any, _sys: str = "", **_kw: Any) -> str:
        return json.dumps({
            "relations": [{"kind": "permutation_invariance", "param_name": "xs"}],
            "boundaries": [],
        })

    pipe = StrataPipeline(
        [],
        lat,
        has_llm=True,
        generate_fn=_code_gen,
        oracle_generate_fn=_oracle_gen,
        enable_dynamic_contract_synthesis=False,
        enable_behavioral_oracle=True,
        sandbox_exec_fn=_exec_capture,
        enable_bidirectional_elaboration=True,
        max_elaboration_repairs=2,
    )
    res = pipe.run(
        prompt,
        synthesis_mode="open_assisted",
        function_name="mean_val",
        function_params=("xs",),
        execute=False,
    )
    assert res.ok, res.error
    assert len(attempts) >= 2
    assert "Metamorphic behavioral oracle failed" in attempts[1]
    assert "sum(xs) / len(xs)" in res.code


def test_soft_law_best_of_k_ranking_and_no_false_refusal() -> None:
    lat = _make_basic_lattice()
    # Uncorroborated soft law: fails on candidate A, passes on candidate B.
    prev_bok = settings.elaboration_best_of_k
    try:
        # 1. With Best-of-K == 2, picks candidate B satisfying soft law.
        settings.elaboration_best_of_k = 2
        call_n = {"n": 0}

        def _code_gen_bok(_u: str, _s: Any, _sys: str = "", **_kw: Any) -> str:
            call_n["n"] += 1
            if call_n["n"] == 1:
                return "```python\ndef agg(xs):\n    return xs[0]\n```"
            return "```python\ndef agg(xs):\n    return sum(xs)\n```"

        def _oracle_gen(_u: str, _s: Any, _sys: str = "", **_kw: Any) -> str:
            return json.dumps({
                "relations": [{"kind": "permutation_invariance", "param_name": "xs"}],
                "boundaries": [],
            })

        pipe_bok = StrataPipeline(
            [],
            lat,
            has_llm=True,
            generate_fn=_code_gen_bok,
            oracle_generate_fn=_oracle_gen,
            enable_dynamic_contract_synthesis=False,
            enable_behavioral_oracle=True,
            sandbox_exec_fn=_exec_capture,
            enable_bidirectional_elaboration=True,
            max_elaboration_repairs=0,
        )
        res_bok = pipe_bok.run(
            "Aggregate list xs.",
            synthesis_mode="open_assisted",
            function_name="agg",
            function_params=("xs",),
            execute=False,
        )
        assert res_bok.ok, res_bok.error
        assert "sum(xs)" in res_bok.code

        # 2. With Best-of-K == 1, uncorroborated soft law failure does NOT cause false refusal.
        settings.elaboration_best_of_k = 1
        pipe_single = StrataPipeline(
            [],
            lat,
            has_llm=True,
            generate_fn=lambda *_a, **_kw: "```python\ndef agg(xs):\n    return xs[0]\n```",
            oracle_generate_fn=_oracle_gen,
            enable_dynamic_contract_synthesis=False,
            enable_behavioral_oracle=True,
            sandbox_exec_fn=_exec_capture,
            enable_bidirectional_elaboration=True,
            max_elaboration_repairs=0,
        )
        res_single = pipe_single.run(
            "Aggregate list xs.",
            synthesis_mode="open_assisted",
            function_name="agg",
            function_params=("xs",),
            execute=False,
        )
        assert res_single.ok, res_single.error
    finally:
        settings.elaboration_best_of_k = prev_bok


def test_rank_candidates_with_oracle_ordering() -> None:
    ranked = rank_candidates_with_oracle([
        ("hard_fail", OracleEvaluationResult(passed_hard=False, soft_passed=3, soft_total=3, score=1.0)),
        ("soft_0", OracleEvaluationResult(passed_hard=True, soft_passed=0, soft_total=2, score=0.0)),
        ("soft_2", OracleEvaluationResult(passed_hard=True, soft_passed=2, soft_total=2, score=1.0)),
    ])
    assert [name for name, _ in ranked] == ["soft_2", "soft_0", "hard_fail"]
