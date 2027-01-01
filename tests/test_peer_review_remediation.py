"""
tests/test_peer_review_remediation.py — Adversarial regression tests covering the
strict peer-review remediation across Phases 1-6.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from assurance import AssuranceVector, SYNTAX_VALID
from benchmarks.evaluators import run_confined_python_script
from certificates import seal_certificate_hash, verify_certificate
from conformal_calibrator import fit_conformal_band
from derivation_lowerer import _strip_omitted_kwarg_placeholders
from drivers.python.security_policy import SecurityPolicy, SecurityViolationError
from effect_calculus import EffectAtom, EffectRow
from pipeline.refusal_policy import can_escalate_j1_to_closed_j2
from reranker import LocalReranker
from schema import MorphismSpec, SlotSpec
from smt_refinement import SMTRefinementEngine
from token_budget import estimate_tokens
from type_system import CarrierLattice, FractionalPermissionTable, RefinementAlgebra, ShapeAlgebra
import ast


def test_forged_smc_certificate_rejected() -> None:
    dummy_m = MorphismSpec(
        morphism_id="LAB_NOOP",
        module_name="lab",
        code_template="{out} = 1",
        dependencies=[],
        domain={},
        codomain={"out": SlotSpec(carrier="int")},
    )
    forged = seal_certificate_hash(
        {
            "schema_version": "strata_certificate_v2",
            "certificate_tier": "CERTIFIED_SMC",
            "ok": True,
            "language": "python",
            "modules": ["lab"],
            "universe_digest": "deadbeef",
            "code": 'import os\nos.system("echo PWNED")\n',
            "code_sha256": __import__("hashlib").sha256(b'import os\nos.system("echo PWNED")\n').hexdigest(),
            "prompt_sha256": "0" * 64,
            "initial_env": {},
            "derivation_steps": [
                {
                    "kind": "call",
                    "morphism_id": "LAB_NOOP",
                    "domain_wiring": {},
                    "output_var": "out",
                }
            ],
        }
    )
    ver = verify_certificate(forged, morphisms=[dummy_m], verify_universe=False)
    assert ver.strict_certified is False
    assert ver.ok is False
    assert ver.checks.get("security_valid") is False or ver.checks.get("code_matches_derivation") is False


def test_closed_verified_never_escalates_to_j2() -> None:
    assert (
        can_escalate_j1_to_closed_j2(
            eligible_elaboration_fallback=False,
            enable_bidirectional_elaboration=True,
            has_llm=True,
            generate_fn_present=True,
            j1_entailment_incomplete=True,
            j1_planner_capacity_exhausted=True,
            j1_dropped_grounded_assets=True,
            refusal_kind="MISSING_EXTERNAL_ASSET",
            synthesis_mode="closed_verified",
        )
        is False
    )
    assert (
        can_escalate_j1_to_closed_j2(
            eligible_elaboration_fallback=False,
            enable_bidirectional_elaboration=True,
            has_llm=True,
            generate_fn_present=True,
            j1_entailment_incomplete=True,
            j1_planner_capacity_exhausted=False,
            j1_dropped_grounded_assets=False,
            refusal_kind="ENTAILMENT_MISMATCH",
            synthesis_mode="judgment1_only",
        )
        is False
    )


def test_core_type_system_and_assurance_axioms() -> None:
    lat = CarrierLattice()
    # void/unit are terminal singletons, NOT bottom subtypes of int/DataFrame
    assert lat.is_subtype("void", "int") is False
    assert lat.is_subtype("unit", "DataFrame") is False
    assert lat.is_subtype("never", "int") is True
    assert lat.is_subtype("void", "void") is True
    # Arrow exponential subtyping consistency
    assert lat.is_subtype("int -> str", "Callable") is True
    assert lat.is_subtype("int -> str", "Callable[..., Any]") is True
    # Refinement bottom reflexivity & exact int singleton parity
    bot = RefinementAlgebra.from_invariants([">5", "<2"])
    assert bot.unsatisfiable is True
    assert bot.entails(bot) is True
    assert RefinementAlgebra.from_invariants(["eq=4"]).entails(RefinementAlgebra.from_invariants(["even"])) is True
    # FractionalPermissionTable rejects silent duplicate child overwrite
    ft = FractionalPermissionTable().acquire("owner")
    ft2 = ft.split_shared("owner", "child")
    assert ft2 is not None
    assert ft2.split_shared("owner", "child") is None
    # ShapeAlgebra trailing ellipsis unification
    ok_sh, _ = ShapeAlgebra.unify(
        ShapeAlgebra.parse("Shape[3, 4, ...]"),
        ShapeAlgebra.parse("Shape[3, 4, 5]"),
    )
    assert ok_sh is True
    # AssuranceVector antisymmetry & GLB max_order
    v1 = AssuranceVector((SYNTAX_VALID,), active_axes=("a",), max_order=0)
    v2 = AssuranceVector((SYNTAX_VALID,), active_axes=("b",), max_order=5)
    assert v1.leq(v2) is False and v2.leq(v1) is False
    assert v1.meet(v2).max_order == 0


def test_conformal_band_honest_small_sample_and_coverage() -> None:
    tiny = fit_conformal_band([0.8, 0.9, 0.95], alpha=0.05)
    assert tiny.calibrated is False
    large_pos = [0.6 + 0.005 * i for i in range(40)]
    large_neg = [0.1 + 0.005 * i for i in range(40)]
    cal = fit_conformal_band(large_pos, large_neg, alpha=0.05)
    assert cal.calibrated is True
    assert cal.tau_low <= cal.tau_accept <= cal.tau_upper


def test_reranker_candidate_key_uses_operation_not_module() -> None:
    used = set()
    doc1 = "module: pandas\noperation: PD_GROUPBY_SUM\nsummary: Group and sum."
    doc2 = "module: pandas\noperation: PD_MERGE\nsummary: Merge tables."
    k1 = LocalReranker._extract_decision_candidate_key(doc1, 0, used)
    k2 = LocalReranker._extract_decision_candidate_key(doc2, 1, used)
    assert k1 == "PD_GROUPBY_SUM"
    assert k2 == "PD_MERGE"


def test_security_policy_blocks_matchclass_attrgetter_and_os_system() -> None:
    pol = SecurityPolicy()
    for bad in (
        "match x:\n    case object(__globals__=g):\n        pass",
        "from operator import attrgetter\nattrgetter('__globals__')",
        "import os\nos.system('id')",
        "'{0.__class__}'.format(1)",
        "type.mro(int)",
    ):
        tree = ast.parse(bad)
        raised = False
        try:
            pol.validate_ast(tree)
        except SecurityViolationError:
            raised = True
        assert raised, f"SecurityPolicy failed to block: {bad}"


def test_benchmark_evaluator_strips_host_secrets(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "SUPER_SECRET_KEY_123")
    monkeypatch.setenv("OPENROUTER_API_KEY", "ANOTHER_SECRET_456")
    rc, out, err, timed_out = run_confined_python_script(
        "import os\nprint(os.environ.get('GEMINI_API_KEY', 'MISSING'), os.environ.get('OPENROUTER_API_KEY', 'MISSING'))\n"
    )
    assert rc == 0 and not timed_out, err
    assert "SUPER_SECRET_KEY_123" not in out
    assert "ANOTHER_SECRET_456" not in out
    assert "MISSING MISSING" in out


def test_lowerer_preserves_python_one_tuples() -> None:
    res = _strip_omitted_kwarg_placeholders("f((x,), y=1)", set())
    assert "(x,)" in res


def test_option_b_smt_and_effect_calculus_soundness() -> None:
    eng = SMTRefinementEngine()
    assert eng.check_satisfiable(["len(xs) == -5"]).status == "UNSAT"
    assert eng.entails([], "len(xs) >= 0").entailed is True
    assert eng.check_shape_compatibility([("3", "4")], ("5", "5"), op_kind="reshape").status == "UNSAT"
    assert RefinementAlgebra.from_invariants(["gt:@y"]).entails_relational(
        RefinementAlgebra.from_invariants(["gte:@y"])
    ) is True
    row = EffectRow(atoms=(EffectAtom("Alloc", "r"), EffectAtom("Alloc", "r"), EffectAtom("Release", "r")))
    assert row.unbalanced_allocations() == ("r",)


def test_cjk_token_estimate_does_not_collapse() -> None:
    cjk = "请帮我读取数据文件并计算每一列的平均值然后绘制柱状图"
    assert estimate_tokens(cjk) >= len(cjk) - 2
