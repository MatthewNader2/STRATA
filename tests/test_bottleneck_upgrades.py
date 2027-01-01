"""Unit tests for the 6 bottleneck upgrades and dual-track Paper vs. Software attribution."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from config import settings
from drivers.python.bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex
from pipeline.residual_selector import ResidualCandidate, VerifiedResidualSelector
from process_telemetry import compute_run_summary
from strata_pipeline import StrataPipeline
from type_system import CarrierLattice


def test_preserve_raw_if_unmodified_keeps_comments_and_docstrings() -> None:
    idx = UniverseSignatureIndex.build([], ["python_core"])
    elab = BidirectionalElaborator(idx, coercion_graph=None, lattice=CarrierLattice())
    raw = (
        "```python\n"
        "def add_one(x):\n"
        '    """Add one carefully."""\n'
        "    # preserve this comment\n"
        "    return x + 1\n"
        "```"
    )
    res_raw = elab.elaborate_and_verify(
        raw,
        function_name="add_one",
        function_params=["x"],
        allow_external_open_world=True,
        preserve_raw_if_unmodified=True,
    )
    assert res_raw.ok
    assert "# preserve this comment" in res_raw.code
    assert '"""Add one carefully."""' in res_raw.code

    res_unp = elab.elaborate_and_verify(
        raw,
        function_name="add_one",
        function_params=["x"],
        allow_external_open_world=True,
        preserve_raw_if_unmodified=False,
    )
    assert res_unp.ok
    assert "# preserve this comment" not in res_unp.code


def test_residual_selector_edge_witness_and_resnet_dominance() -> None:
    c_id_pass = ResidualCandidate(
        code="def f(x): return x",
        source="identity_shortcut",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        examples_pass=True,
        witness_pass=True,
        edge_witness_pass=True,
        static_clean=True,
        mdl_cost=0.5,
    )
    c_res_tie = ResidualCandidate(
        code="def f(x): return x + 0",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        examples_pass=True,
        witness_pass=True,
        edge_witness_pass=True,
        static_clean=True,
        mdl_cost=0.1,
    )
    picked_tie = VerifiedResidualSelector.select_best([c_id_pass, c_res_tie], prefer_identity_on_tie=True)
    assert picked_tie is c_id_pass

    c_id_edge_fail = ResidualCandidate(
        code="def f(x): return 1 / x",
        source="identity_shortcut",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        examples_pass=True,
        witness_pass=True,
        edge_witness_pass=False,
        static_clean=True,
    )
    c_res_edge_ok = ResidualCandidate(
        code="def f(x): return 0 if x == 0 else 1 / x",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        examples_pass=True,
        witness_pass=True,
        edge_witness_pass=True,
        static_clean=True,
    )
    picked_upgrade = VerifiedResidualSelector.select_best(
        [c_id_edge_fail, c_res_edge_ok], prefer_identity_on_tie=True
    )
    assert picked_upgrade is c_res_edge_ok


def test_adaptive_aux_gating_uses_neutral_n_embd() -> None:
    def _small_gen(u, g=None, s=None, **kw):
        return ""

    _small_gen.supports_structured_aux_calls = True  # type: ignore[attr-defined]
    _small_gen._strata_n_embd = 1024  # type: ignore[attr-defined]

    def _large_gen(u, g=None, s=None, **kw):
        return ""

    _large_gen.supports_structured_aux_calls = True  # type: ignore[attr-defined]
    _large_gen._strata_n_embd = 3584  # type: ignore[attr-defined]

    prev_gate = settings.enable_adaptive_aux_gating
    prev_min = settings.aux_synthesis_min_n_embd
    try:
        settings.enable_adaptive_aux_gating = True
        settings.aux_synthesis_min_n_embd = 2048
        p_small = SimpleNamespace(generate_fn=_small_gen)
        assert StrataPipeline._should_run_aux_synthesis(p_small, None, "enable_behavioral_oracle", None) is None
        p_large = SimpleNamespace(generate_fn=_large_gen)
        assert StrataPipeline._should_run_aux_synthesis(p_large, None, "enable_behavioral_oracle", None) is _large_gen
    finally:
        settings.enable_adaptive_aux_gating = prev_gate
        settings.aux_synthesis_min_n_embd = prev_min


def test_compute_run_summary_paper_vs_software_breakdown() -> None:
    records = [
        {
            "task_id": "t_core",
            "passed": True,
            "acceptable": True,
            "status": "PASSED",
            "certificate_tier": "BOUNDARY_VERIFIED",
            "core_paper_passed": True,
            "upgrade_attribution": {"identity_shortcut_won": False, "best_of_k_selected_idx": 0},
            "security_blocked": False,
        },
        {
            "task_id": "t_id_rescue",
            "passed": True,
            "acceptable": True,
            "status": "PASSED",
            "certificate_tier": "BOUNDARY_VERIFIED",
            "core_paper_passed": False,
            "upgrade_attribution": {"identity_shortcut_won": True, "best_of_k_selected_idx": 0},
            "security_blocked": False,
        },
        {
            "task_id": "t_bok_rescue",
            "passed": True,
            "acceptable": True,
            "status": "PASSED",
            "certificate_tier": "BOUNDARY_VERIFIED",
            "core_paper_passed": False,
            "upgrade_attribution": {"identity_shortcut_won": False, "best_of_k_selected_idx": 2},
            "security_blocked": False,
        },
        {
            "task_id": "t_sec",
            "passed": False,
            "acceptable": False,
            "status": "SECURITY_VIOLATION",
            "refusal_kind": "SECURITY_VIOLATION",
            "certificate_tier": "REFUSED",
            "core_paper_passed": False,
            "upgrade_attribution": {},
            "security_blocked": True,
        },
        {
            "task_id": "t_deg",
            "passed": False,
            "acceptable": False,
            "status": "RUNTIME_ERROR",
            "certificate_tier": "BOUNDARY_VERIFIED",
            "core_paper_passed": True,
            "upgrade_attribution": {"identity_shortcut_won": True, "best_of_k_selected_idx": 0},
            "security_blocked": False,
        },
    ]
    summary = compute_run_summary(records, {}, 1.0)
    pv = summary["paper_vs_software_breakdown"]
    assert pv["core_paper_passed"] == 2
    assert pv["core_paper_pass_rate"] == 0.4
    assert pv["core_plus_identity_passed"] == 3
    assert pv["core_plus_identity_pass_rate"] == 0.6
    assert pv["full_upgraded_passed"] == 3
    assert pv["security_blocked_count"] == 1
    assert pv["safety_adjusted_denom"] == 4
    assert pv["safety_adjusted_pass_rate"] == 0.75
    assert pv["safety_adjusted_core_pass_rate"] == 0.5
    assert pv["rescued_by_identity_shortcut_ids"] == ["t_id_rescue"]
    assert pv["rescued_by_best_of_k_ids"] == ["t_bok_rescue"]
    assert pv["degraded_by_upgrade_ids"] == ["t_deg"]
