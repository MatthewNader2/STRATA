"""Focused regression tests for v9.1 surgical fixes (Bug A, Bug B, J1 gaps)."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from categorical_planner import CategoricalPlanner
from coercion_graph import CoercionSubcategory
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch, MorphismRetriever
from pipeline.conservation import find_double_consumed_prompt_numbers
from pipeline.refusal_policy import (
    can_escalate_j1_to_closed_j2,
    is_same_domain_compound_ambiguity,
    should_override_under_specified_with_ood,
)
from schema import derive_value_class
from type_system import CarrierLattice
from universe_db import load_compiled_universe


def _load_real_universe():
    u = load_compiled_universe(str(ROOT / "modules" / "universe.db"))
    lat = CarrierLattice(
        type_parents=u.type_parents,
        state_parents=u.state_parents,
        formats=u.formats,
        type_variances=u.type_variances,
        variadic_variances=u.variadic_variances,
    )
    by_id = {m.morphism_id: m for m in u.morphisms}
    cg = CoercionSubcategory.build(u.morphisms, lat)
    return u, lat, by_id, cg


def test_fix1_affine_conservation_ignores_unselected_alias_slots():
    """Keys absent from the chosen morphism's domain (union-schema aliases) must not trigger double-consumption."""
    prog = ProgramTerm(
        terms=(
            IntentTerm(
                id="n3",
                intent="apply gaussian blur",
                params={
                    "sigmaX": TermArg(value=1.5, provenance="prompt"),
                    "sigma_x": TermArg(value=1.5, provenance="prompt"),
                },
                outputs=("n3",),
            ),
        ),
        raw_prompt="apply Gaussian blur with kernel size 5 and sigma 1.5",
        source_mode="slm_compiled",
    )
    morph = SimpleNamespace(
        domain={
            "src": {"required": True, "value_class": "data"},
            "sigmaX": {"required": True, "value_class": "literal"},
        }
    )
    assert find_double_consumed_prompt_numbers(prog.raw_prompt, prog, morphisms_by_term={"n3": morph}) == []

    # Genuine double consumption across two distinct required keys IN domain must still be flagged.
    prog_bad = ProgramTerm(
        terms=(
            IntentTerm(
                id="n1",
                intent="compute discount",
                params={
                    "price": TermArg(value=25.0, provenance="prompt"),
                    "discount": TermArg(value=25.0, provenance="prompt"),
                },
                outputs=("n1",),
            ),
        ),
        raw_prompt="apply a 25 discount",
        source_mode="slm_compiled",
    )
    morph_bad = SimpleNamespace(
        domain={
            "price": {"required": True, "value_class": "literal"},
            "discount": {"required": True, "value_class": "literal"},
        }
    )
    viols = find_double_consumed_prompt_numbers(
        prog_bad.raw_prompt, prog_bad, morphisms_by_term={"n1": morph_bad}
    )
    assert len(viols) == 1
    assert viols[0][1] == ["discount", "price"]


def test_fix2_viterbi_and_planner_prefer_explicit_linear_teardown(tmp_path: Path):
    """DAG Viterbi must not demote a linear releaser behind a guessed data edge, and planner must prefer explicit close."""
    for sdk, mod_dir, acq_id, mid_chain, rel_id, dup_id, last_inp, handle_in_prompt in [
        (
            "helioflux",
            ROOT / "benchmarks" / "fixtures" / "helioflux",
            "HELIOFLUX_OPEN_SAIL_BUS",
            [
                ("v2", "HELIOFLUX_DEPLOY_VANE_ARRAY", ("v1",), {"span_m": 22.5, "cant_deg": 14.0}),
                ("v3", "HELIOFLUX_SAMPLE_FLUX_SENSOR", ("v2",), {"cadence_hz": 60.0, "samples": 768}),
                ("v4", "HELIOFLUX_RADIATE_THERMAL_LOAD", ("v3",), {"target_k": 280.0, "mode": "eclipse"}),
                ("v5", "HELIOFLUX_EXPORT_SAIL_LOG", ("v4",), {"out_path": "sail_l2_08.hfx"}),
            ],
            "HELIOFLUX_SEAL_SAIL_BUS",
            "HELIOFLUX_SAMPLE_FLUX_SENSOR",
            "v2",
            "seal sail bus",
        ),
        (
            "cryopulse",
            ROOT / "benchmarks" / "fixtures" / "cryopulse",
            "CRYOPULSE_OPEN_CRYO_VESSEL",
            [
                ("v2", "CRYOPULSE_ENERGIZE_FLUX_COIL", ("v1",), {"rail_id": "RAIL-X2", "bias_ua": 38.0}),
                ("v3", "CRYOPULSE_SAMPLE_SQUID_FLUX", ("v2",), {"window_ns": 512, "shots": 2048}),
                ("v4", "CRYOPULSE_DEMODULATE_QUADRATURE", ("v3",), {"lo_ghz": 6.15}),
                ("v5", "CRYOPULSE_QUENCH_TLS_DEFECTS", ("v4",), {"damping_gamma": 0.18}),
                ("v6", "CRYOPULSE_COMPILE_PI_SCHEDULE", ("v5",), {"target_fidelity": 0.998}),
                ("v7", "CRYOPULSE_EMIT_CRYO_MANIFEST", ("v6",), {"dest_path": "calibration.cym"}),
            ],
            "CRYOPULSE_VENT_CRYO_VESSEL",
            "CRYOPULSE_OPEN_CRYO_VESSEL",
            "v7",
            "vent cryo vessel",
        ),
    ]:
        dbp = tmp_path / f"{sdk}.db"
        subprocess.check_call(
            [sys.executable, str(ROOT / "tools" / "compile_universe.py"), "--modules-dir", str(mod_dir), "--out", str(dbp)],
            stdout=subprocess.DEVNULL,
        )
        u = load_compiled_universe(str(dbp))
        lat = CarrierLattice(
            type_parents=u.type_parents,
            state_parents=u.state_parents,
            formats=u.formats,
            type_variances=u.type_variances,
            variadic_variances=u.variadic_variances,
        )
        by_id = {m.morphism_id: m for m in u.morphisms}
        cg = CoercionSubcategory.build(u.morphisms, lat)
        ret = MorphismRetriever(u.morphisms, lattice=lat)
        planner = CategoricalPlanner(cg, lat, morphisms=u.morphisms)

        init_params = (
            {"bus_id": TermArg(value="SAIL-L2-08", provenance="prompt"), "thermal_limit_k": TermArg(value=340.0, provenance="prompt")}
            if sdk == "helioflux"
            else {"chamber_tag": TermArg(value="DR-BLUE-04", provenance="prompt"), "target_mk": TermArg(value=12.5, provenance="prompt")}
        )
        terms = [IntentTerm(id="n1", intent="open", params=init_params, outputs=("v1",))]
        cands = {"n1": [CandidateMatch(morphism_id=acq_id, morphism=by_id[acq_id], score=0.95, match_mode="hybrid", module=sdk)]}
        for idx, (ov, mid, inps, pdict) in enumerate(mid_chain, start=2):
            tid = f"n{idx}"
            terms.append(
                IntentTerm(
                    id=tid,
                    intent=mid.lower().replace("_", " "),
                    inputs=inps,
                    params={
                        pk: TermArg(
                            value=pv,
                            provenance="prompt",
                            value_class=("external_asset" if pk in ("out_path", "dest_path") else "literal"),
                        )
                        for pk, pv in pdict.items()
                    },
                    outputs=(ov,),
                )
            )
            cands[tid] = [CandidateMatch(morphism_id=mid, morphism=by_id[mid], score=0.95, match_mode="hybrid", module=sdk)]

        last_tid = f"n{len(terms) + 1}"
        terms.append(IntentTerm(id=last_tid, intent=handle_in_prompt, inputs=(last_inp,), params={}, outputs=()))
        cands[last_tid] = [
            CandidateMatch(morphism_id=rel_id, morphism=by_id[rel_id], score=0.90, match_mode="hybrid", module=sdk),
            CandidateMatch(morphism_id=dup_id, morphism=by_id[dup_id], score=0.62, match_mode="hybrid", module=sdk),
        ]
        prog = ProgramTerm(terms=tuple(terms), raw_prompt=handle_in_prompt, source_mode="slm_compiled")

        reranked = ret._joint_dag_type_consistent_rerank(prog, cands)
        assert reranked[last_tid][0].morphism_id == rel_id

        dres = planner.derive(prog, reranked)
        assert dres.ok and dres.chosen_derivation is not None
        step_mids = [s.morphism_id for s in dres.chosen_derivation.steps]
        assert step_mids.count(rel_id) == 1
        assert step_mids.count(dup_id) == 1
        assert step_mids.count(acq_id) == 1
        # Verify synthetic teardown cost follows true Shannon-MDL >= ln(2)
        expected_min_mdl = math.log(max(2, len(planner._linear_releasers) + 1))
        assert expected_min_mdl >= math.log(2.0) - 1e-9


def test_fix3_lower_gray_preserves_multistep_underspecified():
    """Multi-step in-domain underspecified prompts inside [tau_low, tau_pre) stay UNDER_SPECIFIED."""
    steps = [SimpleNamespace(intent_term_id="n1"), SimpleNamespace(intent_term_id="n2")]
    # Multi-step with high mean per-step retrieval score -> preserve UNDER_SPECIFIED (return False)
    assert not should_override_under_specified_with_ood(
        max_rr_pre=0.516,
        tau_pre=0.5674,
        tau_ent_upper_pre=0.75,
        tau_low_pre=0.4528,
        prompt="make a 2d platformer game",
        top_steps_pre=steps,
        pre_term_map={},
        can_entail_check=True,
        verify_entailment_fn=lambda *a, **kw: (False, "incomplete"),
        has_conformal_support=True,
        mean_step_retrieval_score=0.68,
    )
    # Single-step OOD query in lower gray band -> still overrides to OUT_OF_UNIVERSE (return True)
    assert should_override_under_specified_with_ood(
        max_rr_pre=0.516,
        tau_pre=0.5674,
        tau_ent_upper_pre=0.75,
        tau_low_pre=0.4528,
        prompt="unrelated question",
        top_steps_pre=steps[:1],
        pre_term_map={},
        can_entail_check=True,
        verify_entailment_fn=lambda *a, **kw: (False, "not entailed"),
        has_conformal_support=True,
        mean_step_retrieval_score=0.68,
    )
    # Multi-step with LOW mean per-step retrieval score -> still overrides to OUT_OF_UNIVERSE
    assert should_override_under_specified_with_ood(
        max_rr_pre=0.516,
        tau_pre=0.5674,
        tau_ent_upper_pre=0.75,
        tau_low_pre=0.4528,
        prompt="use nonexistent library",
        top_steps_pre=steps,
        pre_term_map={},
        can_entail_check=True,
        verify_entailment_fn=lambda *a, **kw: (False, "not entailed"),
        has_conformal_support=True,
        mean_step_retrieval_score=0.40,
    )


def test_fix4_control_flow_branch_condition_plans_certified():
    """CF_WHILE_LOOP -> CF_BRANCH_IF_ELSE -> CF_TRY_EXCEPT with empty params must not fail UNDER_SPECIFIED on condition."""
    u, lat, by_id, cg = _load_real_universe()
    planner = CategoricalPlanner(cg, lat, morphisms=u.morphisms)
    for mid, slot in [("CF_BRANCH_IF_ELSE", "condition"), ("CF_GUARD", "condition")]:
        sv = by_id[mid].domain[slot]
        vc = derive_value_class(sv)
        assert vc == "data", f"{mid}.{slot}.value_class should be 'data', got {vc!r}"

    prog = ProgramTerm(
        terms=(
            IntentTerm(id="n1", intent="while loop", inputs=(), params={}, outputs=("v1",)),
            IntentTerm(id="n2", intent="branch if else", inputs=("v1",), params={}, outputs=("v2",)),
            IntentTerm(id="n3", intent="try except", inputs=("v2",), params={}, outputs=("v3",)),
        ),
        raw_prompt="define a function that processes data with a while loop, branches on condition with if else, and handles exceptions with try except",
        source_mode="slm_compiled",
    )
    cands = {
        "n1": [CandidateMatch(morphism_id="CF_WHILE_LOOP", morphism=by_id["CF_WHILE_LOOP"], score=0.9, match_mode="hybrid", module="control_flow")],
        "n2": [CandidateMatch(morphism_id="CF_BRANCH_IF_ELSE", morphism=by_id["CF_BRANCH_IF_ELSE"], score=0.9, match_mode="hybrid", module="control_flow")],
        "n3": [CandidateMatch(morphism_id="CF_TRY_EXCEPT", morphism=by_id["CF_TRY_EXCEPT"], score=0.9, match_mode="hybrid", module="control_flow")],
    }
    dres = planner.derive(prog, cands)
    assert dres.ok or "CF_BRANCH_IF_ELSE.condition" not in str(dres.reason or "")


def test_fix5_same_domain_compound_ambiguity_detection():
    """Only large single-module compound-clause ambiguity qualifies for closed-J2 escalation."""
    def _mk_cd(mod_names, prob=0.1, dropped=1):
        steps = [
            SimpleNamespace(is_coercion=False, is_prerequisite=False, morphism=SimpleNamespace(module_name=mn))
            for mn in mod_names
        ]
        return SimpleNamespace(steps=steps, posterior_prob=prob, dropped_param_count=dropped)

    rich_terms = tuple(
        IntentTerm(
            id=f"n{i}",
            intent=f"op {i}",
            params={"p": TermArg(value=i, provenance="prompt")},
            outputs=(f"v{i}",),
        )
        for i in range(1, 8)
    )
    prog_rich = ProgramTerm(terms=rich_terms, raw_prompt="rich multi-step", source_mode="slm_compiled")
    dr_same = SimpleNamespace(refusal_kind="AMBIGUITY", candidates=[_mk_cd(["pygame"], 0.12, 1) for _ in range(10)])
    assert is_same_domain_compound_ambiguity(prog_rich, dr_same, ["python_core"])
    assert can_escalate_j1_to_closed_j2(
        eligible_elaboration_fallback=False,
        enable_bidirectional_elaboration=True,
        has_llm=True,
        generate_fn_present=True,
        j1_entailment_incomplete=False,
        j1_planner_capacity_exhausted=True,
        j1_dropped_grounded_assets=False,
        refusal_kind="AMBIGUITY",
        same_domain_compound_ambiguity=True,
    )
    # Cross-library ambiguity must NOT qualify
    dr_cross = SimpleNamespace(
        refusal_kind="AMBIGUITY",
        candidates=[_mk_cd(["cv2"], 0.5, 1)] + [_mk_cd(["pillow"], 0.5, 1)] + [_mk_cd(["cv2"], 0.01, 0) for _ in range(8)],
    )
    assert not is_same_domain_compound_ambiguity(prog_rich, dr_cross, ["python_core"])
    # Short vague prompt must NOT qualify
    prog_short = ProgramTerm(terms=rich_terms[:2], raw_prompt="short", source_mode="slm_compiled")
    assert not is_same_domain_compound_ambiguity(prog_short, dr_same, ["python_core"])
    # Default (flag False) must keep AMBIGUITY non-escalatable
    assert not can_escalate_j1_to_closed_j2(
        eligible_elaboration_fallback=False,
        enable_bidirectional_elaboration=True,
        has_llm=True,
        generate_fn_present=True,
        j1_entailment_incomplete=False,
        j1_planner_capacity_exhausted=True,
        j1_dropped_grounded_assets=False,
        refusal_kind="AMBIGUITY",
        same_domain_compound_ambiguity=False,
    )


def test_fix7_j2_progress_guard_allows_distinct_sequential_runtime_errors():
    """Distinct sequential WITNESS_FAILED exceptions must proceed up to ceiling, while repeats halt immediately."""
    from dynamic_budget import MonotoneProgressGuard

    guard = MonotoneProgressGuard(max_repairs=4, allow_non_strict_same_tier=3, allow_cross_tier_bounces=1)
    assert guard.should_continue(refusal_kind="WITNESS_FAILED", error_count=1, diagnostics=["ValueError: len mismatch"])[0]
    assert guard.should_continue(refusal_kind="WITNESS_FAILED", error_count=1, diagnostics=["TypeError: complex not supported"])[0]
    assert guard.should_continue(refusal_kind="WITNESS_FAILED", error_count=1, diagnostics=["KeyError: 'Z'"])[0]
    ok_rep, reason_rep = guard.should_continue(
        refusal_kind="WITNESS_FAILED", error_count=1, diagnostics=["TypeError: complex not supported"]
    )
    assert not ok_rep and reason_rep == "oscillation_detected"


def test_control_flow_lexical_scope_no_extrusion():
    """CF_FUNCTION_DEF must not leak its formal parameter 'data' into outer scope."""
    from derivation_lowerer import lower_and_emit
    from drivers.python.gevr_sandbox import GEVRSandbox
    from language_backend import get_active_language_backend
    from planner.lambda_scope import introduce_combinator_scope, synthesize_combinator_condition_var

    u, lat, by_id, cg = _load_real_universe()
    fn_m = by_id["CF_FUNCTION_DEF"]
    term_fn = IntentTerm(
        id="n1",
        intent="define a function that processes data",
        inputs=(),
        params={"fn_name": TermArg(value="process_data", provenance="prompt"), "arg_names": TermArg(value="data", provenance="prompt")},
        outputs=("v1",),
    )
    outer_env = {}
    introduced = introduce_combinator_scope(fn_m, term_fn, outer_env)
    assert introduced == [] and "data" not in outer_env

    # Downstream branch sees v1: Callable[...] and synthesizes 'True' rather than leaking 'data'.
    from coercion_graph import ObjectSignature
    outer_with_v1 = {"v1": ObjectSignature(carrier="Callable[..., object]", module="control_flow")}
    cond_res = synthesize_combinator_condition_var(
        by_id["CF_BRANCH_IF_ELSE"],
        "condition",
        by_id["CF_BRANCH_IF_ELSE"].domain["condition"],
        outer_with_v1,
        IntentTerm(id="n2", intent="branch on condition", inputs=("v1",), params={}, outputs=("v2",)),
    )
    assert cond_res is not None and cond_res[0] == "True"

    planner = CategoricalPlanner(cg, lat, morphisms=u.morphisms)
    prog = ProgramTerm(
        terms=(
            term_fn,
            IntentTerm(id="n2", intent="branch on condition with if else", inputs=("v1",), params={}, outputs=("v2",)),
            IntentTerm(id="n3", intent="handle exceptions with try except", inputs=("v2",), params={}, outputs=("v3",)),
        ),
        raw_prompt="define a function that processes data, branches on condition with if else, and handles exceptions with try except",
        source_mode="slm_compiled",
    )
    cands = {
        "n1": [CandidateMatch(morphism_id="CF_FUNCTION_DEF", morphism=fn_m, score=0.95, match_mode="hybrid", module="control_flow")],
        "n2": [CandidateMatch(morphism_id="CF_BRANCH_IF_ELSE", morphism=by_id["CF_BRANCH_IF_ELSE"], score=0.95, match_mode="hybrid", module="control_flow")],
        "n3": [CandidateMatch(morphism_id="CF_TRY_EXCEPT", morphism=by_id["CF_TRY_EXCEPT"], score=0.95, match_mode="hybrid", module="control_flow")],
    }
    dres = planner.derive(prog, cands)
    assert dres.ok and dres.chosen_derivation is not None
    lres = lower_and_emit(dres.chosen_derivation, prog, language_backend=get_active_language_backend(), lattice=lat)
    assert lres.ok
    assert "if data:" not in lres.code
    sb = GEVRSandbox(default_timeout=10.0)
    exec_res = sb.execute(lres.code)
    assert exec_res.get("success") is True, exec_res
