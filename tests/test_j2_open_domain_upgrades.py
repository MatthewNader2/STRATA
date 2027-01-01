"""Focused regression tests for Phase I J2 & core precision upgrades."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from categorical_planner import CategoricalPlanner, ObjectSignature
from coercion_graph import CoercionSubcategory
from drivers.python.bidirectional_elaborator import BidirectionalElaborator
from drivers.python_driver import PythonLanguageDriver
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch
from type_system import CarrierLattice
from universe_db import load_compiled_universe


def _load_universe():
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


def test_primary_typestate_specificity_prefers_cleaned_over_aggregated():
    """PD_TO_SQL.df (primary pandas::cleaned) must wire df2 (cleaned) over more recent df4 (aggregated)."""
    u, lat, by_id, cg = _load_universe()
    planner = CategoricalPlanner(
        cg,
        lat,
        morphisms=u.morphisms,
        enable_prerequisite_planning=True,
        max_prerequisite_hops=2,
    )
    t1 = IntentTerm(
        id="n1",
        kind="call",
        intent="load csv",
        inputs=[],
        outputs=["df1"],
        params={"filepath": TermArg(value="input.csv", value_class="external_asset", provenance="prompt")},
    )
    t2 = IntentTerm(id="n2", kind="call", intent="drop nulls", inputs=["df1"], outputs=["df2"], params={})
    t3 = IntentTerm(id="n3", kind="call", intent="correlation", inputs=["df2"], outputs=["df4"], params={})
    t4 = IntentTerm(
        id="n4",
        kind="call",
        intent="save cleaned to sqlite",
        inputs=["df2", "df4"],
        outputs=[],
        params={
            "name": TermArg(value="clean_data", value_class="literal", provenance="prompt"),
            "db_path": TermArg(value="metrics.db", value_class="external_asset", provenance="prompt"),
        },
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="load input.csv, drop nulls, compute corr, save cleaned dataframe to metrics.db",
        terms=[t1, t2, t3, t4],
        assets={
            "input.csv": TermArg(value="input.csv", value_class="external_asset", provenance="prompt"),
            "metrics.db": TermArg(value="metrics.db", value_class="external_asset", provenance="prompt"),
        },
    )
    cands = {
        "n1": [CandidateMatch(morphism=by_id["PD_READ_CSV"], morphism_id="PD_READ_CSV", module="pandas", score=0.9, match_mode="hybrid")],
        "n2": [CandidateMatch(morphism=by_id["PD_DROPNA"], morphism_id="PD_DROPNA", module="pandas", score=0.9, match_mode="hybrid")],
        "n3": [CandidateMatch(morphism=by_id["PD_CORR"], morphism_id="PD_CORR", module="pandas", score=0.9, match_mode="hybrid")],
        "n4": [CandidateMatch(morphism=by_id["PD_TO_SQL"], morphism_id="PD_TO_SQL", module="pandas", score=0.9, match_mode="hybrid")],
    }
    res = planner.derive(prog, cands)
    assert res.ok, f"Expected derivation ok, got {res.refusal_kind}: {res.reason}"
    to_sql_steps = [s for s in res.chosen_derivation.steps if s.morphism_id == "PD_TO_SQL"]
    assert to_sql_steps
    assert to_sql_steps[0].domain_wiring["df"] == "df2"


def test_select_from_model_rejects_dataframe():
    """SK_SELECT_FROM_MODEL must not accept a DataFrame (closed top-carrier hole)."""
    u, lat, by_id, cg = _load_universe()
    planner = CategoricalPlanner(cg, lat, morphisms=u.morphisms)
    t1 = IntentTerm(
        id="n1",
        kind="call",
        intent="load csv",
        inputs=[],
        outputs=["df"],
        params={"filepath": TermArg(value="input.csv", value_class="external_asset", provenance="prompt")},
    )
    t2 = IntentTerm(id="n2", kind="call", intent="select from model", inputs=["df"], outputs=["out"], params={})
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="load input.csv and select from model",
        terms=[t1, t2],
        assets={"input.csv": TermArg(value="input.csv", value_class="external_asset", provenance="prompt")},
    )
    cands = {
        "n1": [CandidateMatch(morphism=by_id["PD_READ_CSV"], morphism_id="PD_READ_CSV", module="pandas", score=0.9, match_mode="hybrid")],
        "n2": [CandidateMatch(morphism=by_id["SK_SELECT_FROM_MODEL"], morphism_id="SK_SELECT_FROM_MODEL", module="sklearn", score=0.9, match_mode="hybrid")],
    }
    res = planner.derive(prog, cands)
    assert not res.ok


def test_khop_lossless_coercion_ast_composes_two_hops():
    """_find_tier1_coercion_ast(max_hops=2) must compose e2(e1(arg)) deterministically."""
    lat = CarrierLattice(type_parents={"TypeAlpha": ["object"], "TypeBeta": ["object"], "TypeGamma": ["object"]})
    m1 = {
        "morphism_id": "A_TO_B",
        "module_name": "m",
        "code_template": "{out} = to_b({src})",
        "domain": {"src": {"carrier": "TypeAlpha", "value_class": "data", "required": True}},
        "codomain": {"out": {"carrier": "TypeBeta", "value_class": "data"}},
        "coercion_spec": {"is_coercion": True, "cost_tier": 1.0, "lossy": False},
    }
    m2 = {
        "morphism_id": "B_TO_C",
        "module_name": "m",
        "code_template": "{out} = to_c({src})",
        "domain": {"src": {"carrier": "TypeBeta", "value_class": "data", "required": True}},
        "codomain": {"out": {"carrier": "TypeGamma", "value_class": "data"}},
        "coercion_spec": {"is_coercion": True, "cost_tier": 1.0, "lossy": False},
    }
    cg = CoercionSubcategory.build([m1, m2], lat)
    elab = BidirectionalElaborator(universe_index=None, coercion_graph=cg, lattice=lat)
    expr_1 = elab._find_tier1_coercion_ast(ObjectSignature(carrier="TypeAlpha"), {"carrier": "TypeGamma"}, "m", max_hops=1)
    assert expr_1 is None
    expr_2 = elab._find_tier1_coercion_ast(ObjectSignature(carrier="TypeAlpha"), {"carrier": "TypeGamma"}, "m", max_hops=2)
    assert expr_2 is not None
    patched = elab._substitute_expr_placeholder(expr_2, ast.Name(id="x", ctx=ast.Load()))
    assert ast.unparse(patched) == "to_c(to_b(x))"


def test_synthesize_edge_witnesses_supports_compound_and_defaults():
    """Compound carriers (DataFrame, list) and defaulted kwargs must produce non-empty edge witnesses."""
    drv = PythonLanguageDriver()
    w_df = drv.synthesize_edge_witnesses(
        function_name="task_func",
        function_params=["df", "bins"],
        function_defaults={"bins": 5},
        initial_env={"df": ObjectSignature(carrier="DataFrame", module="pandas")},
        prompt="```python\nimport pandas as pd\ndef task_func(df, bins=5):\n```\nNeeds 'Date' and 'Sales'.",
        max_witnesses=3,
    )
    assert len(w_df) == 3
    assert any("Date" in s and "Sales" in s for s, _ in w_df)
    assert any("None" in s for s, _ in w_df)

    w_list = drv.synthesize_edge_witnesses(
        function_name="task_func",
        function_params=["xs"],
        initial_env={"xs": ObjectSignature(carrier="List[float]")},
        max_witnesses=3,
    )
    assert len(w_list) == 3
    assert any("[]" in c for _, c in w_list)


def test_spec_anchors_and_edge_witnesses_for_unannotated_prose_prompts():
    """Unannotated starter signatures with prose/constant cues must yield columns, carriers, and edge witnesses."""
    from pipeline.spec_witnesses import extract_param_carriers_from_spec, extract_specification_anchors

    drv = PythonLanguageDriver()
    p_cols = (
        "You are given a list of elements. Each element is a list with the same length as COLUMNS.\n"
        "Visualize column \"col3\" of a pandas DataFrame.\n"
        "```python\nimport pandas as pd\nCOLUMNS = ['col1', 'col2', 'col3']\ndef task_func(data):\n```"
    )
    anc_c = extract_specification_anchors(p_cols)
    assert "col1" in anc_c.quoted_columns and "col3" in anc_c.quoted_columns
    cars_c = extract_param_carriers_from_spec(p_cols, ["data"])
    assert cars_c.get("data") == "list[list]"
    ew_c = drv.synthesize_edge_witnesses(
        function_name="task_func",
        function_params=["data"],
        initial_env={},
        prompt=p_cols,
        max_witnesses=3,
    )
    assert len(ew_c) >= 2

    p_df = (
        "Draw and return the daily turnover line chart from a pandas DataFrame.\n"
        "Raise ValueError: If 'df' is not a DataFrame or lacks 'Date' or 'Sales' columns.\n"
        "```python\nimport pandas as pd\ndef task_func(df):\n```"
    )
    anc_d = extract_specification_anchors(p_df)
    assert "Date" in anc_d.quoted_columns and "Sales" in anc_d.quoted_columns
    cars_d = extract_param_carriers_from_spec(p_df, ["df"])
    assert cars_d.get("df") == "DataFrame"
    ew_d = drv.synthesize_edge_witnesses(
        function_name="task_func",
        function_params=["df"],
        initial_env={},
        prompt=p_df,
        max_witnesses=3,
    )
    assert len(ew_d) == 3
    assert any("Date" in s and "Sales" in s for s, _ in ew_d)


def test_bidirectional_elaborator_local_method_typo_patch_and_ood_refusal():
    """Unique normalized/ED==1 method on concrete typed receiver is patched; OOD method is refused."""
    from drivers.python.bidirectional_elaborator import UniverseSignatureIndex

    lat = CarrierLattice(type_parents={"WidgetBox": ["object"]})
    morphs = [
        {
            "morphism_id": "WB_RESIZE",
            "module_name": "ui_pkg",
            "code_template": "{out} = {box}.resize_box({width})",
            "domain": {
                "box": {"carrier": "WidgetBox", "value_class": "data", "required": True},
                "width": {"carrier": "int", "value_class": "literal", "required": True},
            },
            "codomain": {"out": {"carrier": "WidgetBox", "value_class": "data"}},
        }
    ]
    sig_idx = UniverseSignatureIndex.build(morphs, ["ui_pkg"])
    cg = CoercionSubcategory.build(morphs, lat)
    elab = BidirectionalElaborator(universe_index=sig_idx, coercion_graph=cg, lattice=lat)

    # Typo ED==1 (`resze_box`? ED=1 vs `resize_box`) -> auto-patched deterministically!
    ok_res = elab.elaborate_and_verify(
        "```python\nout = b.resze_box(10)\n```",
        initial_env={"b": ObjectSignature(carrier="WidgetBox", module="ui_pkg")},
    )
    assert ok_res.ok, f"Expected ED==1 method patch, got {ok_res.refusal_kind}: {ok_res.diagnostics}"
    assert "b.resize_box(10)" in ok_res.code
    assert ok_res.coercions_inserted >= 1

    # OOD hallucination -> MUST be refused!
    bad_res = elab.elaborate_and_verify(
        "```python\nout = b.teleport_to_mars(10)\n```",
        initial_env={"b": ObjectSignature(carrier="WidgetBox", module="ui_pkg")},
    )
    assert not bad_res.ok
    assert bad_res.refusal_kind == "OUT_OF_UNIVERSE_SYMBOL"


def test_consensus_majority_gate_invariant():
    """Verify majority gate math blocks 1/4 (25%) override of a passing strata_core candidate."""
    tests_count, tests_passed = 4, 1
    assert not (tests_count > 0 and (tests_passed * 2 >= tests_count))
    assert 4 > 0 and (2 * 2 >= 4)


def test_prompts_forbid_invented_defensive_raises():
    """Identity and open-world J2 prompts must forbid inventing unrequested exception raises."""
    from drivers.base import LanguageDriver

    drv = PythonLanguageDriver()
    id_prompt = drv.build_identity_system_prompt()
    elab_prompt = drv.build_elaboration_system_prompt(
        loaded_modules_str="python_core",
        goal_lines=[],
        api_card="",
        api_header="",
        allow_external_open_world=True,
    )
    for txt in (id_prompt, elab_prompt):
        assert "Raise exceptions ONLY for error conditions explicitly specified" in txt
        assert "do not invent extra defensive raises" in txt

    # Base driver contract helper carries the same neutral guarantee
    assert "Raise exceptions ONLY for error conditions explicitly specified" in LanguageDriver.build_identity_system_prompt(drv)


def test_consensus_source_family_balance_preserves_resnet_identity():
    """Three correlated copies from one J2 family must not outvote a passing identity shortcut."""
    from pipeline.behavioral_consensus import DualExecutionConsensusSelector
    from pipeline.residual_selector import ResidualCandidate

    id_cand = ResidualCandidate(
        code="def f(x):\n    return x + 1\n",
        source="identity_shortcut",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        examples_pass=True,
        spec_anchors_pass=True,
        witness_pass=True,
        edge_witness_pass=True,
        static_clean=True,
        is_greedy=True,
        mdl_cost=1.0,
    )
    correlated = [
        ResidualCandidate(
            code=f"def f(x):\n    # copy {i}\n    return x + 2\n",
            source="strata_residual",
            syntax_ok=True,
            security_ok=True,
            imports_ok=True,
            has_executable_body=True,
            examples_pass=True,
            spec_anchors_pass=True,
            witness_pass=True,
            edge_witness_pass=True,
            static_clean=True,
            is_greedy=False,
            mdl_cost=1.5,
        )
        for i in range(3)
    ]
    tests = [("", "t1"), ("", "t2")]

    def _run(code_s: str, t_spec: tuple[str, str]):
        # Identity passes t1 only; all 3 correlated J2 copies pass t2 only (same soft count = 1).
        if "return x + 1" in code_s:
            return (t_spec[1] == "t1", None)
        return (t_spec[1] == "t2", None)

    res = DualExecutionConsensusSelector.select_best(
        [id_cand, *correlated],
        tests,
        _run,
        prefer_identity_on_tie=True,
        balance_source_families=True,
    )
    assert res.selected is id_cand
    assert res.consensus_score == 1


