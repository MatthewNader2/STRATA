"""Comprehensive deterministic CPU unit tests for all 4 STRATA upgrade levers."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from categorical_planner import CategoricalPlanner, CandidateDerivation, DerivationStep
from coercion_graph import CoercionSubcategory, ObjectSignature
from config import settings
from drivers.python_driver import PythonLanguageDriver
from intent_ir import IntentTerm, ProgramTerm
from morphism_retriever import MorphismRetriever
from pipeline.behavioral_consensus import synthesize_property_edge_tests
from pipeline.clarification_session import ClarificationSession
from pipeline.hybrid_holes import build_hole_repair_prompt, splice_filled_holes
from pipeline.spec_completion import ClarificationQuestion, compute_distinguishing_questions
from planner.constraint_solver import ConstraintSolver, RowType
from planner.macro_schemes import MacroSchemeBank, canonical_derivation_signature
from schema import MorphismSpec, SlotSpec
from scheme_db import load_compiled_schemes
from strata_pipeline import StrataPipeline
from type_system import CarrierLattice


def _make_demo_derivation(mids: tuple[str, ...], prob: float = 0.5):
    steps = []
    prev_out = "x"
    for i, mid in enumerate(mids, start=1):
        out_v = f"v{i}"
        m_spec = MorphismSpec(
            morphism_id=mid,
            module_name="demo",
            docstring=f"Step {mid}",
            code_template=f"{{{out_v}}} = demo.{mid.lower()}({{{prev_out}}})",
            domain={prev_out: SlotSpec(carrier="int", value_class="data", required=True)},
            codomain={out_v: SlotSpec(carrier="int", value_class="data", required=True)},
            primary_domain_slot=prev_out,
            primary_codomain_slot=out_v,
        )
        steps.append(
            DerivationStep(
                intent_term_id=f"n{i}",
                morphism=m_spec,
                morphism_id=mid,
                is_coercion=False,
                domain_wiring={prev_out: prev_out},
                output_var=out_v,
                codomain_sig=ObjectSignature(carrier="int", module="demo"),
                step_cost=0.1,
            )
        )
        prev_out = out_v
    return SimpleNamespace(steps=tuple(steps), posterior_prob=prob, total_cost=0.1 * len(steps))


def test_lever1_macro_bank_dedup_persistence_and_closed_loop(tmp_path: Path):
    """MacroSchemeBank deduplicates identical signatures, persists JSON, and feeds StrataPipeline."""
    bank = MacroSchemeBank()
    d1 = _make_demo_derivation(("OP_A", "OP_B"))
    d2 = _make_demo_derivation(("OP_A", "OP_B"))
    assert canonical_derivation_signature(d1) == "OP_A->OP_B"

    # min_occurrences=2 prevents premature promotion on first sighting
    assert bank.promote_derivation(d1, min_occurrences=2) is None
    assert len(bank) == 0
    promoted = bank.promote_derivation(d2, min_occurrences=2)
    assert promoted is not None and len(bank) == 1
    # Third identical sighting reuses existing macro rather than duplicating
    again = bank.promote_derivation(d1, min_occurrences=2)
    assert again is not None and again.morphism_id == promoted.morphism_id
    assert len(bank) == 1
    assert bank.usage_counts[promoted.morphism_id] == 2

    save_p = tmp_path / "macros.json"
    bank.save_json(save_p)
    reloaded = MacroSchemeBank.load_json(save_p)
    assert len(reloaded) == 1
    assert reloaded.get(promoted.morphism_id) is not None

    # Closed-loop injection into _get_scheme_augmented_engines
    prev_flag = settings.enable_macro_promotion
    try:
        settings.enable_macro_promotion = True
        pipe = StrataPipeline([], CarrierLattice(), has_llm=False)
        pipe.macro_bank = reloaded
        aug_ret, _aug_plan, is_aug = pipe._get_scheme_augmented_engines([])
        assert is_aug is True
        assert promoted.morphism_id in aug_ret._morphism_ids
    finally:
        settings.enable_macro_promotion = prev_flag


def test_lever1_kwarg_prefix_decoding_allows_valid_and_positional():
    """Kwarg prefix oracle constrains closed signatures without blocking live positional variables."""
    drv = PythonLanguageDriver()
    m = MorphismSpec(
        morphism_id="MOD_RUN",
        module_name="demo_pkg",
        docstring="Run computation.",
        code_template="{out} = demo_pkg.run({data}, alpha={alpha}, beta={beta})",
        domain={
            "data": SlotSpec(carrier="int", value_class="data", required=True),
            "alpha": SlotSpec(carrier="float", value_class="literal", required=False, default_value=1.0),
            "beta": SlotSpec(carrier="float", value_class="literal", required=False, default_value=2.0),
        },
        codomain={"out": SlotSpec(carrier="int", value_class="data", required=True)},
    )
    sig_index = SimpleNamespace(
        allowed_import_roots={"demo_pkg"},
        import_root_to_modules={"demo_pkg": {"demo_pkg"}},
        core_stdlib_modules=set(),
        alias_to_module={},
        symbol_to_morphisms={"run": [m]},
    )
    prefix = "import demo_pkg\nmy_var = 42\ndemo_pkg.run(al"
    res = drv.inspect_decoding_prefix(prefix, {}, sig_index, CarrierLattice())
    assert res is not None
    mode, allowed, partial = res
    assert mode == "kwarg"
    assert partial == "al"
    assert "alpha" in allowed and "beta" in allowed
    assert "my_var" in allowed  # positional variables NEVER blocked
    assert "bogus_kwarg" not in allowed

    # Immediately after `=` must NOT constrain as kwarg name
    assert drv.inspect_decoding_prefix("import demo_pkg\ndemo_pkg.run(alpha=my", {}, sig_index, CarrierLattice()) is None


def test_lever2_property_edge_tests_and_hole_repair_prompt():
    """Zero-LLM property/edge probes compile cleanly and hole repair prompt isolates target hole."""
    drv = PythonLanguageDriver()
    probes = synthesize_property_edge_tests(
        "sort list of ints",
        function_name="my_sort",
        function_params=["xs"],
        param_carriers={"xs": "list[int]"},
        is_pure=True,
        max_tests=3,
        driver=drv,
    )
    assert len(probes) == 3
    for _setup, chk in probes:
        assert "my_sort(" in chk
        assert drv.check_syntax(chk)[0] is True

    # Non-Python driver returns empty cleanly
    assert synthesize_property_edge_tests(
        "sort", function_name="my_sort", function_params=["xs"], param_carriers={"xs": "list"}, driver=SimpleNamespace(name="rust")
    ) == []

    sys_m, usr_m = build_hole_repair_prompt(
        "compute score",
        "x = load()\nSTRATA_HOLE(h1)",
        "h1",
        prev_fill="y = 1/0",
        diagnostic="ZeroDivisionError: division by zero",
        local_env=[("x", "int")],
    )
    assert "STRATA_HOLE(h1)" in sys_m
    assert "ZeroDivisionError" in usr_m
    ok_sp, spliced, errs = splice_filled_holes("x = 1\nSTRATA_HOLE(h1)\n", {"h1": "y = x + 2"}, driver=drv)
    assert ok_sp and not errs and "y = x + 2" in spliced


def test_lever3_dynamic_n_turn_clarification_session():
    """ClarificationSession converges dynamically in N turns with strict monotonic entropy drop."""
    d_a = _make_demo_derivation(("OP_X1", "OP_Y1"), prob=0.25)
    d_b = _make_demo_derivation(("OP_X1", "OP_Y2"), prob=0.25)
    d_c = _make_demo_derivation(("OP_X2", "OP_Y1"), prob=0.25)
    d_d = _make_demo_derivation(("OP_X2", "OP_Y2"), prob=0.25)

    qs = compute_distinguishing_questions([d_a, d_b, d_c, d_d], weights=[0.25, 0.25, 0.25, 0.25])
    assert len(qs) >= 1 and math.isclose(qs[0].info_gain_bits, 1.0, abs_tol=1e-4)

    # N=2 sequential branching turns: H_0 = 2.0 -> H_1 = 1.0 -> H_2 = 0.0
    sess = ClarificationSession(
        original_prompt="ambiguous pipeline",
        candidates=[d_a, d_b, d_c, d_d],
        max_turns=5,
    )
    p0 = sess.next_turn()
    assert not p0.converged and p0.branching_question is not None
    assert math.isclose(p0.posterior_entropy_bits, 2.0, abs_tol=1e-3)

    p1 = sess.apply_answers({p0.branching_question.slot_or_axis: p0.branching_question.options[0]})
    assert not p1.converged and p1.branching_question is not None
    assert p1.posterior_entropy_bits < p0.posterior_entropy_bits

    p2 = sess.apply_answers({p1.branching_question.slot_or_axis: p1.branching_question.options[0]})
    assert p2.converged and p2.stop_reason == "converged"
    assert math.isclose(p2.posterior_entropy_bits, 0.0, abs_tol=1e-6)
    assert sess.turn == 2

    # N=1 orthogonal slot batching
    prog = ProgramTerm(
        terms=(IntentTerm(id="n1", intent="create window", params={}, outputs=("w",)),),
        raw_prompt="create window",
        source_mode="slm_compiled",
    )
    sess_slots = ClarificationSession(
        original_prompt="create window",
        program=prog,
        missing_questions=(
            ClarificationQuestion(slot_or_axis="WIN.width", question="width?", info_gain_bits=1.0),
            ClarificationQuestion(slot_or_axis="WIN.height", question="height?", info_gain_bits=1.0),
        ),
    )
    ps0 = sess_slots.next_turn()
    assert len(ps0.orthogonal_slot_batch) == 2
    ps1 = sess_slots.apply_answers({"WIN.width": 800, "WIN.height": 600})
    assert ps1.converged and sess_slots.turn == 1
    assert "width" in sess_slots.program.terms[0].params
    assert "height" in sess_slots.program.terms[0].params

    # Abort stops immediately
    sess_ab = ClarificationSession(original_prompt="x", candidates=[d_a, d_b])
    pa = sess_ab.apply_answers({"__abort__": True})
    assert not pa.converged and pa.stop_reason == "user_aborted"

    # End-to-end StrataPipeline.run_interactive_clarification with mock answer_provider
    pipe = StrataPipeline([], CarrierLattice(), has_llm=False)
    res_mock = SimpleNamespace(
        ok=False,
        refusal_kind="UNDER_SPECIFIED",
        error="n1:WIN.width:missing_required_param; n1:WIN.height:missing_required_param",
        warnings=(),
        program=prog,
        derivation_candidates=(),
    )
    calls = []
    def _fake_run(p, **kw):
        calls.append(p)
        if "width" in p:
            return SimpleNamespace(ok=True, refusal_kind=None, code="ok")
        return res_mock
    pipe.run = _fake_run
    final_r, final_s = pipe.run_interactive_clarification(
        "create window",
        lambda plan: {q.slot_or_axis: 100 for q in plan.orthogonal_slot_batch},
    )
    assert final_r.ok is True and final_s is not None and final_s.turn == 1
    assert len(calls) == 2


def test_lever4_row_requirements_hierarchical_routing_and_schemes():
    """Row requirements catch dropped fields; hierarchical routing scales cleanly; schemes compile and load."""
    # 4B: ConstraintSolver row delta + union + requirement
    solver = ConstraintSolver()
    solver.seed_row("df1", RowType(fields={"a": "int", "b": "str"}, row_var=None))
    solver.seed_row("df_extra", RowType(fields={"c": "float"}, row_var=None))
    solver.add_row_delta("df1", "df2", add={"d": "bool"}, drop=["b"], union_var="df_extra")
    solver.add_row_requirement("df2", ["a", "c", "d"])
    ok_good, _u, rows, errs = solver.solve()
    assert ok_good and not errs and set(rows["df2"].fields.keys()) == {"a", "c", "d"}

    solver.add_row_requirement("df2", ["b"])  # dropped!
    ok_bad, _u2, _rows2, errs_bad = solver.solve()
    assert not ok_bad and any("missing_field:b" in e for e in errs_bad)

    # CategoricalPlanner._verify_derivation_row_constraints catches dropped field
    m_drop = SimpleNamespace(
        morphism_id="DROP_B",
        module_name="tbl",
        docstring="Drop column b",
        code_template="{out} = tbl.drop({inp})",
        domain={"inp": SlotSpec(carrier="Table", value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier="Table", value_class="data", required=True)},
        propagation_rules=[{"row_delta": {"drop": ["b"]}}],
    )
    m_need = SimpleNamespace(
        morphism_id="NEED_B",
        module_name="tbl",
        docstring="Requires column b",
        code_template="{out} = tbl.use_b({inp})",
        domain={"inp": SlotSpec(carrier="Table", value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier="Table", value_class="data", required=True)},
        propagation_rules=[{"required_fields": ["b"]}],
    )
    lat = CarrierLattice()
    cg = CoercionSubcategory.build([m_drop, m_need], lat)
    planner = CategoricalPlanner(cg, lat, morphisms=[m_drop, m_need])
    cd = CandidateDerivation(
        steps=(
            DerivationStep(
                intent_term_id="n0",
                morphism=SimpleNamespace(
                    morphism_id="LOAD_TBL",
                    module_name="tbl",
                    docstring="Load closed table",
                    code_template="{out} = tbl.load()",
                    domain={},
                    codomain={"out": SlotSpec(carrier="Table", value_class="data", required=True)},
                    propagation_rules=[],
                ),
                morphism_id="LOAD_TBL",
                is_coercion=False,
                domain_wiring={},
                output_var="t0",
                codomain_sig=ObjectSignature(
                    carrier="Table",
                    module="tbl",
                    properties={"columns": ["a", "b"], "row_closed": True},
                ),
                step_cost=0.1,
            ),
            DerivationStep(
                intent_term_id="n1",
                morphism=m_drop,
                morphism_id="DROP_B",
                is_coercion=False,
                domain_wiring={"inp": "t0"},
                output_var="t1",
                codomain_sig=ObjectSignature(carrier="Table", module="tbl"),
                step_cost=0.1,
            ),
            DerivationStep(
                intent_term_id="n2",
                morphism=m_need,
                morphism_id="NEED_B",
                is_coercion=False,
                domain_wiring={"inp": "t1"},
                output_var="t2",
                codomain_sig=ObjectSignature(carrier="Table", module="tbl"),
                step_cost=0.1,
            ),
        ),
        total_cost=0.3,
    )
    ok_rc, errs_rc = planner._verify_derivation_row_constraints(cd)
    assert not ok_rc and any("missing_field:b" in e for e in errs_rc)

    # 4A: Hierarchical module routing on 400-morphism synthetic universe
    morphs = []
    for mi in range(12):
        mod_nm = f"domain_{mi}"
        for ji in range(34):
            morphs.append(
                MorphismSpec(
                    morphism_id=f"D{mi}_OP{ji}",
                    module_name=mod_nm,
                    sub_namespace=f"ns_{ji % 4}",
                    docstring=f"Operation {ji} for domain {mi} topic_{mi}",
                    code_template=f"{{out}} = {mod_nm}.op{ji}({{x}})",
                    domain={"x": SlotSpec(carrier="int", value_class="data", required=True)},
                    codomain={"out": SlotSpec(carrier="int", value_class="data", required=True)},
                )
            )
    ret = MorphismRetriever(morphs, lattice=lat, core_modules=["domain_0"])
    routed_mods = ret.route_modules_hierarchical("topic_7 domain_7 op3", top_m_modules=3)
    assert "domain_7" in routed_mods
    assert "domain_0" in routed_mods  # core always retained
    assert len(routed_mods) <= 4

    # 4C: Enriched core_algebra schemes load cleanly from compiled schemes.db
    su = load_compiled_schemes(str(ROOT / "schemes" / "schemes.db"))
    scheme_ids = {s.scheme_id for s in su.schemes}
    for req_id in ("ALG_SEQ_FOLD", "ALG_SEQ_ZIP", "ALG_SET_UNION", "ALG_SET_INTERSECT", "ALG_MAP_GET_OR_DEFAULT", "ALG_MAP_MERGE"):
        assert req_id in scheme_ids, f"Missing enriched scheme {req_id}"
