"""Unit tests for BFCL simple_90 coalescing fix & the 5 Theoretical-Limit Paper-Track upgrades."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src.categorical_planner import CandidateDerivation, DerivationStep
from src.coercion_graph import ObjectSignature
from src.config import settings
from src.drivers.python.bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex
from src.drivers.python_driver import PythonLanguageDriver
from src.frontends.grounding_canon import verify_arithmetic_derivation
from src.frontends.neural_frontend import SchemaGroundedBinder
from src.intent_ir import IntentTerm, ProgramTerm, TermArg
from src.morphism_retriever import CandidateMatch, MorphismRetriever
from src.pipeline.behavioral_consensus import (
    DualExecutionConsensusSelector,
    synthesize_independent_self_tests,
)
from src.pipeline.residual_selector import ResidualCandidate
from src.schema import MorphismSpec, SlotSpec
from src.strata_pipeline import StrataPipeline, _coalesce_redundant_pure_calls
from src.type_system import CarrierLattice


def _make_fetch_morphism() -> MorphismSpec:
    return MorphismSpec(
        morphism_id="employee.fetch_data",
        module_name="bfcl_tools",
        docstring="Fetches employee data fields.",
        code_template="{result} = employee.fetch_data(company_name={company_name}, employee_id={employee_id}, data_field={data_field})",
        domain={
            "company_name": SlotSpec(carrier="str", value_class="literal", required=True),
            "employee_id": SlotSpec(carrier="int", value_class="literal", required=True),
            "data_field": SlotSpec(
                carrier="list",
                value_class="enum",
                required=False,
                enum_values=["Personal Info", "Job History", "Payroll", "Attendance"],
            ),
        },
        codomain={"result": SlotSpec(carrier="any", value_class="data", required=True)},
        primary_codomain_slot="result",
        mutation_type="pure",
    )


def test_coalesce_simple90_scalar_list_and_extra_alias():
    m = _make_fetch_morphism()
    t1 = IntentTerm(
        id="n1",
        kind="call",
        intent="fetch personal info",
        outputs=["r1"],
        params={
            "company_name": TermArg(value="ABC Ltd.", provenance="prompt", value_class="literal"),
            "employee_id": TermArg(value=345, provenance="prompt", value_class="literal"),
            "data_field": TermArg(value="Personal Info", provenance="prompt", value_class="enum"),
            # Unmapped alias param whose value is already represented in data_field
            "field": TermArg(value="Personal Info", provenance="prompt", value_class="literal"),
        },
    )
    t2 = IntentTerm(
        id="n2",
        kind="call",
        intent="fetch job history",
        outputs=["r2"],
        params={
            "company_name": TermArg(value="ABC Ltd.", provenance="prompt", value_class="literal"),
            "employee_id": TermArg(value=345, provenance="prompt", value_class="literal"),
            "data_field": TermArg(value=["Job History"], provenance="prompt", value_class="enum"),
        },
    )
    prog = ProgramTerm(source_mode="slm_compiled", raw_prompt="fetch personal info and job history", terms=[t1, t2], deliverable="r2")
    st1 = DerivationStep(kind="call", intent_term_id="n1", morphism_id=m.morphism_id, morphism=m, is_coercion=False, domain_wiring={}, codomain_sig=ObjectSignature(carrier="any"), step_cost=0.1, output_var="r1")
    st2 = DerivationStep(kind="call", intent_term_id="n2", morphism_id=m.morphism_id, morphism=m, is_coercion=False, domain_wiring={}, codomain_sig=ObjectSignature(carrier="any"), step_cost=0.1, output_var="r2")
    deriv = CandidateDerivation(steps=(st1, st2), total_cost=0.2)

    new_d, new_p, warns = _coalesce_redundant_pure_calls(deriv, prog, CarrierLattice())
    assert len(new_d.steps) == 1
    assert len(new_p.terms) == 1
    assert new_p.terms[0].params["data_field"].value == ["Personal Info", "Job History"]
    assert new_p.deliverable == "r1"
    assert warns


def test_consensus_rejects_stub_and_extracts_doctests():
    stub = ResidualCandidate(
        code="def solve(x):\n    pass",
        source="identity_shortcut",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=False,
        witness_pass=True,
    )
    real = ResidualCandidate(
        code="def solve(x):\n    return x + 1",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        witness_pass=True,
    )
    res = DualExecutionConsensusSelector.select_best(
        [stub, real],
        [("", "assert solve(1) == 2")],
        lambda code, spec: (True, None),
        prefer_identity_on_tie=True,
    )
    assert res.selected is not None
    assert res.selected.code == real.code

    drv = PythonLanguageDriver()
    prompt = "Return double x.\n>>> double(3)\n6\n>>> double(5)\n10\n"
    tests = synthesize_independent_self_tests(
        prompt,
        generate_fn=None,
        function_name="double",
        function_params=("x",),
        num_tests=2,
        driver=drv,
    )
    assert len(tests) == 2
    assert "assert (double(3)) == (6)" in tests[0][1]
    assert "assert (double(5)) == (10)" in tests[1][1]


def test_row_polymorphic_schema_key_tracking():
    m_ctor = MorphismSpec(
        morphism_id="TBL_INIT",
        module_name="tbl",
        code_template="{out} = Table({data}, columns={columns})",
        domain={
            "data": SlotSpec(carrier="any", value_class="data", required=True),
            "columns": SlotSpec(carrier="any", value_class="literal", required=False),
        },
        codomain={"out": SlotSpec(carrier="Table", value_class="data", required=True)},
        primary_codomain_slot="out",
        row_effect="construct_from_keys",
        row_key_slots=["data", "columns"],
    )
    m_drop = MorphismSpec(
        morphism_id="TBL_DROP",
        module_name="tbl",
        code_template="{out} = {t}.drop({labels}, axis={axis})",
        domain={
            "t": SlotSpec(carrier="Table", value_class="data", required=True),
            "labels": SlotSpec(carrier="any", value_class="literal", required=False),
            "axis": SlotSpec(carrier="int", value_class="literal", required=False, default_value=0),
        },
        codomain={"out": SlotSpec(carrier="Table", value_class="data", required=True)},
        primary_domain_slot="t",
        primary_codomain_slot="out",
        row_effect="drop_keys",
        row_key_slots=["labels", "columns"],
    )
    m_sort = MorphismSpec(
        morphism_id="TBL_SORT",
        module_name="tbl",
        code_template="{out} = {t}.sort_values(by={by})",
        domain={
            "t": SlotSpec(carrier="Table", value_class="data", required=True),
            "by": SlotSpec(carrier="str", value_class="literal", required=True),
        },
        codomain={"out": SlotSpec(carrier="Table", value_class="data", required=True)},
        primary_domain_slot="t",
        primary_codomain_slot="out",
        row_effect="require_keys",
        row_key_slots=["by"],
    )
    lat = CarrierLattice()
    sig_index = UniverseSignatureIndex.build([m_ctor, m_drop, m_sort], loaded_modules=["tbl"])
    elab = BidirectionalElaborator(sig_index, coercion_graph=None, lattice=lat)

    # 1. Absent key after prior drop (ds1000_sklearn_920 pattern) -> SCHEMA_KEY_MISMATCH
    init_absent = {
        "df": ObjectSignature(
            carrier="Table",
            properties=(("absent_keys", ("Name",)), ("schema_keys", ()), ("schema_keys_exact", False)),
            property_polymorphic=False,
        )
    }
    out_absent = elab.elaborate_and_verify(
        "```python\ndf = df.drop(['Name'], axis=1)\n```",
        initial_env=init_absent,
        allow_external_open_world=True,
    )
    assert not out_absent.ok
    assert out_absent.refusal_kind == "SCHEMA_KEY_MISMATCH"

    # 2. errors='ignore' does NOT false-reject
    out_ignore = elab.elaborate_and_verify(
        "```python\ndf = df.drop(['Name'], axis=1, errors='ignore')\n```",
        initial_env=init_absent,
        allow_external_open_world=True,
    )
    assert out_ignore.ok

    # 3. Opaque dynamic Table with schema_keys_exact=False and no absent_keys does NOT false-reject
    init_opaque = {
        "df": ObjectSignature(
            carrier="Table",
            properties=(("absent_keys", ()), ("schema_keys", ()), ("schema_keys_exact", False)),
            property_polymorphic=False,
        )
    }
    out_opaque = elab.elaborate_and_verify(
        "```python\nx = df['anything']\ndf2 = df.sort_values(by='col_z')\n```",
        initial_env=init_opaque,
        allow_external_open_world=True,
    )
    assert out_opaque.ok

    # 4. Exact dict literal missing key -> SCHEMA_KEY_MISMATCH
    out_dict = elab.elaborate_and_verify(
        "```python\nd = {'a': 1, 'b': 2}\nx = d['missing']\n```",
        allow_external_open_world=True,
    )
    assert not out_dict.ok
    assert out_dict.refusal_kind == "SCHEMA_KEY_MISMATCH"


def test_ds1000_extract_initial_env_absent_name_key():
    from benchmarks.external_ds1000 import extract_ds1000_initial_env

    prompt = (
        "Here is my setup:\n"
        "<code>\n"
        "dataframe = pd.read_csv('animalData.csv', dtype='category')\n"
        "dataframe = dataframe.drop(['Name'], axis=1)\n"
        "cleanup = {'Class': {'Primary Hunter': 0, 'Primary Scavenger': 1}}\n"
        "dataframe.replace(cleanup, inplace=True)\n"
        "</code>\n"
        "BEGIN SOLUTION\n"
        "<code>\n"
    )
    env = extract_ds1000_initial_env("", prompt)
    assert "dataframe" in env
    props = dict(env["dataframe"].properties)
    assert "Name" in props["absent_keys"]
    assert props["schema_keys_exact"] is False


def test_verify_arithmetic_derivation():
    assert verify_arithmetic_derivation("20 * 12 - 15", 225, [20.0, 12.0, 15.0]) == (True, "20 * 12 - 15")
    assert verify_arithmetic_derivation("(20 * 12) - 15", 225.0, [20.0, 12.0, 15.0])[0] is True
    # Ungrounded operand 99
    assert verify_arithmetic_derivation("20 * 99", 1980, [20.0, 12.0])[0] is False
    # Wrong math
    assert verify_arithmetic_derivation("20 * 12", 200, [20.0, 12.0])[0] is False
    # Unsafe injection rejected
    assert verify_arithmetic_derivation("__import__('os').system('id')", 0, [0.0])[0] is False


def test_stage2_binder_derivation_and_evidence():
    m = MorphismSpec(
        morphism_id="paint.calc",
        module_name="paint_tools",
        docstring="Calculate paint needed.",
        code_template="{r} = paint.calc(area={area}, detailed={detailed})",
        domain={
            "area": SlotSpec(carrier="float", value_class="literal", required=True),
            "detailed": SlotSpec(carrier="bool", value_class="literal", required=False, default_value=False),
        },
        codomain={"r": SlotSpec(carrier="float", value_class="data", required=True)},
        primary_codomain_slot="r",
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Paint a wall of width 20ft and height 12ft excluding a 15 sq.ft window, with details.",
        terms=[IntentTerm(id="n1", kind="call", intent="calculate paint", outputs=["r1"], params={})],
        deliverable="r1",
    )

    def _fake_gen(user_msg, schema, sys_prompt, **kw):
        assert "_derivation" in sys_prompt
        assert "_evidence" in sys_prompt
        return json.dumps({
            "n1": {
                "area": 225,
                "detailed": True,
                "_evidence": {"area": None, "detailed": "with details"},
                "_derivation": {"area": "20 * 12 - 15"},
            }
        })

    binder = SchemaGroundedBinder(_fake_gen, allow_estimated_scalars=False)
    res = binder.bind(
        prog,
        {"n1": [CandidateMatch(morphism=m, morphism_id=m.morphism_id, module="paint_tools", score=0.95, match_mode="hybrid")]},
        lattice=CarrierLattice(),
    )
    params = res.program.terms[0].params
    assert params["area"].value == 225
    assert params["area"].provenance == "prompt_derived"
    assert params["area"].derivation_evidence == "20 * 12 - 15"
    assert params["detailed"].value is True
    assert params["detailed"].provenance == "prompt_derived"
    assert params["detailed"].derivation_evidence == "with details"


def test_hierarchical_routing_idf_and_dep_closure():
    morphs = []
    for idx in range(10):
        mod = f"mod_{idx}"
        morphs.append(
            MorphismSpec(
                morphism_id=f"{mod}.op_{idx}",
                module_name=mod,
                docstring=f"Specialized operation alpha{idx} for domain {mod}.",
                code_template=f"{{r}} = {mod}.op_{idx}({{x}})",
                domain={"x": SlotSpec(carrier="any", value_class="data", required=True)},
                codomain={"r": SlotSpec(carrier="any", value_class="data", required=True)},
            )
        )
    ret = MorphismRetriever(
        morphs,
        module_imports={"mod_3": ["mod_7"]},
        core_modules={"mod_0"},
        lattice=CarrierLattice(),
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="run alpha3 operation",
        terms=[IntentTerm(id="n1", kind="call", intent="alpha3", outputs=["r1"], params={})],
    )
    routed = ret._route_hierarchical_modules(prog, max_routed_modules=2)
    assert routed is not None
    assert "mod_0" in routed  # core preserved
    assert "mod_3" in routed  # IDF lexical hit
    assert "mod_7" in routed  # transitive dependency closure


def test_macro_promotion_toggle():
    m1 = MorphismSpec(
        morphism_id="math_t.inc",
        module_name="math_t",
        code_template="{y} = inc({x})",
        domain={"x": SlotSpec(carrier="int", value_class="data", required=True)},
        codomain={"y": SlotSpec(carrier="int", value_class="data", required=True)},
    )
    m2 = MorphismSpec(
        morphism_id="math_t.dbl",
        module_name="math_t",
        code_template="{z} = dbl({y})",
        domain={"y": SlotSpec(carrier="int", value_class="data", required=True)},
        codomain={"z": SlotSpec(carrier="int", value_class="data", required=True)},
    )
    pipe = StrataPipeline([m1, m2], CarrierLattice(), has_llm=False, enable_bidirectional_elaboration=False)
    old_flag = settings.enable_macro_promotion
    try:
        settings.enable_macro_promotion = False
        r_off = pipe.run("v1 = math_t.inc(x=a)\nv2 = math_t.dbl(y=v1)", initial_env={"a": "int"}, execute=False)
        assert r_off.ok
        assert len(pipe.get_promoted_macros()) == 0

        settings.enable_macro_promotion = True
        r_on = pipe.run("v1 = math_t.inc(x=a)\nv2 = math_t.dbl(y=v1)", initial_env={"a": "int"}, execute=False)
        assert r_on.ok
        assert len(pipe.get_promoted_macros()) == 1
        assert "macro_promoted_id" in r_on.upgrade_attribution
    finally:
        settings.enable_macro_promotion = old_flag


def test_split_assertion_blocks_delimiters_and_shared_imports():
    from src.pipeline.behavioral_consensus import _split_assertion_blocks

    drv = PythonLanguageDriver()
    # Multi-line tests with blank lines inside `---` blocks + leading shared import block
    raw = (
        "```python\n"
        "import math\n"
        "\n"
        "---\n"
        "x = 4\n"
        "\n"
        "assert math.sqrt(x) == 2.0\n"
        "---\n"
        "y = 9\n"
        "\n"
        "assert math.sqrt(y) == 3.0\n"
        "```"
    )
    blks = _split_assertion_blocks(raw, driver=drv)
    assert len(blks) == 2
    assert all("import math" in b for b in blks)
    assert "math.sqrt(x) == 2.0" in blks[0]
    assert "math.sqrt(y) == 3.0" in blks[1]


def test_stage2_paraphrased_evidence_fallback_and_required_evidence():
    from src.frontends.neural_frontend import _slot_bool_grounded_in_prompt

    # Language-agnostic root-prefix match for booleans
    assert _slot_bool_grounded_in_prompt(True, "detailed", "standings with details") is True
    assert _slot_bool_grounded_in_prompt(True, "detailed", "flight delay notice") is False

    # Paraphrased _evidence must NOT poison directly grounded dict or ISO date values;
    # and `_evidence` must be in required schema keys in schema_aware mode.
    m = MorphismSpec(
        morphism_id="book.calc",
        module_name="book_tools",
        docstring="Book or calculate.",
        code_template="{r} = book.calc(area={area}, start_date={start_date})",
        domain={
            "area": SlotSpec(carrier="dict", value_class="literal", required=True),
            "start_date": SlotSpec(carrier="str", value_class="literal", required=True),
        },
        codomain={"r": SlotSpec(carrier="any", value_class="data", required=True)},
        primary_codomain_slot="r",
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Wall width 20ft and height 12ft, starting from 10th December 2022.",
        terms=[IntentTerm(id="n1", kind="call", intent="book calc", outputs=["r1"], params={})],
        deliverable="r1",
    )
    seen_required = []
    seen_props = []

    def _fake_gen(user_msg, schema, sys_prompt, **kw):
        seen_required.extend(schema["properties"]["n1"]["required"])
        seen_props.extend(schema["properties"]["n1"]["properties"].keys())
        return json.dumps({
            "n1": {
                "area": {"width": 20, "height": 12},
                "start_date": "2022-12-10",
                # Intentionally paraphrased non-verbatim spans
                "_evidence": {"area": "wall size is 20x12", "start_date": "December 10th, 2022"},
            }
        })

    binder = SchemaGroundedBinder(_fake_gen, allow_estimated_scalars=False)
    res = binder.bind(
        prog,
        {"n1": [CandidateMatch(morphism=m, morphism_id=m.morphism_id, module="book_tools", score=0.95, match_mode="hybrid")]},
        lattice=CarrierLattice(),
    )
    assert "_evidence" in seen_props
    assert "_evidence" not in seen_required
    params = res.program.terms[0].params
    assert params["area"].value == {"width": 20, "height": 12}
    assert params["start_date"].value == "2022-12-10"


def test_strata_pipeline_dual_import_object_signature_guard():
    # Simulate a duck-typed ObjectSignature loaded from another import root
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class ForeignObjectSig:
        carrier: str = "DataFrame"
        typestate: str = "any"
        accepted_states: tuple = ()
        module: str = ""
        properties: tuple = (("absent_keys", ("Name",)), ("schema_keys", ()), ("schema_keys_exact", False))
        property_polymorphic: bool = False
        invariants: tuple = ()
        resource_mode: str = "value"
        qualifier_tags: tuple = ()
        unit: object = None
        extra_axes: tuple = ()
        is_type_var: bool = False
        is_dynamic: bool = False

    m = MorphismSpec(
        morphism_id="df.drop",
        module_name="df_mod",
        code_template="{out} = {df}.drop({labels}, axis={axis})",
        domain={
            "df": SlotSpec(carrier="DataFrame", value_class="data", required=True),
            "labels": SlotSpec(carrier="any", value_class="literal", required=True),
            "axis": SlotSpec(carrier="int", value_class="literal", required=False, default_value=1),
        },
        codomain={"out": SlotSpec(carrier="DataFrame", value_class="data", required=True)},
        primary_domain_slot="df",
        primary_codomain_slot="out",
        row_effect="drop_keys",
        row_key_slots=["labels"],
    )
    pipe = StrataPipeline([m], CarrierLattice(), has_llm=False, enable_bidirectional_elaboration=False)
    res = pipe.run(
        "out = df.drop(df=dataframe, labels=['Name'], axis=1)",
        initial_env={"dataframe": ForeignObjectSig()},
        execute=False,
    )
    assert res.ok
    assert res.derivation is not None


def test_coalesce_unit_normalized_dict_subsumption():
    m = MorphismSpec(
        morphism_id="paint_requirement.calculate",
        module_name="bfcl_tools",
        docstring="Calculate paint required.",
        code_template="{r} = paint_requirement.calculate(area={area}, paint_coverage={paint_coverage}, exclusion={exclusion})",
        domain={
            "area": SlotSpec(carrier="dict", value_class="literal", required=True),
            "paint_coverage": SlotSpec(carrier="int", value_class="literal", required=True),
            "exclusion": SlotSpec(carrier="dict", value_class="literal", required=False),
        },
        codomain={"r": SlotSpec(carrier="any", value_class="data", required=True)},
        primary_codomain_slot="r",
        mutation_type="pure",
    )
    t1 = IntentTerm(
        id="n1",
        kind="call",
        intent="calculate wall paint",
        outputs=["r1"],
        params={
            "area": TermArg(value={"width": "20ft", "height": "12ft"}, provenance="prompt", value_class="literal"),
            "paint_coverage": TermArg(value=350, provenance="prompt", value_class="literal"),
        },
    )
    t2 = IntentTerm(
        id="n2",
        kind="call",
        intent="calculate wall paint excluding window",
        outputs=["r2"],
        params={
            "area": TermArg(value={"height": 12, "width": 20}, provenance="prompt", value_class="literal"),
            "paint_coverage": TermArg(value=350, provenance="prompt", value_class="literal"),
            "exclusion": TermArg(value={"area": 15, "type": "window"}, provenance="prompt", value_class="literal"),
        },
    )
    prog = ProgramTerm(source_mode="slm_compiled", raw_prompt="paint wall 20ft x 12ft exclude 15 sq.ft window", terms=[t1, t2], deliverable="r2")
    st1 = DerivationStep(kind="call", intent_term_id="n1", morphism_id=m.morphism_id, morphism=m, is_coercion=False, domain_wiring={}, codomain_sig=ObjectSignature(carrier="any"), step_cost=0.1, output_var="r1")
    st2 = DerivationStep(kind="call", intent_term_id="n2", morphism_id=m.morphism_id, morphism=m, is_coercion=False, domain_wiring={}, codomain_sig=ObjectSignature(carrier="any"), step_cost=0.1, output_var="r2")
    deriv = CandidateDerivation(steps=(st1, st2), total_cost=0.2)

    new_d, new_p, warns = _coalesce_redundant_pure_calls(deriv, prog, CarrierLattice())
    assert len(new_d.steps) == 1
    assert len(new_p.terms) == 1
    assert new_p.terms[0].params["area"].value == {"height": 12, "width": 20}
    assert new_p.terms[0].params["exclusion"].value == {"area": 15, "type": "window"}
    assert warns


def test_multi_fence_split_and_caller_only_self_test_framing():
    from src.pipeline.behavioral_consensus import _split_assertion_blocks

    drv = PythonLanguageDriver()
    raw = (
        "```python\n"
        "assert task_func(1) == 2\n"
        "```\n\n---\n\n"
        "```python\n"
        "assert task_func(3) == 4\n"
        "```"
    )
    blks = _split_assertion_blocks(raw, driver=drv)
    assert len(blks) == 2
    assert "task_func(1) == 2" in blks[0]
    assert "task_func(3) == 4" in blks[1]

    seen_user = []
    seen_sys = []

    def _fake_gen(u, sch, s, **kw):
        seen_user.append(u)
        seen_sys.append(s)
        return raw

    tests = synthesize_independent_self_tests(
        "You should write self-contained code starting with: def task_func(x):",
        generate_fn=_fake_gen,
        function_name="task_func",
        function_params=("x",),
        num_tests=2,
        driver=drv,
    )
    assert len(tests) == 2
    assert "ALREADY-DEFINED" in seen_user[0]
    assert "do NOT implement or redefine" in seen_user[0]
    assert "DO NOT define" in seen_sys[0]


def test_prefer_identity_on_tie_false_protects_strata_core():
    from src.pipeline.residual_selector import VerifiedResidualSelector

    c_id_short = ResidualCandidate(
        code="x = 1",
        source="identity_shortcut",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        examples_pass=True,
        witness_pass=True,
        static_clean=True,
        mdl_cost=0.0005,
    )
    c_res_longer = ResidualCandidate(
        code="x = 1  # verified core",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        examples_pass=True,
        witness_pass=True,
        static_clean=True,
        mdl_cost=0.0022,
    )
    # On an objective tie, strata_residual beats shorter identity_shortcut when prefer_identity_on_tie=False
    picked = VerifiedResidualSelector.select_best(
        [c_id_short, c_res_longer], prefer_identity_on_tie=False
    )
    assert picked is c_res_longer

    # When strata_residual fails an objective check, identity_shortcut still rescues
    c_res_fail = ResidualCandidate(
        code="x = bad",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        examples_pass=False,
        witness_pass=False,
        static_clean=False,
        mdl_cost=0.0001,
    )
    assert (
        VerifiedResidualSelector.select_best(
            [c_id_short, c_res_fail], prefer_identity_on_tie=False
        )
        is c_id_short
    )

    # DualExecutionConsensusSelector tie-break respects prefer_identity_on_tie=False
    cons_tie = DualExecutionConsensusSelector.select_best(
        [c_id_short, c_res_longer],
        [("", "assert True")],
        lambda code, spec: (True, None),
        prefer_identity_on_tie=False,
    )
    assert cons_tie.selected is c_res_longer

    # Strictly higher consensus pass count still lets identity_shortcut win
    cons_id_better = DualExecutionConsensusSelector.select_best(
        [c_id_short, c_res_longer],
        [("", "assert True")],
        lambda code, spec: (code == c_id_short.code, None),
        prefer_identity_on_tie=False,
    )
    assert cons_id_better.selected is c_id_short


def test_find_dropped_prompt_literals_unit_bearing_numeric():
    from types import SimpleNamespace
    from src.pipeline.conservation import find_dropped_prompt_literals

    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="paint wall 20ft by 12ft exclude window",
        terms=[
            IntentTerm(
                id="n1",
                kind="call",
                intent="calc",
                outputs=["r1"],
                params={
                    "width": TermArg(value="20ft", provenance="prompt", value_class="literal"),
                    "height": TermArg(value="12ft", provenance="prompt", value_class="literal"),
                    "dropped_num": TermArg(value="99ft", provenance="prompt", value_class="literal"),
                    "dropped_tag": TermArg(value="missing_tag", provenance="prompt", value_class="literal"),
                },
            )
        ],
    )
    lower_res = SimpleNamespace(
        steps=[
            SimpleNamespace(
                morphism_id="paint_requirement.calculate",
                bindings={"area": "{'height': 12, 'width': 20}"},
            )
        ],
        code="r1 = paint_requirement.calculate(area={'height': 12, 'width': 20})",
    )
    dropped = find_dropped_prompt_literals(prog, lower_res)
    assert "20ft" not in dropped
    assert "12ft" not in dropped
    assert "99ft" in dropped
    assert "missing_tag" in dropped


def test_asset_demand_entry_filter_in_retriever():
    m_file = MorphismSpec(
        morphism_id="io.iter_files",
        module_name="io_mod",
        docstring="Iterate over files on disk.",
        code_template="{r} = io_mod.iter_files({paths})",
        domain={"paths": SlotSpec(carrier="FilePath", value_class="external_asset", required=True)},
        codomain={"r": SlotSpec(carrier="list", value_class="data", required=True)},
    )
    m_loop = MorphismSpec(
        morphism_id="cf.while_loop",
        module_name="cf_mod",
        docstring="Process items in a while loop.",
        code_template="{r} = cf_mod.while_loop({cond})",
        domain={"cond": SlotSpec(carrier="str", value_class="literal", required=False)},
        codomain={"r": SlotSpec(carrier="any", value_class="data", required=True)},
    )
    ret = MorphismRetriever(
        [m_file, m_loop],
        lattice=CarrierLattice(),
        embed_fn=lambda texts, **kw: [[1.0, 0.0] for _ in texts],
    )
    t = IntentTerm(id="n1", kind="call", intent="while loop over data", outputs=["r1"], params={})
    prep_file, _ = ret._prepare_term_query(t, "slm_compiled", top_k=5, is_entry_term=True)
    assert prep_file is not None
    assert ret._is_morphism_type_feasible(m_file, prep_file) is False
    assert ret._is_morphism_type_feasible(m_loop, prep_file) is True


def test_refusal_policy_slot_coverage_and_vague_in_domain():
    from src.pipeline.refusal_policy import should_override_under_specified_with_ood

    # Non-conformal zero required slot coverage -> OOD even in low score
    assert (
        should_override_under_specified_with_ood(
            max_rr_pre=0.40,
            tau_pre=0.55,
            tau_ent_upper_pre=0.80,
            prompt="How do I find force angle?",
            top_steps_pre=[],
            pre_term_map={},
            can_entail_check=False,
            verify_entailment_fn=lambda *a, **kw: (True, ""),
            has_conformal_support=False,
            required_slot_coverage=0.0,
        )
        is True
    )
    # Non-conformal zero required slot coverage inside [tau_pre, tau_up) checks operation-level entailment (operation_only=True)
    seen_op_only = []
    out_cov = should_override_under_specified_with_ood(
        max_rr_pre=0.62,
        tau_pre=0.55,
        tau_ent_upper_pre=0.80,
        prompt="What is a holy book?",
        top_steps_pre=[object()],
        pre_term_map={},
        can_entail_check=True,
        verify_entailment_fn=lambda *a, **kw: (seen_op_only.append(kw.get("operation_only")), (False, "unentailed"))[1],
        has_conformal_support=False,
        required_slot_coverage=0.0,
    )
    assert out_cov is True
    assert seen_op_only[0] is True

    # Conformal lower gray band preserves UNDER_SPECIFIED when operation-level entailment passes
    assert (
        should_override_under_specified_with_ood(
            max_rr_pre=0.52,
            tau_pre=0.57,
            tau_ent_upper_pre=0.80,
            prompt="make a 2d platformer game",
            top_steps_pre=[object()],
            pre_term_map={},
            can_entail_check=True,
            verify_entailment_fn=lambda *a, **kw: (True, ""),
            tau_low_pre=0.45,
            has_conformal_support=True,
        )
        is False
    )


def test_canonicalize_enum_member_strict_no_edit_distance():
    from src.schema import canonicalize_enum_member

    # Strict closed-enum contract: never guess via edit distance
    assert canonicalize_enum_member("woman", ["men", "women"])[0] is False
    assert canonicalize_enum_member("guitar", ["Guitars", "Pianos"])[0] is False
    assert canonicalize_enum_member("cat", ["bat", "hat"])[0] is False
    assert canonicalize_enum_member("malx", ["male", "mall"])[0] is False
    assert canonicalize_enum_member("min", ["max", "mid"])[0] is False
    # Exact / casefolded / separator-collapsed canonicalization still works
    assert canonicalize_enum_member("pet friendly", ["pet_friendly", "quiet"]) == (True, "pet_friendly")


def test_elaborator_binop_shadow_import_and_deprecation():
    m_mat = MorphismSpec(
        morphism_id="NP_MATRIX",
        module_name="np_mod",
        code_template="{out} = np.matrix({data})",
        domain={"data": SlotSpec(carrier="any", value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier="ndarray", value_class="data", required=True)},
        deprecated_replacement="np.asarray",
    )
    idx = UniverseSignatureIndex.build([m_mat], loaded_modules=["np_mod"])
    elab = BidirectionalElaborator(idx, coercion_graph=None, lattice=CarrierLattice())

    # 1. Static BinOp guard catches int - list (ds1000_sklearn_885)
    r_bin = elab.elaborate_and_verify(
        "```python\ndist = 1 - simM\n```",
        initial_env={"simM": ObjectSignature(carrier="list")},
        allow_external_open_world=True,
    )
    assert not r_bin.ok
    assert r_bin.refusal_kind == "TYPE_MISMATCH"

    # 2. Shadowing local import stripped in is_function_body=True (ds1000_sklearn_874)
    r_imp = elab.elaborate_and_verify(
        "```python\nfrom sklearn.feature_extraction.text import TfidfVectorizer\nx = tfidf.transform(docs)\n```",
        initial_env={"tfidf": ObjectSignature(carrier="any", is_dynamic=True), "docs": ObjectSignature(carrier="list")},
        function_body_locals=["TfidfVectorizer"],
        is_function_body=True,
        allow_external_open_world=True,
    )
    assert r_imp.ok
    assert "from sklearn" not in r_imp.code

    # 3. Declarative deprecated_replacement emits DEPRECATED_API_USE (ds1000_sklearn_907)
    r_dep = elab.elaborate_and_verify(
        "```python\nimport np_mod as np\nm = np.matrix([[1, 2]])\n```",
        allow_external_open_world=True,
    )
    assert not r_dep.ok
    assert r_dep.refusal_kind == "DEPRECATED_API_USE"


def test_differential_self_test_synthesis():
    from src.pipeline.behavioral_consensus import synthesize_differential_self_tests

    drv = PythonLanguageDriver()

    def _fake_gen(u, sch, s, **kw):
        assert "Candidate A unique lines" in u
        assert "Candidate B unique lines" in u
        return "```python\nassert f(0) == 10\n---\nassert f(2) == 20\n```"

    tests = synthesize_differential_self_tests(
        "Spec",
        "def f(x):\n    return x * 5 + 10",
        "def f(x):\n    return x * 10",
        generate_fn=_fake_gen,
        function_name="f",
        function_params=("x",),
        num_tests=2,
        driver=drv,
    )
    assert len(tests) == 2
    assert "assert f(0) == 10" in tests[0][1]
    assert "assert f(2) == 20" in tests[1][1]


def test_ds1000_safe_setup_probe_extracts_list_and_df_columns():
    from benchmarks.external_ds1000 import extract_ds1000_initial_env

    prompt = (
        "<code>\n"
        "simM = [[1.0, 0.2], [0.2, 1.0]]\n"
        "meta = {'a': 1, 'b': 2}\n"
        "</code>\n"
        "BEGIN SOLUTION\n"
        "<code>\n"
    )
    env = extract_ds1000_initial_env("", prompt)
    assert "simM" in env
    sim_car = env["simM"].carrier if hasattr(env["simM"], "carrier") else env["simM"]
    assert sim_car.startswith("list")
    assert hasattr(env["meta"], "properties")
    assert dict(env["meta"].properties)["schema_keys"] == ("a", "b")
    assert dict(env["meta"].properties)["schema_keys_exact"] is True


def test_greedy_on_tie_residual_and_consensus_selection():
    from src.pipeline.residual_selector import ResidualCandidate, VerifiedResidualSelector
    from src.pipeline.behavioral_consensus import DualExecutionConsensusSelector

    c_noisy = ResidualCandidate(
        code="def f(x): return x + 1",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        examples_pass=True,
        witness_pass=True,
        edge_witness_pass=True,
        static_clean=True,
        is_greedy=False,
        mdl_cost=0.001,
    )
    c_greedy = ResidualCandidate(
        code="def f(x):\n    return x + 1",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        has_executable_body=True,
        examples_pass=True,
        witness_pass=True,
        edge_witness_pass=True,
        static_clean=True,
        is_greedy=True,
        mdl_cost=0.010,
    )
    # Exact tie prefers greedy candidate despite slightly higher MDL cost
    picked = VerifiedResidualSelector.select_best([c_noisy, c_greedy], prefer_identity_on_tie=False)
    assert picked is c_greedy

    res_tie = DualExecutionConsensusSelector.select_best(
        [c_noisy, c_greedy],
        [("", "assert f(1) == 2")],
        lambda code, spec: (True, None),
        prefer_identity_on_tie=False,
    )
    assert res_tie.selected is c_greedy

    # Strictly higher CodeT / test pass count from non-greedy still wins
    res_strict = DualExecutionConsensusSelector.select_best(
        [c_noisy, c_greedy],
        [("", "assert f(1) == 2")],
        lambda code, spec: (code == c_noisy.code, None),
        prefer_identity_on_tie=False,
    )
    assert res_strict.selected is c_noisy


def test_ds1000_prompt_prose_literal_fallback_ignores_code_context():
    from benchmarks.external_ds1000 import extract_ds1000_initial_env

    prompt = (
        "Given a distance matrix:\n"
        "       simM=[[0,0.6,0.8],[0.6,0,0.111],[0.8,0.111,0]]\n"
        "<code>\n"
        "import numpy as np\n"
        "simM = load_data()\n"
        "</code>\n"
        "cluster_labels = ... # put solution in this variable\n"
        "BEGIN SOLUTION\n"
        "<code>\n"
    )
    code_ctx = "secret_var = [[1, 2], [3, 4]]\n"
    env = extract_ds1000_initial_env(code_ctx, prompt)
    assert "simM" in env
    sim_car = env["simM"].carrier if hasattr(env["simM"], "carrier") else str(env["simM"])
    assert sim_car.startswith("list[list[")
    assert "secret_var" not in env


def test_elaborator_strips_redundant_absent_key_drop_but_catches_access():
    idx = UniverseSignatureIndex.build([], loaded_modules=[])
    elab = BidirectionalElaborator(idx, coercion_graph=None, lattice=CarrierLattice())
    df_sig = ObjectSignature(
        carrier="DataFrame",
        properties=(
            ("absent_keys", ("Name",)),
            ("schema_keys", ("Age", "Class")),
            ("schema_keys_exact", False),
        ),
        property_polymorphic=False,
    )
    # Redundant echoed drop is stripped cleanly
    r_drop = elab.elaborate_and_verify(
        '```python\ndataframe = dataframe.drop(["Name"], axis=1)\nx = dataframe["Age"]\n```',
        initial_env={"dataframe": df_sig},
        strip_pure_fixture_clobbers=True,
        allow_external_open_world=True,
    )
    assert r_drop.ok, r_drop.diagnostics
    assert ".drop(" not in r_drop.code

    # Genuine access of absent key still fails with SCHEMA_KEY_MISMATCH
    r_acc = elab.elaborate_and_verify(
        '```python\nx = dataframe["Name"]\n```',
        initial_env={"dataframe": df_sig},
        strip_pure_fixture_clobbers=True,
        allow_external_open_world=True,
    )
    assert not r_acc.ok
    assert r_acc.refusal_kind == "SCHEMA_KEY_MISMATCH"


def test_elaborator_strips_trailing_demo_calls_open_world_only():
    idx = UniverseSignatureIndex.build([], loaded_modules=[])
    elab = BidirectionalElaborator(idx, coercion_graph=None, lattice=CarrierLattice())
    src = (
        "```python\n"
        "def task_func(x):\n"
        "    return x + 1\n"
        "res = task_func(5)\n"
        "print(res)\n"
        "```"
    )
    r_ow = elab.elaborate_and_verify(
        src,
        function_name="task_func",
        function_params=("x",),
        allow_external_open_world=True,
        preserve_raw_if_unmodified=True,
    )
    assert r_ow.ok, r_ow.diagnostics
    assert "task_func(5)" not in r_ow.code
    assert "print(res)" not in r_ow.code

    r_cw = elab.elaborate_and_verify(
        src,
        function_name="task_func",
        function_params=("x",),
        allow_external_open_world=False,
        preserve_raw_if_unmodified=True,
    )
    assert r_cw.ok, r_cw.diagnostics
    assert "task_func(5)" in r_cw.code


def test_extract_numeric_tokens_dimension_specs_and_hex_guard():
    from src.pipeline.conservation import _extract_numeric_tokens

    assert _extract_numeric_tokens("verify on a 5x5 obstacle grid") == [5.0, 5.0]
    assert _extract_numeric_tokens("resize to 128X64x3 buffer") == [128.0, 64.0, 3.0]
    assert _extract_numeric_tokens("unicode 4\u00d77 tile") == [4.0, 7.0]
    assert _extract_numeric_tokens("mask 0x10 and var v2") == []


def test_planner_parsimony_tie_breaker_same_module_only():
    from src.categorical_planner import CategoricalPlanner
    from src.coercion_graph import CoercionSubcategory
    from src.intent_ir import IntentTerm, ProgramTerm
    from src.morphism_retriever import CandidateMatch

    m_try = MorphismSpec(
        morphism_id="CF_TRY_EXCEPT",
        module_name="cf_mod",
        docstring="Run action with try except fallback.",
        code_template="{result} = cf_mod.try_except({action}, {fallback}, {data})",
        domain={
            "data": SlotSpec(carrier="any", value_class="data", required=True),
            "action": SlotSpec(carrier="str", value_class="literal", required=False),
            "fallback": SlotSpec(carrier="str", value_class="literal", required=False),
        },
        codomain={"result": SlotSpec(carrier="any", value_class="data", required=True)},
    )
    m_try_else = MorphismSpec(
        morphism_id="CF_TRY_EXCEPT_ELSE",
        module_name="cf_mod",
        docstring="Run action with try except else fallback.",
        code_template="{result} = cf_mod.try_except_else({action}, {success}, {fallback}, {data})",
        domain={
            "data": SlotSpec(carrier="any", value_class="data", required=True),
            "action": SlotSpec(carrier="str", value_class="literal", required=False),
            "success": SlotSpec(carrier="str", value_class="literal", required=False),
            "fallback": SlotSpec(carrier="str", value_class="literal", required=False),
        },
        codomain={"result": SlotSpec(carrier="any", value_class="data", required=True)},
    )
    m_other_mod = MorphismSpec(
        morphism_id="ALT_TRY_EXCEPT_ELSE",
        module_name="other_mod",
        docstring="Run action with try except else fallback in another library.",
        code_template="{result} = other_mod.try_except_else({action}, {success}, {fallback}, {data})",
        domain=dict(m_try_else.domain),
        codomain=dict(m_try_else.codomain),
    )
    lat = CarrierLattice()
    planner = CategoricalPlanner(CoercionSubcategory([], lat), lat, morphisms=[m_try, m_try_else, m_other_mod])
    t1 = IntentTerm(id="n1", kind="call", intent="handle exceptions with try except", outputs=["r1"], params={})
    prog = ProgramTerm(source_mode="slm_compiled", raw_prompt="handle exceptions", terms=[t1], return_vars=["r1"])
    dres = planner.derive(
        prog,
        {
            "n1": [
                CandidateMatch(m_try, m_try.morphism_id, m_try.module_name, 0.90, "dense"),
                CandidateMatch(m_try_else, m_try_else.morphism_id, m_try_else.module_name, 0.90, "dense"),
            ]
        },
        initial_env={"x": ObjectSignature(carrier="any")},
    )
    assert dres.ok, dres.reason
    assert dres.chosen_derivation is not None
    assert dres.chosen_derivation.steps[0].morphism_id == "CF_TRY_EXCEPT"

    # Cross-module ambiguity MUST NOT be broken by parsimony tie-breaker
    dres_cross = planner.derive(
        prog,
        {
            "n1": [
                CandidateMatch(m_try, m_try.morphism_id, m_try.module_name, 0.90, "dense"),
                CandidateMatch(m_other_mod, m_other_mod.morphism_id, m_other_mod.module_name, 0.90, "dense"),
            ]
        },
        initial_env={"x": ObjectSignature(carrier="any")},
    )
    assert not dres_cross.ok
    assert dres_cross.refusal_kind == "AMBIGUITY"


def test_operation_only_entailment_exposes_required_params():
    from src.strata_pipeline import StrataPipeline
    from src.categorical_planner import DerivationStep

    m_vec = MorphismSpec(
        morphism_id="calculate_vector_angle",
        module_name="math_mod",
        docstring="Calculate angle of a vector from X and Y components.",
        code_template="{r} = math_mod.calculate_vector_angle({X_component}, {Y_component})",
        domain={
            "X_component": SlotSpec(carrier="float", value_class="literal", required=True),
            "Y_component": SlotSpec(carrier="float", value_class="literal", required=True),
            "use_degrees": SlotSpec(carrier="bool", value_class="literal", required=False, default_value=False),
        },
        codomain={"r": SlotSpec(carrier="float", value_class="data", required=True)},
    )
    seen_ops = []
    pipe = StrataPipeline(
        [m_vec],
        CarrierLattice(),
        has_llm=False,
        entailment_verify_fn=lambda p, ops, operation_only=False: (seen_ops.append((ops, operation_only)), (False, "mismatch"))[1],
    )
    step = DerivationStep(
        intent_term_id="n1",
        morphism=m_vec,
        morphism_id=m_vec.morphism_id,
        is_coercion=False,
        domain_wiring={},
        output_var="r1",
        codomain_sig=ObjectSignature(carrier="float"),
        step_cost=0.1,
    )
    ok, _ = pipe._verify_semantic_entailment("How do I find force angle?", [step], operation_only=True)
    assert ok is False
    assert seen_ops and seen_ops[0][1] is True
    assert "required_params: X_component, Y_component" in seen_ops[0][0]


def test_consensus_collection_preserves_first_accepted_greedy_sample():
    from src.strata_pipeline import StrataPipeline
    from src.config import settings

    old_cons = settings.enable_dual_execution_consensus
    old_k = settings.consensus_num_candidates
    old_tests = settings.consensus_num_tests
    old_id = settings.enable_residual_identity_shortcut
    settings.enable_dual_execution_consensus = True
    settings.consensus_num_candidates = 3
    settings.consensus_num_tests = 2
    settings.enable_residual_identity_shortcut = False
    try:
        call_temps = []

        def _fake_gen(u, sch, s, **kw):
            t = float(kw.get("temperature", 0.0) or 0.0)
            call_temps.append(t)
            if "assert" in s or "QA test caller" in s:
                return "```python\nassert add_one(1) == 2\n```"
            if t <= 0.0:
                return "```python\ndef add_one(x):\n    return x + 1\n```"
            # Noisy T>0 sample passes the exact same blind test (exact tie)
            return "```python\ndef add_one(x):\n    y = x + 1\n    return y\n```"

        pipe = StrataPipeline([], CarrierLattice(), has_llm=True, generate_fn=_fake_gen)
        res = pipe._run_bidirectional_elaboration(
            "Write def add_one(x) returning x + 1.",
            normalized_env={},
            init_ctx={},
            function_name="add_one",
            function_params=("x",),
            function_defaults={},
            target_var=None,
            expected_return_arity=None,
            expected_return_carriers=(),
            is_function_body=False,
            allow_external_open_world=True,
            warnings_acc=[],
            execute=False,
        )
        assert res.ok, res.error
        assert "y = x + 1" not in res.code
        assert res.upgrade_attribution.get("best_of_k_selected_idx", 0) == 0
    finally:
        settings.enable_dual_execution_consensus = old_cons
        settings.consensus_num_candidates = old_k
        settings.consensus_num_tests = old_tests
        settings.enable_residual_identity_shortcut = old_id


def test_in_universe_underdecomposed_multiclause_escalates_to_closed_j2():
    from src.strata_pipeline import StrataPipeline

    m_try = MorphismSpec(
        morphism_id="CF_TRY_EXCEPT",
        module_name="cf_mod",
        docstring="Handle exceptions with try except.",
        code_template="{r} = cf_mod.try_except({data})",
        domain={"data": SlotSpec(carrier="any", value_class="data", required=True)},
        codomain={"r": SlotSpec(carrier="any", value_class="data", required=True)},
    )
    calls = {"j2": 0}

    def _fake_gen(u, sch, s, **kw):
        if sch is None and "Synthesize clean, verified Python" in s:
            calls["j2"] += 1
            return "```python\ndef process(data):\n    while False:\n        pass\n    return data\n```"
        if sch is not None and "terms" in (sch.get("properties") or {}):
            return json.dumps({
                "terms": [{"id": "n1", "kind": "call", "intent": "handle exceptions", "inputs": [], "outputs": ["r1"], "params": {}}],
                "return_vars": ["r1"],
            })
        return json.dumps({"entailed": False, "mismatch_reason": "missing while loop and if-else"})

    pipe = StrataPipeline(
        [m_try],
        CarrierLattice(),
        has_llm=True,
        generate_fn=_fake_gen,
        embed_fn=lambda texts, **kw: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.68 for _ in docs],
        enable_bidirectional_elaboration=True,
    )
    res = pipe.run(
        "define a function that processes data with a while loop, branches on condition with if else, and handles exceptions with try except",
        initial_env={"data": ObjectSignature(carrier="any")},
        execute=False,
    )
    assert calls["j2"] >= 1
    assert res.ok or res.refusal_kind != "OUT_OF_UNIVERSE"


def test_ds1000_target_var_backtick_and_consumed_setup_literal_exclusion():
    from benchmarks.external_ds1000 import extract_ds1000_initial_env, extract_ds1000_target_var

    prompt = (
        "<code>\n"
        "import pandas as pd\n"
        "filename = 'animalData.csv'\n"
        "dataframe = pd.read_csv(filename, dtype='category')\n"
        "dataframe = dataframe.drop(['Name'], axis=1)\n"
        "cleanup = {'Class': {'A': 0, 'B': 1}}\n"
        "dataframe.replace(cleanup, inplace=True)\n"
        "</code>\n"
        "solve this question with example variable `logReg` and put prediction in `predict`\n"
        "BEGIN SOLUTION\n"
        "<code>\n"
    )
    assert extract_ds1000_target_var(prompt) == "predict"
    env = extract_ds1000_initial_env("", prompt)
    assert "dataframe" in env
    assert "filename" not in env
    assert "cleanup" not in env

    # Unconsumed literal dict stays in Gamma_0
    p_unconsumed = (
        "<code>\n"
        "simM = [[1.0, 0.2], [0.2, 1.0]]\n"
        "meta = {'a': 1, 'b': 2}\n"
        "</code>\n"
        "BEGIN SOLUTION\n"
        "<code>\n"
    )
    env2 = extract_ds1000_initial_env("", p_unconsumed)
    assert "meta" in env2
    assert "simM" in env2


def test_op_only_entailment_structured_schema_rejects_conceptual_or_inverse():
    from src.strata_pipeline import StrataPipeline, _OP_ONLY_ENTAILMENT_JSON_SCHEMA
    from src.categorical_planner import DerivationStep

    m_vec = MorphismSpec(
        morphism_id="calculate_vector_angle",
        module_name="math_mod",
        docstring="Calculate angle of a vector from X and Y components.",
        code_template="{r} = math_mod.calculate_vector_angle({X_component}, {Y_component})",
        domain={
            "X_component": SlotSpec(carrier="float", value_class="literal", required=True),
            "Y_component": SlotSpec(carrier="float", value_class="literal", required=True),
        },
        codomain={"r": SlotSpec(carrier="float", value_class="data", required=True)},
    )
    seen = []

    def _fake_gen(u, sch, s, **kw):
        seen.append((u, sch))
        return json.dumps({
            "requested_action": "conceptual advice",
            "candidate_action": "calculate vector angle",
            "is_conceptual_or_inverse": True,
            "entailed": True,
            "mismatch_reason": "advice question, not a tool call",
        })

    pipe = StrataPipeline([m_vec], CarrierLattice(), has_llm=True, generate_fn=_fake_gen)
    step = DerivationStep(
        intent_term_id="n1",
        morphism=m_vec,
        morphism_id=m_vec.morphism_id,
        is_coercion=False,
        domain_wiring={},
        output_var="r1",
        codomain_sig=ObjectSignature(carrier="float"),
        step_cost=0.1,
    )
    ok, reason = pipe._verify_semantic_entailment(
        "How do I find the angle of the force for a given momentum?",
        [step],
        term_by_id={"n1": IntentTerm(id="n1", kind="call", intent="misleading subgoal", outputs=["r1"], params={})},
        operation_only=True,
    )
    assert ok is False
    assert "advice" in reason
    assert seen and seen[0][1] == _OP_ONLY_ENTAILMENT_JSON_SCHEMA
    assert "[for subgoal:" not in seen[0][0]
    assert "ONLY the listed candidate operation(s) exist" in seen[0][0]


def test_c1_structural_object_signature_protocol():
    from dataclasses import dataclass
    from src.coercion_graph import coerce_object_signature, is_object_signature

    @dataclass(frozen=True)
    class ObjectSignature:  # Foreign class mimicking bare-import mismatch
        carrier: str
        typestate: str = "any"
        properties: tuple = ()
        resource_mode: str = "value"

    foreign = ObjectSignature(carrier="DataFrame", properties=(("schema_keys", ("a",)),))
    assert is_object_signature(foreign) is True
    canon = coerce_object_signature(foreign)
    assert canon is not None
    assert canon.carrier == "DataFrame"
    assert dict(canon.properties)["schema_keys"] == ("a",)
    assert is_object_signature({"carrier": "DataFrame"}) is False


def test_c3_c4_alias_precedence_and_module_method_separation():
    from src.drivers.python.bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex

    m_np = MorphismSpec(
        morphism_id="NP_ARRAY",
        module_name="numpy",
        code_template="{out} = np.array({x})",
        dependencies=["import numpy as np"],
        domain={"x": SlotSpec(carrier="any", value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier="ndarray", value_class="data", required=True)},
    )
    m_audio = MorphismSpec(
        morphism_id="AUDIO_NORM",
        module_name="audio",
        code_template="{out} = np.abs({x})",
        dependencies=["import numpy as np"],
        domain={"x": SlotSpec(carrier="audio_waveform", value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier="audio_waveform", value_class="data", required=True)},
    )
    m_fig_sup = MorphismSpec(
        morphism_id="MPL_FIG_SUPTITLE",
        module_name="matplotlib",
        code_template="{out} = {fig}.suptitle({t})",
        dependencies=["import matplotlib.pyplot as plt"],
        domain={
            "fig": SlotSpec(carrier="Figure", value_class="data", required=True),
            "t": SlotSpec(carrier="str", value_class="literal", required=True),
        },
        codomain={"out": SlotSpec(carrier="Text", value_class="data", required=True)},
    )
    # Without module_aliases, audio MUST NOT hijack np!
    idx = UniverseSignatureIndex.build([m_audio, m_np, m_fig_sup], loaded_modules=["audio", "numpy", "matplotlib"])
    assert idx.alias_to_module.get("np") == "numpy"

    # Module call plt.suptitle('Title') MUST NOT falsely match {fig}.suptitle(self, t)
    elab = BidirectionalElaborator(idx, coercion_graph=None, lattice=CarrierLattice())
    r_mod = elab.elaborate_and_verify(
        "```python\nimport matplotlib.pyplot as plt\nplt.suptitle('Y and Z')\n```",
        allow_external_open_world=False,
    )
    assert not r_mod.ok
    assert r_mod.refusal_kind == "OUT_OF_UNIVERSE_SYMBOL"


def test_c2_vectorized_broadcast_compare_propagation():
    from src.drivers.python.bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex

    m_where = MorphismSpec(
        morphism_id="NUMPY_WHERE",
        module_name="numpy",
        code_template="{out} = np.where({cond}, {x}, {y})",
        dependencies=["import numpy as np"],
        domain={
            "cond": SlotSpec(carrier="ndarray", value_class="data", required=True),
            "x": SlotSpec(carrier="any", value_class="data", required=True),
            "y": SlotSpec(carrier="any", value_class="data", required=True),
        },
        codomain={"out": SlotSpec(carrier="ndarray", value_class="data", required=True)},
    )
    idx = UniverseSignatureIndex.build(
        [m_where],
        loaded_modules=["numpy"],
        module_aliases={"numpy": ["np"]},
        trait_instances=[{"carrier": "ndarray", "trait": "vectorized_broadcast"}],
    )
    elab = BidirectionalElaborator(idx, coercion_graph=None, lattice=CarrierLattice())
    res = elab.elaborate_and_verify(
        "```python\nimport numpy as np\nz = np.where(arr > 0, arr, 0)\n```",
        initial_env={"arr": ObjectSignature(carrier="ndarray")},
        allow_external_open_world=False,
    )
    assert res.ok, res.diagnostics


def test_c5_duplicate_call_detection_catches_prereq_bindings():
    from types import SimpleNamespace
    from src.pipeline.entailment_repair import detect_duplicate_identical_calls

    s1 = SimpleNamespace(
        morphism_id="AETHERIS_LOCK",
        is_coercion=False,
        is_prerequisite=True,
        intent_term_id=None,
        bindings={"bench": "b1", "mode": "TEM00"},
    )
    s2 = SimpleNamespace(
        morphism_id="AETHERIS_LOCK",
        is_coercion=False,
        is_prerequisite=False,
        intent_term_id="n2",
        bindings={"bench": "b1", "mode": "TEM00"},
    )
    dups = detect_duplicate_identical_calls([s1, s2])
    assert dups and "AETHERIS_LOCK" in dups[0]


def test_phase3_requires_explicit_intent_and_module_coverage_floor():
    from src.coercion_graph import PrerequisiteGraph
    from src.strata_pipeline import StrataPipeline

    m_mem = MorphismSpec(
        morphism_id="SQLITE_CONNECT_MEMORY",
        module_name="sqlite3",
        docstring="Open an in-memory sqlite database.",
        code_template="{conn} = sqlite3.connect(':memory:')",
        domain={},
        codomain={"conn": SlotSpec(carrier="connection", typestate="sqlite3::open", value_class="data", required=True)},
        requires_explicit_intent=True,
    )
    m_pd = MorphismSpec(
        morphism_id="PD_READ",
        module_name="pandas",
        docstring="Read table with pandas.",
        code_template="{df} = pandas.read_sql({sql}, {conn})",
        domain={
            "sql": SlotSpec(carrier="str", value_class="literal", required=True),
            "conn": SlotSpec(carrier="connection", value_class="data", required=True),
        },
        codomain={"df": SlotSpec(carrier="DataFrame", value_class="data", required=True)},
    )
    # 1. Excluded from PrerequisiteGraph
    pg = PrerequisiteGraph.build([m_mem, m_pd], CarrierLattice())
    assert not any(e.morphism_id == "SQLITE_CONNECT_MEMORY" for e in getattr(pg, "edges", ()))

    # 2. Missing explicitly named loaded module ('pandas') triggers ENTAILMENT_MISMATCH instead of CERTIFIED_SMC
    def _fake_gen(u, sch, s, **kw):
        if sch is not None and "terms" in (sch.get("properties") or {}):
            return json.dumps({
                "terms": [{"id": "n1", "kind": "call", "intent": "connect db", "inputs": [], "outputs": ["r1"], "params": {}}],
                "return_vars": ["r1"],
            })
        return json.dumps({"requested_action": "x", "candidate_action": "y", "is_conceptual_or_inverse": False, "entailed": True})

    pipe = StrataPipeline(
        [m_mem, m_pd],
        CarrierLattice(),
        has_llm=True,
        generate_fn=_fake_gen,
        embed_fn=lambda texts, **kw: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.95 for _ in docs],
    )
    res = pipe.run("connect sqlite3 database and load table with pandas", execute=False)
    assert not res.ok
    assert res.refusal_kind == "ENTAILMENT_MISMATCH"


def test_phase4_spec_anchors_and_python_compiler():
    from src.pipeline.spec_witnesses import extract_specification_anchors
    from src.drivers.python_driver import PythonLanguageDriver

    prompt = (
        "Generate diagrams for sine and cosine. "
        "The sine plot is labeled 'Sine function', with x-axis labeled 'x' and y-axis labeled 'sin(x)'. "
        "The function should raise ValueError if input is empty. "
        "DataFrame with columns ['Product', 'Quantity', 'Price']. "
        "The function should output with:\n    tuple: (Figure, ndarray)"
    )
    anc = extract_specification_anchors(prompt)
    assert "Sine function" in anc.quoted_titles
    assert "x" in anc.quoted_xlabels
    assert "sin(x)" in anc.quoted_ylabels
    assert "ValueError" in anc.expected_exceptions
    assert anc.quoted_columns == ("Product", "Quantity", "Price")

    drv = PythonLanguageDriver()
    tests0 = drv.compile_spec_anchor_assertions(anc, function_name="task_func", function_params=())
    assert tests0 and "Sine function" in tests0[0][1]
    tests1 = drv.compile_spec_anchor_assertions(anc, function_name="task_func", function_params=("df",))
    assert tests1 and "ValueError" in tests1[0][1]

