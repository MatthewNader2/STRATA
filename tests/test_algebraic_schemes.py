from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex  # noqa: E402
from categorical_planner import CategoricalPlanner, DerivationStep, _check_external_assets  # noqa: E402
from coercion_graph import CarrierLattice, CoercionSubcategory, ObjectSignature  # noqa: E402
from config import settings  # noqa: E402
from derivation_lowerer import lower_and_emit  # noqa: E402
from frontends.neural_frontend import (  # noqa: E402
    IntentDecomposer,
    SchemaGroundedBinder,
    _has_few_shot_contamination,
    _is_path_or_uri_shape,
    _normalize_open_context_scaffolding,
    parse_slm_json_to_program_term,
)
from hole_synthesizer import synthesize_typed_hole  # noqa: E402
from intent_ir import IntentTerm, ProgramTerm, TermArg  # noqa: E402
from morphism_retriever import CandidateMatch  # noqa: E402
from scheme_db import compile_schemes_db, ensure_schemes_compiled, load_compiled_schemes  # noqa: E402
from schema import MorphismSpec, SlotSpec, coerce_literal_for_slot, is_value_compatible_with_slot  # noqa: E402
from drivers.python_driver import PythonLanguageDriver  # noqa: E402
from strata_pipeline import (  # noqa: E402
    StrataPipeline,
    _eta_contract_phantom_asset_loaders,
)

_extract_public_smoke_witness = PythonLanguageDriver().extract_public_smoke_witness


def _toy_morph(mid: str, mod: str, docstring: str, tmpl: str, dom: dict, cod: dict) -> MorphismSpec:
    return MorphismSpec(
        morphism_id=mid,
        module_name=mod,
        docstring=docstring,
        code_template=tmpl,
        domain={k: SlotSpec(**v) for k, v in dom.items()},
        codomain={k: SlotSpec(**v) for k, v in cod.items()},
    )


def test_compile_load_and_project_schemes_db(tmp_path: Path) -> None:
    db_file = tmp_path / "schemes.db"
    compiled = compile_schemes_db("schemes", db_file)
    assert compiled.schema_version == "scheme_v1"
    assert compiled.validate_trait_dag() == []
    assert len(compiled.schemes) >= 14
    assert compiled.trait_instances == []

    reloaded = load_compiled_schemes(db_file).with_trait_instances([
        {"carrier": "ndarray", "trait": "TensorLike", "module_hint": "numpy", "priority": 25},
        {"carrier": "ndarray", "trait": "NumericLike", "module_hint": "numpy", "priority": 20},
        {"carrier": "list", "trait": "SequenceLike", "priority": 10},
        {"carrier": "int", "trait": "NumericLike", "priority": 10},
    ])
    assert reloaded.fingerprint == compiled.fingerprint
    assert len(reloaded.schemes) == len(compiled.schemes)

    lattice = CarrierLattice(type_parents={"ndarray": {"object"}, "int": {"scalar"}, "list": {"object"}})
    proj = reloaded.project_for_universe(
        ["python_core", "numpy"], lattice, active_carriers=["ndarray", "int", "list"]
    )
    by_id = {m.morphism_id: m for m in proj}
    assert "ALG_POWER" in by_id
    assert "**" in by_id["ALG_POWER"].code_template and "np.power" not in by_id["ALG_POWER"].code_template
    assert "ALG_SLICE_STEP" in by_id
    assert "slice(" in by_id["ALG_SLICE_STEP"].code_template
    assert by_id["ALG_SLICE_STEP"].domain["obj"].carrier.lower() == "t<:trait::sliceable"
    assert by_id["ALG_SLICE_STEP"].codomain["out"].carrier == "T"
    assert "ALG_MAP_COMP" in by_id
    hole_meta = by_id["ALG_MAP_COMP"].domain["elem_expr"].hole_spec
    assert isinstance(hole_meta, dict) and hole_meta.get("bound_vars") == ["x"]


def test_hole_synthesizer_enumerative_and_scoped_guard() -> None:
    res = synthesize_typed_hole(
        {
            "slot_name": "pred_expr",
            "bound_vars": ["x"],
            "expected_carrier": "bool",
            "description": "elements strictly greater than 0",
        },
        {"limit": "int"},
        "keep elements x > 0",
    )
    assert res is not None and res.ok
    assert res.inferred_carrier == "bool"

    # Mutating or out-of-scope expression from a mock generator must be rejected cleanly
    bad_gen = lambda _u, _s, _sys: json.dumps({"expr": "secret_undef + x"})
    res_fallback = synthesize_typed_hole(
        {
            "slot_name": "elem_expr",
            "bound_vars": ["x"],
            "expected_carrier": "any",
            "description": "reverse each element",
        },
        {},
        "reverse order of x",
        generate_fn=bad_gen,
    )
    assert res_fallback is not None and res_fallback.ok
    assert "secret_undef" not in res_fallback.expr


def test_planner_relevant_context_prior_prefers_using_all_init_vars() -> None:
    m_single = _toy_morph(
        "OP_SINGLE",
        "demo",
        "Transform list alone",
        "{out} = len({arr})",
        {"arr": {"carrier": "list", "value_class": "data", "required": True}},
        {"out": {"carrier": "int", "value_class": "data", "required": True}},
    )
    m_both = _toy_morph(
        "OP_BOTH",
        "demo",
        "Take prefix with count",
        "{out} = {arr}[:{k}]",
        {
            "arr": {"carrier": "list", "value_class": "data", "required": True},
            "k": {"carrier": "int", "value_class": "literal", "required": True},
        },
        {"out": {"carrier": "list", "value_class": "data", "required": True}},
    )
    lattice = CarrierLattice(type_parents={"list": {"object"}, "int": {"scalar"}})
    cg = CoercionSubcategory.build([m_single, m_both], lattice)
    planner = CategoricalPlanner(cg, lattice, morphisms=[m_single, m_both])

    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="take first k items of arr",
        terms=[IntentTerm(id="n1", kind="call", intent="take prefix", inputs=["arr", "k"], outputs=["out"])],
        initial_context={"arr": "list", "k": "int"},
        target_var="out",
    )
    cands = {
        "n1": [
            CandidateMatch(morphism=m_single, morphism_id="OP_SINGLE", module="demo", score=0.95, match_mode="hybrid"),
            CandidateMatch(morphism=m_both, morphism_id="OP_BOTH", module="demo", score=0.75, match_mode="hybrid"),
        ]
    }
    res = planner.derive(
        prog,
        cands,
        initial_env={"arr": ObjectSignature(carrier="list"), "k": ObjectSignature(carrier="int")},
    )
    assert res.ok and res.chosen_derivation is not None
    assert res.chosen_derivation.steps[0].morphism_id == "OP_BOTH"


def test_resolve_module_constraints_core_only_and_orphan_asset_fallback() -> None:
    morphs = [
        _toy_morph(
            f"MOD{i}_OP",
            f"mod_{i}",
            f"Op in mod {i}",
            "{y} = {x}",
            {"x": {"carrier": "str", "value_class": "external_asset", "slot_role": "destination", "required": True}},
            {"y": {"carrier": "str", "value_class": "data", "required": True}},
        )
        for i in range(7)
    ] + [
        _toy_morph(
            "PY_LEN",
            "python_core",
            "Length",
            "{y} = len({x})",
            {"x": {"carrier": "list", "value_class": "data", "required": True}},
            {"y": {"carrier": "int", "value_class": "data", "required": True}},
        )
    ]
    pipe = StrataPipeline(morphs, CarrierLattice(), core_modules={"python_core"})
    prog_core_only = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="run custom hardware operation on mod_0",
        terms=[IntentTerm(id="n1", intent="op", outputs=["y"])],
        required_modules=["python_core"],
    )
    err, allowed, _, _ = pipe._resolve_module_constraints(prog_core_only)
    assert err is None
    assert allowed is None

    # Asset fallback: missing direct dest_path recovers orphan asset in universe, while empty assets still fails
    term_missing_param = IntentTerm(
        id="n1",
        intent="emit file",
        params={"x": TermArg(value=None, provenance="missing", value_class="external_asset")},
        outputs=["y"],
    )
    ok_a, miss_a, _, _ = _check_external_assets(
        term_missing_param,
        morphs[0],
        {"a1": "calibration.cym"},
        orphan_asset_keys=["a1"],
    )
    assert ok_a and not miss_a

    ok_empty, miss_empty, _, _ = _check_external_assets(term_missing_param, morphs[0], {}, orphan_asset_keys=[])
    assert not ok_empty and miss_empty


def test_compositional_semantic_entailment_full_chain() -> None:
    """Compositional semantic entailment inspects all steps without truncation or contrast regexes."""
    recorded_prompts: list[str] = []

    def _gen(u_msg: str, *_a, **_kw) -> str:
        recorded_prompts.append(u_msg)
        return '{"entailed": true, "mismatch_reason": null}'

    py_core = json.loads((ROOT_DIR / "modules" / "python_core.json").read_text(encoding="utf-8"))
    pipe = StrataPipeline.from_modules([py_core], has_llm=True, generate_fn=_gen)
    steps = [
        DerivationStep(
            intent_term_id=f"n{i}",
            morphism=SimpleNamespace(
                morphism_id=f"DEMO_STEP_{i}",
                docstring=f"Step {i} operation.",
                domain={},
            ),
            morphism_id=f"DEMO_STEP_{i}",
            is_coercion=False,
            domain_wiring={},
            output_var=f"v{i}",
            codomain_sig=ObjectSignature(carrier="str"),
            step_cost=0.1,
        )
        for i in range(1, 7)
    ]
    terms_map = {
        f"n{i}": IntentTerm(id=f"n{i}", intent=f"perform step {i}", outputs=[f"v{i}"])
        for i in range(1, 7)
    }
    ok, _ = pipe._verify_semantic_entailment(
        "run 6 step workflow",
        steps,
        term_by_id=terms_map,
    )
    assert ok
    assert len(recorded_prompts) == 1
    assert "6. DEMO_STEP_6" in recorded_prompts[0]
    assert "6 step(s)" in recorded_prompts[0]


def test_elaborator_function_body_scope_and_fixture_stripping() -> None:
    morphs = [
        _toy_morph(
            "DEMO_POWER",
            "demo",
            "Raise base to exponent",
            "{out} = {a} ** {p}",
            {
                "a": {"carrier": "list", "value_class": "data", "required": True},
                "p": {"carrier": "int", "value_class": "literal", "required": True},
            },
            {"out": {"carrier": "list", "value_class": "data", "required": True}},
        )
    ]
    lattice = CarrierLattice(type_parents={"list": {"object"}, "int": {"scalar"}})
    cg = CoercionSubcategory.build(morphs, lattice)
    idx = UniverseSignatureIndex.build(morphs, ["demo"])
    elab = BidirectionalElaborator(idx, cg, lattice)

    bad_res = elab.elaborate_and_verify(
        "def f(a, power=5):\n    return example_a",
        initial_env={"example_a": "list", "a": "list", "power": "int"},
        function_name="f",
        function_params=["a", "power"],
        function_defaults={"power": 5},
        is_function_body=True,
    )
    assert not bad_res.ok and bad_res.refusal_kind == "UNDEFINED_NAME"

    chained_code = (
        "names = ['a', 'b']\n"
        "times = [1, 2]\n"
        "df = dict(zip(names, times))\n"
        "res = len(df)"
    )
    stripped_res = elab.elaborate_and_verify(
        chained_code,
        initial_env={"names": "list", "times": "list", "df": "dict"},
        target_var="res",
        strip_pure_fixture_clobbers=True,
    )
    assert stripped_res.ok
    assert set(stripped_res.stripped_fixture_vars) == {"names", "times", "df"}


def test_judgment1_primary_and_judgment2_fallback_routing() -> None:
    # Build >20 non-core morphisms so Judgment 2 eligibility applies on open-context tasks
    morphs = [
        _toy_morph(
            f"MOD_OP_{i}",
            "demo_pkg",
            f"Operation {i}",
            "{y} = {x}",
            {"x": {"carrier": "any", "value_class": "data", "required": True}},
            {"y": {"carrier": "any", "value_class": "data", "required": True}},
        )
        for i in range(25)
    ]
    lattice = CarrierLattice(type_parents={"list": {"object"}, "int": {"scalar"}})
    ensure_schemes_compiled("schemes", "schemes/schemes.db")
    schemes = load_compiled_schemes("schemes/schemes.db").with_trait_instances([
        {"carrier": "list", "trait": "SequenceLike", "priority": 10},
        {"carrier": "int", "trait": "NumericLike", "priority": 10},
    ])

    # 1. Judgment 1 succeeds directly via algebraic schemes without calling Judgment 2
    def _j1_gen(prompt: str, schema: object = None, sys_prompt: str = "", **kw: object) -> str:
        return json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [
                    {
                        "id": "n1",
                        "kind": "call",
                        "intent": "slice leading items of seq up to stop 3",
                        "inputs": ["seq"],
                        "outputs": ["result"],
                        "params": {"stop": 3},
                    }
                ],
                "deliverable": "result",
                "ambiguities": [],
            }
        )

    old_wit = settings.enable_witness_cegis
    settings.enable_witness_cegis = False
    try:
        pipe1 = StrataPipeline(
            morphs,
            lattice,
            has_llm=True,
            generate_fn=_j1_gen,
            embed_fn=lambda texts, **_kw: [[1.0] for _ in texts],
            rerank_fn=lambda q, docs: [0.97 if "ALG_SLICE_STEP" in d else 0.1 for d in docs],
            scheme_universe=schemes,
        )
        res1 = pipe1.run(
            "get first 3 items of seq",
            initial_env={"seq": "list"},
            target_var="result",
            synthesis_mode="auto",
        )
        assert res1.ok and res1.program is not None
        assert "seq[slice(" in res1.code
        assert not any("Judgment 2" in w for w in res1.warnings)

        # 2. When Judgment 1 cannot parse or derive, auto mode cleanly invokes Judgment 2 fallback
        def _j2_only_gen(prompt: str, schema: object = None, sys_prompt: str = "", **kw: object) -> str:
            if schema is not None:
                return "not valid json for stage 1"
            return "```python\nresult = seq[:3]\n```"

        pipe2 = StrataPipeline(
            morphs,
            lattice,
            has_llm=True,
            generate_fn=_j2_only_gen,
            embed_fn=lambda texts, **_kw: [[1.0] for _ in texts],
            scheme_universe=schemes,
        )
        res2 = pipe2.run(
            "get first 3 items of seq",
            initial_env={"seq": "list"},
            target_var="result",
            synthesis_mode="auto",
        )
        assert res2.ok
        assert "seq[:3]" in res2.code
        assert any("Judgment 2" in w for w in res2.warnings)
    finally:
        settings.enable_witness_cegis = old_wit


def test_bipartite_slot_wiring_preserves_gamma0_order_and_carrier_specificity() -> None:
    m_pow = _toy_morph(
        "ALG_POWER",
        "algebraic_schemes",
        "Raise base to exponent power",
        "{out} = {base} ** {exp}",
        {
            "base": {"carrier": "any", "value_class": "data", "required": True, "description": "Base operand"},
            "exp": {"carrier": "int", "value_class": "data", "required": True, "description": "Exponent power"},
        },
        {"out": {"carrier": "any", "value_class": "data", "required": True}},
    )
    m_idx = _toy_morph(
        "ALG_ROW_PERMUTE",
        "algebraic_schemes",
        "Reorder rows of table using row order list",
        "{out} = {table}.loc[{order}]",
        {
            "table": {"carrier": "DataFrame", "value_class": "data", "required": True, "description": "Input table"},
            "order": {"carrier": "list", "value_class": "data", "required": True, "description": "Row order sequence"},
        },
        {"out": {"carrier": "DataFrame", "value_class": "data", "required": True}},
    )
    lattice = CarrierLattice(
        type_parents={
            "ndarray": {"object"},
            "DataFrame": {"object"},
            "list": {"object"},
            "int": {"scalar"},
        }
    )
    planner = CategoricalPlanner(
        CoercionSubcategory.build([m_pow, m_idx], lattice),
        lattice,
        morphisms=[m_pow, m_idx],
    )

    # Even when power: int precedes a: ndarray in initial_context, bipartite matching binds base=a, exp=power
    prog_pow = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="raise a to power",
        terms=[IntentTerm(id="n1", intent="raise a to power", inputs=[], outputs=["res"], params={})],
        initial_context={"power": "int", "a": "ndarray"},
        deliverable="res",
    )
    cands_pow = {
        "n1": [CandidateMatch(morphism=m_pow, morphism_id="ALG_POWER", module="algebraic_schemes", score=0.95, match_mode="dense")]
    }
    res_pow = planner.derive(
        prog_pow,
        cands_pow,
        initial_env={
            "power": ObjectSignature(carrier="int", properties=(("rank", 0),), property_polymorphic=True),
            "a": ObjectSignature(carrier="ndarray", properties=(("rank", 2),), property_polymorphic=True),
        },
    )
    assert res_pow.ok and res_pow.chosen_derivation is not None
    assert res_pow.chosen_derivation.steps[0].domain_wiring == {"base": "a", "exp": "power"}

    prog_idx = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="reorder df rows by List",
        terms=[IntentTerm(id="n1", intent="reorder df", inputs=[], outputs=["res"], params={})],
        initial_context={"df": "DataFrame", "List": "list"},
        deliverable="res",
    )
    cands_idx = {
        "n1": [CandidateMatch(morphism=m_idx, morphism_id="ALG_ROW_PERMUTE", module="algebraic_schemes", score=0.95, match_mode="dense")]
    }
    res_idx = planner.derive(
        prog_idx,
        cands_idx,
        initial_env={
            "df": ObjectSignature(carrier="DataFrame", properties=(("rank", 2),), property_polymorphic=True),
            "List": ObjectSignature(carrier="list", properties=(("rank", 1),), property_polymorphic=True),
        },
    )
    assert res_idx.ok and res_idx.chosen_derivation is not None
    assert res_idx.chosen_derivation.steps[0].domain_wiring == {"table": "df", "order": "List"}


def test_relevant_context_algebraic_closure() -> None:
    m_sort = _toy_morph(
        "ALG_ARGSORT_DESC",
        "algebraic_schemes",
        "Sort indices of array in descending order",
        "{out} = sorted(range(len({obj})), key=lambda i: {obj}[i], reverse=True)",
        {"obj": {"carrier": "ndarray", "value_class": "data", "required": True}},
        {"out": {"carrier": "ndarray", "properties": {"rank": 1}, "property_polymorphic": True, "value_class": "data", "required": True}},
    )
    m_take = _toy_morph(
        "ALG_PREFIX_TAKE",
        "algebraic_schemes",
        "Take or slice the first N leading elements of an array or sequence",
        "{out} = {obj}[:{count}]",
        {
            "obj": {"carrier": "any", "properties": {}, "property_polymorphic": True, "value_class": "data", "required": True},
            "count": {"carrier": "int", "properties": {"rank": 0}, "property_polymorphic": True, "value_class": "literal", "required": True, "description": "Number of leading elements N to keep."},
        },
        {"out": {"carrier": "any", "properties": {}, "property_polymorphic": True, "value_class": "data", "required": True}},
    )
    lattice = CarrierLattice(type_parents={"ndarray": {"object"}, "int": {"scalar"}})
    planner = CategoricalPlanner(
        CoercionSubcategory.build([m_sort, m_take], lattice),
        lattice,
        morphisms=[m_sort, m_take],
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="get first N largest element indices from array a",
        terms=[IntentTerm(id="n1", intent="sort array descending", inputs=["a"], outputs=["idx"], params={})],
        initial_context={"a": "ndarray", "N": "int"},
        deliverable="idx",
    )
    cands = {
        "n1": [CandidateMatch(morphism=m_sort, morphism_id="ALG_ARGSORT_DESC", module="algebraic_schemes", score=0.95, match_mode="dense")]
    }
    res = planner.derive(
        prog,
        cands,
        initial_env={
            "a": ObjectSignature(carrier="ndarray", properties=(("rank", 1),), property_polymorphic=True),
            "N": ObjectSignature(carrier="int", properties=(("rank", 0),), property_polymorphic=True),
        },
    )
    assert res.ok and res.chosen_derivation is not None
    step_ids = [s.morphism_id for s in res.chosen_derivation.steps]
    assert step_ids == ["ALG_ARGSORT_DESC", "ALG_PREFIX_TAKE"]
    assert res.chosen_derivation.unused_context_count == 0
    assert res.chosen_derivation.steps[-1].domain_wiring["count"] == "N"


def test_observational_witness_extracts_literal_and_shape() -> None:
    prompt_det = (
        "Return 2 * x.\n"
        ">>> double(3)\n"
        "6\n"
    )
    wit_det = _extract_public_smoke_witness(prompt_det, "double", ("x",), None, is_function_body=True)
    assert wit_det is not None
    setup_d, assert_d = wit_det
    assert "assert callable(double)" in assert_d and "double(3)" in assert_d

    ns_bad: dict = {}
    failed = False
    try:
        exec(setup_d + "\ndef double(x):\n    return x + 1\n" + assert_d, ns_bad)
    except AssertionError:
        failed = True
    assert failed

    ns_good: dict = {}
    exec(setup_d + "\ndef double(x):\n    return 2 * x\n" + assert_d, ns_good)

    # Prose-only open-context prompts must NOT scrape shapes or literals heuristically
    prompt_prose_only = (
        "Convert array a of shape (75, 4) into a 3D array whose shape becomes (4, 15, 5).\n"
        "<code>\nimport numpy as np\na = np.random.randint(0, 10, (75, 4))\n</code>\n"
        "this is (2, 2)\n"
        "BEGIN SOLUTION\n<code>\n"
    )
    assert _extract_public_smoke_witness(prompt_prose_only, None, (), "result", is_function_body=False) is None


def test_stage1_to_stage2_stem_aligned_param_conservation() -> None:
    m_mod = _toy_morph(
        "configure_modulator",
        "aetheris",
        "Configure optical modulator lanes and rate",
        "configure_modulator(lane_count={lane_count})",
        {
            "lane_count": {
                "carrier": "int",
                "value_class": "literal",
                "required": False,
                "default_value": 8,
                "description": "Modulator lane count.",
            }
        },
        {"status": {"carrier": "bool", "value_class": "data", "required": True}},
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Configure modulator with 16 lanes.",
        terms=[
            IntentTerm(
                id="n1",
                intent="configure modulator",
                params={"lane": TermArg(value=16, provenance="prompt", value_class="literal")},
                outputs=["ok1"],
            )
        ],
    )
    # Stage-2 LLM would never even need to be invoked if aligned deterministically
    binder = SchemaGroundedBinder(generate_fn=lambda *a, **k: "{}")
    res = binder.bind(
        prog,
        {"n1": [CandidateMatch(morphism=m_mod, morphism_id="configure_modulator", module="aetheris", score=0.95, match_mode="dense")]},
    )
    bound_term = res.program.terms[0]
    assert "lane_count" in bound_term.params
    assert bound_term.params["lane_count"].value == 16
    assert bound_term.params["lane_count"].provenance == "prompt"
    assert "lane" not in bound_term.params


def test_few_shot_exemplar_leakage_triggers_zero_shot_retry() -> None:
    calls: list = []

    def _mock_gen(user_msg: str, schema: object = None, sys_prompt: str = "", **kw: object) -> str:
        fs = kw.get("few_shot")
        calls.append(len(fs) if isinstance(fs, list) else -1)
        if fs:
            return json.dumps(
                {
                    "assets": {},
                    "required_modules": [],
                    "terms": [
                        {
                            "id": "n1",
                            "intent": "invoke acme_op",
                            "inputs": ["a"],
                            "outputs": ["result"],
                            "params": {"N": 3},
                        }
                    ],
                    "deliverable": "result",
                }
            )
        return json.dumps(
            {
                "assets": {},
                "required_modules": ["numpy"],
                "terms": [
                    {
                        "id": "n1",
                        "intent": "get indices of N largest elements in descending order",
                        "inputs": ["a", "N"],
                        "outputs": ["result"],
                        "params": {},
                    }
                ],
                "deliverable": "result",
            }
        )

    decomp = IntentDecomposer(_mock_gen)
    res = decomp.compile(
        "get the indices of the N largest values in array a",
        loaded_modules=["numpy"],
        initial_context={"a": "ndarray", "N": "int"},
        target_var="result",
    )
    assert res.ok and res.term is not None
    assert len(calls) == 2 and calls[0] > 0 and calls[1] == 0
    assert "acme_op" not in res.term.terms[0].intent
    assert any("few-shot exemplar leakage" in w for w in res.warnings)

    # Legitimate domain step named "save output" must NOT falsely trigger exemplar contamination
    legit_prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="load image input.png and write output to edges.png",
        terms=[
            IntentTerm(id="n1", intent="load image", outputs=["img"]),
            IntentTerm(id="n2", intent="save output", inputs=["img"], outputs=["out"]),
        ],
    )
    assert not _has_few_shot_contamination(legit_prog, legit_prog.raw_prompt)


def test_bare_backslash_rejected_as_external_asset() -> None:
    assert not _is_path_or_uri_shape("\\")
    assert not _is_path_or_uri_shape("/")
    assert not _is_path_or_uri_shape("./")
    assert not _is_path_or_uri_shape("../")
    assert _is_path_or_uri_shape("/tmp/data.csv")
    assert _is_path_or_uri_shape("input.png")


def test_trait_qualified_carrier_projection_blocks_unsound_iloc(tmp_path: Path) -> None:
    db_file = tmp_path / "schemes.db"
    compiled = compile_schemes_db("schemes", db_file).with_trait_instances([
        {"carrier": "ndarray", "trait": "TensorLike", "module_hint": "numpy", "priority": 25},
        {"carrier": "DataFrame", "trait": "Tabular", "module_hint": "pandas", "priority": 25},
        {"carrier": "list", "trait": "SequenceLike", "priority": 10},
        {"carrier": "int", "trait": "NumericLike", "priority": 10},
    ])
    base_lattice = CarrierLattice(
        type_parents={
            "ndarray": {"object"},
            "DataFrame": {"object"},
            "list": {"object"},
            "int": {"scalar"},
        }
    )
    aug_lattice = compiled.augment_lattice(base_lattice, ["python_core", "numpy", "pandas"])
    proj = compiled.project_for_universe(
        ["python_core", "numpy", "pandas"],
        base_lattice,
        active_carriers=["ndarray", "DataFrame", "list", "int"],
    )
    by_id = {m.morphism_id: m for m in proj}
    assert "ALG_INDEX_SELECT" in by_id
    assert "ALG_SLICE_STEP" in by_id

    pd_manifest = json.loads((ROOT_DIR / "modules" / "pandas.json").read_text(encoding="utf-8"))
    iloc_morph = next(
        MorphismSpec(**m)
        for m in pd_manifest["morphisms"]
        if m["morphism_id"] == "PD_ILOC_SELECT"
    )

    from coercion_graph import signatures_unify

    iloc_df_dom = ObjectSignature.from_slot(iloc_morph.domain["df"], "pandas")
    iloc_idx_dom = ObjectSignature.from_slot(iloc_morph.domain["indexer"], "pandas")
    idx_dom = ObjectSignature.from_slot(by_id["ALG_INDEX_SELECT"].domain["obj"], "algebraic_schemes")
    slice_dom = ObjectSignature.from_slot(by_id["ALG_SLICE_STEP"].domain["obj"], "algebraic_schemes")

    nd_sig = ObjectSignature(carrier="ndarray", properties=(("rank", 2),), property_polymorphic=True)
    df_sig = ObjectSignature(carrier="DataFrame", properties=(("rank", 2),), property_polymorphic=True)
    lst_sig = ObjectSignature(carrier="list", properties=(("rank", 1),), property_polymorphic=True)
    int_sig = ObjectSignature(carrier="int", properties=(("rank", 0),))

    assert not signatures_unify(nd_sig, iloc_df_dom, aug_lattice)
    assert signatures_unify(df_sig, iloc_df_dom, aug_lattice)
    assert signatures_unify(nd_sig, idx_dom, aug_lattice)
    assert not signatures_unify(int_sig, slice_dom, aug_lattice)
    assert not signatures_unify(df_sig, iloc_idx_dom, aug_lattice)
    assert signatures_unify(lst_sig, iloc_idx_dom, aug_lattice)
    assert signatures_unify(nd_sig, iloc_idx_dom, aug_lattice)


def test_clause_local_anti_stealing_and_literal_conservation() -> None:
    m_mount = _toy_morph(
        "mount_optical_table",
        "aetheris",
        "Mount optical table at wavelength nm",
        "mount_optical_table(wavelength_nm={wavelength_nm})",
        {
            "wavelength_nm": {"carrier": "float", "value_class": "literal", "required": False, "default_value": 1550.0, "description": "Wavelength in nm."},
        },
        {"bench": {"carrier": "Bench", "value_class": "data", "required": True}},
    )
    m_sweep = _toy_morph(
        "sweep_fringe_interferogram",
        "aetheris",
        "Sweep fringe interferogram over span_pm with frames",
        "sweep_fringe_interferogram(span_pm={span_pm}, frames={frames})",
        {
            "span_pm": {"carrier": "float", "value_class": "literal", "required": False, "default_value": 40.0, "description": "Sweep span in picometers."},
            "frames": {"carrier": "int", "value_class": "literal", "required": False, "default_value": 512, "description": "Captured frame count."},
        },
        {"fringes": {"carrier": "Fringes", "value_class": "data", "required": True}},
    )
    m_park = _toy_morph(
        "park_optical_table",
        "aetheris",
        "Park optical table",
        "park_optical_table()",
        {},
        {"status": {"carrier": "bool", "value_class": "data", "required": True}},
    )
    prompt = (
        "mount optical table at wavelength 1550.0 nm, "
        "sweep fringe interferogram over 65.0 pm with 1024 frames, "
        "and park optical table"
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt=prompt,
        terms=[
            IntentTerm(
                id="n1",
                intent="mount optical table at wavelength 1550.0 nm",
                params={"wavelength_nm": TermArg(value=1550.0, provenance="prompt", value_class="literal")},
                outputs=["b1"],
            ),
            IntentTerm(
                id="n2",
                intent="sweep fringe interferogram over 65.0 pm with 1024 frames",
                # Simulate Stage-1 omitting span_pm while Stage-2 steals 1550.0 from clause 1
                params={"frames": TermArg(value=1024, provenance="prompt", value_class="literal")},
                inputs=["b1"],
                outputs=["f1"],
            ),
            IntentTerm(
                id="n3",
                intent="park optical table",
                params={},
                inputs=["b1"],
                outputs=["ok"],
            ),
        ],
    )
    # Grounded Stage-2 literal (65.0) is accepted; ungrounded (999.0) is rejected
    binder_ok = SchemaGroundedBinder(
        generate_fn=lambda *a, **k: json.dumps({"n2": {"span_pm": 65.0}})
    )
    binder_bad = SchemaGroundedBinder(
        generate_fn=lambda *a, **k: json.dumps({"n2": {"span_pm": 999.0}})
    )
    cands = {
        "n1": [CandidateMatch(morphism=m_mount, morphism_id="mount_optical_table", module="aetheris", score=0.95, match_mode="dense")],
        "n2": [CandidateMatch(morphism=m_sweep, morphism_id="sweep_fringe_interferogram", module="aetheris", score=0.95, match_mode="dense")],
        "n3": [CandidateMatch(morphism=m_park, morphism_id="park_optical_table", module="aetheris", score=0.95, match_mode="dense")],
    }
    res = binder_ok.bind(prog, cands)
    n2 = res.program.terms[1]
    assert n2.params["span_pm"].value == 65.0
    assert n2.params["span_pm"].provenance == "prompt"
    res_bad = binder_bad.bind(prog, cands)
    assert "span_pm" not in res_bad.program.terms[1].params

    # Stage-1 alias (`frame_rate=1024` -> `frames=1024`) aligns cleanly to schema slot
    prog_alias = prog.model_copy(
        update={
            "terms": [
                prog.terms[0],
                prog.terms[1].model_copy(
                    update={
                        "params": {
                            "frame_rate": TermArg(value=1024, provenance="prompt", value_class="literal"),
                        }
                    }
                ),
                prog.terms[2],
            ]
        }
    )
    res_alias = binder_ok.bind(prog_alias, cands)
    n2_alias = res_alias.program.terms[1]
    assert n2_alias.params["frames"].value == 1024
    assert n2_alias.params["span_pm"].value == 65.0


def test_open_context_scaffolding_and_phantom_loader_normalization() -> None:
    raw_json = json.dumps(
        {
            "assets": {},
            "required_modules": [],
            "terms": [
                {"id": "init_array", "kind": "bind", "intent": "Bind existing array", "inputs": ["a"], "outputs": []},
                {"id": "init_N", "kind": "bind", "intent": "Bind existing N", "inputs": ["N"], "outputs": []},
                {"id": "get_max", "kind": "call", "intent": "Get indices of N largest elements", "inputs": ["init_array", "init_N"], "outputs": ["idx"]},
                {"id": "assign_res", "kind": "bind", "intent": "Alias result to idx", "inputs": ["idx"], "outputs": ["result"]},
            ],
            "deliverable": "result",
        }
    )
    parsed = parse_slm_json_to_program_term(
        raw_json,
        "Get indices of N largest elements in array a",
        initial_context={"a": "ndarray", "N": "int"},
        target_var="result",
    )
    assert parsed.ok and parsed.term is not None
    assert [t.id for t in parsed.term.terms] == ["get_max"]
    assert parsed.term.deliverable == "idx"

    # Phantom ungrounded asset loader eta-contraction
    m_read = _toy_morph(
        "PD_READ_CSV",
        "pandas",
        "Read CSV file into DataFrame",
        "{df} = pd.read_csv({filepath})",
        {"filepath": {"carrier": "File[table, csv]", "value_class": "external_asset", "required": True}},
        {"df": {"carrier": "DataFrame", "value_class": "data", "required": True}},
    )
    m_perm = _toy_morph(
        "ALG_ROW_PERMUTE",
        "algebraic_schemes",
        "Reorder DataFrame rows",
        "{out} = {table}.iloc[{order}]",
        {
            "table": {"carrier": "DataFrame", "value_class": "data", "required": True},
            "order": {"carrier": "trait::Sliceable", "value_class": "data", "required": True},
        },
        {"out": {"carrier": "DataFrame", "value_class": "data", "required": True}},
    )
    prog_phantom = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="shuffle rows of df according to List",
        terms=[
            IntentTerm(id="n1", intent="read csv", inputs=[], outputs=["df_n1"]),
            IntentTerm(id="n2", intent="shuffle rows", inputs=["df_n1"], outputs=["df_n2"]),
        ],
        initial_context={"df": "DataFrame", "List": "any"},
        deliverable="df_n2",
    )
    cands_map = {
        "n1": [CandidateMatch(morphism=m_read, morphism_id="PD_READ_CSV", module="pandas", score=0.8, match_mode="dense")],
        "n2": [CandidateMatch(morphism=m_perm, morphism_id="ALG_ROW_PERMUTE", module="algebraic_schemes", score=0.9, match_mode="dense")],
    }
    h0_map = {"n1": 0.6, "n2": 0.6}
    norm_env = {
        "df": ObjectSignature(carrier="DataFrame", properties=(("rank", 2),), property_polymorphic=True),
        "List": ObjectSignature(carrier="any", property_polymorphic=True, is_type_var=True),
    }
    lattice = CarrierLattice(type_parents={"DataFrame": {"object"}})
    new_prog, new_cands, new_h0, warns = _eta_contract_phantom_asset_loaders(
        prog_phantom, cands_map, h0_map, norm_env, lattice
    )
    assert [t.id for t in new_prog.terms] == ["n2"]
    assert new_prog.terms[0].inputs == ["df"]
    assert "n1" not in new_cands and "n1" not in new_h0
    assert any("phantom ungrounded asset-loader" in w for w in warns)


def test_term_id_sanitization_scalar_literal_guard_and_unbound_clause_steal() -> None:
    # 1. Non-identifier numeric term id "1" sanitizes safely to valid identifier "n1"
    raw_num_id = json.dumps(
        {
            "assets": {},
            "required_modules": [],
            "terms": [{"id": "1", "intent": "load data", "inputs": [], "outputs": []}],
        }
    )
    parsed_id = parse_slm_json_to_program_term(raw_num_id, "load data")
    assert parsed_id.ok and parsed_id.term is not None
    assert parsed_id.term.terms[0].id.isidentifier()

    # 2. Structured DataFrame cannot wire into literal/any slot (`ascending`), and unused=0 beats dropped=0
    m_sort = _toy_morph(
        "PD_SER_SORT_VALUES",
        "pandas",
        "Sort Series values",
        "{out} = {series}.sort_values(ascending={ascending})",
        {
            "series": {"carrier": "Series", "value_class": "data", "required": True},
            "ascending": {"carrier": "any", "value_class": "literal", "required": False, "default_value": True},
        },
        {"out": {"carrier": "Series", "value_class": "data", "required": True}},
    )
    m_sample = _toy_morph(
        "PD_SAMPLE",
        "pandas",
        "Sample random rows from DataFrame",
        "{out} = {df}.sample(n={n})",
        {
            "df": {"carrier": "DataFrame", "value_class": "data", "required": True},
            "n": {"carrier": "int", "value_class": "literal", "required": False, "default_value": 5},
        },
        {"out": {"carrier": "DataFrame", "value_class": "data", "required": True}},
    )
    m_perm = _toy_morph(
        "ALG_ROW_PERMUTE",
        "algebraic_schemes",
        "Reorder DataFrame rows",
        "{out} = {table}.iloc[{order}]",
        {
            "table": {"carrier": "DataFrame", "value_class": "data", "required": True},
            "order": {"carrier": "any", "value_class": "data", "required": True},
        },
        {"out": {"carrier": "DataFrame", "value_class": "data", "required": True}},
    )
    lattice = CarrierLattice(type_parents={"DataFrame": {"object"}, "Series": {"object"}})
    planner = CategoricalPlanner(
        CoercionSubcategory.build([m_sort, m_sample, m_perm], lattice),
        lattice,
        morphisms=[m_sort, m_sample, m_perm],
    )
    prog_pd = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="shuffle rows of df according to List",
        terms=[
            IntentTerm(
                id="n1",
                intent="shuffle rows",
                inputs=["df", "List"],
                outputs=["res"],
                params={"n": TermArg(value=6, provenance="prompt", value_class="literal")},
            )
        ],
        initial_context={"df": "DataFrame", "List": "any"},
        deliverable="res",
    )
    res_pd = planner.derive(
        prog_pd,
        {
            "n1": [
                CandidateMatch(morphism=m_sort, morphism_id="PD_SER_SORT_VALUES", module="pandas", score=0.9, match_mode="dense"),
                CandidateMatch(morphism=m_sample, morphism_id="PD_SAMPLE", module="pandas", score=0.88, match_mode="dense"),
                CandidateMatch(morphism=m_perm, morphism_id="ALG_ROW_PERMUTE", module="algebraic_schemes", score=0.85, match_mode="dense"),
            ]
        },
        initial_env={
            "df": ObjectSignature(carrier="DataFrame", properties=(("rank", 2),), property_polymorphic=True),
            "List": ObjectSignature(carrier="any", property_polymorphic=True, is_type_var=True),
        },
    )
    assert res_pd.ok and res_pd.chosen_derivation is not None
    assert res_pd.chosen_derivation.steps[0].morphism_id == "ALG_ROW_PERMUTE"

    # 3. Cross-clause stolen number caught via clause_num_units_by_term even when n1 has NOT bound it in Stage 1
    m_mount = _toy_morph(
        "mount_optical_table",
        "aetheris",
        "Mount optical table at wavelength nm",
        "mount_optical_table(wavelength_nm={wavelength_nm})",
        {"wavelength_nm": {"carrier": "float", "value_class": "literal", "required": False, "default_value": 40.0}},
        {"bench": {"carrier": "Bench", "value_class": "data", "required": True}},
    )
    m_sweep = _toy_morph(
        "sweep_fringe_interferogram",
        "aetheris",
        "Sweep fringe interferogram over span_pm with frames",
        "sweep_fringe_interferogram(span_pm={span_pm}, frames={frames})",
        {
            "span_pm": {"carrier": "float", "value_class": "literal", "required": False, "default_value": 40.0, "description": "Sweep span in pm."},
            "frames": {"carrier": "int", "value_class": "literal", "required": False, "default_value": 512},
        },
        {"fringes": {"carrier": "Fringes", "value_class": "data", "required": True}},
    )
    m_park = _toy_morph(
        "park_optical_table",
        "aetheris",
        "Park optical table",
        "park_optical_table()",
        {},
        {"ok": {"carrier": "bool", "value_class": "data", "required": True}},
    )
    prompt = (
        "mount optical table at wavelength 1550.0 nm, "
        "sweep fringe interferogram over 65.0 pm with 1024 frames, "
        "and park optical table"
    )
    prog_unbound = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt=prompt,
        terms=[
            IntentTerm(id="n1", intent="mount optical table", params={}, outputs=["b1"]),
            IntentTerm(
                id="n2",
                intent="sweep fringe interferogram",
                params={
                    "wavelength": TermArg(value=1550.0, provenance="prompt", value_class="literal"),
                    "frame_rate": TermArg(value=1024, provenance="prompt", value_class="literal"),
                },
                inputs=["b1"],
                outputs=["f1"],
            ),
            IntentTerm(id="n3", intent="park optical table", params={}, inputs=["b1"], outputs=["ok"]),
        ],
    )
    binder = SchemaGroundedBinder(
        generate_fn=lambda *a, **k: json.dumps(
            {
                "n1": {"wavelength_nm": {"value": 1550.0, "span": "1550.0 nm"}},
                "n2": {"span_pm": None, "frames": {"value": 1024, "span": "1024 frames"}},
            }
        )
    )
    res_unbound = binder.bind(
        prog_unbound,
        {
            "n1": [CandidateMatch(morphism=m_mount, morphism_id="mount_optical_table", module="aetheris", score=0.95, match_mode="dense")],
            "n2": [CandidateMatch(morphism=m_sweep, morphism_id="sweep_fringe_interferogram", module="aetheris", score=0.95, match_mode="dense")],
            "n3": [CandidateMatch(morphism=m_park, morphism_id="park_optical_table", module="aetheris", score=0.95, match_mode="dense")],
        },
    )
    assert res_unbound.program.terms[1].params["frames"].value == 1024
    assert "span_pm" not in res_unbound.program.terms[1].params


def test_alg_typed_table_init_and_live_gamma0_precedence(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    pd_manifest = json.loads((ROOT_DIR / "modules" / "pandas.json").read_text(encoding="utf-8"))
    df_from_map = next(
        MorphismSpec(**m)
        for m in pd_manifest["morphisms"]
        if m["morphism_id"] == "PD_DATAFRAME_FROM_MAPPING"
    )
    base_lattice = CarrierLattice(
        type_parents={
            "list": {"sequence"},
            "tuple": {"sequence"},
            "dict": {"mapping"},
            "ndarray": {"object"},
            "DataFrame": {"object"},
        }
    )
    planner = CategoricalPlanner(
        CoercionSubcategory.build([df_from_map], base_lattice),
        base_lattice,
        morphisms=[df_from_map],
    )
    term = IntentTerm(
        id="n1",
        intent="Construct DataFrame from columnar mapping data with index and columns",
        params={
            "index": TermArg(value=["x", "y"], provenance="prompt", value_class="literal"),
            "columns": TermArg(value=["a", "b", "c"], provenance="prompt", value_class="literal"),
        },
        inputs=["data", "index", "columns"],
        outputs=["df"],
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        initial_context={"data": "dict", "index": "list[str]", "columns": "list[str]"},
        raw_prompt="Construct DataFrame with live index and columns",
        terms=[term],
        deliverable="df",
    )
    plan_res = planner.derive(
        prog,
        {"n1": [CandidateMatch(morphism=df_from_map, morphism_id="PD_DATAFRAME_FROM_MAPPING", module="pandas", score=1.0, match_mode="dense")]},
        initial_env={
            "data": ObjectSignature(carrier="dict"),
            "index": ObjectSignature(carrier="list[str]"),
            "columns": ObjectSignature(carrier="list[str]"),
        },
    )
    assert plan_res.ok and plan_res.candidates
    best = plan_res.candidates[0]
    assert best.unused_context_count == 0
    step = best.steps[0]
    assert step.domain_wiring["data"] == "data"
    assert step.domain_wiring["index"] == "index"
    assert step.domain_wiring["columns"] == "columns"

    emit_res = lower_and_emit(
        best,
        prog,
        lattice=base_lattice,
    )
    assert emit_res.ok, emit_res.error
    ns = {
        "np": np,
        "pd": pd,
        "data": {"c1": [0, 0, 0], "c2": [0.0, 0.0, 0.0], "c3": [0.0, 0.0, 0.0]},
        "index": ["r1", "r2", "r3"],
        "columns": ["c1", "c2", "c3"],
    }
    exec(emit_res.code, ns)
    df_out = ns["df"]
    assert list(df_out.index) == ["r1", "r2", "r3"]
    assert list(df_out.columns) == ["c1", "c2", "c3"]
    assert bool((df_out.values == 0).all())


def test_alg_tensor_transpose_reshape_and_kronecker_witness() -> None:
    sh_slot = SlotSpec(carrier="Tuple[int, ...]", value_class="literal")
    assert coerce_literal_for_slot([4, 15, 5], sh_slot) == (4, 15, 5)
    assert coerce_literal_for_slot([4.0, 15.0, 5.0], sh_slot) == (4, 15, 5)
    assert is_value_compatible_with_slot([4, 15, 5], sh_slot) is True
    assert is_value_compatible_with_slot(["a", "b"], sh_slot) is False

    warns: list[str] = []
    t1 = IntentTerm(id="n1", kind="bind", intent="Bind pre-existing df", inputs=["df"], outputs=["df_new"])
    t2 = IntentTerm(id="n2", intent="Project the DataFrame to array shape (4, 15, 5)", inputs=["df_new"], outputs=["result"])
    pruned, _ = _normalize_open_context_scaffolding(
        [t1, t2],
        init_ctx={"names": "list[str]", "df": "DataFrame"},
        deliverable="result",
        target_var="result",
        warnings=warns,
    )
    assert [t.id for t in pruned] == ["n2"]
    assert pruned[0].inputs == ["df"]

    prompt = (
        "Problem:\n"
        "Generate a NumPy array from this DataFrame with a shape of (4, 15, 5).\n"
        "A:\n"
        "<code>\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "df = pd.DataFrame(np.arange(15 * 5 * 4).reshape(15 * 5, 4))\n"
        "</code>\n"
        "result = ...\n"
    )
    assert _extract_public_smoke_witness(prompt, None, [], "result", is_function_body=False) is None

    # Explicit external caller `public_spec` runs inside GEVRSandbox
    pipe = StrataPipeline.from_modules([])
    setup_code = (
        "import numpy as np\n"
        "import pandas as pd\n"
        "df = pd.DataFrame(np.arange(15 * 5 * 4).reshape(15 * 5, 4))\n"
    )
    assertions = "assert tuple(result.shape) == (4, 15, 5)\nassert result[0, 0, 0] == 0 and result[0, 1, 0] == 20"
    ok_bad, _ = pipe._run_public_witness("result = np.asarray(df).reshape((4, 15, 5))", (setup_code, assertions))
    assert not ok_bad
    ok_good, err_good = pipe._run_public_witness("result = np.asarray(df).T.reshape((4, 15, 5))", (setup_code, assertions))
    assert ok_good, err_good


def test_tabular_nan_and_mixed_dtype_witness() -> None:
    prompt_typed = (
        "Problem:\n"
        "I want a DataFrame with zeros, first column of integers and the other of floats. "
        "My constructor only returns NaN values.\n"
        "<code>\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "index = ['x', 'y']\n"
        "columns = ['a', 'b', 'c']\n"
        "</code>\n"
    )
    assert _extract_public_smoke_witness(prompt_typed, None, [], "df", is_function_body=False) is None

    pipe = StrataPipeline.from_modules([])
    setup_code = "import numpy as np\nimport pandas as pd\nindex = ['x', 'y']\ncolumns = ['a', 'b', 'c']\n"
    assertions = "assert not bool(df.isna().any().any())\n_dts = [str(d).lower() for d in list(df.dtypes)]\nassert any(d.startswith('int') for d in _dts) and any(d.startswith('float') for d in _dts)"
    ok_nan, _ = pipe._run_public_witness("df = pd.DataFrame(np.full((2, 3), np.nan), index=index, columns=columns)", (setup_code, assertions))
    assert not ok_nan
    ok_homog, _ = pipe._run_public_witness("df = pd.DataFrame(np.zeros((2, 3)), index=index, columns=columns)", (setup_code, assertions))
    assert not ok_homog
    ok_good, err_good = pipe._run_public_witness(
        "df = pd.DataFrame({'a': np.zeros(2, dtype='int32'), 'b': np.zeros(2, dtype='float32'), 'c': np.zeros(2, dtype='float32')}, index=index)",
        (setup_code, assertions),
    )
    assert ok_good, err_good


def test_dropped_param_algebraic_closure_and_kronecker_cegis(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    np_manifest = json.loads((ROOT_DIR / "modules" / "numpy.json").read_text(encoding="utf-8"))
    np_reshape = next(
        MorphismSpec(**m)
        for m in np_manifest["morphisms"]
        if m["morphism_id"] == "NUMPY_RESHAPE_ND"
    )
    base_lattice = CarrierLattice(
        type_parents={
            "list": {"sequence"},
            "tuple": {"sequence"},
            "ndarray": {"object"},
            "DataFrame": {"object"},
        }
    )
    m_to_np = _toy_morph(
        "PD_DF_TO_NUMPY",
        "pandas",
        "Convert a DataFrame to a NumPy ndarray.",
        "{result} = {df}.to_numpy()",
        {"df": {"carrier": "DataFrame", "value_class": "data", "required": True}},
        {"result": {"carrier": "ndarray", "value_class": "data", "required": True}},
    )
    all_morphs = [m_to_np, np_reshape]
    planner = CategoricalPlanner(
        CoercionSubcategory.build(all_morphs, base_lattice),
        base_lattice,
        morphisms=all_morphs,
    )
    term1 = IntentTerm(
        id="n1",
        intent="Convert DataFrame df to NumPy array",
        inputs=["df"],
        outputs=["arr"],
    )
    term2 = IntentTerm(
        id="n2",
        intent="Reshape NumPy array arr to shape (4, 15, 5)",
        inputs=["arr"],
        params={"new_shape": TermArg(value=[4, 15, 5], provenance="prompt", value_class="literal")},
        outputs=["result"],
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        initial_context={"df": "DataFrame"},
        raw_prompt=term2.intent,
        terms=[term1, term2],
        deliverable="result",
    )
    res = planner.derive(
        prog,
        {
            "n1": [CandidateMatch(morphism=m_to_np, morphism_id="PD_DF_TO_NUMPY", module="pandas", score=0.95, match_mode="dense")],
            "n2": [CandidateMatch(morphism=np_reshape, morphism_id="NUMPY_RESHAPE_ND", module="numpy", score=0.95, match_mode="dense")],
        },
        initial_env={"df": ObjectSignature(carrier="DataFrame")},
    )
    assert (res.ok or res.refusal_kind == "AMBIGUITY") and res.candidates
    op_seqs = [tuple(s.morphism_id for s in c.steps if not s.is_coercion) for c in res.candidates]
    assert ("PD_DF_TO_NUMPY", "NUMPY_RESHAPE_ND") in op_seqs
    closed = [c for c in res.candidates if c.dropped_param_count == 0 and tuple(s.morphism_id for s in c.steps if not s.is_coercion) == ("PD_DF_TO_NUMPY", "NUMPY_RESHAPE_ND")]
    assert len(closed) >= 1

    emit_res = lower_and_emit(closed[0], prog, lattice=base_lattice)
    assert emit_res.ok, emit_res.error
    ns = {"np": np, "pd": pd, "df": pd.DataFrame(np.arange(15 * 5 * 4).reshape(15 * 5, 4))}
    exec(emit_res.code, ns)
    assert ns["result"].shape == (4, 15, 5)


def test_pareto_diverse_beam_preserves_dropped_param_closure(tmp_path: Path) -> None:
    np_manifest = json.loads((ROOT_DIR / "modules" / "numpy.json").read_text(encoding="utf-8"))
    np_reshape = next(
        MorphismSpec(**m)
        for m in np_manifest["morphisms"]
        if m["morphism_id"] == "NUMPY_RESHAPE_ND"
    )
    base_lattice = CarrierLattice(
        type_parents={
            "list": {"sequence"},
            "tuple": {"sequence"},
            "ndarray": {"object"},
            "DataFrame": {"object"},
        }
    )
    m_to_np_a = _toy_morph(
        "PD_DF_TO_NUMPY",
        "pandas",
        "Convert a DataFrame to a NumPy ndarray.",
        "{result} = {df}.to_numpy()",
        {"df": {"carrier": "DataFrame", "value_class": "data", "required": True}},
        {"result": {"carrier": "ndarray", "value_class": "data", "required": True}},
    )
    m_to_np_b = _toy_morph(
        "PANDAS_DATAFRAME_TO_NUMPY",
        "pandas",
        "Return NumPy ndarray representation of a DataFrame.",
        "{output_var} = {df}.to_numpy()",
        {"df": {"carrier": "DataFrame", "value_class": "data", "required": True}},
        {"output_var": {"carrier": "ndarray", "value_class": "data", "required": True}},
    )
    all_morphs = [m_to_np_a, m_to_np_b, np_reshape]
    planner = CategoricalPlanner(
        CoercionSubcategory.build(all_morphs, base_lattice),
        base_lattice,
        morphisms=all_morphs,
    )
    term1 = IntentTerm(
        id="n1",
        intent="Convert DataFrame df to NumPy array",
        inputs=["df"],
        outputs=["arr"],
    )
    term2 = IntentTerm(
        id="n2",
        intent="Reshape NumPy array arr to shape (4, 15, 5)",
        inputs=["arr"],
        params={"new_shape": TermArg(value=[4, 15, 5], provenance="prompt", value_class="literal")},
        outputs=["result"],
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        initial_context={"names": "list[str]", "times": "list", "df": "DataFrame"},
        raw_prompt="names times create a numpy array with a shape of (4, 15, 5)",
        terms=[term1, term2],
        deliverable="result",
    )
    res = planner.derive(
        prog,
        {
            "n1": [
                CandidateMatch(morphism=m_to_np_a, morphism_id="PD_DF_TO_NUMPY", module="pandas", score=0.85, match_mode="dense"),
                CandidateMatch(morphism=m_to_np_b, morphism_id="PANDAS_DATAFRAME_TO_NUMPY", module="pandas", score=0.80, match_mode="dense"),
            ],
            "n2": [
                CandidateMatch(morphism=np_reshape, morphism_id="NUMPY_RESHAPE_ND", module="numpy", score=0.90, match_mode="dense"),
            ],
        },
        max_derivations=8,
        initial_env={
            "names": ObjectSignature(carrier="list[str]"),
            "times": ObjectSignature(carrier="list"),
            "df": ObjectSignature(carrier="DataFrame"),
        },
    )
    assert res.candidates
    op_seqs = [tuple(s.morphism_id for s in c.steps if not s.is_coercion) for c in res.candidates]
    assert ("PD_DF_TO_NUMPY", "NUMPY_RESHAPE_ND") in op_seqs
    assert any(c.dropped_param_count == 0 for c in res.candidates)

    sh_slot = SlotSpec(carrier="Tuple[int, ...]", value_class="literal")
    assert is_value_compatible_with_slot("(4,15,5)", sh_slot) is True
    assert coerce_literal_for_slot("(4,15,5)", sh_slot) == (4, 15, 5)
    term_str = IntentTerm(
        id="n2",
        intent="Reshape NumPy array arr to shape (4,15,5)",
        inputs=["arr"],
        params={"new_shape": TermArg(value="(4,15,5)", provenance="prompt", value_class="literal")},
        outputs=["result"],
    )
    prog_str = ProgramTerm(
        source_mode="slm_compiled",
        initial_context={"names": "list[str]", "times": "list", "df": "DataFrame"},
        raw_prompt="names times create numpy array with shape (4,15,5)",
        terms=[term1, term_str],
        deliverable="result",
    )
    res_str = planner.derive(
        prog_str,
        {
            "n1": [
                CandidateMatch(morphism=m_to_np_a, morphism_id="PD_DF_TO_NUMPY", module="pandas", score=0.85, match_mode="dense"),
            ],
            "n2": [
                CandidateMatch(morphism=np_reshape, morphism_id="NUMPY_RESHAPE_ND", module="numpy", score=0.90, match_mode="dense"),
            ],
        },
        max_derivations=8,
        initial_env={
            "names": ObjectSignature(carrier="list[str]"),
            "times": ObjectSignature(carrier="list"),
            "df": ObjectSignature(carrier="DataFrame"),
        },
    )
    closed_tr = [
        c for c in res_str.candidates
        if tuple(s.morphism_id for s in c.steps if not s.is_coercion) == ("PD_DF_TO_NUMPY", "NUMPY_RESHAPE_ND")
    ]
    assert len(closed_tr) == 1
    emit_tr = lower_and_emit(closed_tr[0], prog_str, lattice=base_lattice)
    assert emit_tr.ok, emit_tr.error
    assert "np.reshape(" in emit_tr.code and "(4, 15, 5)" in emit_tr.code


def test_open_context_stutter_chain_contraction() -> None:
    s1 = IntentTerm(
        id="n1",
        intent="invoke numpy::NUMPY_POWER",
        params={"power": TermArg(value=2, provenance="prompt", value_class="literal")},
        inputs=["a"],
        outputs=["a_sq"],
    )
    # Identical inputs + intent + params -> sound SSA CSE eliminates duplicate computation
    s2_dup = IntentTerm(
        id="n2",
        intent="invoke numpy::NUMPY_POWER",
        params={"power": TermArg(value=2, provenance="prompt", value_class="literal")},
        inputs=["a"],
        outputs=["a_sq_dup"],
    )
    s3_use = IntentTerm(
        id="n3",
        intent="summarize",
        inputs=["a_sq_dup"],
        outputs=["res"],
    )
    warns: list[str] = []
    pruned, deliv = _normalize_open_context_scaffolding(
        [s1, s2_dup, s3_use],
        init_ctx={"a": "ndarray", "power": "any"},
        deliverable="a_sq_dup",
        target_var=None,
        warnings=warns,
    )
    assert [t.id for t in pruned] == ["n1", "n3"]
    assert pruned[1].inputs == ["a_sq"]
    assert deliv == "a_sq"

    # Composed chain f(f(a)) has distinct inputs (['a'] vs ['a_sq']) and MUST be preserved
    s2_cmp = IntentTerm(
        id="n2",
        intent="invoke numpy::NUMPY_POWER",
        params={"power": TermArg(value=2, provenance="prompt", value_class="literal")},
        inputs=["a_sq"],
        outputs=["a_sq_sq"],
    )
    pruned_cmp, deliv_cmp = _normalize_open_context_scaffolding(
        [s1, s2_cmp],
        init_ctx={"a": "ndarray", "power": "any"},
        deliverable="a_sq_sq",
        target_var=None,
        warnings=[],
    )
    assert [t.id for t in pruned_cmp] == ["n1", "n2"]
    assert deliv_cmp == "a_sq_sq"

    # Different literal argument -> distinct CSE key, must be preserved
    s2_diff = s2_dup.model_copy(update={"params": {"power": TermArg(value=3, provenance="prompt", value_class="literal")}})
    pruned_diff, deliv_diff = _normalize_open_context_scaffolding(
        [s1, s2_diff],
        init_ctx={"a": "ndarray", "power": "any"},
        deliverable="a_sq_dup",
        target_var=None,
        warnings=[],
    )
    assert [t.id for t in pruned_diff] == ["n1", "n2"]
    assert deliv_diff == "a_sq_dup"

    # Zero-input alias call for pre-bound symbol is pruned cleanly
    raw_bind_json = json.dumps({
        "terms": [
            {
                "id": "n0",
                "kind": "bind",
                "intent": "bind input array",
                "inputs": ["a"],
                "outputs": ["arr_ref"],
                "params": {},
            },
            {
                "id": "n1",
                "kind": "call",
                "intent": "invoke numpy::NUMPY_POWER",
                "inputs": ["arr_ref", "2"],
                "outputs": ["a_sq"],
                "params": {"power": 2},
            },
        ],
        "deliverable": "a_sq",
        "required_modules": ["numpy"],
        "ambiguities": [],
    })
    parsed_res = parse_slm_json_to_program_term(
        raw_bind_json,
        "raise numpy array a to power N",
        initial_context={"a": "ndarray", "power": "any"},
        function_name="f",
        function_params=["a", "power"],
    )
    assert parsed_res.ok and parsed_res.term is not None
    parsed_prog = parsed_res.term
    assert [t.id for t in parsed_prog.terms] == ["n1"]
    assert parsed_prog.terms[0].inputs == ["a"]
    assert parsed_prog.deliverable == "a_sq"








