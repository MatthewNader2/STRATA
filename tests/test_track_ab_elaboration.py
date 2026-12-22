"""
tests/test_track_ab_elaboration.py — Track A & Track B verification tests.

Covers BFCL array-item enum compilation & stem canonicalization, H_0 reranker gating in
pre-retrieval, Stage-2 duplicate optional-default suppression, optional None kwarg omission
in lowering, Axis carrier coercion, Dynamic & Void categorical soundness, DS-1000/BCB
zero-oracle extractors, and lambda_STRATA BidirectionalElaborator + strata_hole splicing.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
for p in (str(SRC_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.external_bfcl import bfcl_functions_to_strata_module
from benchmarks.external_bigcodebench import extract_bcb_return_spec
from benchmarks.external_ds1000 import (
    extract_ds1000_function_body_spec,
    extract_ds1000_initial_context,
    format_ds1000_solution_for_context,
)
from bidirectional_elaborator import (
    BidirectionalElaborator,
    UniverseSignatureIndex,
    extract_python_code_block,
)
from categorical_planner import CandidateDerivation, CategoricalPlanner, DerivationStep
from coercion_graph import (
    CarrierLattice,
    CoercionSubcategory,
    ObjectSignature,
    build_carrier_entry_prototypes,
    signatures_unify,
)
from derivation_lowerer import lower_and_emit
from frontends.neural_frontend import (
    SLM_FEW_SHOT_MESSAGES,
    SchemaGroundedBinder,
    _canonicalize_enum_value,
    compile_neural_program_term,
)
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch, MorphismRetriever
from schema import MorphismSpec, SlotSpec, coerce_literal_for_slot, is_value_compatible_with_slot, validate_enum_slot_value
from security_policy import SecurityPolicy, SecurityViolationError
import ast
import pytest
from strata_pipeline import StrataPipeline
from universe_db import ensure_universe_compiled, load_compiled_universe


def _compiled_universe():
    db_path = ROOT_DIR / "modules" / "universe.db"
    ensure_universe_compiled(modules_dir=str(ROOT_DIR / "modules"), db_path=str(db_path))
    return load_compiled_universe(db_path)


def test_bfcl_items_enum_and_canonicalization() -> None:
    fn = {
        "name": "hotel_booking",
        "description": "Book hotel room.",
        "parameters": {
            "type": "object",
            "required": ["location"],
            "properties": {
                "location": {"type": "string", "description": "City"},
                "preferences": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["pet_friendly", "gym"]},
                    "description": "Stay preferences",
                },
                "visitor_type": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["child", "adult"]},
                    "description": "Visitors",
                },
                "instruments": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["Guitars", "Violins"]},
                    "description": "Instruments",
                },
            },
        },
    }
    manifest = bfcl_functions_to_strata_module([fn], module_name="bfcl_test")
    dom = manifest["morphisms"][0]["domain"]
    assert dom["preferences"]["value_class"] == "enum"
    assert dom["preferences"]["carrier"] == "list"
    assert dom["preferences"]["enum_values"] == ["pet_friendly", "gym"]

    assert _canonicalize_enum_value(["pet friendly"], ["pet_friendly", "gym"]) == ["pet_friendly"]
    assert _canonicalize_enum_value(["guitars"], ["Guitars", "Violins"]) == ["Guitars"]
    assert _canonicalize_enum_value(["guitar"], ["Guitars", "Violins"]) == ["guitar"]
    assert _canonicalize_enum_value(["Child", "adult"], ["child", "adult"]) == ["child", "adult"]


def test_preretrieval_reranker_h0_gating() -> None:
    morphs = [
        {
            "morphism_id": "search_holy_books",
            "module_name": "bfcl_test",
            "docstring": "Retrieve verses from a holy book by chapter.",
            "domain": {"book": {"carrier": "str", "required": True}},
            "codomain": {"out": {"carrier": "any"}},
        }
    ]

    def embed_all_high(texts: List[str], *, mode: str = "document") -> List[List[float]]:
        return [[1.0, 0.0] for _ in texts]

    # Reranker below threshold (0.20 < 0.55) must filter out even small pools (<= top_m)
    retr_low = MorphismRetriever(
        morphs,
        embed_fn=embed_all_high,
        rerank_fn=lambda _q, docs: [0.20 for _ in docs],
        ood_dense_threshold=0.38,
        ood_rerank_threshold=0.55,
    )
    assert retr_low.pre_retrieve_context("What is a holy book?", top_m=10) == []

    retr_high = MorphismRetriever(
        morphs,
        embed_fn=embed_all_high,
        rerank_fn=lambda _q, docs: [0.88 for _ in docs],
        ood_dense_threshold=0.38,
        ood_rerank_threshold=0.55,
    )
    sigs = retr_high.pre_retrieve_context("Search verses in book Genesis", top_m=10)
    assert len(sigs) == 1 and "search_holy_books" in sigs[0]


def test_stage2_duplicate_optional_default_string_guard() -> None:
    prompt = "How to save game progress at stage 7 in easy mode?"
    morph = {
        "morphism_id": "game.save_progress",
        "domain": {
            "stage": {"carrier": "int", "required": True, "value_class": "literal"},
            "mode": {"carrier": "str", "required": True, "value_class": "enum", "enum_values": ["easy", "hard"]},
            "level": {"carrier": "str", "required": False, "default_value": "user", "value_class": "literal"},
        },
    }
    term = IntentTerm(
        id="n1",
        intent="save game progress",
        inputs=[],
        outputs=["r1"],
        params={
            "stage": TermArg(value=7, provenance="prompt", value_class="literal"),
            "mode": TermArg(value="easy", provenance="prompt", value_class="enum"),
        },
    )
    prog = ProgramTerm(source_mode="slm_compiled", raw_prompt=prompt, terms=[term], deliverable="r1")

    def fake_stage2(_prompt: str, _schema: Dict[str, Any], _sys: str) -> str:
        return json.dumps({"n1": {"level": "7"}})

    binder = SchemaGroundedBinder(fake_stage2)
    res = binder.bind(prog, {"n1": [morph]})
    assert "level" not in res.program.terms[0].params


def test_lowerer_omits_optional_none_kwargs_and_coerces_axis() -> None:
    raw_slot = {"carrier": "Union[int, str]", "value_class": "literal", "required": False, "default_value": 0}
    assert is_value_compatible_with_slot(0, raw_slot)
    assert is_value_compatible_with_slot("columns", raw_slot)
    assert coerce_literal_for_slot("0", raw_slot) == 0
    assert coerce_literal_for_slot("columns", raw_slot) == "columns"

    cu = _compiled_universe()
    by_id = {m.morphism_id: m for m in cu.morphisms}
    divmod_m = by_id["NUMPY_DIVMOD"]

    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="compute quotient and remainder",
        terms=[IntentTerm(id="n1", intent="divmod", inputs=["a", "b"], outputs=["out"], params={})],
        deliverable="out",
        initial_context={"a": "ndarray", "b": "ndarray"},
    )
    deriv = CandidateDerivation(
        steps=(
            DerivationStep(
                intent_term_id="n1",
                morphism=divmod_m,
                morphism_id="NUMPY_DIVMOD",
                is_coercion=False,
                domain_wiring={"x1": "a", "x2": "b"},
                output_var="out",
                codomain_sig=ObjectSignature(carrier="ndarray"),
                step_cost=0.1,
            ),
        ),
        semantic_nll=0.1,
        mdl_cost=0.0,
        tier2_count=0,
        prerequisite_count=0,
        total_cost=0.1,
        open_resources=(),
    )
    res = lower_and_emit(deriv, prog)
    assert res.ok, res.error
    assert "signature=None" not in res.code
    assert "np.divmod(a, b)" in res.code


def test_dynamic_and_void_coercion_soundness() -> None:
    lat = CarrierLattice(type_parents={"ndarray": {"any"}, "DataFrame": {"any"}}, top_types=["any"])
    cg = CoercionSubcategory.build([], lat)
    dyn = ObjectSignature(carrier="any", property_polymorphic=True, is_dynamic=True)
    strict_arr = ObjectSignature(carrier="ndarray", properties=(("dtype", "float64"), ("rank", 2)), typestate="numpy::ndarray_generic")
    loose_df = ObjectSignature(carrier="DataFrame", typestate="any")

    assert not signatures_unify(dyn, strict_arr, lat)
    assert signatures_unify(dyn, loose_df, lat)
    assert cg.find_coercions(dyn, strict_arr, max_hops=2) == []

    void_sig = ObjectSignature(carrier="void")
    any_data = ObjectSignature(carrier="any")
    assert not signatures_unify(void_sig, any_data, lat)
    assert not signatures_unify(void_sig, ObjectSignature(carrier="int"), lat)


def test_ds1000_body_insert_and_bcb_return_spec() -> None:
    ds_prompt = (
        "Raise numpy array to power.\n"
        "<code>\n"
        "import numpy as np\n"
        "example_a = np.arange(4).reshape(2, 2)\n"
        "def f(a = example_a, power = 5):\n"
        "    # return the solution in this function\n"
        "    ### BEGIN SOLUTION\n"
    )
    fn_name, fn_params, fn_defs, is_body = extract_ds1000_function_body_spec(ds_prompt)
    assert is_body and fn_name == "f" and fn_params == ["a", "power"]
    assert fn_defs["power"] == 5
    ctx = extract_ds1000_initial_context("", ds_prompt)
    assert "a" in ctx and "power" in ctx

    wrapped = format_ds1000_solution_for_context(
        "import numpy as np\n\ndef f(a, power):\n    return np.power(a, power)\n",
        ds_prompt,
    )
    compile("import numpy as np\ndef f(a, power):\n" + wrapped + "\n", "<test>", "exec")

    raw_mpl_prompt = (
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "x = np.random.randn(10)\n"
        "# scatter plot x\n"
        "# SOLUTION START\n"
    )
    mpl_ctx = extract_ds1000_initial_context("", raw_mpl_prompt)
    assert mpl_ctx["x"] == "ndarray"

    bcb_doc = (
        "Normalize data and plot.\n"
        "The function should output with:\n"
        "    DataFrame: Normalized values.\n"
        "    Axes: Scatter plot. Plot includes:\n"
        "        - Title: 'My Plot'\n"
    )
    ar, rcs = extract_bcb_return_spec("", instruct_prompt=bcb_doc)
    assert ar == 2 and rcs == ["DataFrame", "Axes"]


def test_bidirectional_elaborator_end_to_end_and_hole_splicing() -> None:
    cu = _compiled_universe()
    lat = CarrierLattice(
        type_parents=cu.type_parents,
        state_parents=cu.state_parents,
        top_types=cu.top_types,
        type_variances=cu.type_variances,
        variadic_variances=cu.variadic_variances,
        formats=cu.formats,
    )
    cg = CoercionSubcategory.build(cu.morphisms, lat)
    protos = build_carrier_entry_prototypes(cu.morphisms, lat)
    mods = sorted({m.module_name for m in cu.morphisms if m.module_name})
    idx = UniverseSignatureIndex.build(cu.morphisms, mods, cu.module_aliases, protos)
    elab = BidirectionalElaborator(idx, cg, lat)

    # 1. Auto-import elaboration
    r_imp = elab.elaborate_and_verify("result = np.mean(a)", initial_env={"a": "ndarray"}, target_var="result")
    assert r_imp.ok and "import numpy as np" in r_imp.code

    # 2. Unloaded module rejection
    r_unavail = elab.elaborate_and_verify("import torch\nresult = torch.tensor([1])", target_var="result")
    assert not r_unavail.ok and r_unavail.refusal_kind == "UNAVAILABLE_DOMAIN"

    # 3. Hallucinated symbol + Void misuse + Return arity mismatch + Dict method mismatch
    r_oob = elab.elaborate_and_verify("result = np.totally_fake_func(a)", initial_env={"a": "ndarray"}, target_var="result")
    assert not r_oob.ok and r_oob.refusal_kind == "OUT_OF_UNIVERSE_SYMBOL"

    r_void = elab.elaborate_and_verify("x = np.random.seed(42)\ny = np.mean(x)", target_var="y")
    assert not r_void.ok and r_void.refusal_kind == "VOID_VALUE_USE"

    r_arity = elab.elaborate_and_verify(
        "def task_func(df):\n    ax = plt.gca()\n    return ax",
        initial_env={"df": "DataFrame"},
        function_name="task_func",
        function_params=["df"],
        expected_return_arity=2,
        expected_return_carriers=["DataFrame", "Axes"],
    )
    assert not r_arity.ok and r_arity.refusal_kind == "RETURN_ARITY_MISMATCH"

    r_dict = elab.elaborate_and_verify(
        "def task_func(car_dict):\n    return car_dict.reshape(-1, 2)",
        initial_env={"car_dict": "dict"},
        function_name="task_func",
        function_params=["car_dict"],
    )
    assert not r_dict.ok and r_dict.refusal_kind == "TYPE_MISMATCH"

    # 4. Counterexample-guided repair loop + typed strata_hole("...", x) splicing inside control flow
    calls: List[str] = []

    def fake_llm_repair(user_msg: str, schema: Any, sys_prompt: str) -> str:
        calls.append(user_msg)
        if len(calls) == 1:
            return "```python\ny = np.totally_fake_mean(a)\n```"
        return (
            "```python\n"
            "if len(a) > 0:\n"
            '    y = strata_hole("compute array mean numpy", a)\n'
            "else:\n"
            "    y = 0.0\n"
            "```"
        )

    pipe = StrataPipeline.from_compiled_universe(
        cu,
        has_llm=True,
        generate_fn=fake_llm_repair,
        embed_fn=None,
        max_elaboration_repairs=2,
    )
    res_pipe = pipe.run(
        "Compute the mean of array a into y when non-empty.",
        initial_env={"a": ObjectSignature(carrier="ndarray", typestate="numpy::nd_tensor", properties=(("dtype", "float64"), ("rank", 1)))},
        target_var="y",
        synthesis_mode="elaboration",
    )
    assert res_pipe.ok, res_pipe.error
    assert len(calls) == 2
    assert "np.totally_fake_mean" in calls[1]
    assert "np.mean" in res_pipe.code
    assert "if len(a) > 0:" in res_pipe.code


def test_unified_list_enum_planner_and_isotropic_tuple() -> None:
    # 1. Single-source list-of-enum validation + canonicalization
    slot_arr = SlotSpec(
        carrier="list",
        value_class="enum",
        resource_mode="value",
        required=True,
        enum_values=["pet_friendly", "gym", "Violin Lessons", "child", "adult"],
    )
    ok_pet, val_pet = validate_enum_slot_value(["pet friendly"], slot_arr)
    assert ok_pet and val_pet == ["pet_friendly"]
    ok_v, val_v = validate_enum_slot_value(["Violin Lessons"], slot_arr)
    assert ok_v and val_v == ["Violin Lessons"]
    ok_bad, _ = validate_enum_slot_value(["pet friendly", "unknown_pref"], slot_arr)
    assert not ok_bad

    # Planner must accept valid list-of-enum (BFCL multiple_80 / simple_380 / parallel_40 regression check)
    morph = MorphismSpec(
        morphism_id="shop.find_nearby",
        module_name="music_shop",
        docstring="Find shop",
        code_template="{res} = shop.find_nearby(services={services})",
        dependencies=[],
        domain={"services": slot_arr},
        codomain={"res": SlotSpec(carrier="any", value_class="data", resource_mode="value", required=True)},
        primary_codomain_slot="res",
    )
    lat_shop = CarrierLattice()
    planner = CategoricalPlanner(lat_shop, CoercionSubcategory((), lat_shop))
    term = IntentTerm(
        id="n1",
        kind="call",
        intent="find shop",
        inputs=[],
        outputs=["res"],
        params={"services": TermArg(value=["pet friendly", "Violin Lessons"], provenance="prompt", value_class="enum")},
    )
    prog = ProgramTerm(source_mode="slm_compiled", raw_prompt="find shop", terms=[term], deliverable="res")
    cm = CandidateMatch(morphism=morph, morphism_id=morph.morphism_id, module="music_shop", score=0.9, dense_score=0.9, bm25_score=0.9, match_mode="dense", rerank_score=0.9)
    dres = planner.derive(prog, {"n1": [cm]}, h0_thresholds={"n1": 0.0})
    assert dres.ok, dres.reason

    # 2. Isotropic fixed-length homogeneous tuple coercion (5 -> (5, 5))
    slot_tup2 = SlotSpec(
        carrier="tuple[int, int]",
        value_class="literal",
        resource_mode="value",
        required=True,
        isotropic_scalar_broadcast=True,
    )
    assert coerce_literal_for_slot(5, slot_tup2) == (5, 5)
    assert coerce_literal_for_slot([7], slot_tup2) == (7, 7)
    assert coerce_literal_for_slot([3, 5], slot_tup2) == (3, 5)


def test_gamma0_non_clobbering_and_annotation_scope_soundness() -> None:
    cu = _compiled_universe()
    pipe_el = StrataPipeline.from_compiled_universe(cu, has_llm=False)
    elab = BidirectionalElaborator(
        pipe_el._ensure_signature_index(),
        pipe_el.coercion_graph,
        pipe_el.lattice,
        unit_algebra=pipe_el.unit_algebra,
        retriever=pipe_el.retriever,
    )

    # Single-var overwrite before read -> INPUT_VAR_CLOBBERED
    r_clob = elab.elaborate_and_verify(
        "import pandas as pd\ndf = pd.DataFrame({'a': [1, 2]})\nresult = df.dropna()",
        initial_env={"df": "DataFrame"},
        target_var="result",
    )
    assert not r_clob.ok and r_clob.refusal_kind == "INPUT_VAR_CLOBBERED"

    # Tuple unpack overwrite before read (e.g. `p, X = ...`) -> INPUT_VAR_CLOBBERED
    r_tup_clob = elab.elaborate_and_verify(
        "import numpy as np\np, X = (1, np.zeros((3, 2)))\nresult = X",
        initial_env={"p": "int", "X": "ndarray"},
        target_var="result",
    )
    assert not r_tup_clob.ok and r_tup_clob.refusal_kind == "INPUT_VAR_CLOBBERED"

    # Reading before/during reassignment (`df = df.dropna()` or `if df is None: df = ...`) MUST be allowed
    r_ok_read = elab.elaborate_and_verify(
        "result = df.dropna()",
        initial_env={"df": "DataFrame"},
        target_var="result",
    )
    assert r_ok_read.ok, r_ok_read.diagnostics

    r_ok_guard = elab.elaborate_and_verify(
        "import pandas as pd\ndef task_func(df=None):\n    if df is None:\n        df = pd.DataFrame({'a': [1]})\n    return df",
        initial_env={"df": "DataFrame"},
        function_name="task_func",
        function_params=["df"],
        function_defaults={"df": None},
    )
    assert r_ok_guard.ok, r_ok_guard.diagnostics

    # Unimported return/param annotations get `from __future__ import annotations` and execute with 0 NameError
    r_ann = elab.elaborate_and_verify(
        "import pandas as pd\ndef task_func(df: DataFrame) -> Axes:\n    return df.plot()",
        initial_env={"df": "DataFrame"},
        function_name="task_func",
        function_params=["df"],
    )
    assert r_ann.ok, r_ann.diagnostics
    assert "from __future__ import annotations" in r_ann.code
    ns: Dict[str, Any] = {}
    exec(r_ann.code, ns)
    assert callable(ns["task_func"])


def test_slm_resilient_extraction_fewshot_suppression_and_security_class_name() -> None:
    # 1. `<think>` + `<code>` extraction
    raw1 = "<think>Let me analyze the array.</think>\n<code>\nimport numpy as np\nresult = np.mean(a)\n</code>"
    assert extract_python_code_block(raw1) == "import numpy as np\nresult = np.mean(a)"

    # 2. Prose-wrapped Python fallback
    raw2 = "Here is the solution:\nimport numpy as np\nresult = np.mean(a)\nHope that helps!"
    assert extract_python_code_block(raw2) == "import numpy as np\nresult = np.mean(a)"

    # 3. Trailing-indented DS-1000 function body preserves indentation
    ds_body = format_ds1000_solution_for_context(
        "import numpy as np\nreturn np.power(a, power)",
        "<code>\ndef f(a, power = 5):\n    ### BEGIN SOLUTION\n</code>",
    )
    assert ds_body.startswith("    import numpy as np\n    return")

    # 4. Suppress few-shot examples when candidate_signatures are provided
    seen_few_shots: List[Any] = []
    def mock_gen(prompt: str, schema: Any, sys_prompt: str, few_shot: Any = None) -> str:
        seen_few_shots.append(few_shot)
        return json.dumps({"terms": [{"id": "n1", "intent": "compute", "inputs": [], "outputs": ["r"], "params": {}}], "deliverable": "r"})

    compile_neural_program_term("compute mean", mock_gen, candidate_signatures=["NUMPY_MEAN_ALL"])
    assert seen_few_shots[-1] == SLM_FEW_SHOT_MESSAGES[-2:]
    compile_neural_program_term("compute mean", mock_gen, candidate_signatures=[])
    assert seen_few_shots[-1] == SLM_FEW_SHOT_MESSAGES

    # 5. SecurityPolicy allows `<expr>.__class__.__name__` while blocking `__class__.__bases__` / `__subclasses__`
    sp = SecurityPolicy()
    sp.validate_ast(ast.parse("cls_name = estimator.__class__.__name__"))
    with pytest.raises(SecurityViolationError):
        sp.validate_ast(ast.parse("bad = obj.__class__.__bases__"))
    with pytest.raises(SecurityViolationError):
        sp.validate_ast(ast.parse("bad = obj.__subclasses__()"))
    with pytest.raises(SecurityViolationError):
        sp.validate_ast(ast.parse("bad = obj.__class__"))
