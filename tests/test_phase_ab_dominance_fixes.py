"""Regression & unit tests for Phase A and Phase B universal dominance fixes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from coercion_graph import ObjectSignature
from drivers.python.bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex
from drivers.python_driver import PythonLanguageDriver
from frontends.neural_frontend import SchemaGroundedBinder
from intent_ir import IntentTerm, ProgramTerm
from morphism_retriever import CandidateMatch, MorphismRetriever
from schema import MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline
from type_system import (
    REFINEMENT_SAT,
    REFINEMENT_UNSAT,
    CarrierLattice,
    RefinementAlgebra,
)
from witness_synthesizer import synthesize_type_directed_witness


def _make_morph(
    mid: str,
    mod: str,
    doc: str,
    tmpl: str,
    dom: Dict[str, SlotSpec],
    cod: Dict[str, SlotSpec],
) -> MorphismSpec:
    return MorphismSpec(
        morphism_id=mid,
        module_name=mod,
        docstring=doc,
        code_template=tmpl,
        dependencies=[mod] if mod not in ("python_core",) else [],
        domain=dom,
        codomain=cod,
    )


def _base_lattice() -> CarrierLattice:
    return CarrierLattice(
        type_parents={
            "float": ["numeric"],
            "int": ["numeric"],
            "numeric": ["object"],
            "str": ["object"],
        }
    )


def _elaborate_code(compiled_universe, code: str, env: Optional[Dict[str, ObjectSignature]] = None):
    pipe = StrataPipeline.from_compiled_universe(compiled_universe)
    idx = UniverseSignatureIndex.build(
        pipe.morphisms,
        sorted(pipe.module_imports.keys()) or ["python_core"],
        module_aliases=pipe._module_to_aliases,
    )
    elab = BidirectionalElaborator(idx, pipe.coercion_graph, pipe.lattice)
    return elab.elaborate_and_verify(code, initial_env=env or {})


# ---------------------------------------------------------------------------
# Phase A1: Refusal Precedence (OUT_OF_UNIVERSE > UNDER_SPECIFIED)
# ---------------------------------------------------------------------------

def test_a1_refusal_precedence_upgrades_irrelevant_under_specified_to_ood() -> None:
    """Near-domain irrelevant tool missing a required param must refuse as OUT_OF_UNIVERSE, not UNDER_SPECIFIED."""
    op = _make_morph(
        "calc_vector_angle",
        "math_tools",
        "Calculate the angle between two 2D vectors given x and y components.",
        "{res} = math_tools.calc_vector_angle(x={x}, y={y})",
        {
            "x": SlotSpec(carrier="float", required=True, value_class="literal", description="X component"),
            "y": SlotSpec(carrier="float", required=True, value_class="literal", description="Y component"),
        },
        {"res": SlotSpec(carrier="float", value_class="data")},
    )
    calls: List[Tuple[str, bool]] = []

    def _fake_ent(prompt: str, ops_text: str, operation_only: bool = False) -> Tuple[bool, str]:
        calls.append((ops_text, operation_only))
        return False, "User asked for weather forecast, not vector angle."

    def _fake_gen(user_msg: str, schema: Any, sys_msg: str = "", **kwargs: Any) -> str:
        return json.dumps({
            "terms": [{"id": "n1", "kind": "call", "intent": "vector angle", "inputs": [], "outputs": ["r1"], "params": {}}],
            "return_vars": ["r1"],
        })

    pipe = StrataPipeline(
        [op],
        _base_lattice(),
        has_llm=True,
        generate_fn=_fake_gen,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.62 for _ in docs],  # clears tau_h0=0.55 but below tau_high=0.775
        entailment_verify_fn=_fake_ent,
    )
    res = pipe.run("What is the weather in Cairo tomorrow?", execute=False)
    assert not res.ok
    assert res.refusal_kind == "OUT_OF_UNIVERSE", res.error
    assert calls and calls[0][1] is True


def test_a1_refusal_precedence_preserves_genuine_under_specified() -> None:
    """In-universe operation that IS entailed but lacks required slot stays UNDER_SPECIFIED."""
    op = _make_morph(
        "order_item",
        "shop_tools",
        "Order a grocery item with a required quantity.",
        "{res} = shop_tools.order_item(item={item}, quantity={quantity})",
        {
            "item": SlotSpec(carrier="str", required=True, value_class="literal", description="Item name"),
            "quantity": SlotSpec(carrier="int", required=True, value_class="literal", description="Number of units"),
        },
        {"res": SlotSpec(carrier="str", value_class="data")},
    )

    def _fake_gen(user_msg: str, schema: Any, sys_msg: str = "", **kwargs: Any) -> str:
        return json.dumps({
            "terms": [{"id": "n1", "kind": "call", "intent": "order milk", "inputs": [], "outputs": ["r1"], "params": {"item": "milk"}}],
            "return_vars": ["r1"],
        })

    pipe = StrataPipeline(
        [op],
        _base_lattice(),
        has_llm=True,
        generate_fn=_fake_gen,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.62 for _ in docs],
        entailment_verify_fn=lambda p, o, operation_only=False: (True, "") if operation_only else (False, "missing qty"),
    )
    res = pipe.run("Order milk from the store", execute=False)
    assert not res.ok
    assert res.refusal_kind == "UNDER_SPECIFIED", res.error


# ---------------------------------------------------------------------------
# Phase A2: Three-Way Conformal Uncertainty Band [tau_low, tau_high)
# ---------------------------------------------------------------------------

def test_a2_conformal_gray_band_routes_to_entailment_instead_of_blind_reject() -> None:
    """Single-op score in [tau_low, tau_ent) is adjudicated by entailment; below tau_low fast-rejects."""
    op = _make_morph(
        "get_discoverer",
        "science_tools",
        "Look up who discovered a scientific element or concept.",
        "{res} = science_tools.get_discoverer(topic={topic})",
        {"topic": SlotSpec(carrier="str", required=True, value_class="literal", description="Topic name")},
        {"res": SlotSpec(carrier="str", value_class="data")},
    )

    def _fake_gen(user_msg: str, schema: Any, sys_msg: str = "", **kwargs: Any) -> str:
        return json.dumps({
            "terms": [{"id": "n1", "kind": "call", "intent": "find discoverer", "inputs": [], "outputs": ["r1"], "params": {"topic": "penicillin"}}],
            "return_vars": ["r1"],
        })

    # Score 0.528 sits inside gray band [0.4938, 0.55) -> entailment rescues it!
    ent_called: List[bool] = []
    pipe_rescue = StrataPipeline(
        [op],
        _base_lattice(),
        has_llm=True,
        generate_fn=_fake_gen,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.528 for _ in docs],
        entailment_verify_fn=lambda p, o, operation_only=False: (ent_called.append(True) or (True, "")),
    )
    assert pipe_rescue.retriever is not None
    assert pipe_rescue.retriever.effective_rerank_low_threshold() < 0.528
    res_ok = pipe_rescue.run("Who discovered penicillin?", execute=False)
    assert res_ok.ok, res_ok.error
    assert ent_called

    # Score 0.30 is strictly below tau_low -> fast reject WITHOUT calling entailment LLM!
    ent_fast: List[bool] = []
    pipe_fast = StrataPipeline(
        [op],
        _base_lattice(),
        has_llm=True,
        generate_fn=_fake_gen,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.30 for _ in docs],
        entailment_verify_fn=lambda p, o, operation_only=False: (ent_fast.append(True) or (True, "")),
    )
    res_rej = pipe_fast.run("Bake a sourdough loaf", execute=False)
    assert not res_rej.ok
    assert res_rej.refusal_kind == "OUT_OF_UNIVERSE"
    assert not ent_fast


def test_a2_dense_gray_zone_admits_borderline_candidates_when_reranker_present() -> None:
    op = _make_morph(
        "find_seafood_restaurant",
        "dining_tools",
        "Find a seafood restaurant accommodating a party size in a city.",
        "{res} = dining_tools.find_seafood_restaurant(city={city})",
        {"city": SlotSpec(carrier="str", required=True, value_class="literal", description="City name")},
        {"res": SlotSpec(carrier="str", value_class="data")},
    )
    ret_with_rr = MorphismRetriever(
        [op],
        embed_fn=lambda texts: [[0.51, (1.0 - 0.51**2) ** 0.5] if "seafood" in t else [1.0, 0.0] for t in texts],
        rerank_fn=lambda q, docs: [0.85 for _ in docs],
        ood_dense_threshold=0.53,
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Locate a coastal eatery in Seattle",
        terms=[IntentTerm(id="n1", kind="call", intent="locate coastal eatery", inputs=[], outputs=["r1"])],
        return_vars=["r1"],
    )
    r_rr = ret_with_rr.retrieve_program_with_diagnostics(prog)
    assert not r_rr.ood_terms
    assert r_rr.candidates_by_term.get("n1")

    ret_no_rr = MorphismRetriever(
        [op],
        embed_fn=lambda texts: [[0.51, (1.0 - 0.51**2) ** 0.5] if "seafood" in t else [1.0, 0.0] for t in texts],
        ood_dense_threshold=0.53,
    )
    r_no = ret_no_rr.retrieve_program_with_diagnostics(prog)
    assert "n1" in r_no.ood_terms


# ---------------------------------------------------------------------------
# Phase A3: Lossless Stage-2 Schema Context
# ---------------------------------------------------------------------------

def test_a3_schema_grounded_binder_includes_verbatim_operation_doc() -> None:
    op = _make_morph(
        "sports_ranking.get_team_position",
        "sports",
        "Retrieve league standing for a team; set detailed=True to include conference breakdown.",
        "{res} = sports_ranking.get_team_position(team={team}, detailed={detailed})",
        {
            "team": SlotSpec(carrier="str", required=True, value_class="literal", description="Official team name"),
            "detailed": SlotSpec(
                carrier="bool",
                required=False,
                default_value=False,
                value_class="literal",
                description="Return extended standings breakdown when explicitly requested",
            ),
        },
        {"res": SlotSpec(carrier="dict", value_class="data")},
    )
    seen_msgs: List[str] = []

    def _capture_gen(user_msg: str, schema: Any, sys_msg: str = "", **kwargs: Any) -> str:
        seen_msgs.append(user_msg)
        return json.dumps({"n1": {"team": "Warriors", "detailed": True}})

    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Get detailed standings for Warriors",
        terms=[IntentTerm(id="n1", kind="call", intent="get team position", inputs=[], outputs=["r1"])],
        return_vars=["r1"],
    )
    binder = SchemaGroundedBinder(_capture_gen)
    binder.bind(prog, {"n1": [CandidateMatch(morphism=op, morphism_id=op.morphism_id, module=op.module_name, score=0.95, dense_score=0.9, bm25_score=1.0, match_mode="dense")]})
    assert seen_msgs
    msg = seen_msgs[0]
    assert "sports_ranking.get_team_position" in msg
    assert "conference breakdown" in msg
    assert "extended standings breakdown" in msg


# ---------------------------------------------------------------------------
# Phase B1-B4: Elaborator Dispatch, Accessor Unwrapping, Disjunctive Refinements, Unions & Protocols
# ---------------------------------------------------------------------------

def test_b1_plt_hist_dispatches_module_function_not_axes_method(compiled_universe) -> None:
    code = (
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "data = np.random.normal(0.0, 1.0, size=100)\n"
        "res = plt.hist(data, bins=10, alpha=0.75, color='blue')\n"
    )
    out = _elaborate_code(compiled_universe, code)
    assert out.ok, out.diagnostics


def test_b2_pandas_plot_accessor_unwraps_varkw_and_keeps_real_invalid_kwarg(compiled_universe) -> None:
    code_ok = (
        "import pandas as pd\n"
        "df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})\n"
        "ax1 = df.plot(kind='bar', stacked=True)\n"
        "s = pd.Series([1, 2, 3])\n"
        "ax2 = s.plot(kind='pie', autopct='%1.1f%%')\n"
    )
    out_ok = _elaborate_code(compiled_universe, code_ok)
    assert out_ok.ok, out_ok.diagnostics

    code_bad = (
        "import numpy as np\n"
        "x = np.linspace(0, 1, fake_invalid_kwarg=1)\n"
    )
    out_bad = _elaborate_code(compiled_universe, code_bad)
    assert not out_bad.ok
    assert any("fake_invalid_kwarg" in d for d in out_bad.diagnostics), out_bad.diagnostics


def test_b3_disjunctive_sentinel_refinement_algebra_and_reshape(compiled_universe) -> None:
    alg = RefinementAlgebra.from_invariants([">= 1 | == -1"])
    assert not alg.unsatisfiable
    assert alg.evaluate_literal(-1)[0] == REFINEMENT_SAT
    assert alg.evaluate_literal(1)[0] == REFINEMENT_SAT
    assert alg.evaluate_literal(4)[0] == REFINEMENT_SAT
    assert alg.evaluate_literal(0)[0] == REFINEMENT_UNSAT
    assert alg.evaluate_literal(-2)[0] == REFINEMENT_UNSAT
    assert RefinementAlgebra.from_invariants([">= 1", "<= 10"]).entails(alg)
    assert alg.entails(RefinementAlgebra.from_invariants(["nonzero"]))

    code_ok = (
        "import numpy as np\n"
        "arr = np.random.normal(0.0, 1.0, size=(4, 3))\n"
        "a1 = arr.reshape(-1, 1)\n"
        "a2 = arr.reshape(1, -1)\n"
        "a3 = arr.reshape(-1)\n"
    )
    out_ok = _elaborate_code(compiled_universe, code_ok)
    assert out_ok.ok, out_ok.diagnostics

    code_bad = (
        "import numpy as np\n"
        "arr = np.random.normal(0.0, 1.0, size=(4, 3))\n"
        "a0 = arr.reshape(0, 1)\n"
    )
    out_bad = _elaborate_code(compiled_universe, code_bad)
    assert not out_bad.ok
    assert out_bad.refusal_kind == "REFINEMENT_VIOLATION", out_bad.diagnostics


def test_b4_union_optional_protocol_subtyping_and_elaboration(compiled_universe) -> None:
    pipe = StrataPipeline.from_compiled_universe(compiled_universe)
    lat = pipe.lattice
    assert lat.is_subtype("int", "Union[int, tuple]")
    assert lat.is_subtype("tuple", "Union[int, tuple]")
    assert not lat.is_subtype("str", "Union[int, tuple]")
    assert lat.is_subtype("Optional[int]", "Union[int, None]")
    assert lat.is_subtype("int", "Hashable")
    assert lat.is_subtype("str", "Hashable")
    assert lat.is_subtype("tuple", "Hashable")
    assert lat.is_subtype("list", "ArrayLike")
    assert lat.is_subtype("callable", "Union[callable, str, list, dict]")

    code = (
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "r = np.random.randint(0, 10, size=100)\n"
        "df = pd.DataFrame([[1, 2], [3, 4]])\n"
        "df2 = df.apply(lambda x: x)\n"
        "s = pd.Series(r)\n"
        "u = s.unstack(fill_value=0)\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot(1, 2)\n"
    )
    out = _elaborate_code(compiled_universe, code)
    assert out.ok, out.diagnostics


# ---------------------------------------------------------------------------
# Phase B5: Constraint-Guided Witness & Synthetic Dtype TypeError Classification
# ---------------------------------------------------------------------------

def test_b5_witness_prefers_numeric_producer_and_classifies_synthetic_dtype_error() -> None:
    str_prod = _make_morph(
        "aaa_make_str_box",
        "box_mod",
        "Create a box from a string label.",
        "{out} = box_mod.from_str({label})",
        {"label": SlotSpec(carrier="str", required=True, value_class="literal", description="Label text")},
        {"out": SlotSpec(carrier="Box", value_class="data")},
    )
    num_prod = _make_morph(
        "zzz_make_num_box",
        "box_mod",
        "Create a box from a numeric value.",
        "{out} = box_mod.from_num({val})",
        {"val": SlotSpec(carrier="float", required=True, value_class="literal", description="Numeric value")},
        {"out": SlotSpec(carrier="Box", value_class="data")},
    )
    lat = CarrierLattice(type_parents={"str": ["object"], "float": ["numeric"], "numeric": ["object"], "Box": ["object"]})
    spec = synthesize_type_directed_witness(
        function_name="fn",
        function_params=["b"],
        initial_env={"b": ObjectSignature(carrier="Box")},
        morphisms=[str_prod, num_prod],
        lattice=lat,
        driver=PythonLanguageDriver(),
    )
    assert spec is not None
    setup, _post = spec
    assert "from_num" in setup and "from_str" not in setup, setup

    drv = PythonLanguageDriver()
    inapp, reason = drv.classify_witness_failure(
        {
            "error": "TypeError: the resolved dtypes are not compatible with add.reduce. Resolved (dtype('<U5'), dtype('<U5'), dtype('<U10'))",
            "exception_meta": {
                "type_name": "TypeError",
                "mro": ["TypeError", "Exception", "BaseException"],
                "origin_frame": "external_lib",
                "ast_node_kind": "Call",
                "is_security_policy": False,
                "errno": None,
            },
        },
        is_synthetic_witness=True,
    )
    assert inapp and reason == "WITNESS_INAPPLICABLE"

    real_bug, _ = drv.classify_witness_failure(
        {
            "error": "TypeError: foo() got an unexpected keyword argument 'bar'",
            "exception_meta": {
                "type_name": "TypeError",
                "mro": ["TypeError", "Exception", "BaseException"],
                "origin_frame": "user_code",
                "ast_node_kind": "Call",
                "is_security_policy": False,
                "errno": None,
            },
        },
        is_synthetic_witness=True,
    )
    assert not real_bug

    name_err, _ = drv.classify_witness_failure(
        {
            "error": "NameError: name 'Image' is not defined",
            "exception_meta": {
                "type_name": "NameError",
                "mro": ["NameError", "Exception", "BaseException"],
                "origin_frame": "user_code",
                "ast_node_kind": "Name",
                "is_security_policy": False,
                "errno": None,
            },
        },
        is_synthetic_witness=True,
    )
    assert not name_err
