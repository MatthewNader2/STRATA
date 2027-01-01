"""CPU-only regression micro-tests for the STRATA Architectural Reset (Waves 1-3 + upgrades)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from assurance import (
    CONTRACTS_VERIFIED,
    EFFECTS_VERIFIED,
    REFINEMENTS_VERIFIED,
    AssuranceLattice,
)
from categorical_planner import CategoricalPlanner
from coercion_graph import CarrierLattice, CoercionSubcategory
from config import settings
from contract_ir import FormalContractSpec, PostconditionClause
from derivation_lowerer import lower_and_emit
from drivers.python_driver import PythonLanguageDriver
from dynamic_budget import MonotoneProgressGuard
from intent_ir import (
    GROUNDED_PROVENANCES,
    PROMPT_PROVENANCES,
    IntentTerm,
    ProgramTerm,
    TermArg,
)
from morphism_retriever import CandidateMatch, MorphismRetriever
from proof_obligations import ProofObligationGraph
from schema import ModuleManifest, MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline
from token_budget import resolve_context_window


def test_t1_1_dynamic_context_window_resolution() -> None:
    def _closure() -> str:
        return ""

    _closure._strata_n_ctx = 4096  # type: ignore[attr-defined]
    assert resolve_context_window(_closure) == 4096

    def _plain_closure() -> str:
        return ""

    assert resolve_context_window(_plain_closure) == int(settings.llm_context_length)


def test_t1_6_pog_depth_cache_and_cross_tier_bounce() -> None:
    pog = ProofObligationGraph.from_canonical_template()
    d1 = pog.topological_depths()
    d2 = pog.topological_depths()
    assert d1 is d2
    assert d1

    guard = MonotoneProgressGuard(
        max_repairs=3,
        allow_non_strict_same_tier=1,
        allow_cross_tier_bounces=1,
    )
    ok1, _ = guard.should_continue(
        refusal_kind="WITNESS_FAILED",
        error_count=1,
        diagnostics=["AssertionError: wrong result"],
        pog=pog,
    )
    assert ok1 is True
    # Bounded cross-tier bounce (WITNESS_FAILED -> SYNTAX_ERROR during rewrite) is allowed once.
    ok2, _ = guard.should_continue(
        refusal_kind="SYNTAX_ERROR",
        error_count=1,
        diagnostics=["SyntaxError: invalid syntax"],
        pog=pog,
    )
    assert ok2 is True


def test_t1_7_vocab_gated_param_enrichment() -> None:
    m = MorphismSpec(
        morphism_id="HASH_SHA256",
        module_name="crypto",
        docstring="Compute sha256 cryptographic digest of input bytes.",
        code_template="{out} = sha256({data})",
        domain={
            "data": SlotSpec(carrier="bytes", required=True),
            "algorithm": SlotSpec(carrier="str", value_class="literal", required=False, default_value="sha256"),
        },
        codomain={"out": SlotSpec(carrier="str")},
        mutation_type="pure",
    )
    ret = MorphismRetriever([m], embed_fn=lambda texts, **_kw: [[1.0] for _ in texts])
    # "sha256" is in the universe vocab (self._idf); "Manhattan" is not.
    t_vocab = IntentTerm(
        id="n1",
        kind="call",
        intent="compute hash",
        params={"algorithm": TermArg(value="sha256", provenance="prompt", value_class="literal")},
    )
    t_noise = IntentTerm(
        id="n2",
        kind="call",
        intent="compute hash",
        params={"city": TermArg(value="Manhattan", provenance="prompt", value_class="literal")},
    )
    prep_vocab, _ = ret._prepare_term_query(t_vocab, "slm_compiled")
    prep_noise, _ = ret._prepare_term_query(t_noise, "slm_compiled")
    assert prep_vocab is not None and "sha256" in prep_vocab.query.lower()
    assert prep_noise is not None and "manhattan" not in prep_noise.query.lower()


def test_t2_2_t2_3_assurance_exports_from_pog_and_certificate() -> None:
    import assurance

    for const_name in ("CONTRACTS_VERIFIED", "ORACLE_PASSED", "EFFECT_ROW_VERIFIED", "MICRO_UNIVERSE_PROBED"):
        assert const_name in assurance.__all__
    smc_default = AssuranceLattice.for_smc_derivation()
    assert REFINEMENTS_VERIFIED not in smc_default.obligations
    assert EFFECTS_VERIFIED not in smc_default.obligations

    mod = ModuleManifest(
        module="demo",
        morphisms=[
            MorphismSpec(
                morphism_id="DEMO_INC",
                module_name="demo",
                docstring="Increment integer value by one.",
                code_template="{out} = {x} + 1",
                domain={"x": SlotSpec(carrier="int", required=True)},
                codomain={"out": SlotSpec(carrier="int")},
                mutation_type="pure",
            )
        ],
    )
    pipe = StrataPipeline.from_modules([mod], has_llm=False)
    res = pipe.run(
        "y = DEMO_INC(x=$x)",
        initial_env={"x": "int"},
        synthesis_mode="closed_verified",
    )
    assert res.ok
    assert res.proof_obligation_graph is not None
    assert res.effect_row is not None
    cert = pipe.build_certificate(res, prompt="y = DEMO_INC(x=$x)", initial_env={"x": "int"})
    assert cert["proof_obligation_graph"] is not None
    assert cert["effect_row"] is not None


def test_t2_5_equiv_ambiguity_and_prompt_derived_provenance() -> None:
    assert "prompt_derived" in PROMPT_PROVENANCES
    assert "prompt_derived" in GROUNDED_PROVENANCES

    # External assets must still reject prompt_derived.
    try:
        TermArg(value="foo.png", provenance="prompt_derived", value_class="external_asset")
        raise AssertionError("Expected ValueError for external_asset with prompt_derived provenance")
    except ValueError:
        pass

    # Identical callable heads in same module collapse instead of refusing AMBIGUITY.
    m_save1 = MorphismSpec(
        morphism_id="IMG_SAVE_A",
        module_name="imgmod",
        docstring="save image to file",
        code_template="{image}.save({path})",
        domain={"image": SlotSpec(carrier="Image", required=True), "path": SlotSpec(carrier="str", value_class="literal", required=True)},
        codomain={},
        mutation_type="pure",
    )
    m_save2 = MorphismSpec(
        morphism_id="IMG_SAVE_B",
        module_name="imgmod",
        docstring="save image as png file",
        code_template="{image}.save({path}, format='PNG')",
        domain={"image": SlotSpec(carrier="Image", required=True), "path": SlotSpec(carrier="str", value_class="literal", required=True)},
        codomain={},
        mutation_type="pure",
    )
    lat = CarrierLattice({"Image": set()})
    cg = CoercionSubcategory.build([m_save1, m_save2], lat)
    planner = CategoricalPlanner(cg, lat, morphisms=[m_save1, m_save2])
    prog_eq = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="save image to out.png",
        terms=[
            IntentTerm(
                id="n1",
                kind="call",
                intent="save image",
                inputs=["img"],
                params={"path": TermArg(value="out.png", provenance="prompt_derived", value_class="literal", derivation_evidence="out.png")},
            )
        ],
        initial_context={"img": "Image"},
    )
    res_eq = planner.derive(
        prog_eq,
        {
            "n1": [
                CandidateMatch(morphism=m_save1, morphism_id=m_save1.morphism_id, module="imgmod", score=0.90, match_mode="neural_reranked"),
                CandidateMatch(morphism=m_save2, morphism_id=m_save2.morphism_id, module="imgmod", score=0.90, match_mode="neural_reranked"),
            ]
        },
    )
    assert res_eq.ok and res_eq.chosen_derivation is not None
    lowered = lower_and_emit(res_eq.chosen_derivation, prog_eq, lattice=lat)
    assert lowered.ok and "out.png" in lowered.code

    # Genuine distinct callable heads in the same module remain AMBIGUITY.
    m_alpha = MorphismSpec(
        morphism_id="OP_ALPHA",
        module_name="amb",
        docstring="compute metric",
        code_template="{out} = alpha({x})",
        domain={"x": SlotSpec(carrier="int", required=True)},
        codomain={"out": SlotSpec(carrier="int")},
        mutation_type="pure",
    )
    m_beta = MorphismSpec(
        morphism_id="OP_BETA",
        module_name="amb",
        docstring="compute metric",
        code_template="{out} = beta({x})",
        domain={"x": SlotSpec(carrier="int", required=True)},
        codomain={"out": SlotSpec(carrier="int")},
        mutation_type="pure",
    )
    lat_i = CarrierLattice({"int": set()})
    cg_i = CoercionSubcategory.build([m_alpha, m_beta], lat_i)
    planner_i = CategoricalPlanner(cg_i, lat_i, morphisms=[m_alpha, m_beta])
    prog_amb = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="compute metric on x",
        terms=[IntentTerm(id="n1", kind="call", intent="compute metric", inputs=["x"], outputs=["y"])],
        initial_context={"x": "int"},
    )
    res_amb = planner_i.derive(
        prog_amb,
        {
            "n1": [
                CandidateMatch(morphism=m_alpha, morphism_id=m_alpha.morphism_id, module="amb", score=0.90, match_mode="neural_reranked"),
                CandidateMatch(morphism=m_beta, morphism_id=m_beta.morphism_id, module="amb", score=0.90, match_mode="neural_reranked"),
            ]
        },
    )
    assert not res_amb.ok and res_amb.refusal_kind == "AMBIGUITY"


def test_t3_3_property_lens_macro_endo_and_reduction() -> None:
    getter = MorphismSpec(
        morphism_id="REC_GET_FIELD",
        module_name="recmod",
        docstring="Extract a named field sequence from a record.",
        code_template="{out} = {rec}[{field}]",
        domain={
            "rec": SlotSpec(carrier="Record", required=True),
            "field": SlotSpec(carrier="str", value_class="literal", required=True),
        },
        codomain={"out": SlotSpec(carrier="Vec")},
        mutation_type="pure",
    )
    setter = MorphismSpec(
        morphism_id="REC_SET_FIELD",
        module_name="recmod",
        docstring="Return a new record with a named field updated.",
        code_template="{out} = set_field({rec}, {field}, {val})",
        domain={
            "rec": SlotSpec(carrier="Record", required=True),
            "val": SlotSpec(carrier="Vec", required=True),
            "field": SlotSpec(carrier="str", value_class="literal", required=True),
        },
        codomain={"out": SlotSpec(carrier="Record")},
        mutation_type="pure",
    )
    norm_op = MorphismSpec(
        morphism_id="VEC_NORM",
        module_name="recmod",
        docstring="Normalize a vector.",
        code_template="{out} = norm({v})",
        domain={"v": SlotSpec(carrier="Vec", required=True)},
        codomain={"out": SlotSpec(carrier="Vec")},
        mutation_type="pure",
    )
    sum_op = MorphismSpec(
        morphism_id="VEC_SUM",
        module_name="recmod",
        docstring="Sum a vector to a scalar.",
        code_template="{out} = vsum({v})",
        domain={"v": SlotSpec(carrier="Vec", required=True)},
        codomain={"out": SlotSpec(carrier="float")},
        mutation_type="pure",
    )
    lat = CarrierLattice({"Record": set(), "Vec": set(), "float": set()}, property_schema={"field": {"law": "discrete_eq"}})
    morphs = [getter, setter, norm_op, sum_op]
    cg = CoercionSubcategory.build(morphs, lat)
    planner = CategoricalPlanner(cg, lat, morphisms=morphs)
    assert planner.find_property_lens("Record", "field") is not None

    # 3-step endomorphism: getter -> norm -> setter
    prog_endo = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="normalize field 'score' of rec",
        terms=[
            IntentTerm(
                id="n1",
                kind="call",
                intent="normalize vector",
                inputs=["rec"],
                outputs=["rec2"],
                params={"field": TermArg(value="score", provenance="prompt", value_class="literal")},
            )
        ],
        initial_context={"rec": "Record"},
    )
    res_endo = planner.derive(
        prog_endo,
        {"n1": [CandidateMatch(morphism=norm_op, morphism_id=norm_op.morphism_id, module="recmod", score=0.95, match_mode="neural_reranked")]},
    )
    assert res_endo.ok and res_endo.chosen_derivation is not None
    mids_endo = [s.morphism_id for s in res_endo.chosen_derivation.steps]
    assert mids_endo == ["REC_GET_FIELD", "VEC_NORM", "REC_SET_FIELD"]

    # 2-step reduction: getter -> sum
    prog_red = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="sum field 'score' of rec",
        terms=[
            IntentTerm(
                id="n1",
                kind="call",
                intent="sum vector",
                inputs=["rec"],
                outputs=["total"],
                params={"field": TermArg(value="score", provenance="prompt", value_class="literal")},
            )
        ],
        initial_context={"rec": "Record"},
    )
    res_red = planner.derive(
        prog_red,
        {"n1": [CandidateMatch(morphism=sum_op, morphism_id=sum_op.morphism_id, module="recmod", score=0.95, match_mode="neural_reranked")]},
    )
    assert res_red.ok and res_red.chosen_derivation is not None
    mids_red = [s.morphism_id for s in res_red.chosen_derivation.steps]
    assert mids_red == ["REC_GET_FIELD", "VEC_SUM"]


def test_ast_contract_hints_and_soft_layer_s_base_dominance() -> None:
    drv = PythonLanguageDriver()
    fc = FormalContractSpec(
        preconditions=(
            PostconditionClause(expr="isinstance(tbl, CustomFrame)"),
            PostconditionClause(expr="'age' in tbl.fields"),
            PostconditionClause(expr="tbl.encoding == 'float32'"),
        ),
        postconditions=(PostconditionClause(expr="len(result) == 999"),),
    )
    vtypes, vprops = drv.extract_contract_hints(fc, property_schema={"fields": {}, "encoding": {}})
    assert vtypes == {"tbl": "CustomFrame"}
    assert vprops == {"tbl": {"fields": ["age"], "encoding": "float32"}}

    # Soft Layer S failure must NOT override a passing base witness on the final attempt.
    def _gen_ok(_u: str, _s: Any, _sys: str, **_kw: Any) -> str:
        return "```python\ndef fn(x):\n    return x + 1\n```"

    def _gen_bad_contract(_u: str, _s: Any, _sys: str, **_kw: Any) -> str:
        import json

        return json.dumps(
            {
                "preconditions": [],
                "postconditions": [{"expr": "result == 9999", "kind": "relational", "rationale": "bogus"}],
                "unmodified_inputs": [],
                "shape_equations": [],
            }
        )

    def _exec_fn(code: str, **_kw: Any) -> Dict[str, Any]:
        ns: Dict[str, Any] = {}
        try:
            exec(compile(code, "<test>", "exec"), ns, ns)
            return {"success": True, "stdout": "", "stderr": "", "error": ""}
        except Exception as exc:
            return {"success": False, "stdout": "", "stderr": "", "error": f"{type(exc).__name__}: {exc}"}

    pipe = StrataPipeline.from_modules(
        [],
        has_llm=True,
        generate_fn=_gen_ok,
        contract_generate_fn=_gen_bad_contract,
        enable_dynamic_contract_synthesis=True,
        enable_behavioral_oracle=False,
        sandbox_exec_fn=_exec_fn,
        max_elaboration_repairs=0,
    )
    res = pipe.run(
        "Write fn(x) returning x + 1",
        function_name="fn",
        function_params=["x"],
        public_spec=("", "assert fn(2) == 3"),
        synthesis_mode="open_assisted",
        allow_external_open_world=True,
    )
    assert res.ok
    assert res.proof_obligation_graph is not None
    obs = {o["obligation_id"]: o["status"] for o in res.proof_obligation_graph["obligations"]}
    assert obs[CONTRACTS_VERIFIED] == "SKIPPED"


def test_union_return_carrier_matches_expected_branch() -> None:
    import json
    from drivers.python.bidirectional_elaborator import BidirectionalElaborator

    mpl_raw = json.loads((REPO / "modules" / "matplotlib.json").read_text(encoding="utf-8"))
    pipe = StrataPipeline.from_modules([mpl_raw])
    sig_index = pipe._ensure_signature_index()
    elab = BidirectionalElaborator(
        universe_index=sig_index,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
    )
    code = (
        "import matplotlib.pyplot as plt\n"
        "def make_ax():\n"
        "    fig, ax = plt.subplots(1, 1)\n"
        "    return ax\n"
    )
    out = elab.elaborate_and_verify(
        code,
        allowed_modules={"matplotlib"},
        function_name="make_ax",
        expected_return_carriers=["Axes"],
    )
    assert out.ok, f"Expected Union[Axes, ndarray] return to match Axes, got: {out.refusal_kind} {out.diagnostics}"


def test_control_flow_try_except_emits_unquoted_exception_class() -> None:
    import json
    from categorical_planner import CandidateDerivation, DerivationStep
    from coercion_graph import ObjectSignature

    cf_raw = json.loads((REPO / "modules" / "control_flow.json").read_text(encoding="utf-8"))
    cf_manifest = ModuleManifest.model_validate(cf_raw)
    try_except = next(m for m in cf_manifest.morphisms if m.morphism_id == "CF_TRY_EXCEPT")
    assert try_except.domain["exception_type"].value_class == "identifier"
    assert try_except.domain["exception_type"].slot_role == "source_identifier"

    step = DerivationStep(
        intent_term_id="n1",
        morphism=try_except,
        morphism_id=try_except.morphism_id,
        is_coercion=False,
        domain_wiring={
            "action": "fn",
            "data": "x",
            "exception_type": "Exception",
            "fallback": "fb",
        },
        output_var="res",
        codomain_sig=ObjectSignature(carrier="any", typestate="any"),
        step_cost=0.1,
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="handle error",
        terms=[
            IntentTerm(
                id="n1",
                intent="handle error",
                params={
                    "exception_type": TermArg(value="Exception", provenance="prompt"),
                },
            ),
        ],
    )
    deriv = CandidateDerivation(steps=(step,), total_cost=0.1)
    lowered = lower_and_emit(deriv, prog)
    assert lowered.ok, lowered.error
    assert "except Exception as _err:" in lowered.code
    assert "except 'Exception' as _err:" not in lowered.code


def test_layer_u_build_signature_index_and_probe_default_rng() -> None:
    drv = PythonLanguageDriver()
    syms = drv.introspect_symbols(
        ["numpy.random.default_rng"],
        context_code="def task_func():\n    return 42\n",
    )
    qnames = [s.qualified_name for s in syms]
    assert qnames == ["numpy.random.default_rng"], f"Unexpected introspected symbols: {qnames}"

    pipe = StrataPipeline.from_modules_dir(REPO / "modules")
    overlay = pipe.inject_micro_universe(
        targets=["numpy.random.default_rng"],
        context_code="import numpy as np\ndef task_func():\n    return np.random.default_rng(0)\n",
        synthesis_mode="open_assisted",
        generate_fn=None,
        morphisms=pipe.morphisms,
    )
    assert overlay is not None and not overlay.is_empty()
    from micro_universe import merge_session_overlay

    active_morphs = merge_session_overlay(pipe.morphisms, overlay)
    core_stdlib = (
        pipe.language_backend.core_stdlib_modules()
        if pipe.language_backend is not None and pipe.language_backend.core_stdlib_modules()
        else None
    )
    sig_index = drv.build_signature_index(
        active_morphs,
        pipe.loaded_modules,
        module_aliases=pipe._declared_module_aliases,
        carrier_prototypes=pipe._carrier_prototypes,
        core_stdlib_modules=core_stdlib,
    )
    assert sig_index is not None


def test_open_world_runtime_reflection_admits_real_method_rejects_hallucination() -> None:
    import json
    from coercion_graph import ObjectSignature
    from drivers.python.bidirectional_elaborator import BidirectionalElaborator

    mpl_raw = json.loads((REPO / "modules" / "matplotlib.json").read_text(encoding="utf-8"))
    pipe = StrataPipeline.from_modules([mpl_raw])
    sig_index = pipe._ensure_signature_index()
    elab = BidirectionalElaborator(
        universe_index=sig_index,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
    )
    env = {"scatter": ObjectSignature(carrier="PathCollection", module="matplotlib", typestate="any")}
    ok_res = elab.elaborate_and_verify(
        "import matplotlib.collections\ndef f(scatter):\n    return scatter.legend_elements()\n",
        initial_env=env,
        function_name="f",
        allow_external_open_world=True,
    )
    assert ok_res.ok and ok_res.used_open_world_external, f"Expected open-world reflection pass, got: {ok_res}"

    bad_res = elab.elaborate_and_verify(
        "import matplotlib.collections\ndef f(scatter):\n    return scatter.totally_nonexistent_method_xyz()\n",
        initial_env=env,
        function_name="f",
        allow_external_open_world=True,
    )
    assert not bad_res.ok and bad_res.refusal_kind == "OUT_OF_UNIVERSE_SYMBOL", f"Expected refusal, got: {bad_res}"


def test_j2_script_mode_executes_sandbox_cegis_and_repairs_runtime_error() -> None:
    prompts_seen: list[str] = []
    sandbox_calls: list[str] = []

    def _gen(u_msg: str, _s: Any, _sys: str, **_kw: Any) -> str:
        prompts_seen.append(u_msg)
        if len(prompts_seen) == 1:
            return "```python\nval = 1 / 0\n```"
        return "```python\nval = 1 / 1\n```"

    def _exec(code: str, **_kw: Any) -> Dict[str, Any]:
        sandbox_calls.append(code)
        ns: Dict[str, Any] = {}
        try:
            exec(compile(code, "<test>", "exec"), ns, ns)
            return {"success": True, "stdout": "", "stderr": "", "error": ""}
        except Exception as exc:
            return {"success": False, "stdout": "", "stderr": "", "error": f"{type(exc).__name__}: {exc}"}

    pipe = StrataPipeline.from_modules(
        [],
        has_llm=True,
        generate_fn=_gen,
        enable_dynamic_contract_synthesis=False,
        enable_behavioral_oracle=False,
        sandbox_exec_fn=_exec,
        max_elaboration_repairs=2,
    )
    res = pipe.run(
        "Compute val = 1 / 1",
        execute=True,
        function_name=None,
        synthesis_mode="open_assisted",
        allow_external_open_world=True,
    )
    assert res.ok, f"Expected repaired J2 script success, got: {res.refusal_kind} {res.error}"
    assert len(sandbox_calls) == 2, f"Expected exactly 2 sandbox executions (no double-exec), got {len(sandbox_calls)}"
    assert len(prompts_seen) == 2 and "ZeroDivisionError" in prompts_seen[1]


def test_pandas_groupby_cumsum_elaborates_cleanly() -> None:
    import json
    from coercion_graph import ObjectSignature
    from drivers.python.bidirectional_elaborator import BidirectionalElaborator

    pd_raw = json.loads((REPO / "modules" / "pandas.json").read_text(encoding="utf-8"))
    pipe = StrataPipeline.from_modules([pd_raw])
    sig_index = pipe._ensure_signature_index()
    elab = BidirectionalElaborator(
        universe_index=sig_index,
        coercion_graph=pipe.coercion_graph,
        lattice=pipe.lattice,
    )
    out = elab.elaborate_and_verify(
        'import pandas as pd\nout = df.groupby("k").cumsum()\n',
        initial_env={"df": ObjectSignature(carrier="DataFrame", module="pandas", typestate="any")},
        allowed_modules={"pandas"},
    )
    assert out.ok, f"Expected df.groupby('k').cumsum() to elaborate cleanly, got: {out.refusal_kind} {out.diagnostics}"

