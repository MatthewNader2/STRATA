"""Unit tests for Phase 15-16 grounding calibration, sub-capabilities, RAII vacuity, repair loop, and basis_complete."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmarks.domain_coverage import is_task_basis_complete, load_universe_api_symbols
from benchmarks.external_bigcodebench import extract_bcb_return_arity
from frontends.neural_frontend import (
    SchemaGroundedBinder,
    _canonicalize_enum_value,
    _extract_prompt_numbers,
    _is_grounded_in_prompt,
    _is_path_or_uri_shape,
    parse_slm_json_to_program_term,
)
from categorical_planner import CategoricalPlanner
from coercion_graph import CarrierLattice, CoercionSubcategory, ObjectSignature, PrerequisiteGraph
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import CandidateMatch, MorphismRetriever
from schema import MorphismSpec
from strata_pipeline import StrataPipeline


def _slot(carrier: str, **kw: Any) -> Dict[str, Any]:
    out = {
        "carrier": carrier,
        "typestate": "any",
        "accepted_states": ["any"],
        "properties": {},
        "property_polymorphic": False,
        "invariants": [],
        "value_class": "data",
        "resource_mode": "value",
        "required": True,
        "description": "test slot",
    }
    out.update(kw)
    return out


def _core_mod() -> Dict[str, Any]:
    return json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8"))


def test_grounding_numbers_paths_booleans_and_enums() -> None:
    nums = _extract_prompt_numbers("Drive 12,000 miles with $500,000 loan, 25% down, 2 nights, 25 days")
    assert 12000.0 in nums
    assert 500000.0 in nums
    assert 25.0 in nums and 0.25 in nums
    assert 2.0 in nums

    assert not _is_path_or_uri_shape("2022/AL2562")
    assert _is_path_or_uri_shape("./data/input.csv")
    assert _is_path_or_uri_shape("sub/file.bin")

    assert _is_grounded_in_prompt(True, "team rank with detailed stats", slot_name="detailed")
    assert not _is_grounded_in_prompt(True, "sculpture by artist", slot_name="detail")
    assert _is_grounded_in_prompt(False, "team rank with detailed stats", slot_name="detailed")
    assert _is_grounded_in_prompt(False, "set detailed false", slot_name="detailed")

    assert _canonicalize_enum_value(["guitars"], ["Guitars", "Drums"]) == ["Guitars"]
    assert _canonicalize_enum_value("Single", ["single", "double"]) == "single"

    m = MorphismSpec(
        morphism_id="MUSIC_FIND",
        module_name="music_tools",
        docstring="Find nearby music shop.",
        code_template="{res} = music_find(instruments={instruments}, detail={detail})",
        dependencies=[],
        domain={
            "instruments": {
                **_slot("list", value_class="literal", enum_values=["Guitars", "Pianos"]),
            },
            "detail": {
                **_slot("bool", value_class="literal"),
            },
        },
        codomain={"res": _slot("dict")},
        primary_codomain_slot="res",
    )
    raw = json.dumps(
        {
            "assets": {},
            "required_modules": [],
            "terms": [{"id": "n1", "intent": "find guitar shop with detailed info", "inputs": [], "outputs": ["r1"], "params": {}}],
            "deliverable": "r1",
            "ambiguities": [],
        }
    )
    prog = parse_slm_json_to_program_term(raw, "find nearby shop for guitars with detail description").term
    assert prog is not None
    binder = SchemaGroundedBinder(lambda *_a, **_kw: json.dumps({"n1": {"instruments": {"value": ["guitars"], "span": "guitars"}, "detail": {"value": True, "span": "detail description"}}}))
    bres = binder.bind(prog, {"n1": [m]})
    params = bres.program.terms[0].params
    assert params["instruments"].value == ["Guitars"] and params["instruments"].provenance == "prompt_derived"
    assert params["detail"].value is True and params["detail"].provenance == "prompt_derived"


def test_subcapability_resolution_and_raii_vacuity_guard() -> None:
    game_mod = {
        "module": "widget_engine",
        "version": "1.0.0",
        "description": "Synthetic interactive engine.",
        "is_core": False,
        "imports": ["python_core"],
        "types": {"Surface": {"parent": "object"}},
        "typestates": {"module": "widget_engine", "states": []},
        "morphisms": [
            {
                "morphism_id": "WE_INIT",
                "module_name": "widget_engine",
                "docstring": "Initialize widget engine subsystem.",
                "code_template": "widget_engine.init()",
                "dependencies": ["import widget_engine"],
                "domain": {},
                "codomain": {},
                "effects": [{"target": "widget_engine"}],
                "ambient_effects": [{"capability": "engine_ctx", "mode": "acquire"}],
                "mutation_type": "stateful",
            },
            {
                "morphism_id": "WE_FONT_CREATE",
                "module_name": "widget_engine",
                "docstring": "Create rendering font handle.",
                "code_template": "{f} = widget_engine.font.Font({size})",
                "dependencies": ["import widget_engine"],
                "domain": {"size": _slot("int", value_class="literal")},
                "codomain": {"f": _slot("Surface")},
                "primary_codomain_slot": "f",
                "effects": [],
                "ambient_effects": [{"capability": "engine_ctx", "mode": "borrow"}],
                "mutation_type": "pure",
            },
            {
                "morphism_id": "WE_QUIT",
                "module_name": "widget_engine",
                "docstring": "Shutdown widget engine subsystem.",
                "code_template": "widget_engine.quit()",
                "dependencies": ["import widget_engine"],
                "domain": {},
                "codomain": {},
                "effects": [{"target": "widget_engine"}],
                "ambient_effects": [{"capability": "engine_ctx", "mode": "release"}],
                "mutation_type": "sink",
            },
        ],
    }

    def gen_font(prompt, schema, sys_prompt, **_kw):
        return json.dumps(
            {
                "assets": {},
                "required_modules": ["widget_engine", "font"],
                "terms": [
                    {"id": "n1", "intent": "initialize widget engine", "inputs": [], "outputs": [], "params": {}},
                    {"id": "n2", "intent": "create font", "inputs": [], "outputs": ["f1"], "params": {"size": 24}},
                ],
                "deliverable": "f1",
                "ambiguities": [],
            }
        )

    def emb(texts, **_kw):
        vecs = []
        for t in texts:
            tl = t.lower()
            v = [
                1.0 if "init" in tl else 0.0,
                1.0 if "font" in tl else 0.0,
                1.0 if "quit" in tl or "shutdown" in tl else 0.0,
                0.2,
            ]
            vecs.append(v)
        return vecs

    pipe = StrataPipeline.from_modules([_core_mod(), game_mod], has_llm=True, generate_fn=gen_font, embed_fn=emb)
    res_ok = pipe.run("using widget_engine and font, initialize engine and create font size 24")
    assert res_ok.ok and "widget_engine.font.Font(24)" in res_ok.code and "widget_engine.quit()" in res_ok.code

    # Unloaded non-subcapability still refuses UNAVAILABLE_DOMAIN
    pipe_unavail = StrataPipeline.from_modules(
        [_core_mod(), game_mod],
        has_llm=True,
        generate_fn=lambda *_a, **_kw: json.dumps(
            {
                "assets": {},
                "required_modules": ["missing_pkg"],
                "terms": [{"id": "n1", "intent": "use missing_pkg", "inputs": [], "outputs": ["r1"], "params": {}}],
                "deliverable": "r1",
            }
        ),
        embed_fn=emb,
    )
    res_unavail = pipe_unavail.run("using missing_pkg compute foo")
    assert not res_unavail.ok and res_unavail.refusal_kind == "UNAVAILABLE_DOMAIN"

    # Vacuous acquire-only NL prompt must refuse UNDER_SPECIFIED instead of emitting empty init+quit
    pipe_vacuous = StrataPipeline.from_modules(
        [_core_mod(), game_mod],
        has_llm=True,
        generate_fn=lambda *_a, **_kw: json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [{"id": "n1", "intent": "initialize widget engine", "inputs": [], "outputs": [], "params": {}}],
                "deliverable": None,
            }
        ),
        embed_fn=emb,
        rerank_fn=lambda q, docs: [0.95 if "WE_INIT" in d else 0.1 for d in docs],
    )
    res_vac = pipe_vacuous.run("make an interactive widget app")
    assert not res_vac.ok and res_vac.refusal_kind == "UNDER_SPECIFIED"


def test_h0_soft_band_and_static_repair_loop() -> None:
    sensor_mod = {
        "module": "sensor_pkg",
        "version": "1.0.0",
        "description": "Synthetic sensor ops.",
        "is_core": False,
        "imports": ["python_core"],
        "types": {"Signal": {"parent": "object"}},
        "typestates": {"module": "sensor_pkg", "states": []},
        "morphisms": [
            {
                "morphism_id": "SENSOR_CALIBRATE",
                "module_name": "sensor_pkg",
                "docstring": "Calibrate raw sensor signal with gain.",
                "code_template": "{out} = sensor_calibrate({sig}, gain={gain})",
                "dependencies": [],
                "domain": {
                    "sig": _slot("Signal"),
                    "gain": _slot("float", value_class="literal"),
                },
                "codomain": {"out": _slot("Signal")},
                "primary_codomain_slot": "out",
                "effects": [],
                "mutation_type": "pure",
            }
        ],
    }

    # Fixed uncalibrated threshold strictly rejects 0.52 < 0.55; split-conformal calibration adapts cutoff mathematically
    pipe_base = StrataPipeline.from_modules([_core_mod(), sensor_mod])
    retr = MorphismRetriever(
        pipe_base.morphisms,
        lattice=pipe_base.lattice,
        embed_fn=lambda texts, **_kw: [[1.0 if ("calibrat" in t.lower() or "sensor_calibrate" in t.lower()) else 0.0, 0.2] for t in texts],
        rerank_fn=lambda q, docs: [0.52 if "SENSOR_CALIBRATE" in d else 0.1 for d in docs],
        ood_dense_threshold=0.38,
        ood_rerank_threshold=0.55,
    )
    prog_soft = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="calibrate sig with gain 2.0",
        terms=[
            IntentTerm(
                id="n1",
                intent="calibrate sensor",
                inputs=["sig"],
                outputs=["res"],
                params={"gain": TermArg(value=2.0, provenance="prompt", value_class="literal")},
            )
        ],
        deliverable="res",
    )
    rr_uncal = retr.retrieve_program_with_diagnostics(prog_soft)
    assert rr_uncal.ood_terms
    assert abs(rr_uncal.h0_thresholds["n1"] - 0.55) < 1e-6

    tau = retr.calibrate_conformal([0.52, 0.70, 0.82, 0.91, 0.95], alpha=0.2)
    assert abs(tau - 0.52) < 1e-6
    rr = retr.retrieve_program_with_diagnostics(prog_soft)
    assert not rr.ood_terms and rr.candidates_by_term["n1"][0].morphism_id == "SENSOR_CALIBRATE"

    # Repair loop fixes partial filler step, while pure OOD stops in 1 call
    seen_prompts: List[str] = []

    def repair_gen(user_msg, schema, sys_prompt, **_kw):
        seen_prompts.append(user_msg)
        if len(seen_prompts) == 1:
            return json.dumps(
                {
                    "assets": {},
                    "required_modules": [],
                    "terms": [
                        {"id": "n1", "intent": "quantum teleport spaceship", "inputs": ["sig"], "outputs": ["s1"], "params": {}},
                        {"id": "n2", "intent": "calibrate sensor", "inputs": ["s1"], "outputs": ["r1"], "params": {"gain": 2.0}},
                    ],
                    "deliverable": "r1",
                }
            )
        return json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [
                    {"id": "n1", "intent": "calibrate sensor", "inputs": ["sig"], "outputs": ["s2"], "params": {"gain": 2.0}},
                ],
                "deliverable": "s2",
            }
        )

    def emb_repair(texts, **_kw):
        out = []
        for t in texts:
            tl = t.lower()
            if "teleport" in tl or "spaceship" in tl:
                out.append([0.0, 1.0, 0.0])
            elif "calibrat" in tl or "sensor_calibrate" in tl:
                out.append([1.0, 0.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out

    pipe_rep = StrataPipeline.from_modules(
        [_core_mod(), sensor_mod],
        has_llm=True,
        generate_fn=repair_gen,
        embed_fn=emb_repair,
        rerank_fn=lambda q, docs: [0.92 if ("SENSOR_CALIBRATE" in d and "calibrat" in q.lower()) else 0.1 for d in docs],
        max_repair_turns=2,
    )
    res_rep = pipe_rep.run(
        "calibrate sig with gain 2.0",
        initial_env={"sig": "Signal"},
        synthesis_mode="judgment1_only",
    )
    assert res_rep.ok and len(seen_prompts) == 2
    assert "Static Verification Diagnostic" in seen_prompts[1]

    # Pure OOD does NOT retry
    ood_calls: List[str] = []

    def ood_gen(user_msg, *_a, **_kw):
        ood_calls.append(user_msg)
        return json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [{"id": "n1", "intent": "quantum teleport spaceship", "inputs": [], "outputs": ["r1"], "params": {}}],
                "deliverable": "r1",
            }
        )

    pipe_ood = StrataPipeline.from_modules(
        [_core_mod(), sensor_mod],
        has_llm=True,
        generate_fn=ood_gen,
        embed_fn=emb_repair,
        max_repair_turns=2,
    )
    res_ood = pipe_ood.run("quantum teleport spaceship")
    assert not res_ood.ok and res_ood.refusal_kind == "OUT_OF_UNIVERSE" and len(ood_calls) == 1


def test_bcb_return_arity_and_basis_complete_filter() -> None:
    bcb_prompt = (
        "def task_func(df):\n"
        '    """Compute summary.\n\n    Returns:\n'
        "        tuple: (DataFrame, Axes) pair of results.\n"
        '    """\n'
    )
    assert extract_bcb_return_arity(bcb_prompt) == 2
    assert extract_bcb_return_arity("def task_func(x) -> int:\n    pass\n") == 1

    apis = load_universe_api_symbols(ROOT / "modules")
    assert "gcd" in apis and "unravel_index" in apis and "gca" in apis
    loaded_tokens = {"numpy"}
    ok_cov, miss_ok = is_task_basis_complete(
        {"reference_code": "result = np.gcd(a, b)"},
        {"numpy"},
        loaded_tokens,
        "reference_code",
        apis,
    )
    assert ok_cov and miss_ok == []
    bad_cov, miss_bad = is_task_basis_complete(
        {"reference_code": "result = np.definitely_nonexistent_api_xyz(a)"},
        {"numpy"},
        loaded_tokens,
        "reference_code",
        apis,
    )
    assert not bad_cov and "definitely_nonexistent_api_xyz" in miss_bad


def test_choice_penalty_does_not_inflate_h0_semantic_nll() -> None:
    """Within-universe choice disambiguation priors must not trigger false H_0 rejection."""
    m_dead_end = MorphismSpec.model_validate(
        {
            "morphism_id": "OP_DEAD_END",
            "module_name": "test_mod",
            "docstring": "Dead-end candidate op.",
            "code_template": "{out} = dead_end({x})",
            "domain": {"x": _slot("TargetType")},
            "codomain": {"out": _slot("WrongOut")},
            "effects": [],
        }
    )
    m_valid = MorphismSpec.model_validate(
        {
            "morphism_id": "OP_VALID",
            "module_name": "test_mod",
            "docstring": "Valid candidate op.",
            "code_template": "{out} = valid({x})",
            "domain": {"x": _slot("TargetType")},
            "codomain": {"out": _slot("ValidOut")},
            "effects": [],
        }
    )
    m_sink = MorphismSpec.model_validate(
        {
            "morphism_id": "OP_SINK",
            "module_name": "test_mod",
            "docstring": "Sink op consuming ValidOut.",
            "code_template": "{out} = sink({y})",
            "domain": {"y": _slot("ValidOut")},
            "codomain": {"out": _slot("float")},
            "effects": [],
        }
    )
    lat = CarrierLattice()
    planner = CategoricalPlanner(
        coercion_graph=CoercionSubcategory((), lat),
        lattice=lat,
        morphisms=[m_dead_end, m_valid, m_sink],
        choice_scorer_fn=lambda _q, mids: [
            0.99 if mid == "OP_DEAD_END" else (0.01 if mid == "OP_VALID" else 0.95)
            for mid in mids
        ],
        choice_scorer_weight=0.5,
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="apply valid op on x then sink",
        initial_context={"x": "TargetType"},
        terms=[
            IntentTerm(id="n1", intent="apply valid op", inputs=["x"], outputs=["y"]),
            IntentTerm(id="n2", intent="apply sink", inputs=["y"], outputs=["r"]),
        ],
        deliverable="r",
    )
    cands = {
        "n1": [
            CandidateMatch(morphism=m_dead_end, morphism_id="OP_DEAD_END", module="test_mod", score=0.90, match_mode="neural_reranked"),
            CandidateMatch(morphism=m_valid, morphism_id="OP_VALID", module="test_mod", score=0.85, match_mode="neural_reranked"),
        ],
        "n2": [
            CandidateMatch(morphism=m_sink, morphism_id="OP_SINK", module="test_mod", score=0.90, match_mode="neural_reranked"),
        ],
    }
    res = planner.derive(prog, cands, h0_thresholds={"n1": 0.55, "n2": 0.55})
    assert res.ok and res.chosen_derivation is not None
    assert [s.morphism_id for s in res.chosen_derivation.steps] == ["OP_VALID", "OP_SINK"]
    # Without the fix, ch_pen (~2.297) pushed semantic_nll (~2.56) above E_H0 (~1.196).
    # With T2.4 bounded relative log-odds prior (kappa_max = 1.5), mdl_cost is strictly > 0 and bounded.
    assert res.chosen_derivation.semantic_nll < 1.196
    assert 0.0 < res.chosen_derivation.mdl_cost <= 1.5


def test_bounded_unit_prerequisite_chain_and_tie_refusal() -> None:
    """PrerequisiteGraph composes unique (1 -> A -> B) chains and refuses tied allocators."""
    m_alloc = MorphismSpec.model_validate(
        {
            "morphism_id": "ALLOC_KEY",
            "module_name": "test_mod",
            "docstring": "Allocate secret key handle.",
            "code_template": "{k} = alloc_key()",
            "domain": {},
            "codomain": {"k": _slot("KeyCarrier")},
            "effects": [],
            "mutation_type": "stateful_allocation",
        }
    )
    m_init = MorphismSpec.model_validate(
        {
            "morphism_id": "INIT_CIPHER",
            "module_name": "test_mod",
            "docstring": "Initialize cipher from secret key.",
            "code_template": "{c} = init_cipher({k})",
            "domain": {"k": _slot("KeyCarrier")},
            "codomain": {"c": _slot("CipherCarrier")},
            "effects": [],
            "mutation_type": "pure",
            "prerequisite_safe": True,
        }
    )
    m_encrypt = MorphismSpec.model_validate(
        {
            "morphism_id": "ENCRYPT_OP",
            "module_name": "test_mod",
            "docstring": "Encrypt payload using initialized cipher.",
            "code_template": "{out} = encrypt({cipher}, {data})",
            "domain": {"cipher": _slot("CipherCarrier"), "data": _slot("bytes")},
            "codomain": {"out": _slot("bytes")},
            "effects": [],
            "mutation_type": "pure",
        }
    )
    lat = CarrierLattice()
    pg = PrerequisiteGraph.build([m_alloc, m_init, m_encrypt], lat)
    dst_cipher = ObjectSignature.from_slot(m_encrypt.domain["cipher"], "test_mod")
    chain = pg.find_unit_prerequisite_chain(dst_cipher, max_hops=2)
    assert chain is not None
    u_edge, tail_pp = chain
    assert u_edge.morphism_id == "ALLOC_KEY"
    assert tail_pp is not None and list(tail_pp.morphism_ids) == ["INIT_CIPHER"]

    planner = CategoricalPlanner(
        coercion_graph=CoercionSubcategory((), lat),
        lattice=lat,
        prerequisite_graph=pg,
        enable_prerequisite_planning=True,
        max_prerequisite_hops=2,
        morphisms=[m_alloc, m_init, m_encrypt],
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="encrypt payload bytes",
        initial_context={"payload": "bytes"},
        terms=[IntentTerm(id="n1", intent="encrypt payload", inputs=["payload"], outputs=["ct"])],
        deliverable="ct",
    )
    cands = {
        "n1": [CandidateMatch(morphism=m_encrypt, morphism_id="ENCRYPT_OP", module="test_mod", score=0.92, match_mode="neural_reranked")]
    }
    res = planner.derive(prog, cands, h0_thresholds={"n1": 0.55})
    assert res.ok and res.chosen_derivation is not None, res.reason
    assert [s.morphism_id for s in res.chosen_derivation.steps] == ["ALLOC_KEY", "INIT_CIPHER", "ENCRYPT_OP"]

    # Two equal-cost/arity allocators reaching CipherCarrier must be refused (never guessed)
    m_alloc_alt = MorphismSpec.model_validate(
        {
            "morphism_id": "ALLOC_KEY_ALT",
            "module_name": "test_mod",
            "docstring": "Alternative secret key allocator.",
            "code_template": "{k} = alloc_key_alt()",
            "domain": {},
            "codomain": {"k": _slot("KeyCarrier")},
            "effects": [],
            "mutation_type": "stateful_allocation",
        }
    )
    pg_ambig = PrerequisiteGraph.build([m_alloc, m_alloc_alt, m_init, m_encrypt], lat)
    assert pg_ambig.find_unit_prerequisite_chain(dst_cipher, max_hops=2) is None


def test_prune_unentailed_disconnected_terms() -> None:
    """Disconnected distractor terms are pruned iff >=1 term is entailed, without bypassing OOD refusal."""
    from strata_pipeline import _prune_unentailed_disconnected_terms

    m_food = MorphismSpec.model_validate(
        {
            "morphism_id": "FIND_RESTAURANTS",
            "module_name": "test_mod",
            "docstring": "Find restaurants nearby offering specific cuisine.",
            "code_template": "{out} = find_restaurants()",
            "domain": {},
            "codomain": {"out": _slot("list")},
            "effects": [],
        }
    )
    m_stock = MorphismSpec.model_validate(
        {
            "morphism_id": "GET_STOCK_INFO",
            "module_name": "test_mod",
            "docstring": "Retrieve stock ticker price details.",
            "code_template": "{out} = get_stock_info()",
            "domain": {},
            "codomain": {"out": _slot("dict")},
            "effects": [],
        }
    )

    class _StubRetriever:
        def __init__(self, fn, ood_rerank_threshold=0.55):
            self.rerank_fn = fn
            self.ood_rerank_threshold = ood_rerank_threshold
            self._conformal_threshold = None

        def _run_reranker_single(self, query, docs):
            return self.rerank_fn(query, docs)

    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="find Thai vegan restaurants nearby Manhattan",
        terms=[
            IntentTerm(id="n1", intent="find restaurants", inputs=[], outputs=["r1"]),
            IntentTerm(id="n2", intent="get stock info", inputs=[], outputs=["r2"]),
        ],
        deliverable="r2",
    )
    cands = {
        "n1": [CandidateMatch(morphism=m_food, morphism_id="FIND_RESTAURANTS", module="test_mod", score=0.92, match_mode="neural_reranked")],
        "n2": [CandidateMatch(morphism=m_stock, morphism_id="GET_STOCK_INFO", module="test_mod", score=0.90, match_mode="neural_reranked")],
    }
    h0 = {"n1": 0.55, "n2": 0.55}

    # 1. One entailed + one disconnected unentailed distractor -> distractor pruned & deliverable updated
    r_prune = _StubRetriever(lambda _q, docs: [0.92 if "FIND_RESTAURANTS" in d else 0.04 for d in docs])
    p1, c1, h1, w1 = _prune_unentailed_disconnected_terms(prog, cands, h0, r_prune)
    assert [t.id for t in p1.terms] == ["n1"]
    assert p1.deliverable == "r1"
    assert set(c1.keys()) == {"n1"} and set(h1.keys()) == {"n1"}
    assert w1

    # 2. Both entailed -> keep both
    r_both = _StubRetriever(lambda _q, docs: [0.90 if "FIND_RESTAURANTS" in d else 0.80 for d in docs])
    p2, c2, _, w2 = _prune_unentailed_disconnected_terms(prog, cands, h0, r_both)
    assert [t.id for t in p2.terms] == ["n1", "n2"]
    assert not w2 and len(c2) == 2

    # 3. Both low (OOD/irrelevance) -> prune nothing so OOD refusal still fires
    r_ood = _StubRetriever(lambda _q, docs: [0.05 if "FIND_RESTAURANTS" in d else 0.03 for d in docs])
    p3, c3, _, w3 = _prune_unentailed_disconnected_terms(prog, cands, h0, r_ood)
    assert [t.id for t in p3.terms] == ["n1", "n2"]
    assert not w3 and len(c3) == 2

    # 4. Mid-band distractor below tau_h0 (0.73 vs 0.41 with tau_h0=0.55) -> distractor pruned
    r_mid = _StubRetriever(lambda _q, docs: [0.73 if "FIND_RESTAURANTS" in d else 0.41 for d in docs], ood_rerank_threshold=0.55)
    p4, c4, h4, w4 = _prune_unentailed_disconnected_terms(prog, cands, h0, r_mid)
    assert [t.id for t in p4.terms] == ["n1"]
    assert p4.deliverable == "r1"
    assert set(c4.keys()) == {"n1"} and set(h4.keys()) == {"n1"}
    assert w4


    # 5. Distractor whose intent shares content stems with the prompt is never pruned (irrelevance safety)
    prog_lex = prog.model_copy(update={"raw_prompt": "find Thai vegan restaurants nearby Manhattan and stock info"})
    p5, c5, _, w5 = _prune_unentailed_disconnected_terms(prog_lex, cands, h0, r_mid)
    assert [t.id for t in p5.terms] == ["n1", "n2"]
    assert not w5 and len(c5) == 2


def test_profile_e_entailment_mismatch_triggers_j2_fallback() -> None:
    """In Profile E, low prompt->morphism entailment rejects J1 with ENTAILMENT_MISMATCH and invokes J2."""
    mod_arr = {
        "module": "arr_pkg",
        "version": "1.0.0",
        "description": "Array helper ops.",
        "is_core": False,
        "imports": ["python_core"],
        "types": {"Arr": {"parent": "object"}},
        "typestates": {"module": "arr_pkg", "states": []},
        "morphisms": [
            {
                "morphism_id": "ARR_WRONG_OP",
                "module_name": "arr_pkg",
                "docstring": "Reshape array into grid.",
                "code_template": "{out} = arr_reshape({a})",
                "dependencies": [],
                "domain": {"a": _slot("Arr")},
                "codomain": {"out": _slot("Arr")},
                "primary_codomain_slot": "out",
                "effects": [],
                "mutation_type": "pure",
            }
        ],
    }
    j2_called: List[bool] = []

    def gen_fn(user_msg, schema, sys_prompt, **_kw):
        # Stage 1 SLM JSON compiler
        if schema is not None and "terms" in json.dumps(schema):
            return json.dumps(
                {
                    "assets": {},
                    "required_modules": [],
                    "terms": [{"id": "n1", "intent": "reshape matrix", "inputs": ["a"], "outputs": ["res"], "params": {}}],
                    "deliverable": "res",
                }
            )
        # Semantic entailment GBNF check returns entailed=False
        if schema is not None and "entailed" in json.dumps(schema):
            return json.dumps({"entailed": False, "mismatch_reason": "reshape does not return array shape"})
        # J2 fallback synthesis
        j2_called.append(True)
        return "```python\nresult = a.shape\n```"

    def emb_fn(texts, **_kw):
        return [[1.0, 0.0] if ("reshape" in t.lower() or "arr_wrong_op" in t.lower()) else [0.2, 0.9] for t in texts]

    # Term query ('reshape matrix') scores 0.75 (borderline < 0.82); full user prompt scores 0.30
    def rr_fn(query, docs):
        ql = query.lower()
        return [0.75 if "reshape" in ql else 0.30 for _ in docs]

    pipe_e = StrataPipeline.from_modules(
        [_core_mod(), mod_arr],
        has_llm=True,
        generate_fn=gen_fn,
        embed_fn=emb_fn,
        rerank_fn=rr_fn,
        enable_bidirectional_elaboration=True,
    )
    res_e = pipe_e.run(
        "get dimensions of array a",
        initial_env={"a": "Arr"},
        target_var="result",
        execute=False,
    )
    assert res_e.ok and j2_called
    assert "a.shape" in res_e.code

    # Meanwhile Profile O (without bidirectional elaboration) refuses OUT_OF_UNIVERSE
    pipe_o = StrataPipeline.from_modules(
        [_core_mod(), mod_arr],
        has_llm=True,
        generate_fn=gen_fn,
        embed_fn=emb_fn,
        rerank_fn=rr_fn,
        enable_bidirectional_elaboration=False,
    )
    res_o = pipe_o.run(
        "get dimensions of array a",
        initial_env={"a": "Arr"},
        target_var="result",
        execute=False,
    )
    assert not res_o.ok and res_o.refusal_kind == "OUT_OF_UNIVERSE"


def test_bfcl_tuple_items_and_separator_grounding() -> None:
    from benchmarks.external_bfcl import bfcl_functions_to_strata_module
    from schema import SlotSpec, coerce_literal_for_slot

    mod = bfcl_functions_to_strata_module(
        [
            {
                "name": "geo.lookup",
                "description": "Lookup by coordinates.",
                "parameters": {
                    "type": "dict",
                    "properties": {"coordinates": {"type": "tuple", "items": {"type": "float"}, "description": "lat, lon"}},
                    "required": ["coordinates"],
                },
            }
        ]
    )
    slot = mod["morphisms"][0]["domain"]["coordinates"]
    assert slot["carrier"] == "tuple[float, ...]"
    assert coerce_literal_for_slot(["46.6", "1.8"], SlotSpec(**slot)) == (46.6, 1.8)
    assert _is_grounded_in_prompt("ice_age", "how many years ago was the Ice age?")
    assert not _is_grounded_in_prompt("ice_age", "how many years ago was the bronze era?")


def test_verbatim_evidence_span_and_asset_str_binding() -> None:
    from frontends.neural_frontend import _is_span_in_prompt

    # Language-agnostic verbatim span checks (ASCII + Unicode)
    assert _is_span_in_prompt("Ice age", "how many years ago was the Ice age?")
    assert _is_span_in_prompt("Manhattan", "restaurants in Manhattan")
    assert _is_span_in_prompt("deux nuits", "Réserver pour deux nuits à Montréal")
    assert _is_span_in_prompt("25 Tage", "Die Reise dauert 25 Tage.")
    assert not _is_span_in_prompt("bronze_era", "how many years ago was the Ice age?")

    # Evidence-span grounded binding accepts verbatim span and rejects fabricated span
    m_shop = MorphismSpec(
        morphism_id="MUSIC_FIND",
        module_name="music_tools",
        docstring="Find nearby music shop.",
        code_template="{res} = music_find(city={city}, detail={detail})",
        dependencies=[],
        domain={
            "city": _slot("str", value_class="literal", required=True),
            "detail": _slot("bool", value_class="literal", required=False, default_value=False),
        },
        codomain={"res": _slot("dict", value_class="data")},
        primary_codomain_slot="res",
        effects=[],
        mutation_type="pure",
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Find music store in Montréal with detailed catalog",
        terms=[IntentTerm(id="n1", intent="find music shop", params={}, outputs=["r1"])],
    )
    binder = SchemaGroundedBinder(
        generate_fn=lambda *_a, **_k: json.dumps(
            {
                "n1": {
                    "city": {"value": "Montréal", "span": "Montréal"},
                    "detail": {"value": True, "span": "detailed catalog"},
                }
            }
        )
    )
    bound = binder.bind(
        prog,
        {"n1": [CandidateMatch(morphism=m_shop, morphism_id="MUSIC_FIND", module="music_tools", score=0.95, match_mode="dense")]},
    )
    assert bound.program.terms[0].params["city"].value == "Montréal"
    assert bound.program.terms[0].params["detail"].value is True

    # Fabricated span is rejected by evidence-span provenance verification
    binder_fab = SchemaGroundedBinder(
        generate_fn=lambda *_a, **_k: json.dumps(
            {
                "n1": {
                    "city": {"value": "Paris", "span": "Paris"},
                    "detail": None,
                }
            }
        )
    )
    bound_fab = binder_fab.bind(
        prog,
        {"n1": [CandidateMatch(morphism=m_shop, morphism_id="MUSIC_FIND", module="music_tools", score=0.95, match_mode="dense")]},
    )
    assert "city" not in bound_fab.program.terms[0].params

    # Required no-default `str` path slot binds from Stage-1 asset URI when no external_asset slot exists (helioflux-style)
    m_export = MorphismSpec(
        morphism_id="EXPORT_LOG",
        module_name="helioflux",
        docstring="Export telemetry log to path.",
        code_template="{ok} = export_log({tbl}, {out_path})",
        dependencies=[],
        domain={
            "tbl": _slot("Table", value_class="data", required=True),
            "out_path": _slot("str", value_class="literal", required=True),
        },
        codomain={"ok": _slot("bool", value_class="data")},
        primary_codomain_slot="ok",
        effects=["filesystem"],
        mutation_type="io",
    )
    prog_exp = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Export the telemetry table to geo03.hfx",
        assets={"log_out": TermArg(value="geo03.hfx", provenance="prompt", value_class="external_asset")},
        terms=[IntentTerm(id="n1", intent="export telemetry log", inputs=["t1"], params={"out_path": TermArg(value="$log_out", provenance="prompt", value_class="external_asset")}, outputs=["ok"])],
    )
    binder_exp = SchemaGroundedBinder(
        generate_fn=lambda *_a, **_k: json.dumps({"n1": {"out_path": {"value": "geo03.hfx", "span": "geo03.hfx"}}})
    )
    bound_exp = binder_exp.bind(
        prog_exp,
        {"n1": [CandidateMatch(morphism=m_export, morphism_id="EXPORT_LOG", module="helioflux", score=0.95, match_mode="dense")]},
    )
    assert bound_exp.program.terms[0].params["out_path"].value == "geo03.hfx"


def test_unclosed_fence_extraction_and_ambiguity_j2_fallback() -> None:
    """Unclosed python fences trim trailing prose, and Profile E falls back to J2 on AMBIGUITY."""
    from bidirectional_elaborator import extract_python_code_block

    raw = "```python\nx = [1, 2]\nresult = sum(x)\nHere is the answer — note the sum."
    extracted = extract_python_code_block(raw)
    assert extracted == "x = [1, 2]\nresult = sum(x)"

    mod_ambig = {
        "module": "ambig_pkg",
        "version": "1.0.0",
        "description": "Two tied ops.",
        "is_core": False,
        "imports": ["python_core"],
        "types": {"Arr": {"parent": "object"}},
        "typestates": {"module": "ambig_pkg", "states": []},
        "morphisms": [
            {
                "morphism_id": "OP_A",
                "module_name": "ambig_pkg",
                "docstring": "Compute transform alpha.",
                "code_template": "{out} = op_a({a})",
                "dependencies": [],
                "domain": {"a": _slot("Arr")},
                "codomain": {"out": _slot("Arr")},
                "primary_codomain_slot": "out",
                "effects": [],
                "mutation_type": "pure",
            },
            {
                "morphism_id": "OP_B",
                "module_name": "ambig_pkg",
                "docstring": "Compute transform alpha.",
                "code_template": "{out} = op_b({a})",
                "dependencies": [],
                "domain": {"a": _slot("Arr")},
                "codomain": {"out": _slot("Arr")},
                "primary_codomain_slot": "out",
                "effects": [],
                "mutation_type": "pure",
            },
        ],
    }
    j2_called: List[bool] = []

    def gen_fn(_u, schema, _s, **_kw):
        if schema is not None and "terms" in json.dumps(schema):
            return json.dumps(
                {
                    "assets": {},
                    "required_modules": [],
                    "terms": [{"id": "n1", "intent": "transform array", "inputs": ["a"], "outputs": ["res"], "params": {}}],
                    "deliverable": "res",
                }
            )
        j2_called.append(True)
        return "```python\nresult = a.copy()\n```"

    pipe_e = StrataPipeline.from_modules(
        [_core_mod(), mod_ambig],
        has_llm=True,
        generate_fn=gen_fn,
        embed_fn=lambda texts, **_kw: [[1.0, 0.0] for _ in texts],
        rerank_fn=lambda _q, docs: [0.90 for _ in docs],
        enable_bidirectional_elaboration=True,
    )
    res = pipe_e.run(
        "transform array a",
        initial_env={"a": "Arr"},
        target_var="result",
        execute=False,
    )
    assert res.ok and j2_called
    assert "a.copy()" in res.code


def test_layer3_5_entailment_sees_auto_closed_ambient_teardown() -> None:
    """Layer-3.5 entailment receives auto-inserted linear/ambient teardown release steps."""
    mod_we = {
        "module": "widget_engine",
        "version": "1.0.0",
        "description": "Synthetic interactive engine.",
        "is_core": False,
        "imports": ["python_core"],
        "types": {"Surface": {"parent": "object"}},
        "typestates": {"module": "widget_engine", "states": []},
        "morphisms": [
            {
                "morphism_id": "WE_INIT",
                "module_name": "widget_engine",
                "docstring": "Initialize widget engine subsystem.",
                "code_template": "widget_engine.init()",
                "dependencies": ["import widget_engine"],
                "domain": {},
                "codomain": {},
                "effects": [{"target": "widget_engine"}],
                "ambient_effects": [{"capability": "engine_ctx", "mode": "acquire"}],
                "mutation_type": "stateful",
            },
            {
                "morphism_id": "WE_FONT_CREATE",
                "module_name": "widget_engine",
                "docstring": "Create rendering font handle.",
                "code_template": "{f} = widget_engine.font.Font({size})",
                "dependencies": ["import widget_engine"],
                "domain": {"size": _slot("int", value_class="literal")},
                "codomain": {"f": _slot("Surface")},
                "primary_codomain_slot": "f",
                "effects": [],
                "ambient_effects": [{"capability": "engine_ctx", "mode": "borrow"}],
                "mutation_type": "pure",
            },
            {
                "morphism_id": "WE_QUIT",
                "module_name": "widget_engine",
                "docstring": "Shutdown widget engine subsystem.",
                "code_template": "widget_engine.quit()",
                "dependencies": ["import widget_engine"],
                "domain": {},
                "codomain": {},
                "effects": [{"target": "widget_engine"}],
                "ambient_effects": [{"capability": "engine_ctx", "mode": "release"}],
                "mutation_type": "sink",
            },
        ],
    }
    seen_pipelines: List[str] = []

    def gen_fn(_u, schema, _s, **_kw):
        if schema is not None and "terms" in json.dumps(schema):
            return json.dumps(
                {
                    "assets": {},
                    "required_modules": ["widget_engine"],
                    "terms": [
                        {"id": "n1", "intent": "initialize widget engine", "inputs": [], "outputs": [], "params": {}},
                        {"id": "n2", "intent": "create font", "inputs": [], "outputs": ["f1"], "params": {"size": 24}},
                    ],
                    "deliverable": "f1",
                    "ambiguities": [],
                }
            )
        return json.dumps({"entailed": True, "mismatch_reason": None})

    def entail_fn(_prompt: str, op_lines: str) -> tuple[bool, str]:
        seen_pipelines.append(op_lines)
        return True, ""

    def emb_fn(texts, **_kw):
        out = []
        for t in texts:
            tl = t.lower()
            out.append([
                1.0 if "init" in tl else 0.0,
                1.0 if "font" in tl else 0.0,
                1.0 if "quit" in tl or "shutdown" in tl else 0.0,
                0.2,
            ])
        return out

    def rr_fn(q: str, docs: List[str]) -> List[float]:
        ql = q.lower()
        scores: List[float] = []
        for d in docs:
            dl = d.lower()
            if "init" in ql and "initialize" in dl:
                scores.append(0.75)
            elif "font" in ql and "font" in dl:
                scores.append(0.75)
            elif "shut" in ql and "shutdown" in dl:
                scores.append(0.75)
            else:
                scores.append(0.15)
        return scores

    pipe = StrataPipeline.from_modules(
        [_core_mod(), mod_we],
        has_llm=True,
        generate_fn=gen_fn,
        embed_fn=emb_fn,
        rerank_fn=rr_fn,
        entailment_verify_fn=entail_fn,
    )
    res = pipe.run("Initialize widget engine, create font size 24, and shut it down cleanly.", execute=False)
    assert res.ok, f"Expected ok pipeline, got: {res.error}"
    assert seen_pipelines, "Expected Layer-3.5 entailment_verify_fn to be invoked"
    assert "WE_INIT" in seen_pipelines[0]
    assert "WE_FONT_CREATE" in seen_pipelines[0]
    assert "WE_QUIT" in seen_pipelines[0], f"Auto-closed teardown missing from entailment view: {seen_pipelines[0]}"
