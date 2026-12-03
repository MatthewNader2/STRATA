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
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import MorphismRetriever
from schema import MorphismSpec
from strata_pipeline import StrataPipeline


def _slot(carrier: str, **kw: Any) -> Dict[str, Any]:
    out = {
        "carrier": carrier,
        "typestate": "any",
        "accepted_states": ["any"],
        "layout": {},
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
    nums = _extract_prompt_numbers("Drive 12,000 miles with $500,000 loan, 25% down, two nights, twenty-five days")
    assert 12000.0 in nums
    assert 500000.0 in nums
    assert 25.0 in nums and 0.25 in nums
    assert 2.0 in nums
    assert 25.0 in nums

    assert not _is_path_or_uri_shape("2022/AL2562")
    assert _is_path_or_uri_shape("./data/input.csv")
    assert _is_path_or_uri_shape("sub/file.bin")

    assert _is_grounded_in_prompt(True, "sculpture by artist with detailed description", slot_name="detail")
    assert not _is_grounded_in_prompt(False, "team rank with detailed stats", slot_name="detailed")
    assert _is_grounded_in_prompt(False, "set detailed false", slot_name="detailed")

    assert _canonicalize_enum_value(["guitar"], ["Guitars", "Drums"]) == ["Guitars"]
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
    prog = parse_slm_json_to_program_term(raw, "find nearby shop for guitar with detailed description").term
    assert prog is not None
    binder = SchemaGroundedBinder(lambda *_a, **_kw: json.dumps({"n1": {"instruments": ["guitar"], "detail": True}}))
    bres = binder.bind(prog, {"n1": [m]})
    params = bres.program.terms[0].params
    assert params["instruments"].value == ["Guitars"] and params["instruments"].provenance == "prompt"
    assert params["detail"].value is True and params["detail"].provenance == "prompt"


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

    # Soft band accepts 0.52 when dense >= floor + 0.08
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
                        {"id": "n1", "intent": "calibrate sensor", "inputs": ["sig"], "outputs": ["s2"], "params": {"gain": 2.0}},
                        {"id": "n2", "intent": "quantum teleport spaceship", "inputs": ["s2"], "outputs": ["r1"], "params": {}},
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
    res_rep = pipe_rep.run("calibrate sig with gain 2.0", initial_env={"sig": "Signal"})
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
