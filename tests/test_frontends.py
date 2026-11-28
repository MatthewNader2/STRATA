"""Deterministic tests for the formal parser, neural frontend (Stage-1 prompt, Stage-2 binder) and GBNF helpers."""
from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from frontends.formal_parser import parse_formal_term
from frontends.neural_frontend import (
    _SCHEMA_BINDER_SYSTEM_PROMPT,
    SLM_SYSTEM_PROMPT_TEMPLATE,
    SchemaGroundedBinder,
)
from inference import (
    _attach_schema_hint_messages,
    _count_fixed_leaves,
    _get_cached_llama_grammar,
    clear_gbnf_grammar_cache,
    get_gbnf_grammar_cache_stats,
)
from intent_ir import IntentTerm, ProgramTerm, TermArg
from schema import UnitSpec
from type_system import UnitAlgebra


def test_formal_parser_dag_pipe_and_surface_control_flow() -> None:
    dag = parse_formal_term(
        'img = cv2::CV2_IMREAD(image_path=@"input.png", flags=1)\n'
        "blur = cv2::CV2_GAUSSIAN_BLUR(src=$img, ksize=(5, 5), sigma_x=1.5)"
    )
    assert dag.ok and dag.term is not None and len(dag.term.terms) == 2
    t0, t1 = dag.term.terms
    assert t0.module_hint == "cv2" and t0.intent == "CV2_IMREAD"
    assert t0.params["image_path"].value_class == "external_asset"
    assert t1.params["ksize"].value == (5, 5)
    assert t1.inputs == ["img"]

    pipe = parse_formal_term("OP_A(k=3, flag=true) |> OP_B(scale=2.5)")
    assert pipe.ok and pipe.term is not None
    assert [t.intent for t in pipe.term.terms] == ["OP_A", "OP_B"]
    assert pipe.term.terms[0].params["flag"].value is True
    assert pipe.term.terms[1].inputs == ["v1"]

    br = parse_formal_term("c = m::MK()\nr = if ($c) { x = m::A() } else { x = m::B() }")
    assert br.ok and br.term is not None and br.term.terms[1].kind == "branch"
    assert br.term.terms[1].condition == "$c" and br.term.terms[1].body and br.term.terms[1].else_body

    fr = parse_formal_term("xs = m::MK()\nfor (x in $xs) { y = m::A(v=$x) }")
    assert fr.ok and fr.term is not None
    assert fr.term.terms[1].kind == "loop" and fr.term.terms[1].condition == "x in $xs"

    wh = parse_formal_term("c = m::MK()\nwhile ($c) { y = m::A() }")
    assert wh.ok and wh.term is not None
    assert wh.term.terms[1].kind == "loop" and wh.term.terms[1].condition == "while $c"

    assert not parse_formal_term('load image "input.png", convert to grayscale').ok
    assert not parse_formal_term("a = OP1() |> OP2()").ok


def test_slm_prompt_has_no_benchmark_leakage() -> None:
    for prompt in (SLM_SYSTEM_PROMPT_TEMPLATE, _SCHEMA_BINDER_SYSTEM_PROMPT):
        words = {w.strip(".,;:()[]{}/\"'") for w in prompt.replace("/", " ").split()}
        for leaked in ("vent", "park", "quit", "cryopulse", "aetheris", "nm", "mK", "mW", "GHz", "ns"):
            assert leaked not in words


def _binder_fixture():
    raw_prompt = "load 'input.csv', mount rack 'OPT-NORTH-2' at 15 mK, save to 'out.csv'"
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt=raw_prompt,
        assets={
            "src": TermArg(value="input.csv", value_class="external_asset"),
            "dst": TermArg(value="out.csv", value_class="external_asset"),
        },
        terms=[IntentTerm(id="n1", intent="mount rack", inputs=["src"], outputs=["o1"])],
    )
    morph = {
        "morphism_id": "MOUNT",
        "domain": {
            "rack_id": {"carrier": "str", "value_class": "literal", "required": True},
            "temp_k": {"carrier": "float", "value_class": "literal", "unit": "K", "required": True},
            "subset": {"carrier": "List[str]", "value_class": "literal", "required": False},
            "hallucinated": {"carrier": "str", "value_class": "literal", "required": False},
        },
    }
    ua = UnitAlgebra(
        {
            "K": UnitSpec(symbol="K", dimension="temperature", scale_to_base=1.0),
            "mK": UnitSpec(symbol="mK", dimension="temperature", scale_to_base=1e-3),
        }
    )
    return prog, {"n1": [{"morphism": morph}]}, ua


def test_schema_grounded_binder_grounds_params_rejects_hallucinations_and_blocks_asset_leakage() -> None:
    prog, cands, ua = _binder_fixture()

    def gen(user_msg, schema, system_prompt, **kw):
        return json.dumps(
            {"n1": {"rack_id": "OPT-NORTH-2", "temp_k": "15 mK", "subset": ["input.csv"], "hallucinated": "INVENTED-999"}}
        )

    res = SchemaGroundedBinder(gen).bind(prog, cands, unit_algebra=ua)
    assert res.invoked
    n1 = res.program.terms[0]
    assert n1.params["rack_id"].value == "OPT-NORTH-2" and n1.params["rack_id"].provenance == "prompt"
    assert n1.params["temp_k"].value == "15 mK" and n1.params["temp_k"].provenance == "prompt"
    assert "subset" not in n1.params
    assert "hallucinated" not in n1.params
    joined = " | ".join(res.warnings)
    assert "asset-channel leakage" in joined
    assert "ungrounded" in joined

    def gen_null(user_msg, schema, system_prompt, **kw):
        return json.dumps({"n1": {"rack_id": None, "temp_k": None, "subset": None, "hallucinated": None}})

    res_null = SchemaGroundedBinder(gen_null).bind(prog, cands, unit_algebra=ua)
    assert res_null.program.terms[0].params == {}


def test_inference_gbnf_cache_and_schema_hint_helper() -> None:
    schema: Dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"k": {"type": "integer"}},
        "required": ["k"],
    }
    base = [{"role": "system", "content": "Extract."}, {"role": "user", "content": "k is 3"}]
    hinted = _attach_schema_hint_messages(base, schema)
    assert "TypeSpec:" in hinted[0]["content"]
    again = _attach_schema_hint_messages(hinted, schema)
    assert again[0]["content"].count("TypeSpec:") == 1
    for marker in ("Loaded modules: x", "Example format: y"):
        pre = [{"role": "system", "content": marker}, base[1]]
        assert "TypeSpec:" not in _attach_schema_hint_messages(pre, schema)[0]["content"]

    stage2 = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "n1": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"subset": {"type": ["array", "null"], "items": {"type": ["string", "number"]}}},
                "required": ["subset"],
            }
        },
        "required": ["n1"],
    }
    assert isinstance(_count_fixed_leaves(stage2, 0), int)

    pytest.importorskip("llama_cpp")
    clear_gbnf_grammar_cache()
    g1 = _get_cached_llama_grammar(schema)
    g2 = _get_cached_llama_grammar(schema)
    assert g1 is g2
    assert get_gbnf_grammar_cache_stats() == {"hits": 1, "misses": 1, "size": 1}
