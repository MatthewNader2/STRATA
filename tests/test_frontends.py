"""Deterministic tests for the formal parser, neural frontend (Stage-1 prompt, Stage-2 binder) and GBNF helpers."""
from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from frontends.formal_parser import parse_formal_term
from frontends.neural_frontend import (
    _SCHEMA_BINDER_SYSTEM_PROMPT,
    SLM_FEW_SHOT_MESSAGES,
    SLM_SYSTEM_PROMPT_TEMPLATE,
    SchemaGroundedBinder,
    compile_neural_program_term,
    parse_slm_json_to_program_term,
)
from inference import (
    _attach_schema_hint_messages,
    _count_fixed_leaves,
    _get_cached_llama_grammar,
    clear_gbnf_grammar_cache,
    get_gbnf_grammar_cache_stats,
)
from intent_ir import IntentTerm, ProgramTerm, TermArg
from morphism_retriever import MorphismRetriever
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
    suppressed = _attach_schema_hint_messages(base, schema, attach_schema_hint=False)
    assert "TypeSpec:" not in suppressed[0]["content"]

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


def test_stage1_few_shot_balance_pre_retrieval_and_ood_guard() -> None:
    term_counts = [
        len(json.loads(msg["content"])["terms"])
        for msg in SLM_FEW_SHOT_MESSAGES
        if msg["role"] == "assistant"
    ]
    assert 1 in term_counts and max(term_counts) >= 2 and term_counts[-1] == 1
    for leaked_tpl in ("raw.dat", "shut down engine", "open context", "allocate grid", "pkg_x", "in_f"):
        assert all(leaked_tpl not in msg["content"] for msg in SLM_FEW_SHOT_MESSAGES)

    captured: Dict[str, Any] = {}

    def gen(prompt, schema, sys_prompt, **kw):
        captured["sys_prompt"] = sys_prompt
        return json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [{"id": "n1", "intent": "calculate sine", "inputs": [], "outputs": ["y1"], "params": {}}],
                "deliverable": "y1",
                "ambiguities": [],
            }
        )

    r_with = compile_neural_program_term(
        "compute sine",
        gen,
        loaded_modules=["math"],
        candidate_signatures=["- math::MATH_SIN(x: float) -> float: Return sine of x"],
    )
    assert r_with.ok and "Relevant available operations" in captured["sys_prompt"]
    assert "MATH_SIN" in captured["sys_prompt"]

    r_without = compile_neural_program_term("compute sine", gen, loaded_modules=["math"])
    assert r_without.ok and "Relevant available operations" not in captured["sys_prompt"]

    morphs = [
        {
            "morphism_id": "MATH_SIN",
            "module_name": "math",
            "docstring": "compute trigonometric sine",
            "domain": {"x": {"carrier": "float"}},
            "codomain": {"out": {"carrier": "float"}},
        }
    ]

    def embed_id(texts, *, mode="document"):
        return [[1.0, 0.0] if ("sine" in t.lower() or "math" in t.lower()) else [0.0, 1.0] for t in texts]

    retr = MorphismRetriever(morphs, embed_fn=embed_id, ood_dense_threshold=0.38)
    sigs = retr.pre_retrieve_context("compute trigonometric sine", top_m=5)
    assert len(sigs) == 1 and "math::MATH_SIN(x: float) -> float" in sigs[0]
    assert retr.pre_retrieve_context("book a vacation hotel", top_m=5) == []


def test_stage2_syntactic_identifier_grounding_rejects_unquoted_prose() -> None:
    raw_prompt = 'load csv file "input.csv", drop missing rows, normalize column X, export clean_data and col_1 plus "revenue"'
    morph = {
        "morphism_id": "PD_DROPNA_SUBSET",
        "domain": {
            "subset": {"carrier": "List[str]", "value_class": "identifier", "required": True},
            "col": {"carrier": "str", "value_class": "identifier", "required": False},
        },
    }

    # Case 1: Stage-2 tries unquoted prose "missing" -> MUST reject
    prog_stage2_prose = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt=raw_prompt,
        terms=[IntentTerm(id="n1", intent="drop missing rows", inputs=[], outputs=["d1"])],
    )
    res_prose = SchemaGroundedBinder(
        lambda *a, **kw: json.dumps({"n1": {"subset": ["missing"], "col": None}})
    ).bind(prog_stage2_prose, {"n1": [{"morphism": morph}]})
    assert "subset" not in res_prose.program.terms[0].params
    assert any("ungrounded" in w for w in res_prose.warnings)

    # Case 2: Stage-1 leaked unquoted prose "missing" -> MUST be stripped
    prog_stage1_leak = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt=raw_prompt,
        terms=[
            IntentTerm(
                id="n1",
                intent="drop missing rows",
                inputs=[],
                outputs=["d1"],
                params={"subset": TermArg(value=["missing"], provenance="prompt", value_class="literal")},
            )
        ],
    )
    res_stripped = SchemaGroundedBinder(
        lambda *a, **kw: json.dumps({"n1": {"subset": None, "col": "clean_data"}})
    ).bind(prog_stage1_leak, {"n1": [{"morphism": morph}]})
    assert "subset" not in res_stripped.program.terms[0].params
    assert res_stripped.program.terms[0].params["col"].value == "clean_data"
    assert any("Stripped ungrounded Stage-1 prose identifier" in w for w in res_stripped.warnings)

    # Case 3: Quoted/syntactic identifiers ("revenue", X, col_1) -> MUST accept
    res_valid = SchemaGroundedBinder(
        lambda *a, **kw: json.dumps({"n1": {"subset": ["revenue", "X"], "col": "col_1"}})
    ).bind(prog_stage2_prose, {"n1": [{"morphism": morph}]})
    assert res_valid.program.terms[0].params["subset"].value == ["revenue", "X"]
    assert res_valid.program.terms[0].params["col"].value == "col_1"


def test_parse_slm_json_prunes_forward_out_of_scope_inputs() -> None:
    raw_json = json.dumps(
        {
            "assets": {"src": "input.csv"},
            "required_modules": [],
            "terms": [
                {"id": "n1", "intent": "load csv", "inputs": ["df", "src"], "outputs": ["d1"], "params": {}},
                {"id": "n2", "intent": "drop missing", "inputs": ["d1"], "outputs": ["df"], "params": {}},
            ],
            "deliverable": "df",
            "ambiguities": [],
        }
    )
    res = parse_slm_json_to_program_term(raw_json, 'load csv "input.csv" and drop missing')
    assert res.ok and res.term is not None
    assert res.term.terms[0].inputs == ["src"]
    assert any("Dropped undefined SLM input reference(s)" in w for w in res.warnings)


def test_phase11_type_directed_retrieval_prefers_entry_and_format_match() -> None:
    from type_system import CarrierLattice

    lattice = CarrierLattice(
        type_parents={
            "File[tabular, csv]": ["FilePath", "str"],
            "File[binary, bin]": ["FilePath", "str"],
            "FilePath": ["str"],
        },
        formats={
            "csv": {"format_id": "csv", "modality": "tabular", "extensions": [".csv"]},
            "bin": {"format_id": "bin", "modality": "binary", "extensions": [".bin"]},
        },
    )
    m_sink = {
        "morphism_id": "EXPORT_TABLE",
        "module_name": "tab",
        "docstring": "load and export csv file",
        "code_template": "write({df}, {path})",
        "domain": {
            "df": {"carrier": "DataFrame", "value_class": "data", "required": True},
            "path": {"carrier": "File[tabular, csv]", "value_class": "external_asset", "required": True},
        },
        "codomain": {"ok": {"carrier": "bool"}},
    }
    m_bad_fmt = {
        "morphism_id": "READ_BIN_FILE",
        "module_name": "tab",
        "docstring": "read binary file input",
        "code_template": "{out} = read_bin({path})",
        "domain": {
            "path": {"carrier": "File[binary, bin]", "value_class": "external_asset", "required": True},
        },
        "codomain": {"out": {"carrier": "DataFrame"}},
    }
    m_read_csv = {
        "morphism_id": "READ_CSV_FILE",
        "module_name": "tab",
        "docstring": "read csv file input",
        "code_template": "{out} = read_csv({path})",
        "domain": {
            "path": {"carrier": "File[tabular, csv]", "value_class": "external_asset", "required": True},
        },
        "codomain": {"out": {"carrier": "DataFrame"}},
    }

    def _emb(texts, **_kw):
        # Give m_sink highest dense score on doc texts, while query aligns cleanly to test type-feasible priority
        vecs = []
        for t in texts:
            tl = t.lower()
            if "EXPORT_TABLE".lower() in tl:
                vecs.append([0.99, 0.1])
            elif "READ_BIN_FILE".lower() in tl:
                vecs.append([0.95, 0.2])
            elif "READ_CSV_FILE".lower() in tl:
                vecs.append([0.85, 0.3])
            else:
                vecs.append([0.98, 0.1])
        return vecs

    ret = MorphismRetriever(
        [m_sink, m_bad_fmt, m_read_csv],
        embed_fn=_emb,
        rerank_fn=lambda _q, docs: [
            0.95 if "EXPORT_TABLE" in d else (0.90 if "READ_BIN_FILE" in d else 0.80)
            for d in docs
        ],
        lattice=lattice,
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt='read "data.csv"',
        assets={"src": TermArg(value="data.csv", provenance="prompt", value_class="external_asset")},
        terms=[IntentTerm(id="n1", intent="read file", inputs=["src"], outputs=["df"], params={})],
        deliverable="df",
    )
    r = ret.retrieve_program_with_diagnostics(prog, top_k=3)
    cands = r.candidates_by_term["n1"]
    assert cands[0].morphism_id == "READ_CSV_FILE"
    assert cands[0].score == pytest.approx(0.80, abs=1e-6)  # H_0 / score not inflated!


def test_neural_frontend_expr_term_and_target_var_wiring() -> None:
    raw = json.dumps({
        "assets": {},
        "required_modules": ["numpy"],
        "terms": [
            {"id": "n1", "kind": "expr", "intent": "half length", "inputs": [], "outputs": ["h"], "expr": "len(a) // 2"},
        ],
        "deliverable": "h",
        "ambiguities": [],
    })
    res = parse_slm_json_to_program_term(
        raw,
        "compute half length of a",
        initial_context={"a": "ndarray"},
        target_var="result",
        return_vars=["h"],
    )
    assert res.ok and res.term is not None
    assert res.term.target_var == "result"
    assert res.term.return_vars == ["h"]
    assert res.term.terms[0].kind == "expr"
    assert res.term.terms[0].expr == "len(a) // 2"
    assert "a" in res.term.terms[0].inputs


def test_stage2_asset_channel_leakage_and_enum_grounding_guards() -> None:
    from language_backend import PythonASTBackend
    from morphism_retriever import CandidateMatch
    from schema import MorphismSpec, SlotSpec
    from universe_db import load_compiled_universe

    # 1. Disjoint value-class guard: external asset path must never bind to literal slot
    m_rail = MorphismSpec(
        morphism_id="COIL_ENERGIZE",
        module_name="lab",
        docstring="Energize coil on rail.",
        code_template="{out} = energize({rail_id})",
        domain={
            "rail_id": SlotSpec(
                carrier="str",
                typestate="any",
                value_class="literal",
                required=True,
                description="Coil rail identifier.",
            ),
            "channel": SlotSpec(
                carrier="str",
                typestate="any",
                value_class="enum",
                enum_values=["R", "G", "B", "K"],
                required=True,
                description="Channel code.",
            ),
            "code": SlotSpec(
                carrier="int",
                typestate="any",
                value_class="enum",
                enum_values=[3, 5, 6],
                required=True,
                description="Numeric depth code.",
            ),
            "currency": SlotSpec(
                carrier="str",
                typestate="any",
                value_class="enum",
                enum_values=["USD", "EUR"],
                required=True,
                description="Currency code (e.g. USD, EUR).",
            ),
        },
        codomain={"out": SlotSpec(carrier="int", typestate="any")},
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="energize coil and convert dollars to file 'red09.cym'",
        assets={"dst": TermArg(value="red09.cym", provenance="prompt", value_class="external_asset")},
        terms=[IntentTerm(id="n1", intent="energize coil", inputs=[], outputs=["r1"], params={})],
        deliverable="r1",
    )
    cands = {"n1": [CandidateMatch(morphism=m_rail, morphism_id="COIL_ENERGIZE", module="lab", score=0.95, match_mode="dense")]}

    def _gen_bad(_user: str, _schema: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "n1": {
                "rail_id": "red09.cym",
                "channel": "K",
                "code": 3,
                "currency": "USD",
            }
        })

    res = SchemaGroundedBinder(_gen_bad, grounding_mode="schema_aware").bind(prog, cands)
    bound_p = res.program.terms[0].params
    assert "rail_id" not in bound_p, f"Asset leaked into literal slot: {bound_p}"
    assert "channel" not in bound_p, f"1-char opaque enum should not pass ungrounded: {bound_p}"
    assert "code" not in bound_p, f"Numeric enum should not pass ungrounded: {bound_p}"
    # Bare ungrounded enum without prompt evidence span must NOT bypass grounding
    assert "currency" not in bound_p, f"Bare ungrounded enum should not bypass grounding: {bound_p}"

    # When SLM cites a verbatim prompt evidence span, normalized enum grounding succeeds
    def _gen_with_span(_user: str, _schema: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "n1": {
                "currency": {"value": "USD", "span": "dollars"},
            }
        })

    res_span = SchemaGroundedBinder(_gen_with_span, grounding_mode="schema_aware").bind(prog, cands)
    assert res_span.program.terms[0].params["currency"].value == "USD"

    # 1b. Even when program.assets is empty, a prompt file path must not leak into a non-asset slot
    prog_no_assets = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="energize coil and write output to 'red09.cym'",
        assets={},
        terms=[IntentTerm(id="n1", intent="energize coil", inputs=[], outputs=["r1"], params={})],
        deliverable="r1",
    )
    res_no_assets = SchemaGroundedBinder(_gen_bad, grounding_mode="schema_aware").bind(prog_no_assets, cands)
    bound_no_assets = res_no_assets.program.terms[0].params
    assert "rail_id" not in bound_no_assets, f"Prompt asset leaked with empty program.assets: {bound_no_assets}"
    assert "currency" not in bound_no_assets, f"Bare ungrounded enum bypassed grounding: {bound_no_assets}"

    # 2. PythonASTBackend.safe_builtins keeps core type-check/diagnostic builtins
    u = load_compiled_universe("modules/universe.db")
    py_be = PythonASTBackend(u.language_spec)
    for bname in ("isinstance", "TypeError", "ValueError", "print", "type"):
        assert bname in py_be.safe_builtins, f"Missing safe builtin {bname}"
    assert "getattr" not in py_be.safe_builtins
    assert "eval" not in py_be.safe_builtins
