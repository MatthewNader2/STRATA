"""Unit tests covering layer bug fixes, dynamic calibration, cascades, and flaggable overrides."""
from __future__ import annotations

import argparse
import json
import threading
from typing import Any, Dict, List, Optional

import pytest

import config as config_mod
import inference as inf_mod
import morphism_retriever as mr_mod
import profile_adapters as pa_mod
from config import resolve_profile_spec
from frontends.neural_frontend import (
    SchemaGroundedBinder,
    _is_grounded_in_prompt,
    _is_schema_documented_grounded,
)
from intent_ir import IntentTerm, ProgramTerm
from morphism_retriever import CandidateMatch, MorphismRetriever
from reranker import CascadeReranker, parse_cascade_band
from schema import MorphismSpec, SlotSpec


def _slot(
    carrier: str,
    *,
    value_class: str = "literal",
    required: bool = True,
    default_value: Any = None,
    enum_values: Optional[List[Any]] = None,
    description: str = "",
) -> SlotSpec:
    return SlotSpec(
        carrier=carrier,
        value_class=value_class,
        required=required,
        default_value=default_value,
        enum_values=enum_values,
        description=description,
    )


def _toy_morph(mid: str, mod: str, doc: str) -> MorphismSpec:
    return MorphismSpec(
        morphism_id=mid,
        module_name=mod,
        docstring=doc,
        code_template="{res} = " + mid.lower() + "()",
        dependencies=[],
        domain={},
        codomain={"res": _slot("str", value_class="data")},
        primary_codomain_slot="res",
        effects=[],
        mutation_type="pure",
    )


def test_grounded_dict_support_and_rejection() -> None:
    prompt = "Calculate paint area with width 20 and height 12 meters"
    assert _is_grounded_in_prompt({"width": 20, "height": 12}, prompt, allow_normalized_span=True)
    assert not _is_grounded_in_prompt({"width": 20, "height": 99}, prompt, allow_normalized_span=True)
    assert not _is_grounded_in_prompt({}, prompt, allow_normalized_span=True)
    assert not _is_grounded_in_prompt({"width": None}, prompt, allow_normalized_span=True)


def test_direct_gbnf_vs_three_pass_fallback_and_thinking_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_calls: List[Dict[str, Any]] = []

    class _MockLlama:
        def create_chat_completion(
            self,
            *,
            messages=None,
            grammar=None,
            response_format=None,
            chat_template_kwargs=None,
            **_kw,
        ):
            seen_calls.append(
                {
                    "has_grammar_or_rf": (grammar is not None) or (response_format is not None),
                    "chat_template_kwargs": dict(chat_template_kwargs or {}),
                    "attempt": len(seen_calls) + 1,
                }
            )
            if len(seen_calls) >= 2 or (grammar is not None) or (response_format is not None):
                content = json.dumps({"terms": [{"id": "alpha"}]})
            else:
                content = "not valid json"
            return {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
            }

    array_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "terms": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            }
        },
        "required": ["terms"],
    }
    monkeypatch.setattr(inf_mod, "_get_cached_llama_grammar", lambda _s: object())

    llm = _MockLlama()
    lock = threading.Lock()
    msgs = [{"role": "user", "content": "emit alpha"}]

    # 1. Default direct_gbnf: single pass with grammar + disable_thinking propagated
    monkeypatch.setattr(inf_mod.settings, "llm_schema_decode_mode", "direct_gbnf")
    seen_calls.clear()
    out1 = inf_mod._generate_llama_with_optional_schema(
        llm, lock, msgs, {}, array_schema, disable_thinking=False
    )
    assert json.loads(out1) == {"terms": [{"id": "alpha"}]}
    assert len(seen_calls) == 1
    assert seen_calls[0]["has_grammar_or_rf"] is True
    assert seen_calls[0]["chat_template_kwargs"].get("enable_thinking") is True

    # 2. Legacy three_pass_fallback: fails first pass without grammar before recovering
    monkeypatch.setattr(inf_mod.settings, "llm_schema_decode_mode", "three_pass_fallback")
    seen_calls.clear()
    out2 = inf_mod._generate_llama_with_optional_schema(
        llm, lock, msgs, {}, array_schema, disable_thinking=True
    )
    assert json.loads(out2) == {"terms": [{"id": "alpha"}]}
    assert len(seen_calls) >= 2
    assert seen_calls[0]["has_grammar_or_rf"] is False
    assert seen_calls[0]["chat_template_kwargs"].get("enable_thinking") is False


def test_binder_schema_aware_vs_legacy_strict_and_hallucination_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    m_op = MorphismSpec(
        morphism_id="BOARD_INFO",
        module_name="board_mod",
        docstring="Fetch board game metadata and paint area.",
        code_template="{res} = board_info(area={area}, info_required={info_required}, mode={mode}, strict_only={strict_only}, opt_flag={opt_flag})",
        dependencies=[],
        domain={
            "area": _slot("dict", value_class="literal", required=True, description="width and height dict"),
            "info_required": _slot(
                "list[str]",
                value_class="literal",
                required=True,
                description="Fields from ['average_review_rating', 'age_range', 'secret_option']",
            ),
            "mode": _slot("str", value_class="enum", required=True, enum_values=["FAST", "FULL"], description="Query mode"),
            "strict_only": _slot("bool", value_class="literal", required=True, description="Mandatory bool flag"),
            "opt_flag": _slot("bool", value_class="literal", required=False, default_value=False, description="Optional flag"),
        },
        codomain={"res": _slot("dict", value_class="data")},
        primary_codomain_slot="res",
        effects=[],
        mutation_type="pure",
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Get board game rating with area width 20 height 12 in full mode",
        terms=[IntentTerm(id="t1", kind="call", intent="get board game info", outputs=["r1"])],
    )
    cands = {"t1": [CandidateMatch(morphism=m_op, morphism_id="BOARD_INFO", module="board_mod", score=0.9, match_mode="dense")]}

    captured_schemas: List[Dict[str, Any]] = []

    def _gen_schema_aware(_u: str, schema: Optional[Dict[str, Any]] = None, _s: str = "") -> str:
        if schema:
            captured_schemas.append(schema)
        return json.dumps(
            {
                "t1": {
                    "area": {"width": 20, "height": 12},
                    "info_required": ["average_review_rating"],
                    "mode": "FULL",
                    "strict_only": True,
                    "opt_flag": True,  # optional flag NOT in prompt -> must still be rejected
                }
            }
        )

    monkeypatch.setattr(config_mod.settings, "binder_grounding_mode", "schema_aware")
    binder_sa = SchemaGroundedBinder(_gen_schema_aware)
    res_sa = binder_sa.bind(prog, cands)
    t1_props = captured_schemas[0]["properties"]["t1"]["properties"]
    assert "span" not in str(t1_props["strict_only"])
    p_sa = res_sa.program.terms[0].params
    assert p_sa["area"].value == {"width": 20, "height": 12}
    assert p_sa["info_required"].value == ["average_review_rating"]
    assert p_sa["mode"].value == "FULL"
    assert "strict_only" not in p_sa  # bare ungrounded bool absent from prompt is rejected
    assert "opt_flag" not in p_sa  # optional bool absent from prompt stays rejected

    # Fabricated schema-documented option without prompt token corroboration stays rejected
    assert not _is_schema_documented_grounded(
        ["secret_option"],
        prog.raw_prompt,
        "Fields from ['average_review_rating', 'secret_option']",
    )

    # Legacy strict wraps booleans in {value, span}
    captured_schemas.clear()

    def _gen_legacy(_u: str, schema: Optional[Dict[str, Any]] = None, _s: str = "") -> str:
        if schema:
            captured_schemas.append(schema)
        return json.dumps(
            {
                "t1": {
                    "area": None,
                    "info_required": None,
                    "mode": "FULL",
                    "strict_only": {"value": True, "span": "full"},
                    "opt_flag": None,
                }
            }
        )

    binder_leg = SchemaGroundedBinder(_gen_legacy, grounding_mode="legacy_strict")
    _ = binder_leg.bind(prog, cands)
    assert "span" in str(captured_schemas[0]["properties"]["t1"]["properties"]["strict_only"])


def test_choice_scorer_mode_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubRR:
        model = object()

        def score_documents(self, _q: str, docs: List[str]) -> List[float]:
            return [0.9 if "target" in d.lower() else 0.1 for d in docs]

    class _StubMM:
        embedder_name = "stub-emb"
        embedding_dimension = 2
        llm = object()

        def has_embedder(self) -> bool:
            return True

        def has_llm(self) -> bool:
            return True

        def has_choice_scorer(self) -> bool:
            return True

        def get_embeddings(self, texts: List[str], mode: str = "document") -> List[List[float]]:
            return [[1.0, 0.0] for _ in texts]

        def score_choices(self, _p: str, cands: List[str]) -> Dict[str, float]:
            return {c: 0.5 for c in cands}

    spec_e = resolve_profile_spec("E")
    spec_o = resolve_profile_spec("O")
    docs = {"OP_TARGET": "target operation", "OP_OTHER": "unrelated helper"}

    # auto: skips redundant reranker re-scoring inside beam search (Layer 1 already cross-encoder-scored)
    # while explicit cs_mode='reranker' runs the reranker choice scorer on Profile E and Profile O.
    monkeypatch.setattr(pa_mod.settings, "choice_scorer_mode", "auto")
    cb_e_auto = pa_mod._resolve_profile_callbacks(spec_e, _StubMM(), reranker=_StubRR(), morphism_docs=docs)
    assert cb_e_auto["choice_scorer_fn"] is None

    monkeypatch.setattr(pa_mod.settings, "choice_scorer_mode", "reranker")
    cb_e = pa_mod._resolve_profile_callbacks(spec_e, _StubMM(), reranker=_StubRR(), morphism_docs=docs)
    cb_o = pa_mod._resolve_profile_callbacks(spec_o, _StubMM(), reranker=_StubRR(), morphism_docs=docs)
    assert cb_e["choice_scorer_fn"] is not None
    assert cb_o["choice_scorer_fn"] is not None
    assert cb_e["choice_scorer_fn"]("run goal", ["OP_TARGET", "OP_OTHER"]) == [0.9, 0.1]

    # llm: legacy Profile O only, none on Profile E
    monkeypatch.setattr(pa_mod.settings, "choice_scorer_mode", "llm")
    cb_e_llm = pa_mod._resolve_profile_callbacks(spec_e, _StubMM(), reranker=_StubRR(), morphism_docs=docs)
    cb_o_llm = pa_mod._resolve_profile_callbacks(spec_o, _StubMM(), reranker=_StubRR(), morphism_docs=docs)
    assert cb_e_llm["choice_scorer_fn"] is None
    assert cb_o_llm["choice_scorer_fn"]("run goal", ["OP_TARGET", "OP_OTHER"]) == [0.5, 0.5]

    # none: legacy Profile E behavior
    monkeypatch.setattr(pa_mod.settings, "choice_scorer_mode", "none")
    cb_o_none = pa_mod._resolve_profile_callbacks(spec_o, _StubMM(), reranker=_StubRR(), morphism_docs=docs)
    assert cb_o_none["choice_scorer_fn"] is None


def test_dynamic_calibration_small_universe_and_rrf_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    mr_mod._CONFORMAL_CALIBRATION_CACHE.clear()
    mr_mod._MODEL_CONFORMAL_PROFILE_CACHE.clear()

    def _sep_embed(texts: List[str], **_kw: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            if "reverse" in tl or "txet" in tl or "ahpla" in tl or "ateb" in tl:
                out.append([0.0, 0.0, 1.0])
            elif any(w in tl for w in ("moda", "alpha", "transform", "matrix", "signal")):
                out.append([0.95, 0.1, 0.0])
            elif any(w in tl for w in ("modb", "beta", "packet", "stream", "decode", "socket", "filter")):
                out.append([0.1, 0.95, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out

    def _sep_rr_batch(pairs: List[Any]) -> List[List[float]]:
        out: List[List[float]] = []
        for q, docs in pairs:
            ql = q.lower()
            q_a = any(w in ql for w in ("moda", "alpha", "transform"))
            row: List[float] = []
            for d in docs:
                dl = d.lower()
                d_a = any(w in dl for w in ("moda", "alpha", "transform"))
                row.append(0.90 if (q_a == d_a) else 0.18)
            out.append(row)
        return out

    morphs_full = [
        _toy_morph(f"MODA_ALPHA_OP_{i}", "moda", f"Compute alpha transform matrix {i}")
        for i in range(4)
    ] + [
        _toy_morph(f"MODB_BETA_OP_{i}", "modb", f"Filter beta packet stream {i}")
        for i in range(4)
    ]
    ret_full = MorphismRetriever(morphs_full, embed_fn=_sep_embed, rerank_batch_fn=_sep_rr_batch)
    cal = ret_full.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",))
    assert "rrf_dense_weight" in cal and 1.0 <= cal["rrf_dense_weight"] <= 2.0
    assert "cascade_band_low" in cal and "cascade_band_high" in cal
    assert 0.05 <= cal["cascade_band_low"] < cal["cascade_band_high"] <= 0.95

    monkeypatch.setattr(mr_mod.settings, "retrieval_rrf_dense_weight_mode", "auto")
    assert ret_full._effective_rrf_dense_weight() == cal["rrf_dense_weight"]
    monkeypatch.setattr(mr_mod.settings, "retrieval_rrf_dense_weight_mode", "uniform")
    assert ret_full._effective_rrf_dense_weight() == 1.0
    monkeypatch.setattr(mr_mod.settings, "retrieval_rrf_dense_weight_mode", "dense_2_1")
    assert ret_full._effective_rrf_dense_weight() == 2.0

    # Small (<5 non-core) universe: default False still returns {}, True transfers model profile
    small_morphs = [
        _toy_morph("CORE_ID", "python_core", "Identity helper"),
        _toy_morph("MODA_ALPHA_SINGLE", "moda", "Compute alpha transform signal"),
    ]
    ret_small = MorphismRetriever(small_morphs, embed_fn=_sep_embed, rerank_batch_fn=_sep_rr_batch)
    assert ret_small.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",), allow_small_universe=False) == {}
    transferred = ret_small.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",), allow_small_universe=True)
    assert transferred["tau_dense"] == cal["tau_dense"]
    assert ret_small._conformal_dense_threshold == cal["tau_dense"]

    # Direct small-universe probe without cached profile still separates non-degenerate embedder and rejects constant embedder
    mr_mod._MODEL_CONFORMAL_PROFILE_CACHE.clear()
    probe_cal = ret_small.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",), allow_small_universe=True)
    assert "tau_dense" in probe_cal and 0.05 <= probe_cal["tau_dense"] <= 0.95

    ret_const = MorphismRetriever(
        small_morphs,
        embed_fn=lambda texts, **_kw: [[1.0, 0.0] for _ in texts],
    )
    assert ret_const.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",), allow_small_universe=True) == {}


def test_cascade_reranker_and_runtime_flag_helpers() -> None:
    assert parse_cascade_band("auto") is None
    assert parse_cascade_band("0.50,0.75") == (0.50, 0.75)
    with pytest.raises(ValueError):
        parse_cascade_band("0.80,0.20")

    class _MockRR:
        def __init__(self, name: str, table: Dict[str, List[float]]) -> None:
            self.model = object()
            self.model_name = name
            self.table = table
            self.calls: List[str] = []

        def score_documents(self, q: str, _docs: List[str]) -> List[float]:
            self.calls.append(q)
            return list(self.table[q])

        def score_batch(self, items):
            out = []
            for q, docs in items:
                out.append(self.score_documents(q, list(docs)))
            return out

        def score_entailment(self, q: str, docs: List[str]) -> List[float]:
            self.calls.append(q)
            return list(self.table[q])[: len(docs)]

    prim = _MockRR("jina-reranker-v3.5", {"easy_pos": [0.91, 0.1], "ambig": [0.62, 0.2], "easy_neg": [0.15, 0.05]})
    sec = _MockRR("valen-decision-1.5-2b", {"easy_pos": [0.99, 0.01], "ambig": [0.88, 0.05], "easy_neg": [0.02, 0.01]})
    casc = CascadeReranker(prim, sec, band=None)
    casc.set_dynamic_band(0.50, 0.75)
    assert casc.active_band == (0.50, 0.75)

    assert casc.score_documents("easy_pos", ["d1", "d2"]) == [0.91, 0.1]
    assert casc.score_documents("ambig", ["d1", "d2"]) == [0.88, 0.05]
    assert casc.score_documents("easy_neg", ["d1", "d2"]) == [0.15, 0.05]
    assert sec.calls == ["ambig"]

    batch_out = casc.score_batch([("easy_pos", ["d1", "d2"]), ("ambig", ["d1", "d2"])])
    assert batch_out == [[0.91, 0.1], [0.88, 0.05]]
    assert sec.calls == ["ambig", "ambig"]

    ap = argparse.ArgumentParser()
    config_mod.register_strata_runtime_flags(ap)
    parsed = ap.parse_args(
        [
            "--schema-decode-mode", "three_pass_fallback",
            "--binder-grounding-mode", "legacy_strict",
            "--choice-scorer-mode", "llm",
            "--reranker-cascade-model", "valen-decision-1.5-2b",
            "--reranker-cascade-band", "0.45,0.80",
            "--rrf-dense-weight-mode", "uniform",
            "--max-coercion-hops", "3",
            "--elaboration-best-of-k", "3",
            "--no-small-universe-calibration",
        ]
    )
    st_copy = config_mod.StrataSettings()
    config_mod.apply_strata_runtime_flags(parsed, st_copy)
    meta = config_mod.active_strata_flags_metadata(st_copy)
    assert meta["schema_decode_mode"] == "three_pass_fallback"
    assert meta["binder_grounding_mode"] == "legacy_strict"
    assert meta["choice_scorer_mode"] == "llm"
    assert meta["reranker_cascade_model"] == "valen-decision-1.5-2b"
    assert meta["reranker_cascade_band"] == "0.45,0.80"
    assert meta["rrf_dense_weight_mode"] == "uniform"
    assert meta["max_coercion_hops"] == 3
    assert meta["elaboration_best_of_k"] == 3
    assert meta["small_universe_calibration"] is False


def test_numeric_string_grounding_and_record_fields_gbnf() -> None:
    from frontends.neural_frontend import _slot_to_nullable_json_schema
    from benchmarks.external_bfcl import bfcl_functions_to_strata_module

    assert _is_grounded_in_prompt("20", "Calculate area for wall width 20ft and height 12ft")
    assert _is_grounded_in_prompt("440", "Two notes of 440Hz and 880Hz frequency")
    assert not _is_grounded_in_prompt("99", "Calculate area for wall width 20ft and height 12ft")

    slot_dict = SlotSpec(
        carrier="dict",
        value_class="literal",
        required=True,
        record_fields={"width": "integer", "height": "int"},
    )
    sch = _slot_to_nullable_json_schema(slot_dict)
    obj_branch = next(b for b in sch["anyOf"] if b.get("type") == "object")
    assert obj_branch["properties"]["width"] == {"type": ["integer", "null"]}
    assert obj_branch["properties"]["height"] == {"type": ["integer", "null"]}

    mod = bfcl_functions_to_strata_module(
        [
            {
                "name": "paint.calc",
                "description": "Calc paint",
                "parameters": {
                    "type": "dict",
                    "required": ["area"],
                    "properties": {
                        "area": {
                            "type": "dict",
                            "description": "Area dimensions",
                            "properties": {
                                "width": {"type": "integer"},
                                "height": {"type": "number"},
                            },
                        }
                    },
                },
            }
        ],
        module_name="test_paint",
    )
    area_slot = mod["morphisms"][0]["domain"]["area"]
    assert area_slot["record_fields"] == {"width": "int", "height": "float"}


def test_binder_prompt_matches_grounding_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    m_op = MorphismSpec(
        morphism_id="FLAG_TEST",
        module_name="flag_mod",
        docstring="Check detail flag.",
        code_template="{res} = flag_test(detailed={detailed})",
        dependencies=[],
        domain={"detailed": _slot("bool", value_class="literal", required=True, description="Details flag")},
        codomain={"res": _slot("str", value_class="data")},
        primary_codomain_slot="res",
        effects=[],
        mutation_type="pure",
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Fetch stats with detailed mode",
        terms=[IntentTerm(id="t1", kind="call", intent="check detail", outputs=["r1"])],
    )
    cands = {"t1": [CandidateMatch(morphism=m_op, morphism_id="FLAG_TEST", module="flag_mod", score=0.9, match_mode="dense")]}

    seen_sys: List[str] = []

    def _gen_sa(_u: str, _sch=None, sys_p: str = "") -> str:
        seen_sys.append(sys_p)
        return json.dumps({"t1": {"detailed": True}})

    monkeypatch.setattr(config_mod.settings, "binder_grounding_mode", "schema_aware")
    SchemaGroundedBinder(_gen_sa, grounding_mode="schema_aware").bind(prog, cands)
    assert "do NOT wrap booleans in objects" in seen_sys[-1]

    def _gen_leg(_u: str, _sch=None, sys_p: str = "") -> str:
        seen_sys.append(sys_p)
        return json.dumps({"t1": {"detailed": {"value": True, "span": "detailed"}}})

    SchemaGroundedBinder(_gen_leg, grounding_mode="legacy_strict").bind(prog, cands)
    assert '{"value": true|false, "span"' in seen_sys[-1]


def test_elaboration_best_of_k_varies_temp_seed_and_picks_valid_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    from coercion_graph import CarrierLattice
    from strata_pipeline import StrataPipeline

    m_core = _toy_morph("CORE_PING", "python_core", "Ping helper")
    m_work = MorphismSpec(
        morphism_id="WORK_ADD",
        module_name="work_mod",
        docstring="Add two numbers.",
        code_template="{res} = work_add(a={a}, b={b})",
        dependencies=[],
        domain={"a": _slot("int", value_class="data"), "b": _slot("int", value_class="data")},
        codomain={"res": _slot("int", value_class="data")},
        primary_codomain_slot="res",
        effects=[],
        mutation_type="pure",
    )
    lattice = CarrierLattice(type_parents={"int": ["any"], "str": ["any"]}, state_parents={})

    calls: List[Dict[str, Any]] = []

    def _mock_gen(
        _user_prompt: str,
        _schema=None,
        _sys: str = "",
        *,
        max_tokens: Optional[int] = None,
        disable_thinking: Optional[bool] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> str:
        calls.append({"temperature": temperature, "seed": seed, "disable_thinking": disable_thinking})
        if len(calls) == 1:
            return "```python\ndef solve_fn(x: int) -> int:\n    return unknown_sym(x)\n```"
        return "```python\ndef solve_fn(x: int) -> int:\n    return x + 1\n```"

    monkeypatch.setattr(config_mod.settings, "llm_seed", 42)
    monkeypatch.setattr(config_mod.settings, "elaboration_best_of_k", 3)
    pipe = StrataPipeline(
        [m_core, m_work],
        lattice,
        has_llm=True,
        generate_fn=_mock_gen,
        core_modules=("python_core",),
        max_elaboration_repairs=0,
    )
    res = pipe.run(
        "Return x + 1",
        function_name="solve_fn",
        function_params=["x"],
        initial_env={"x": "int"},
        synthesis_mode="elaboration",
    )
    assert res.ok, res.error
    assert "return x + 1" in (res.code or "")
    assert len(calls) == 2
    assert calls[0]["temperature"] == 0.0
    assert calls[0]["seed"] == 42
    assert calls[1]["temperature"] == 0.45
    assert calls[1]["seed"] == 42 + 97


def test_schema_aware_estimated_mode_unifies_flags_and_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    from categorical_planner import CategoricalPlanner
    from coercion_graph import CarrierLattice, CoercionSubcategory
    from strata_pipeline import _should_repair_under_specified

    monkeypatch.setattr(config_mod.settings, "binder_grounding_mode", "schema_aware")
    monkeypatch.setattr(config_mod.settings, "allow_model_estimated_scalars", False)

    parser = argparse.ArgumentParser()
    config_mod.register_strata_runtime_flags(parser)
    parsed = parser.parse_args(["--binder-grounding-mode", "schema_aware_estimated"])
    config_mod.apply_strata_runtime_flags(parsed)

    assert config_mod.settings.binder_grounding_mode == "schema_aware_estimated"
    assert config_mod.effective_allow_estimated_scalars() is True
    meta = config_mod.active_strata_flags_metadata()
    assert meta["binder_grounding_mode"] == "schema_aware_estimated"
    assert meta["allow_model_estimated_scalars"] is True

    m_est = MorphismSpec(
        morphism_id="M_EST",
        module_name="est_mod",
        docstring="Run bounded job on input file.",
        code_template="{res} = run_job(count={count}, file_path={file_path})",
        dependencies=[],
        domain={
            "count": _slot("int", value_class="literal", required=True, description="Positive count"),
            "file_path": _slot("str", value_class="external_asset", required=True, description="Input file path"),
        },
        codomain={"res": _slot("str", value_class="data")},
        primary_codomain_slot="res",
        effects=[],
        mutation_type="pure",
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Run job",
        terms=[IntentTerm(id="t1", kind="call", intent="run job", outputs=["r1"])],
    )
    cands = {"t1": [CandidateMatch(morphism=m_est, morphism_id="M_EST", module="est_mod", score=0.95, match_mode="dense")]}

    def _gen(_u: str, _sch=None, _sys: str = "") -> str:
        return json.dumps({"t1": {"count": 5, "file_path": "invented.csv"}})

    res = SchemaGroundedBinder(_gen).bind(prog, cands)
    t1_out = res.program.terms[0]
    assert "count" in t1_out.params
    assert t1_out.params["count"].value == 5
    assert t1_out.params["count"].provenance == "estimated"
    assert "file_path" not in t1_out.params

    lattice = CarrierLattice(type_parents={"int": ["any"], "str": ["any"]}, state_parents={})
    planner = CategoricalPlanner(CoercionSubcategory.build([m_est], lattice), lattice)
    assert planner._effective_allow_estimated_scalars() is True
    assert _should_repair_under_specified(
        "t1:M_EST.count:missing_required_param",
        cands,
        "Run job",
        config_mod.effective_allow_estimated_scalars(None),
        lattice=lattice,
    ) is True


def test_cascade_reranker_primary_only_calibration_and_choice_scorer() -> None:
    class _CountingReranker:
        def __init__(self, name: str, base_score: float) -> None:
            self.model = object()
            self.model_name = name
            self.base_score = base_score
            self.batch_calls = 0
            self.doc_calls = 0

        def score_batch(self, items):
            self.batch_calls += 1
            return [[self.base_score, 0.25, 0.30][: len(docs)] for _, docs in items]

        def score_documents(self, _query: str, docs):
            self.doc_calls += 1
            return [0.9 if i == 0 else 0.1 for i in range(len(docs))]

    primary = _CountingReranker("primary-rr", 0.88)
    secondary = _CountingReranker("secondary-dec", 0.99)
    cascade = CascadeReranker(primary, secondary, band=None)

    rr_batch = pa_mod.make_rerank_batch_fn(cascade)
    rr_fn = pa_mod.make_rerank_fn(cascade)
    cs_fn = pa_mod.make_reranker_choice_scorer_fn(cascade, {"M0": "M0 alpha doc", "M1": "M1 beta doc"})
    assert rr_batch is not None and rr_fn is not None and cs_fn is not None

    morphs = [
        _toy_morph(f"MA_{i}", "mod_a", f"Module A operation {i} alpha")
        for i in range(3)
    ] + [
        _toy_morph(f"MB_{i}", "mod_b", f"Module B operation {i} beta")
        for i in range(3)
    ]
    retriever = MorphismRetriever(morphs, rerank_fn=rr_fn, rerank_batch_fn=rr_batch)
    cal = retriever.auto_calibrate_conformal(core_modules=())
    assert "cascade_band_low" in cal and "cascade_band_high" in cal
    assert "tau_rerank_secondary" in cal
    assert primary.batch_calls >= 1
    assert secondary.batch_calls == 1
    assert secondary.doc_calls == 0
    assert cascade.total_queries == 0
    assert cascade.escalated_queries == 0

    scores = cs_fn("Select M0 alpha", ["M0", "M1"])
    assert len(scores) == 2 and scores[0] > scores[1]
    assert primary.doc_calls == 1
    assert secondary.doc_calls == 0


def test_initialize_profile_skips_logits_all_when_reranker_handles_choice_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mm = inf_mod.ModelManager()
    recorded_logits_all: List[bool] = []

    monkeypatch.setattr(inf_mod.HardwareProfiler, "get_optimal_device", staticmethod(lambda: "cpu"))
    monkeypatch.setattr(inf_mod, "select_optimal_embedder", lambda req="": "fake-emb")
    monkeypatch.setattr(inf_mod, "select_optimal_llm", lambda req="": "fake-llm")
    monkeypatch.setattr(
        mm,
        "_load_embedder",
        lambda emb_name, _dev: (
            setattr(mm, "embedder", object()),
            setattr(mm, "embedder_name", emb_name),
            setattr(mm, "_dim", 16),
        ),
    )

    def _fake_load_llm(llm_name: str, _dev: str, *, logits_all: bool) -> None:
        recorded_logits_all.append(bool(logits_all))
        mm.llm = object()
        mm.llm_name = llm_name
        mm._llm_logits_all = bool(logits_all)

    monkeypatch.setattr(mm, "_load_llm", _fake_load_llm)

    monkeypatch.setattr(inf_mod.settings, "use_reranker", True)
    monkeypatch.setattr(inf_mod.settings, "choice_scorer_mode", "auto")
    mm.initialize_profile("O")
    assert recorded_logits_all[-1] is False
    assert mm.has_choice_scorer() is False

    monkeypatch.setattr(inf_mod.settings, "use_reranker", False)
    monkeypatch.setattr(inf_mod.settings, "choice_scorer_mode", "auto")
    mm.initialize_profile("O")
    assert recorded_logits_all[-1] is True
    assert mm.has_choice_scorer() is True

    monkeypatch.setattr(inf_mod.settings, "use_reranker", True)
    monkeypatch.setattr(inf_mod.settings, "choice_scorer_mode", "llm")
    mm.llm = None
    mm._llm_logits_all = False
    mm.initialize_profile("O")
    assert recorded_logits_all[-1] is True
    assert mm.has_choice_scorer() is True
