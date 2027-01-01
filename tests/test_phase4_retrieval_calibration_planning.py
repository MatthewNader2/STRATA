"""Phase 4 micro-tests: bidirectional retrieval, conformal calibration, hierarchical Stage-1, J1->J2 routing, and Unicode/locale neutrality."""
from __future__ import annotations

from datetime import datetime
import gc
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from coercion_graph import CarrierLattice
from drivers.python_driver import PythonLanguageDriver
from frontends.neural_frontend import (
    _count_structural_clauses,
    compile_hierarchical_program_term,
)
from intent_ir import IntentTerm, ProgramTerm, TermArg
import morphism_retriever as mr_mod
from morphism_retriever import MorphismRetriever, _tokenize_bm25
from schema import ModuleManifest, MorphismSpec
from strata_pipeline import StrataPipeline
from type_system import TemporalAlgebra


ROOT = Path(__file__).resolve().parent.parent


def _toy_morph(
    mid: str,
    mod: str,
    doc: str,
    *,
    domain: Dict[str, Any] | None = None,
    codomain: Dict[str, Any] | None = None,
    coercion_spec: Dict[str, Any] | None = None,
    code_template: str | None = None,
) -> MorphismSpec:
    return MorphismSpec.model_validate(
        {
            "morphism_id": mid,
            "module_name": mod,
            "docstring": doc,
            "code_template": code_template or f"{{out}} = {mid.lower()}()",
            "domain": domain or {},
            "codomain": codomain or {"out": {"carrier": "any"}},
            "coercion_spec": coercion_spec,
        }
    )


# ---------------------------------------------------------------------------
# 1. Sound coercion closure excludes parameterized operations
# ---------------------------------------------------------------------------
def test_coercible_carrier_edges_excludes_parameterized_operations() -> None:
    pd_data = json.loads((ROOT / "modules" / "pandas.json").read_text(encoding="utf-8"))
    pd_manifest = ModuleManifest.model_validate(pd_data)
    type_parents = {
        k: ([v["parent"]] if isinstance(v, dict) and v.get("parent") else (list(v.get("parents") or []) if isinstance(v, dict) else []))
        for k, v in (pd_data.get("types") or {}).items()
    }
    lattice = CarrierLattice(type_parents=type_parents)
    ret = MorphismRetriever(pd_manifest.morphisms, lattice=lattice)

    # Operations requiring non-default user parameters (like PD_COLUMN_EXTRACT) must NOT
    # be collapsed into free coercion edges from DataFrame -> Series.
    assert "series" not in ret._coercible_carrier_edges.get("dataframe", set())

    ser_dropna = next(m for m in pd_manifest.morphisms if m.morphism_id == "PD_SER_DROPNA")
    df_dropna = next(m for m in pd_manifest.morphisms if m.morphism_id == "PD_DF_DROPNA")
    prep = mr_mod._PreparedTermQuery(
        term=IntentTerm(id="n2", kind="call", intent="drop missing rows", inputs=["df"], outputs=["df2"]),
        source_mode="slm_compiled",
        top_k=5,
        hint_mod="",
        strict_l="",
        allowed_l=None,
        requires_asset_slot=False,
        paths_clean=[],
        use_format_filter=False,
        query="drop missing rows",
        unique_q_tokens=["drop", "missing", "rows"],
        total_q_idf=3.0,
        is_entry_term=False,
        initial_env_carriers=(),
        unit_prereq_carriers=(),
    )
    assert ret._is_morphism_type_feasible(ser_dropna, prep, live_in_carriers={"DataFrame"}) is False
    assert ret._is_morphism_type_feasible(df_dropna, prep, live_in_carriers={"DataFrame"}) is True


# ---------------------------------------------------------------------------
# 2. Bidirectional retrieval rescues bytes reader for downstream consumer
# ---------------------------------------------------------------------------
def test_bidirectional_retrieval_rescues_bytes_reader_for_downstream_consumer() -> None:
    m_csv = _toy_morph(
        "TAB_READ_CSV",
        "tab_mod",
        "Read tabular CSV file into a DataFrame.",
        domain={"filepath": {"carrier": "File[Tabular, CSV]", "value_class": "external_asset", "required": True}},
        codomain={"df": {"carrier": "DataFrame"}},
    )
    m_bytes = _toy_morph(
        "RAW_READ_BYTES",
        "raw_mod",
        "Read raw file content as bytes.",
        domain={"src_path": {"carrier": "File[any]", "value_class": "external_asset", "required": True}},
        codomain={"data": {"carrier": "bytes"}},
    )
    m_hash = _toy_morph(
        "HASH_SHA256",
        "crypto_mod",
        "Compute SHA256 digest of bytes payload.",
        domain={"data": {"carrier": "bytes", "value_class": "data", "required": True}},
        codomain={"digest": {"carrier": "bytes"}},
    )
    lattice = CarrierLattice(
        type_parents={
            "File[Tabular, CSV]": ["File[any]"],
            "File[any]": ["str"],
        }
    )

    def _embed(texts: List[str], **_kw: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            if "tabular" in tl or "csv" in tl:
                # Forward format-biased query strongly favors TAB_READ_CSV over RAW_READ_BYTES.
                out.append([0.96, 0.36, 0.05])
            elif "sha256" in tl or "hash" in tl or "digest" in tl:
                out.append([0.05, 0.05, 0.98])
            elif "read raw" in tl or "bytes" in tl:
                out.append([0.20, 0.95, 0.05])
            elif "read file" in tl:
                # Neutral format-unbiased query gives RAW_READ_BYTES a passing H_0 score.
                out.append([0.75, 0.85, 0.05])
            else:
                out.append([0.0, 0.0, 0.0])
        return out

    ret = MorphismRetriever(
        [m_csv, m_bytes, m_hash],
        lattice=lattice,
        embed_fn=_embed,
        ood_dense_threshold=0.50,
    )
    prog = ProgramTerm(
        raw_prompt="read file 'input.csv' and hash with sha256",
        assets={"f1": TermArg(value="input.csv", provenance="prompt", value_class="external_asset")},
        source_mode="slm_compiled",
        terms=[
            IntentTerm(id="n1", kind="call", intent="read file", inputs=["f1"], outputs=["raw"]),
            IntentTerm(id="n2", kind="call", intent="hash data with sha256", inputs=["raw"], outputs=["h"]),
        ],
        deliverable="h",
    )
    # top_k=1 forces forward pass to return only TAB_READ_CSV for n1 initially.
    res = ret.retrieve_program_with_diagnostics(prog, top_k=1)
    assert not res.ood_terms
    assert res.candidates_by_term["n1"][0].morphism_id == "RAW_READ_BYTES"
    assert res.candidates_by_term["n2"][0].morphism_id == "HASH_SHA256"

    # An OOD consumer MUST still be refused under H_0 calibration.
    ood_prog = ProgramTerm(
        raw_prompt="send quantum teleportation packet",
        source_mode="slm_compiled",
        terms=[IntentTerm(id="n1", kind="call", intent="quantum teleportation", inputs=[], outputs=["x"])],
    )
    ood_res = ret.retrieve_program_with_diagnostics(ood_prog, top_k=2)
    assert "n1" in ood_res.ood_terms


# ---------------------------------------------------------------------------
# 3. Split-conformal calibration: no tok[::-1], dynamic RRF, GC-safe cache
# ---------------------------------------------------------------------------
def test_conformal_calibration_no_reverse_hack_dynamic_rrf_and_gc_safe_cache() -> None:
    morphs = [
        _toy_morph(f"MODA_ALPHA_TRANSFORM_{i}", "moda", f"Perform alpha transform {i}") for i in range(4)
    ] + [
        _toy_morph(f"MODB_BETA_STREAM_{i}", "modb", f"Filter beta stream {i}") for i in range(4)
    ]

    # Embedder that cleanly separates moda vs modb (high dense R@1).
    def _sep_embed(texts: List[str], **_kw: Any) -> List[List[float]]:
        vecs: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            if "moda" in tl or "alpha" in tl or "transform" in tl:
                vecs.append([0.95, 0.05])
            else:
                vecs.append([0.05, 0.95])
        return vecs

    ret = MorphismRetriever(morphs, embed_fn=_sep_embed)
    cal = ret.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",))
    assert "rrf_dense_weight" in cal and 1.0 <= cal["rrf_dense_weight"] <= 2.0
    assert ret.effective_rerank_threshold() == pytest.approx(ret.ood_rerank_threshold)
    # Uncalibrated median derives midpoint above tau_h0 (no hardcoded 0.82).
    assert ret.effective_entailment_upper_threshold() == pytest.approx(
        round(0.5 * (ret.effective_rerank_threshold() + 1.0), 4)
    )
    ret.calibrate_conformal([0.6, 0.7, 0.8, 0.9], alpha=0.10)
    assert ret.effective_rerank_threshold() == pytest.approx(ret._conformal_threshold)
    assert ret.effective_entailment_upper_threshold() == pytest.approx(ret._conformal_entailment_q20)

    # Small universe (>= 2 docs) calibrates using real disjoint docs without tok[::-1].
    seen_texts: List[str] = []

    def _track_embed(texts: List[str], **_kw: Any) -> List[List[float]]:
        seen_texts.extend(texts)
        return _sep_embed(texts)

    small_ret = MorphismRetriever(
        [
            _toy_morph("CORE_ID", "python_core", "Identity helper"),
            _toy_morph("MODA_SINGLE", "moda", "Perform alpha transform signal"),
        ],
        embed_fn=_track_embed,
    )
    small_cal = small_ret.auto_calibrate_conformal(
        alpha=0.05, core_modules=("python_core",), allow_small_universe=True
    )
    assert "tau_dense" in small_cal
    # Verify reversed tokens never appeared in any probe text.
    assert not any("ahpla" in s or "mrofsnart" in s for s in seen_texts)

    # GC-safe eviction of temporary callable IDs from _CONFORMAL_CALIBRATION_CACHE.
    class _TempEmbed:
        def __call__(self, texts: List[str], **_kw: Any) -> List[List[float]]:
            return _sep_embed(texts)

    temp_fn = _TempEmbed()
    temp_id = id(temp_fn)
    temp_ret = MorphismRetriever(morphs, embed_fn=temp_fn)
    assert temp_ret.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",))
    assert any(k[2] == temp_id for k in mr_mod._CONFORMAL_CALIBRATION_CACHE)
    del temp_ret
    del temp_fn
    gc.collect()
    assert not any(k[2] == temp_id for k in mr_mod._CONFORMAL_CALIBRATION_CACHE)


# ---------------------------------------------------------------------------
# 4. Hierarchical Stage-1 decomposition & monotonic fallback
# ---------------------------------------------------------------------------
def test_hierarchical_stage1_decomposition_composes_segments_and_falls_back() -> None:
    long_prompt = (
        "initialize graphics engine, create display window of size 800 by 600, "
        "initialize font module, allocate frame clock, build entity rectangle at origin, "
        "create target rectangle, fill background surface with black color, "
        "draw entity and target rectangles, render score text onto surface, "
        "tick frame clock at 60 fps, flip display buffer, and finally shut down graphics engine"
    )
    assert _count_structural_clauses(long_prompt) >= 7

    seg1 = "initialize graphics engine, create display window of size 800 by 600, initialize font module, allocate frame clock, build entity rectangle at origin, create target rectangle,"
    seg2 = "fill background surface with black color, draw entity and target rectangles, render score text onto surface, tick frame clock at 60 fps, flip display buffer, and finally shut down graphics engine"

    calls: List[str] = []

    def _mock_gen(user_msg: str, schema: Any, sys_msg: str, **_kw: Any) -> str:
        calls.append(user_msg)
        if schema and "segments" in (schema.get("properties") or {}):
            return json.dumps(
                {
                    "required_modules": ["gfx"],
                    "segments": [
                        {"stage_id": "setup", "span": seg1, "is_loop_block": False},
                        {"stage_id": "loop_exit", "span": seg2, "is_loop_block": True},
                    ],
                }
            )
        if user_msg.startswith("initialize graphics"):
            return json.dumps(
                {
                    "assets": {},
                    "required_modules": ["gfx"],
                    "terms": [
                        {"id": "n1", "intent": "initialize graphics engine", "inputs": [], "outputs": ["eng"], "params": {}},
                        {"id": "n2", "intent": "create display window", "inputs": ["eng"], "outputs": ["win"], "params": {"w": 800, "h": 600}},
                    ],
                    "deliverable": "win",
                    "ambiguities": [],
                }
            )
        return json.dumps(
            {
                "assets": {},
                "required_modules": ["gfx"],
                "terms": [
                    {"id": "n1", "intent": "draw frame on window", "inputs": ["win"], "outputs": ["frame"], "params": {}},
                    {"id": "n2", "intent": "shut down graphics engine", "inputs": ["frame"], "outputs": ["done"], "params": {}},
                ],
                "deliverable": "done",
                "ambiguities": [],
            }
        )

    res = compile_hierarchical_program_term(long_prompt, _mock_gen, loaded_modules=["gfx"])
    assert res is not None and res.ok and res.term is not None
    ids = [t.id for t in res.term.terms]
    assert ids == ["s1_n1", "s1_n2", "s2_n1", "s2_n2"]
    assert res.term.deliverable == "done"
    assert res.term.terms[2].inputs == ["win"]  # cross-segment reference preserved
    assert not res.term.validate_dag()

    # Low-coverage partition must return None (monotonic fallback to single-pass Stage 1).
    def _bad_part_gen(user_msg: str, schema: Any, sys_msg: str, **_kw: Any) -> str:
        return json.dumps(
            {
                "required_modules": [],
                "segments": [
                    {"stage_id": "a", "span": "initialize graphics", "is_loop_block": False},
                    {"stage_id": "b", "span": "flip display", "is_loop_block": False},
                ],
            }
        )

    assert compile_hierarchical_program_term(long_prompt, _bad_part_gen, loaded_modules=["gfx"]) is None


# ---------------------------------------------------------------------------
# 5. Function-signature routing (J1 -> J2) without weakening OOD refusals
# ---------------------------------------------------------------------------
def test_function_signature_detection_routes_custom_algo_without_weakening_ood() -> None:
    drv = PythonLanguageDriver()
    p_astar = (
        "write a Python function astar_grid(grid, start, goal) implementing A* shortest-path search "
        "with Manhattan distance heuristic using heapq and verify the shortest path on a 5x5 obstacle grid"
    )
    assert drv.detect_requested_function_signature(p_astar) == ("astar_grid", ("grid", "start", "goal"))
    assert drv.detect_requested_function_signature("create a display window of size (640, 480)") is None
    assert drv.detect_requested_function_signature("using OpenCV (cv2), read image") is None
    assert drv.detect_requested_function_signature("build an end-to-end anomaly detection microservice with alerts") is None
    assert drv.detect_requested_function_signature("send an email to bob@example.com") is None

    py_core = ModuleManifest.model_validate(
        json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8"))
    )

    def _gen_ood_import(prompt: str, schema: Any, sys_msg: str, **_kw: Any) -> str:
        return "```python\nimport smtplib\ndef astar_grid(grid, start, goal):\n    return []\n```"

    pipe_ood = StrataPipeline.from_modules(
        [py_core],
        has_llm=True,
        generate_fn=_gen_ood_import,
    )
    r_ood = pipe_ood.run(p_astar, execute=False, synthesis_mode="auto")
    assert not r_ood.ok
    assert r_ood.refusal_kind in ("OUT_OF_UNIVERSE_IMPORT", "OUT_OF_UNIVERSE", "TYPE_MISMATCH", "SECURITY_VIOLATION")

    def _gen_valid_stdlib(prompt: str, schema: Any, sys_msg: str, **_kw: Any) -> str:
        return (
            "```python\nimport heapq\n"
            "def astar_grid(grid, start, goal):\n"
            "    h = []\n"
            "    heapq.heappush(h, (0, start))\n"
            "    return [start, goal]\n```"
        )

    pipe_ok = StrataPipeline.from_modules(
        [py_core],
        has_llm=True,
        generate_fn=_gen_valid_stdlib,
    )
    r_ok = pipe_ok.run(p_astar, execute=False, synthesis_mode="auto")
    assert r_ok.ok
    assert r_ok.certificate_tier == "BOUNDARY_VERIFIED"


# ---------------------------------------------------------------------------
# 6. Unicode tokenization & locale-independent TemporalAlgebra
# ---------------------------------------------------------------------------
def test_unicode_tokenization_and_locale_independent_temporal_algebra(monkeypatch: pytest.MonkeyPatch) -> None:
    toks_latin = _tokenize_bm25("résumé größe άλφα")
    assert "résumé" in toks_latin
    assert "grösse" in toks_latin  # NFKC + casefold("größe") == "grösse" (Wait: wait ß -> ss!)
    assert "άλφα" in toks_latin

    toks_jp = _tokenize_bm25("データ分析")
    assert "デー" in toks_jp and "分析" in toks_jp

    toks_zh = _tokenize_bm25("数据分析")
    assert "数据" in toks_zh and "分析" in toks_zh

    # Simulate broken non-English strptime locale to prove zero locale dependency.
    def _broken_strptime(*_a: Any, **_kw: Any) -> datetime:
        raise ValueError("locale failure simulation")

    class _FakeDT(datetime):
        strptime = classmethod(_broken_strptime)  # type: ignore[assignment]

    import type_system as ts_mod

    monkeypatch.setattr(ts_mod, "datetime", _FakeDT)
    assert TemporalAlgebra.parse_calendar_date("2025-03-15T14:30:00Z") == (2025, 3, 15)
    assert TemporalAlgebra.parse_calendar_date("15.03.2025") == (2025, 3, 15)
    assert TemporalAlgebra.parse_calendar_date("2025年3月15日") == (2025, 3, 15)
    assert TemporalAlgebra.parse_calendar_date("March 15th, 2025") == (2025, 3, 15)
    assert TemporalAlgebra.is_date_grounded_in_prompt("2025-03-15", "scheduled on 2025年3月15日 at noon")
    assert TemporalAlgebra.is_date_grounded_in_prompt("15.03.2025", "event on March 15th, 2025")
    assert not TemporalAlgebra.is_date_grounded_in_prompt("2025-03-16", "event on March 15th, 2025")
