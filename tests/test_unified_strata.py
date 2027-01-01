"""Unit tests for Unified Two-Tier STRATA, Safe Prerequisites, Evidence Spans, Conformal H_0, and Held-Out SDKs."""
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

from benchmarks.evaluators import audit_sdk_code, evaluate_task_response
from benchmarks.skill_docs import MODULE_SET_PATHS
from benchmarks.suites import HELDOUT_UNSEEN_TASKS
from bidirectional_elaborator import BidirectionalElaborator, UniverseSignatureIndex
from coercion_graph import CoercionSubcategory, ObjectSignature, PrerequisiteGraph
from frontends.neural_frontend import SchemaGroundedBinder, _is_span_in_prompt
from intent_ir import IntentTerm, ProgramTerm
from morphism_retriever import CandidateMatch, MorphismRetriever
from type_system import CarrierLattice
from schema import ModuleManifest, MorphismSpec
from strata_pipeline import StrataPipeline


def _slot(carrier: str, **kw: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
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


def _load_manifest(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Safe Prerequisite Subcategory (strict gate + tie refusal)
# ---------------------------------------------------------------------------


def test_prerequisite_graph_rejects_data_reductions_and_ties() -> None:
    df_sig = _slot("DataFrame")
    sr_sig = _slot("Series")
    # Pure DataFrame -> Series data reduction without prerequisite_safe MUST NOT become a prerequisite edge
    m_median = MorphismSpec.model_validate(
        {
            "morphism_id": "DF_MEDIAN",
            "module_name": "table_mod",
            "docstring": "Compute column median.",
            "code_template": "{out} = df_median({df})",
            "domain": {"df": df_sig},
            "codomain": {"out": sr_sig},
            "effects": [],
            "mutation_type": "pure",
        }
    )
    # Two competing equal-cost prerequisite_safe morphisms to the same target must trigger strict tie refusal
    m_safe_a = MorphismSpec.model_validate(
        {
            "morphism_id": "PREP_ALPHA",
            "module_name": "table_mod",
            "docstring": "Prepare resource A.",
            "code_template": "{out} = prep_a({df})",
            "domain": {"df": df_sig},
            "codomain": {"out": {**df_sig, "typestate": "table_mod::prepared"}},
            "effects": [],
            "mutation_type": "pure",
            "prerequisite_safe": True,
        }
    )
    m_safe_b = MorphismSpec.model_validate(
        {
            "morphism_id": "PREP_BETA",
            "module_name": "table_mod",
            "docstring": "Prepare resource B.",
            "code_template": "{out} = prep_b({df})",
            "domain": {"df": df_sig},
            "codomain": {"out": {**df_sig, "typestate": "table_mod::prepared"}},
            "effects": [],
            "mutation_type": "pure",
            "prerequisite_safe": True,
        }
    )
    # Unique resource-lifecycle transition must succeed
    h_uninit = _slot("Handle", typestate="table_mod::opened", resource_mode="acquire")
    h_ready = _slot("Handle", typestate="table_mod::calibrated", resource_mode="borrow")
    m_cal = MorphismSpec.model_validate(
        {
            "morphism_id": "CALIBRATE_HANDLE",
            "module_name": "table_mod",
            "docstring": "Calibrate opened handle.",
            "code_template": "{out} = calibrate({h})",
            "domain": {"h": h_uninit},
            "codomain": {"out": h_ready},
            "effects": [],
            "mutation_type": "pure",
        }
    )

    lat = CarrierLattice(
        state_parents={
            "table_mod::prepared": {"any"},
            "table_mod::opened": {"any"},
            "table_mod::calibrated": {"any"},
        }
    )
    pg = PrerequisiteGraph.build([m_median, m_safe_a, m_safe_b, m_cal], lat)

    # DF_MEDIAN is excluded from prerequisites
    assert pg.find_prerequisites(
        ObjectSignature.from_slot(df_sig, "table_mod"),
        ObjectSignature.from_slot(sr_sig, "table_mod"),
    ) == []

    # Tie between PREP_ALPHA and PREP_BETA refuses ambiguity
    assert pg.find_prerequisites(
        ObjectSignature.from_slot(df_sig, "table_mod"),
        ObjectSignature.from_slot({**df_sig, "typestate": "table_mod::prepared"}, "table_mod"),
    ) == []

    # Resource transition succeeds uniquely
    res_path = pg.find_prerequisites(
        ObjectSignature.from_slot(h_uninit, "table_mod"),
        ObjectSignature.from_slot(h_ready, "table_mod"),
    )
    assert len(res_path) == 1 and res_path[0].morphism_ids == ("CALIBRATE_HANDLE",)


# ---------------------------------------------------------------------------
# 2. Language-Agnostic {value, span} Evidence-Span Grounding
# ---------------------------------------------------------------------------


def test_evidence_span_grounding_multilingual_and_fabricated_rejection() -> None:
    assert _is_span_in_prompt("東京駅", "東京駅周辺のレストランを検索")
    assert _is_span_in_prompt("Café Central", "Reserve a table at Café Central for 2 guests")
    assert not _is_span_in_prompt("Paris", "東京駅周辺のレストランを検索")

    m_op = MorphismSpec.model_validate(
        {
            "morphism_id": "SEARCH_PLACE",
            "module_name": "geo_mod",
            "docstring": "Search place with tags and active flag.",
            "code_template": "{out} = search_place(query={query}, tags={tags}, active={active}, asset={asset})",
            "domain": {
                "query": _slot("str", value_class="literal", required=True),
                "tags": _slot("list[str]", value_class="literal", required=False),
                "active": _slot("bool", value_class="literal", required=False, default_value=False),
                "asset": _slot("str", value_class="external_asset", required=False),
            },
            "codomain": {"out": _slot("dict", value_class="data")},
            "effects": [],
            "mutation_type": "pure",
        }
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="Search Café Central with tags jazz, live and active open now",
        terms=[IntentTerm(id="n1", intent="search place", params={}, outputs=["res"])],
    )

    # Valid verbatim spans accepted
    binder_ok = SchemaGroundedBinder(
        generate_fn=lambda *_a, **_k: json.dumps(
            {
                "n1": {
                    "query": {"value": "Café Central", "span": "Café Central"},
                    "tags": {"value": ["jazz", "live"], "span": "jazz, live"},
                    "active": {"value": True, "span": "active open now"},
                    "asset": None,
                }
            }
        )
    )
    res_ok = binder_ok.bind(
        prog,
        {"n1": [CandidateMatch(morphism=m_op, morphism_id="SEARCH_PLACE", module="geo_mod", score=0.95, match_mode="dense")]},
    )
    p = res_ok.program.terms[0].params
    assert p["query"].value == "Café Central"
    assert p["tags"].value == ["jazz", "live"]
    assert p["active"].value is True

    # Fabricated span and fabricated external_asset rejected
    binder_bad = SchemaGroundedBinder(
        generate_fn=lambda *_a, **_k: json.dumps(
            {
                "n1": {
                    "query": {"value": "Invented Place", "span": "Invented Place"},
                    "tags": {"value": ["rock"], "span": "jazz"},
                    "active": None,
                    "asset": {"value": "secret.txt", "span": "secret.txt"},
                }
            }
        )
    )
    res_bad = binder_bad.bind(
        prog,
        {"n1": [CandidateMatch(morphism=m_op, morphism_id="SEARCH_PLACE", module="geo_mod", score=0.95, match_mode="dense")]},
    )
    p_bad = res_bad.program.terms[0].params
    assert "query" not in p_bad
    assert "asset" not in p_bad

    # Single unquoted number 0.2 bound to float slot cannot be double-spent as '0.2' into required str slot
    m_inoc = MorphismSpec.model_validate(
        {
            "morphism_id": "INOCULATE_TEST",
            "module_name": "bio_mod",
            "docstring": "Inoculate culture with strain name and inoculum density.",
            "code_template": "{out} = inoculate(strain={strain}, density_od={density_od})",
            "domain": {
                "strain": _slot("str", value_class="literal", required=True),
                "density_od": _slot("float", value_class="literal", required=False, default_value=0.1),
            },
            "codomain": {"out": _slot("str", value_class="data")},
            "effects": [],
            "mutation_type": "pure",
        }
    )
    prog_inoc = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="inoculate culture at density 0.2",
        terms=[IntentTerm(id="n1", intent="inoculate culture", params={}, outputs=["c1"])],
    )
    binder_inoc = SchemaGroundedBinder(
        generate_fn=lambda *_a, **_k: json.dumps({"n1": {"strain": "0.2", "density_od": 0.2}})
    )
    res_inoc = binder_inoc.bind(
        prog_inoc,
        {"n1": [CandidateMatch(morphism=m_inoc, morphism_id="INOCULATE_TEST", module="bio_mod", score=0.95, match_mode="dense")]},
    )
    p_inoc = res_inoc.program.terms[0].params
    assert "strain" not in p_inoc
    assert p_inoc["density_od"].value == 0.2


# ---------------------------------------------------------------------------
# 3. Split-Conformal Auto-Calibration
# ---------------------------------------------------------------------------


def _toy_morph(mid: str, mod: str, doc: str) -> MorphismSpec:
    return MorphismSpec.model_validate(
        {
            "morphism_id": mid,
            "module_name": mod,
            "docstring": doc,
            "code_template": f"{{out}} = {mid.lower()}({{x}})",
            "domain": {"x": _slot("float", value_class="data")},
            "codomain": {"out": _slot("float", value_class="data")},
            "effects": [],
            "mutation_type": "pure",
        }
    )


def test_auto_calibrate_conformal_separation_small_universe_and_cache_isolation() -> None:
    # Small (<5 non-core) universe skips cleanly
    small_ret = MorphismRetriever(
        [
            _toy_morph("CORE_ID", "python_core", "Identity helper."),
            _toy_morph("A_ONE", "alpha", "Alpha one"),
            _toy_morph("A_TWO", "alpha", "Alpha two"),
        ],
        embed_fn=lambda texts, **_kw: [[1.0, 0.0] for _ in texts],
    )
    assert small_ret.auto_calibrate_conformal(core_modules=("python_core",)) == {}

    morphs = [
        _toy_morph(f"MODA_ALPHA_OP_{i}", "moda", f"Compute alpha transform step {i} signal")
        for i in range(4)
    ] + [
        _toy_morph(f"MODB_BETA_OP_{i}", "modb", f"Filter beta packet frame {i} stream")
        for i in range(4)
    ]

    def _sep_embed(texts: List[str], **_kw: Any) -> List[List[float]]:
        vecs: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            is_a = ("moda" in tl) or ("alpha" in tl) or ("transform" in tl)
            is_b = ("modb" in tl) or ("beta" in tl) or ("packet" in tl)
            vecs.append([0.95 if is_a else 0.1, 0.95 if is_b else 0.1])
        return vecs

    def _const_embed(texts: List[str], **_kw: Any) -> List[List[float]]:
        return [[1.0, 0.0] for _ in texts]

    def _sep_rerank_batch(pairs: List[Any]) -> List[List[float]]:
        out: List[List[float]] = []
        for q, docs in pairs:
            ql = q.lower()
            q_a = ("moda" in ql) or ("alpha" in ql) or ("transform" in ql)
            row: List[float] = []
            for d in docs:
                dl = d.lower()
                d_a = ("moda" in dl) or ("alpha" in dl) or ("transform" in dl)
                row.append(0.88 if (q_a == d_a) else 0.22)
            out.append(row)
        return out

    ret_sep = MorphismRetriever(morphs, embed_fn=_sep_embed, rerank_batch_fn=_sep_rerank_batch)
    cal = ret_sep.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",))
    assert "tau_dense" in cal and 0.05 <= cal["tau_dense"] <= 0.95
    assert "tau_rerank" in cal and 0.05 <= cal["tau_rerank"] <= 0.95
    assert "tau_median" in cal and cal["tau_median"] >= cal["tau_rerank"]

    # Constant scorer skips degenerate calibration and is isolated by callable id in cache
    ret_const = MorphismRetriever(morphs, embed_fn=_const_embed)
    assert ret_const.auto_calibrate_conformal(alpha=0.05, core_modules=("python_core",)) == {}
    assert ret_const._conformal_dense_threshold is None


# ---------------------------------------------------------------------------
# 4. BidirectionalElaborator Typestate Preservation & ndarray <= Array Subtyping
# ---------------------------------------------------------------------------


def test_elaborator_preserves_gca_typestate_and_ndarray_subtyping() -> None:
    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    np_mod = _load_manifest(ROOT / "modules" / "numpy.json")
    mpl_mod = _load_manifest(ROOT / "modules" / "matplotlib.json")

    pipe_elab = StrataPipeline.from_modules([py_core, np_mod, mpl_mod], has_llm=False)
    assert pipe_elab.lattice.is_subtype("ndarray", "array")
    assert pipe_elab.lattice.is_subtype("ndarray", "Array")

    manifests = [ModuleManifest.model_validate(m) for m in (py_core, np_mod, mpl_mod)]
    morphs = [m for man in manifests for m in man.morphisms]
    sig_index = UniverseSignatureIndex.build(
        morphs,
        loaded_modules=[man.module for man in manifests],
    )
    elab = BidirectionalElaborator(
        universe_index=sig_index,
        coercion_graph=CoercionSubcategory((), pipe_elab.lattice),
        lattice=pipe_elab.lattice,
    )
    v_plt = elab.elaborate_and_verify(
        "```python\n"
        "import matplotlib.pyplot as plt\n"
        "ax = plt.gca()\n"
        "ax.plot([1, 2], [3, 4], label='series')\n"
        "ax.legend()\n"
        "result = ax\n"
        "```",
        target_var="result",
        allowed_modules={"python_core", "numpy", "matplotlib"},
        initial_env={},
    )
    assert v_plt.ok, f"plt.gca() elaboration failed: {v_plt.diagnostics}"

    v_arr = elab.elaborate_and_verify(
        "```python\n"
        "import numpy as np\n"
        "def f(x):\n"
        "    return np.asarray(x, dtype=float)\n"
        "```",
        function_name="f",
        function_params=["x"],
        initial_env={"x": "list"},
        expected_return_arity=1,
        expected_return_carriers=["array"],
        allowed_modules={"python_core", "numpy", "matplotlib"},
        is_function_body=True,
    )
    assert v_arr.ok, f"ndarray <= array return carrier check failed: {v_arr.diagnostics}"


# ---------------------------------------------------------------------------
# 5. Unified Two-Tier STRATA Certificates & Function Escalation
# ---------------------------------------------------------------------------


def test_unified_strata_certificate_tiers_and_function_escalation() -> None:
    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    qf_mod = _load_manifest(ROOT / "benchmarks" / "fixtures" / "heldout_quasarfleet" / "quasarfleet.json")

    def _bow(texts: List[str], **_kw: Any) -> List[List[float]]:
        vocab = ["open", "relay", "terminal", "stow", "quasarfleet", "beacon", "station", "power"]
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            vec = [1.0 if w in tl else 0.01 for w in vocab]
            out.append(vec)
        return out

    # J1 success emits CERTIFIED_SMC
    pipe_j1 = StrataPipeline.from_modules(
        [py_core, qf_mod],
        has_llm=True,
        embed_fn=_bow,
        enable_bidirectional_elaboration=True,
        generate_fn=lambda u, schema, sp, **_k: (
            json.dumps({"entailed": True, "mismatch_reason": ""})
            if isinstance(schema, dict) and "entailed" in (schema.get("properties") or {})
            else (
                json.dumps(
                    {
                        "assets": {},
                        "required_modules": ["quasarfleet"],
                        "terms": [
                            {
                                "id": "n1",
                                "kind": "call",
                                "intent": "open relay terminal",
                                "inputs": [],
                                "outputs": ["term"],
                                "params": {"station_id": "QF-1"},
                            },
                            {
                                "id": "n2",
                                "kind": "call",
                                "intent": "stow terminal",
                                "inputs": ["term"],
                                "outputs": ["done"],
                                "params": {},
                            },
                        ],
                        "deliverable": "done",
                    }
                )
                if schema is not None and "terms" in json.dumps(schema)
                else json.dumps({"n1": {"station_id": {"value": "QF-1", "span": "QF-1"}}})
            )
        ),
    )
    res_j1 = pipe_j1.run("open relay terminal 'QF-1' and stow terminal", execute=False)
    assert res_j1.ok
    assert res_j1.certificate_tier == "CERTIFIED_SMC"

    # Explicit open_assisted mode produces BOUNDARY_VERIFIED without Stage-1 regex heuristics
    np_mod = _load_manifest(ROOT / "modules" / "numpy.json")

    def _gen_j2(u: str, schema: Any = None, sp: str = "", **_k: Any) -> str:
        if schema is not None and "terms" in json.dumps(schema):
            raise AssertionError("open_assisted mode should skip Stage-1")
        return (
            "```python\n"
            "import numpy as np\n"
            "def scale_norm(arr, factor=2.0):\n"
            "    out = np.asarray(arr, dtype=float) * factor\n"
            "    return out\n"
            "```"
        )

    pipe_j2 = StrataPipeline.from_modules(
        [py_core, np_mod],
        has_llm=True,
        enable_bidirectional_elaboration=True,
        generate_fn=_gen_j2,
    )
    res_j2 = pipe_j2.run(
        "Write a Python function scale_norm(arr, factor=2.0) to scale a numeric array",
        function_name="scale_norm",
        function_params=["arr", "factor"],
        synthesis_mode="open_assisted",
        execute=False,
    )
    assert res_j2.ok
    assert res_j2.certificate_tier == "BOUNDARY_VERIFIED"

    # Refusal emits REFUSED
    res_ref = pipe_j2.run("plot a red square using nonexistent_xyz", execute=False)
    assert not res_ref.ok or res_ref.certificate_tier in {"REFUSED", "BOUNDARY_VERIFIED"}
    # On closed Profile O, OOD refuses with REFUSED
    pipe_o = StrataPipeline.from_modules(
        [py_core, qf_mod],
        has_llm=True,
        embed_fn=_bow,
        enable_bidirectional_elaboration=False,
        generate_fn=lambda *_a, **_k: json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [{"id": "n1", "kind": "call", "intent": "frobnicate quantum flux", "inputs": [], "outputs": ["r"], "params": {}}],
                "deliverable": "r",
            }
        ),
    )
    res_o_ref = pipe_o.run("frobnicate quantum flux", execute=False)
    assert not res_o_ref.ok and res_o_ref.certificate_tier == "REFUSED"


# ---------------------------------------------------------------------------
# 6. Held-Out Unseen SDKs Compile & End-to-End Profile 0 Audit
# ---------------------------------------------------------------------------


def test_heldout_quasarfleet_and_bioreactorx_e2e_profile0() -> None:
    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    for mod_set in ("quasarfleet_only", "bioreactorx_only", "bioreactorx_pandas"):
        paths = MODULE_SET_PATHS(ROOT, mod_set)
        assert all(p.exists() for p in paths), f"Missing manifest in {mod_set}: {paths}"

    qf_mod = _load_manifest(ROOT / "benchmarks" / "fixtures" / "heldout_quasarfleet" / "quasarfleet.json")
    bx_mod = _load_manifest(ROOT / "benchmarks" / "fixtures" / "heldout_bioreactorx" / "bioreactorx.json")

    qf_task = next(t for t in HELDOUT_UNSEEN_TASKS if t["id"] == "heldout_qf_explicit")
    bx_task = next(t for t in HELDOUT_UNSEEN_TASKS if t["id"] == "heldout_bx_explicit")
    bx_clarify = next(t for t in HELDOUT_UNSEEN_TASKS if t["id"] == "heldout_bx_missing_strain")

    pipe_qf = StrataPipeline.from_modules([py_core, qf_mod], has_llm=False)
    res_qf = pipe_qf.run(
        'term = quasarfleet::QUASARFLEET_OPEN_RELAY_TERMINAL(station_id="QF-ALPHA-7", power_budget_mw=320.0)\n'
        "gim = quasarfleet::QUASARFLEET_ALIGN_GIMBAL(terminal=$term, azimuth_deg=15.0, elevation_deg=52.0)\n"
        "lck = quasarfleet::QUASARFLEET_LOCK_BEACON(gimbal=$gim, wavelength_nm=1550.0)\n"
        'frm = quasarfleet::QUASARFLEET_MODULATE_TELEMETRY(lock=$lck, rate_mbps=200.0, coding="turbo")\n'
        "pkt = quasarfleet::QUASARFLEET_VERIFY_CHECKSUM(frame=$frm)\n"
        'exported = quasarfleet::QUASARFLEET_EXPORT_DOWNLINK(packet=$pkt, out_path=@"qf_alpha7.bin")\n'
        "quasarfleet::QUASARFLEET_STOW_TERMINAL(terminal=$term)",
        execute=False,
    )
    assert res_qf.ok, f"QuasarFleet Profile 0 failed: {res_qf.error}"
    assert res_qf.certificate_tier == "CERTIFIED_SMC"
    aud_qf = audit_sdk_code(res_qf.code, qf_task)
    assert aud_qf["spec_compliant"], f"QuasarFleet SDK audit failed: {aud_qf}"

    pipe_bx = StrataPipeline.from_modules([py_core, bx_mod], has_llm=False)
    res_bx = pipe_bx.run(
        'v0 = bioreactorx::BIOREACTORX_OPEN_VESSEL(batch_id="BIO-101", volume_l=75.0)\n'
        'c1 = bioreactorx::BIOREACTORX_INOCULATE_CULTURE(vessel=$v0, strain="K12-OPT", density_od=0.3)\n'
        "t2 = bioreactorx::BIOREACTORX_REGULATE_THERMAL_JACKET(culture=$c1, target_c=36.5)\n"
        'summ = bioreactorx::BIOREACTORX_HARVEST_SUMMARY(thermal_culture=$t2, mode="fed_batch")\n'
        'logged = bioreactorx::BIOREACTORX_EXPORT_BATCH_LOG(summary=$summ, out_path=@"bio_101.log")\n'
        "bioreactorx::BIOREACTORX_STERILIZE_VESSEL(vessel=$v0)",
        execute=False,
    )
    assert res_bx.ok, f"BioreactorX Profile 0 failed: {res_bx.error}"
    assert res_bx.certificate_tier == "CERTIFIED_SMC"
    aud_bx = audit_sdk_code(res_bx.code, bx_task)
    assert aud_bx["spec_compliant"], f"BioreactorX SDK audit failed: {aud_bx}"

    # Verify clarify expected handling in evaluator on underspecified held-out SDK task
    ev_ref = evaluate_task_response("Clarification needed: missing strain.", "", bx_clarify)
    assert ev_ref["status"] == "REFUSED_OK" and ev_ref["acceptable"] is True


# ---------------------------------------------------------------------------
# 7. Wave 1-4 Unified STRATA Upgrades (Escalation, Witness, Overloads, GraphRAG)
# ---------------------------------------------------------------------------


def test_wave1_open_context_direct_j2_and_schema_normalization() -> None:
    from frontends.neural_frontend import SLM_PROGRAM_JSON_SCHEMA, _TERM_JSON_SCHEMA, parse_slm_json_to_program_term
    from inference import _normalize_json_to_schema, _validate_json_schema

    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    np_mod = _load_manifest(ROOT / "modules" / "numpy.json")

    def _emb_fn(texts: List[str], **_kw: Any) -> List[List[float]]:
        vocab = ["mean", "array", "mean_arr", "compute", "average"]
        return [[1.0 if w in t.lower() else 0.05 for w in vocab] for t in texts]

    # 1. Open-context tasks (function_name OR initial_env/target_var) route directly to Tier 2 (BOUNDARY_VERIFIED)
    # in Profile E `auto` mode, while judgment1_only and closed-world prompts run Tier 1 (CERTIFIED_SMC).
    seen_schemas: List[Any] = []

    def _gen_fn(u: str, schema: Any = None, sp: str = "", **_k: Any) -> str:
        seen_schemas.append(schema)
        if schema is not None and "terms" in json.dumps(schema):
            return json.dumps(
                {
                    "assets": {},
                    "required_modules": ["numpy"],
                    "terms": [
                        {
                            "id": "n1",
                            "kind": "call",
                            "intent": "compute mean of array",
                            "inputs": ["x"],
                            "outputs": ["r1"],
                            "params": {},
                        }
                    ],
                    "deliverable": "r1",
                }
            )
        return (
            "```python\n"
            "import numpy as np\n"
            "def f(x):\n"
            "    return float(np.mean(x))\n"
            "```"
        )

    pipe_j2 = StrataPipeline.from_modules(
        [py_core, np_mod],
        has_llm=True,
        embed_fn=_emb_fn,
        enable_bidirectional_elaboration=True,
        generate_fn=_gen_fn,
    )
    res_j2 = pipe_j2.run(
        "Compute the arithmetic mean",
        initial_env={"x": "ndarray"},
        function_name="f",
        function_params=["x"],
        expected_return_carriers=["float"],
        is_function_body=True,
        execute=False,
    )
    assert res_j2.ok and res_j2.certificate_tier == "BOUNDARY_VERIFIED"
    assert not any(sc is not None and "terms" in json.dumps(sc) for sc in seen_schemas)

    seen_schemas.clear()
    res_open_var = StrataPipeline.from_modules(
        [py_core, np_mod],
        has_llm=True,
        embed_fn=_emb_fn,
        enable_bidirectional_elaboration=True,
        generate_fn=lambda *_a, **_k: "```python\nimport numpy as np\nresult = np.mean(a)\n```",
    ).run("compute mean of a", initial_env={"a": "ndarray"}, target_var="result", execute=False)
    assert res_open_var.ok and res_open_var.certificate_tier == "BOUNDARY_VERIFIED"

    # judgment1_only still runs Stage-1 J1 even on open-context function tasks
    seen_schemas.clear()
    pipe_j1_only = StrataPipeline.from_modules(
        [py_core, np_mod],
        has_llm=True,
        embed_fn=_emb_fn,
        enable_bidirectional_elaboration=True,
        generate_fn=_gen_fn,
    )
    res_j1 = pipe_j1_only.run(
        "Compute the arithmetic mean",
        initial_env={"x": "ndarray"},
        function_name="f",
        function_params=["x"],
        synthesis_mode="judgment1_only",
        is_function_body=True,
        execute=False,
    )
    assert any(sc is not None and "terms" in json.dumps(sc) for sc in seen_schemas)
    assert res_j1.certificate_tier == "CERTIFIED_SMC" or not res_j1.ok

    # 2. Control term loop/branch validation + single-dict & null-field normalization under anyOf _TERM_JSON_SCHEMA
    assert not _validate_json_schema(
        {"id": "n1", "kind": "loop", "intent": "iterate items", "condition": None, "body": []},
        _TERM_JSON_SCHEMA,
    )
    assert _validate_json_schema(
        {"id": "n1", "kind": "loop", "intent": "iterate items", "condition": "x > 0", "body": [{"id": "n1_b1", "intent": "step"}]},
        _TERM_JSON_SCHEMA,
    )
    norm_single = _normalize_json_to_schema(
        {
            "assets": {},
            "required_modules": [],
            "terms": {"id": "n1", "kind": "call", "intent": "compute", "condition": None, "body": []},
            "deliverable": "r1",
            "ambiguities": [],
        },
        SLM_PROGRAM_JSON_SCHEMA,
    )
    assert isinstance(norm_single.get("terms"), list) and len(norm_single["terms"]) == 1
    assert _validate_json_schema(norm_single, SLM_PROGRAM_JSON_SCHEMA)

    bad_loop_res = parse_slm_json_to_program_term(
        json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [
                    {
                        "id": "n1",
                        "kind": "loop",
                        "intent": "iterate items",
                        "condition": None,
                        "body": [],
                    }
                ],
            }
        ),
        "iterate over items",
    )
    assert not bad_loop_res.ok and "condition" in (bad_loop_res.error or "").lower() and "body" in (bad_loop_res.error or "").lower()


def test_wave2_witness_confinement_guards_fit_typestate_and_manifest_apis() -> None:
    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    np_mod = _load_manifest(ROOT / "modules" / "numpy.json")
    pd_mod = _load_manifest(ROOT / "modules" / "pandas.json")
    mpl_mod = _load_manifest(ROOT / "modules" / "matplotlib.json")
    sk_mod = _load_manifest(ROOT / "modules" / "sklearn.json")

    pipe_con = StrataPipeline.from_modules(
        [py_core],
        has_llm=False,
        sandbox_exec_fn=lambda *_a, **_k: {
            "success": False,
            "extrinsic": True,
            "error": "SecurityViolation: Sandbox read access denied for /path/to/data.csv",
        },
    )
    w_ok_sec, w_msg_sec = pipe_con._run_public_witness("def f():\n    pass\n", ("", "f()"))
    assert w_ok_sec and w_msg_sec == "WITNESS_INAPPLICABLE"

    # Wrapped ValueError originating from sandbox security policy still returns WITNESS_INAPPLICABLE
    pipe_wrapped_net = StrataPipeline.from_modules(
        [py_core],
        has_llm=False,
        sandbox_exec_fn=lambda *_a, **_k: {
            "success": False,
            "error": "ValueError: An error occurred: <urlopen error Network socket creation is prohibited in the sandbox>",
            "error_kind": "security",
            "exception_meta": {
                "type_name": "ValueError",
                "mro": ["ValueError", "Exception", "BaseException"],
                "origin_frame": "harness",
                "ast_node_kind": None,
                "is_security_policy": True,
                "errno": None,
            },
        },
    )
    w_ok_net, w_msg_net = pipe_wrapped_net._run_public_witness("def f():\n    pass\n", ("", "f()"))
    assert w_ok_net and w_msg_net == "WITNESS_INAPPLICABLE"

    pipe_fnf = StrataPipeline.from_modules(
        [py_core],
        has_llm=False,
        sandbox_exec_fn=lambda *_a, **_k: {
            "success": False,
            "error": "FileNotFoundError: [Errno 2] No such file or directory: '/missing.csv'",
        },
    )
    w_ok_fnf, w_msg_fnf = pipe_fnf._run_public_witness("def f():\n    pass\n", ("", "f()"))
    assert w_ok_fnf and w_msg_fnf == "WITNESS_INAPPLICABLE"

    pipe_bug = StrataPipeline.from_modules(
        [py_core],
        has_llm=False,
        sandbox_exec_fn=lambda *_a, **_k: {
            "success": False,
            "error": "AssertionError: expected 4, got 2",
        },
    )
    w_ok_bug, _ = pipe_bug._run_public_witness("def f():\n    pass\n", ("", "f()"))
    assert not w_ok_bug

    pipe_elab = StrataPipeline.from_modules(
        [py_core, np_mod, pd_mod, mpl_mod, sk_mod],
        has_llm=True,
        enable_bidirectional_elaboration=True,
        generate_fn=lambda *_a, **_k: "",
    )
    elab = BidirectionalElaborator(
        pipe_elab._ensure_signature_index(),
        pipe_elab.coercion_graph,
        pipe_elab.lattice,
        unit_algebra=pipe_elab.unit_algebra,
        retriever=pipe_elab.retriever,
    )

    # Pure structural early-exit guard string return + Figure main return & Union return carrier check + GroupBy/set_rticks/marker
    code_guard = (
        "```python\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "def task_func(df, flag):\n"
        "    if flag:\n"
        "        return 'Invalid input'\n"
        "    grp = df.groupby('a').size()\n"
        "    fig, axes = plt.subplots(2, 2)\n"
        "    axes.flat[0].scatter([1, 2], [3, 4], marker='*')\n"
        "    axes.flat[0].set_rticks([1, 2])\n"
        "    axes.flat[0].xaxis.set_tick_params(labelsize=10.0)\n"
        "    return fig\n"
        "```"
    )
    v_guard = elab.elaborate_and_verify(
        code_guard,
        function_name="task_func",
        function_params=["df", "flag"],
        initial_env={"df": "DataFrame", "flag": "bool"},
        expected_return_arity=1,
        expected_return_carriers=["Figure"],
        allowed_modules={"python_core", "numpy", "pandas", "matplotlib"},
        is_function_body=True,
    )
    assert v_guard.ok, f"Structural guard + GroupBy + subplots(2,2) + marker='*' + set_rticks failed: {v_guard.diagnostics}"

    v_union = elab.elaborate_and_verify(
        code_guard,
        function_name="task_func",
        function_params=["df", "flag"],
        initial_env={"df": "DataFrame", "flag": "bool"},
        expected_return_arity=1,
        expected_return_carriers=["Figure | str"],
        allowed_modules={"python_core", "numpy", "pandas", "matplotlib"},
        is_function_body=True,
    )
    assert v_union.ok, f"Union return carrier failed: {v_union.diagnostics}"

    # .fit() typestate propagation + ndarray.sum() + np.random.choice(colors) -> str
    v_fit = elab.elaborate_and_verify(
        "```python\n"
        "import numpy as np\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "def f(X_tr, y_tr, X_te):\n"
        "    clf = LogisticRegression()\n"
        "    clf.fit(X_tr, y_tr)\n"
        "    preds = clf.predict(X_te)\n"
        "    return preds\n"
        "```",
        function_name="f",
        function_params=["X_tr", "y_tr", "X_te"],
        initial_env={"X_tr": "ndarray", "y_tr": "ndarray", "X_te": "ndarray"},
        allowed_modules={"python_core", "numpy", "sklearn"},
        is_function_body=True,
    )
    assert v_fit.ok, f"Estimator fit->predict typestate propagation failed: {v_fit.diagnostics}"

    v_flat = elab.elaborate_and_verify(
        "```python\n"
        "from sklearn.preprocessing import MinMaxScaler\n"
        "def f(X):\n"
        "    scaler = MinMaxScaler()\n"
        "    scaled = scaler.fit_transform(X)\n"
        "    return scaled.flatten()\n"
        "```",
        function_name="f",
        function_params=["X"],
        initial_env={"X": "ndarray"},
        allowed_modules={"python_core", "numpy", "sklearn"},
        is_function_body=True,
    )
    assert v_flat.ok, f"MinMaxScaler.fit_transform -> ndarray.flatten() failed: {v_flat.diagnostics}"

    v_choice = elab.elaborate_and_verify(
        "```python\n"
        "import numpy as np\n"
        "def f(a):\n"
        "    s = a.sum()\n"
        "    colors = ['blue', 'green']\n"
        "    picked = np.random.choice(colors)\n"
        "    return picked\n"
        "```",
        function_name="f",
        function_params=["a"],
        initial_env={"a": "ndarray"},
        expected_return_arity=1,
        expected_return_carriers=["str"],
        allowed_modules={"python_core", "numpy"},
        is_function_body=True,
    )
    assert v_choice.ok, f"ndarray.sum() + parametric np.random.choice -> str failed: {v_choice.diagnostics}"


def test_wave3_wave4_synthetic_fixtures_and_categorical_type_feasibility() -> None:
    from coercion_graph import CarrierLattice
    from morphism_retriever import MorphismRetriever, _allows_synthetic_fixture
    from schema import CoercionSpec, MorphismSpec, SlotSpec
    from intent_ir import IntentTerm, ProgramTerm, TermArg

    sk_mod = _load_manifest(ROOT / "modules" / "sklearn.json")
    iris_m = next(m for m in sk_mod["morphisms"] if m["morphism_id"] == "sklearn.datasets.load_iris")
    iris_spec = MorphismSpec(**iris_m)
    assert iris_spec.is_synthetic_fixture is True
    assert not _allows_synthetic_fixture(iris_spec, "load dataset and train a machine learning model to predict target")
    assert _allows_synthetic_fixture(iris_spec, "load iris dataset and train a classifier")
    assert _allows_synthetic_fixture(iris_spec, "from sklearn.datasets import load_iris")

    # Categorical DAG-wide type_feasible (Hom_C_coerce): SQLiteConnection makes READ_TABLE_SQL feasible and
    # READ_TABLE_JSON infeasible, while a lossless Table -> Matrix coercion preserves Matrix consumers!
    sql_connect = MorphismSpec(
        morphism_id="SQL_CONNECT",
        module_name="db",
        docstring="open connection to database file",
        code_template="{conn} = sql_connect({path})",
        domain={"path": SlotSpec(carrier="FilePath", value_class="external_asset", required=True)},
        codomain={"conn": SlotSpec(carrier="DBConn", value_class="data")},
        primary_codomain_slot="conn",
    )
    table_to_mat = MorphismSpec(
        morphism_id="TABLE_TO_MAT",
        module_name="tab",
        docstring="coerce table to numeric matrix",
        code_template="{mat} = to_mat({df})",
        domain={"df": SlotSpec(carrier="Table", value_class="data", required=True)},
        codomain={"mat": SlotSpec(carrier="Matrix", value_class="data")},
        primary_domain_slot="df",
        primary_codomain_slot="mat",
        coercion_spec=CoercionSpec(is_coercion=True, lossy=False),
    )
    read_json = MorphismSpec(
        morphism_id="READ_TABLE_JSON",
        module_name="tab",
        docstring="read table into dataframe from file",
        code_template="{df} = read_json({path})",
        domain={"path": SlotSpec(carrier="FilePath", value_class="external_asset", required=True)},
        codomain={"df": SlotSpec(carrier="Table", value_class="data")},
        primary_codomain_slot="df",
    )
    read_sql = MorphismSpec(
        morphism_id="READ_TABLE_SQL",
        module_name="tab",
        docstring="read table into dataframe from database connection",
        code_template="{df} = read_sql({query}, {conn})",
        domain={
            "query": SlotSpec(carrier="str", value_class="literal", required=True),
            "conn": SlotSpec(carrier="DBConn", value_class="data", required=True),
        },
        codomain={"df": SlotSpec(carrier="Table", value_class="data")},
        primary_codomain_slot="df",
    )
    fit_mat = MorphismSpec(
        morphism_id="FIT_MAT",
        module_name="ml",
        docstring="fit model on matrix",
        code_template="{res} = fit_mat({x})",
        domain={"x": SlotSpec(carrier="Matrix", value_class="data", required=True)},
        codomain={"res": SlotSpec(carrier="Model", value_class="data")},
        primary_domain_slot="x",
        primary_codomain_slot="res",
    )

    def _embed_fn(texts: List[str], **_kw: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            if "open connection" in tl or "sql_connect" in tl:
                out.append([1.0, 0.0, 0.0, 0.0])
            elif "coerce table" in tl or "table_to_mat" in tl:
                out.append([0.0, 0.0, 1.0, 0.0])
            elif "read_table_json" in tl or "read table into dataframe from file" in tl:
                out.append([0.0, 0.90, 0.43, 0.0])
            elif "read_table_sql" in tl or "read table into dataframe from database connection" in tl:
                out.append([0.0, 0.72, 0.69, 0.0])
            elif "read table" in tl:
                out.append([0.0, 0.90, 0.43, 0.0])
            elif "fit model" in tl or "fit_mat" in tl:
                out.append([0.0, 0.0, 0.0, 1.0])
            else:
                out.append([0.3, 0.3, 0.3, 0.1])
        return out

    lattice = CarrierLattice(type_parents={"dbconn": {"object"}, "table": {"object"}, "matrix": {"object"}, "model": {"object"}})
    ret = MorphismRetriever(
        [sql_connect, table_to_mat, read_json, read_sql, fit_mat],
        embed_fn=_embed_fn,
        lattice=lattice,
        ood_dense_threshold=0.25,
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt='connect to "metrics.db", read table, and fit model',
        assets={"db": TermArg(value="metrics.db", value_class="external_asset", provenance="prompt")},
        terms=[
            IntentTerm(id="n1", kind="call", intent="open connection", inputs=["db"], outputs=["conn"]),
            IntentTerm(
                id="n2",
                kind="call",
                intent="read table",
                inputs=["conn"],
                outputs=["df"],
                params={"query": TermArg(value="SELECT * FROM m", value_class="literal", provenance="prompt")},
            ),
            IntentTerm(id="n3", kind="call", intent="fit model", inputs=["df"], outputs=["mdl"]),
        ],
    )
    diag = ret.retrieve_program_with_diagnostics(prog, top_k=3)
    assert diag.candidates_by_term["n2"][0].morphism_id == "READ_TABLE_SQL"
    # Even though n2 outputs Table and fit_mat expects Matrix, 1-hop lossless coercion makes fit_mat feasible
    assert diag.candidates_by_term["n3"][0].morphism_id == "FIT_MAT"


def test_v9_entry_term_feasibility_and_introspector_neutrality() -> None:
    from coercion_graph import CarrierLattice
    from introspector import introspect_python_target
    from morphism_retriever import MorphismRetriever
    from schema import MorphismSpec, SlotSpec
    from intent_ir import IntentTerm, ProgramTerm, TermArg

    getattr_like = MorphismSpec(
        morphism_id="GET_ATTR_OBJ",
        module_name="corex",
        docstring="get attribute on object",
        code_template="{res} = getattr({obj}, {attr})",
        domain={
            "obj": SlotSpec(carrier="object", value_class="data", required=True),
            "attr": SlotSpec(carrier="str", value_class="literal", required=True),
        },
        codomain={"res": SlotSpec(carrier="any", value_class="data")},
        primary_domain_slot="obj",
        primary_codomain_slot="res",
    )
    producer = MorphismSpec(
        morphism_id="CREATE_SESSION",
        module_name="corex",
        docstring="create session handle without prior data inputs",
        code_template="{sess} = create_session({name})",
        domain={"name": SlotSpec(carrier="str", value_class="literal", required=True)},
        codomain={"sess": SlotSpec(carrier="Session", value_class="data")},
        primary_domain_slot="name",
        primary_codomain_slot="sess",
    )

    def _emb(texts: List[str], **_kw: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            if "get_attr_obj" in tl or "getattr" in tl:
                out.append([1.0, 0.1])
            else:
                out.append([0.8, 0.6])
        return out

    lattice = CarrierLattice(type_parents={"session": {"object"}})
    ret = MorphismRetriever(
        [getattr_like, producer],
        embed_fn=_emb,
        lattice=lattice,
        ood_dense_threshold=0.25,
    )
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="start a session 's1'",
        terms=[
            IntentTerm(
                id="n1",
                kind="call",
                intent="getattr get session",
                inputs=[],
                outputs=["s"],
                params={"name": TermArg(value="s1", value_class="literal", provenance="prompt")},
            )
        ],
    )
    diag = ret.retrieve_program_with_diagnostics(prog, top_k=2, initial_env_carriers=(), unit_prereq_carriers=())
    assert [c.morphism_id for c in diag.candidates_by_term["n1"]] == ["CREATE_SESSION"]

    gen_no_skip = introspect_python_target("json", ["dumps"], max_optional_params=2)
    assert len(gen_no_skip) == 1 and "skipkeys" in gen_no_skip[0]["domain"]
    gen_custom_skip = introspect_python_target("json", ["dumps"], max_optional_params=2, skip_kwargs=["skipkeys"])
    assert len(gen_custom_skip) == 1 and "skipkeys" not in gen_custom_skip[0]["domain"]


def test_v9_type_directed_witness_synthesis_and_cegis_monotonicity() -> None:
    from witness_synthesizer import synthesize_type_directed_witness
    from schema import MorphismSpec, SlotSpec

    w_core = synthesize_type_directed_witness(
        function_name="fn_core",
        function_params=["n", "tags"],
        initial_env={"n": "int", "tags": "list[str]"},
        expected_return_arity=2,
    )
    assert w_core is not None
    setup_c, post_c = w_core
    assert "_strata_res = fn_core(1, ['a', 'a'])" in post_c
    assert "len(_strata_res) == 2" in post_c

    widget_maker = MorphismSpec(
        morphism_id="WIDGET_MAKE",
        module_name="widgets",
        docstring="construct a widget",
        code_template="{w} = widgets.make_widget({label})",
        dependencies=["import widgets"],
        domain={"label": SlotSpec(carrier="str", value_class="literal", required=True, default_value="w0")},
        codomain={"w": SlotSpec(carrier="Widget", value_class="data")},
        primary_domain_slot="label",
        primary_codomain_slot="w",
    )
    w_univ = synthesize_type_directed_witness(
        function_name="fn_widget",
        function_params=["w"],
        initial_env={"w": "Widget"},
        morphisms=[widget_maker],
    )
    assert w_univ is not None
    setup_u, post_u = w_univ
    assert "import widgets" in setup_u and "make_widget('w0')" in setup_u and "fn_widget(_w_arg_1)" in post_u

    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    pipe_sb = StrataPipeline.from_modules(
        [py_core],
        has_llm=False,
        sandbox_exec_fn=lambda *_a, **_k: {"success": False, "error": "ValueError: empty schema column"},
    )
    ok_syn, msg_syn = pipe_sb._run_public_witness("def f(x):\n    return x\n", ("", "f(1)"), is_synthetic_witness=True)
    assert ok_syn and msg_syn == "WITNESS_INAPPLICABLE"
    ok_pub, _ = pipe_sb._run_public_witness("def f(x):\n    return x\n", ("", "f(1)"), is_synthetic_witness=False)
    assert not ok_pub

    calls: List[str] = []

    def _gen_attr_repair(user_msg: str, schema: Any, sys_prompt: str, **_kw: Any) -> str:
        calls.append(user_msg)
        if len(calls) == 1:
            return "```python\ndef f(x):\n    return x.upper()\n```"
        return "```python\ndef f(x):\n    return x\n```"

    pipe_rep = StrataPipeline.from_modules(
        [py_core],
        has_llm=True,
        enable_bidirectional_elaboration=True,
        max_elaboration_repairs=1,
        generate_fn=_gen_attr_repair,
        sandbox_exec_fn=lambda src, **_k: (
            {"success": False, "error": "AttributeError: 'int' object has no attribute 'upper'"}
            if ".upper()" in src
            else {"success": True, "error": ""}
        ),
    )
    res_rep = pipe_rep.run(
        "return x cleanly",
        initial_env={"x": "int"},
        function_name="f",
        function_params=["x"],
        is_function_body=True,
        execute=False,
    )
    assert res_rep.ok and res_rep.certificate_tier == "BOUNDARY_VERIFIED"
    assert len(calls) == 2 and "AttributeError" in calls[1]


def test_v9_roboguard_safety_fsm_lifecycle_and_refusal() -> None:
    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    rg_mod = _load_manifest(ROOT / "benchmarks" / "fixtures" / "heldout_roboguard" / "roboguard.json")
    pipe = StrataPipeline.from_modules([py_core, rg_mod], has_llm=False)

    good = pipe.run(
        'ctrl = roboguard::ROBOGUARD_INIT_CONTROLLER(controller_id="CELL-1", max_torque_nm=30.0); '
        'tok = roboguard::ROBOGUARD_VERIFY_INTERLOCK(controller=$ctrl, clearance_mm=20.0, safety_token="TOK-1"); '
        'plan = roboguard::ROBOGUARD_ARM_TRAJECTORY(interlock=$tok, waypoint_tag="WP-1", torque_nm=18.0); '
        'rcpt = roboguard::ROBOGUARD_EXECUTE_MOTION(plan=$plan); '
        'out_p = roboguard::ROBOGUARD_LOG_AUDIT_TRAIL(receipt=$rcpt, log_path=@"rg_audit.log"); '
        'roboguard::ROBOGUARD_RELEASE_CONTROLLER(controller=$ctrl); '
        'return $out_p'
    )
    assert good.ok and good.certificate_tier == "CERTIFIED_SMC", good.error

    over_torque = pipe.run(
        'ctrl = roboguard::ROBOGUARD_INIT_CONTROLLER(controller_id="CELL-1", max_torque_nm=95.0); '
        'roboguard::ROBOGUARD_RELEASE_CONTROLLER(controller=$ctrl)'
    )
    assert not over_torque.ok and over_torque.refusal_kind == "REFINEMENT_VIOLATION", (over_torque.refusal_kind, over_torque.error)

    unreleased = pipe.run(
        'ctrl = roboguard::ROBOGUARD_INIT_CONTROLLER(controller_id="CELL-1", max_torque_nm=20.0); '
        'tok = roboguard::ROBOGUARD_VERIFY_INTERLOCK(controller=$ctrl, clearance_mm=20.0, safety_token="TOK-1"); '
        'return $tok'
    )
    assert not unreleased.ok and unreleased.refusal_kind == "UNCLOSED_RESOURCE", (unreleased.refusal_kind, unreleased.error)


def test_v9_mdl_costs_relational_refinements_and_viterbi_dag_opt() -> None:
    import math
    from coercion_graph import CarrierLattice, CoercionSubcategory
    from intent_ir import IntentTerm, ProgramTerm
    from morphism_retriever import CandidateMatch, MorphismRetriever
    from schema import CoercionSpec, MorphismSpec, SlotSpec
    from type_system import REFINEMENT_SAT, REFINEMENT_UNSAT, RefinementAlgebra

    # 1. Exact Shannon MDL edge costs (branching degree nat-cost)
    lat = CarrierLattice(type_parents={"a": {"object"}, "b": {"object"}, "c": {"object"}})
    c1 = MorphismSpec(
        morphism_id="A_TO_B",
        module_name="corex",
        docstring="coerce a to b",
        code_template="{y} = b({x})",
        domain={"x": SlotSpec(carrier="A", value_class="data", required=True)},
        codomain={"y": SlotSpec(carrier="B", value_class="data")},
        primary_domain_slot="x",
        primary_codomain_slot="y",
        coercion_spec=CoercionSpec(is_coercion=True, lossy=False),
    )
    c2 = MorphismSpec(
        morphism_id="A_TO_C",
        module_name="corex",
        docstring="coerce a to c",
        code_template="{y} = c({x})",
        domain={"x": SlotSpec(carrier="A", value_class="data", required=True)},
        codomain={"y": SlotSpec(carrier="C", value_class="data")},
        primary_domain_slot="x",
        primary_codomain_slot="y",
        coercion_spec=CoercionSpec(is_coercion=True, lossy=False),
    )
    subcat = CoercionSubcategory.build([c1, c2], lat)
    expected_mdl = round(math.log(3.0) + math.log(2.0), 6)
    assert len(subcat.edges) == 2 and all(e.cost == expected_mdl for e in subcat.edges)

    # 2. Exact rational relational cross-slot refinements (RefinementAlgebra + pipeline lowering)
    alg_lo = RefinementAlgebra.from_invariants(["lt:@high", "sum_lte:@high:1.0"])
    assert "lt:@high" in alg_lo.relational_predicates and "sum_lte:@high:1" in alg_lo.relational_predicates
    assert not alg_lo.unknown_predicates
    st_ok, _ = RefinementAlgebra.evaluate_relational_invariants(
        {"low": ["lt:@high", "sum_lte:@high:1.0"]}, {"low": 0.2, "high": 0.8}
    )
    assert st_ok == REFINEMENT_SAT
    st_bad, reason_bad = RefinementAlgebra.evaluate_relational_invariants(
        {"low": ["lt:@high", "sum_lte:@high:1.0"]}, {"low": 0.7, "high": 0.5}
    )
    assert st_bad == REFINEMENT_UNSAT and "low" in (reason_bad or "")

    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    rel_morph = MorphismSpec(
        morphism_id="SPLIT_BOUNDED",
        module_name="corex",
        docstring="bounded split",
        code_template="{out} = ({train_size}, {test_size})",
        domain={
            "train_size": SlotSpec(carrier="float", value_class="literal", required=True, invariants=["gt:0", "sum_lte:@test_size:1.0"]),
            "test_size": SlotSpec(carrier="float", value_class="literal", required=True, invariants=["gt:0"]),
        },
        codomain={"out": SlotSpec(carrier="tuple", value_class="data")},
        primary_codomain_slot="out",
    )
    pipe_rel = StrataPipeline.from_modules(
        [
            py_core,
            {"module": "corex", "is_core": False, "imports": ["python_core"], "types": {}, "typestates": {"module": "corex", "states": []}, "morphisms": [rel_morph.model_dump()]},
        ],
        has_llm=False,
    )
    bad_rel = pipe_rel.run("res = corex::SPLIT_BOUNDED(train_size=0.7, test_size=0.4)")
    assert not bad_rel.ok and bad_rel.refusal_kind == "REFINEMENT_VIOLATION"
    good_rel = pipe_rel.run("res = corex::SPLIT_BOUNDED(train_size=0.6, test_size=0.4)")
    assert good_rel.ok and good_rel.certificate_tier == "CERTIFIED_SMC"

    # 3. Global Joint Min-Sum / Viterbi DAG optimization promotes compatible #2 candidate over broken #1 candidate
    p_bad = MorphismSpec(
        morphism_id="PROD_IMAGE",
        module_name="corex",
        docstring="produce image",
        code_template="{y} = img()",
        domain={},
        codomain={"y": SlotSpec(carrier="Img", value_class="data")},
        primary_codomain_slot="y",
    )
    p_good = MorphismSpec(
        morphism_id="PROD_TABLE",
        module_name="corex",
        docstring="produce table",
        code_template="{y} = tbl()",
        domain={},
        codomain={"y": SlotSpec(carrier="Tbl", value_class="data")},
        primary_codomain_slot="y",
    )
    cons_tbl = MorphismSpec(
        morphism_id="CONSUME_TABLE",
        module_name="corex",
        docstring="consume table",
        code_template="{z} = sum_tbl({x})",
        domain={"x": SlotSpec(carrier="Tbl", value_class="data", required=True)},
        codomain={"z": SlotSpec(carrier="int", value_class="data")},
        primary_domain_slot="x",
        primary_codomain_slot="z",
    )
    vit_lat = CarrierLattice(type_parents={"img": {"object"}, "tbl": {"object"}})
    vit_ret = MorphismRetriever([p_bad, p_good, cons_tbl], lattice=vit_lat)
    vit_prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="load and sum table",
        terms=[
            IntentTerm(id="n1", kind="call", intent="load source", inputs=[], outputs=["buf"]),
            IntentTerm(id="n2", kind="call", intent="sum table", inputs=["buf"], outputs=["ans"]),
        ],
    )
    reranked = vit_ret._joint_dag_type_consistent_rerank(
        vit_prog,
        {
            "n1": [
                CandidateMatch(morphism=p_bad, morphism_id="PROD_IMAGE", module="corex", score=0.95, match_mode="dense"),
                CandidateMatch(morphism=p_good, morphism_id="PROD_TABLE", module="corex", score=0.78, match_mode="dense"),
            ],
            "n2": [
                CandidateMatch(morphism=cons_tbl, morphism_id="CONSUME_TABLE", module="corex", score=0.90, match_mode="dense"),
            ],
        },
    )
    assert reranked["n1"][0].morphism_id == "PROD_TABLE"

    # 4. Parameter-free RRF suggest_for_symbol returns valid matches without magic linear coefficients
    sugg_r = vit_ret.suggest_for_symbol("consume table", top_k=2)
    assert sugg_r and sugg_r[0].morphism_id == "CONSUME_TABLE"


def test_option_a_property_algebra_effect_grades_drivers_and_skeleton() -> None:
    from drivers import ExternalCommandDriver, get_language_driver
    from schema import EffectGrade, PropertyLawSpec, SlotSpec, morphism_effect_grade
    from type_system import PropertyAlgebra

    # (a) Axis-2 PropertyAlgebra across all 4 domain-neutral laws
    prop_schema = {
        "mutability": PropertyLawSpec(law="discrete_eq"),
        "dims": PropertyLawSpec(law="indexed_product"),
        "traits": PropertyLawSpec(law="superset_of"),
        "alignment": PropertyLawSpec(law="poset_order", order="ge"),
    }
    prod = {"mutability": "shared", "dims": [480, 640, 3], "traits": ["Clone", "Copy", "Send"], "alignment": 16}
    cons_ok = {"mutability": "shared", "dims": ["H", "W", 3], "traits": ["Clone", "Send"], "alignment": 8}
    cons_bad_mut = {"mutability": "mut", "traits": ["Clone"]}
    cons_bad_trait = {"traits": ["Sync"]}
    cons_bad_align = {"alignment": 32}
    assert PropertyAlgebra.unify_properties(prod, cons_ok, prop_schema, None) is True
    assert PropertyAlgebra.unify_properties(prod, cons_bad_mut, prop_schema, None) is False
    assert PropertyAlgebra.unify_properties(prod, cons_bad_trait, prop_schema, None) is False
    assert PropertyAlgebra.unify_properties(prod, cons_bad_align, prop_schema, None) is False
    assert PropertyAlgebra.join_properties(
        prod, {"mutability": "shared", "dims": [240, 320, 3], "traits": ["Clone"], "alignment": 4}, prop_schema
    ) == {
        "mutability": "shared",
        "dims": (None, None, 3),
        "traits": ("Clone",),
        "alignment": 4,
    }

    # (b) Axis-5 4-grade EffectGrade semilattice governs prerequisite safety
    lat_eff = CarrierLattice(
        type_parents={"Handle": {"any"}, "Seed": {"any"}},
        effect_grades={"custom_alloc": "alloc", "custom_io": "external_io"},
    )
    m_pure = MorphismSpec(
        morphism_id="MK_PURE",
        module_name="demo",
        docstring="pure transition edge",
        code_template="{h} = mk_pure({s})",
        domain={"s": SlotSpec(carrier="Seed", value_class="data", required=True)},
        codomain={"h": SlotSpec(carrier="Handle", value_class="data")},
        primary_domain_slot="s",
        primary_codomain_slot="h",
        prerequisite_safe=True,
        effects=[],
    )
    m_alloc = MorphismSpec(
        morphism_id="MK_ALLOC",
        module_name="demo",
        docstring="allocating constructor",
        code_template="{h} = mk_alloc()",
        domain={},
        codomain={"h": SlotSpec(carrier="Handle", value_class="data")},
        primary_codomain_slot="h",
        effects=["custom_alloc"],
    )
    m_io = MorphismSpec(
        morphism_id="MK_IO",
        module_name="demo",
        docstring="external network/disk initializer",
        code_template="{h} = mk_io()",
        domain={},
        codomain={"h": SlotSpec(carrier="Handle", value_class="data")},
        primary_codomain_slot="h",
        effects=["custom_io"],
    )
    m_io_edge = MorphismSpec(
        morphism_id="MK_IO_EDGE",
        module_name="demo",
        docstring="external IO transition edge",
        code_template="{h} = mk_io_edge({s})",
        domain={"s": SlotSpec(carrier="Seed", value_class="data", required=True)},
        codomain={"h": SlotSpec(carrier="Handle", value_class="data")},
        primary_domain_slot="s",
        primary_codomain_slot="h",
        prerequisite_safe=True,
        effects=["custom_io"],
    )
    assert morphism_effect_grade(m_pure, lat_eff.effect_grades) == EffectGrade.PURE
    assert morphism_effect_grade(m_alloc, lat_eff.effect_grades) == EffectGrade.ALLOC
    assert morphism_effect_grade(m_io, lat_eff.effect_grades) == EffectGrade.EXTERNAL_IO
    prereq = PrerequisiteGraph.build([m_pure, m_alloc, m_io, m_io_edge], lat_eff)
    edge_ids = {e.morphism_id for e in prereq.edges}
    unit_ids = {e.morphism_id for e in prereq.unit_edges}
    assert "MK_PURE" in edge_ids and "MK_IO_EDGE" not in edge_ids
    assert "MK_ALLOC" in unit_ids and "MK_IO" not in unit_ids

    # (c) Pillow <-> OpenCV manifest independence + 3-hop categorical composition
    py_core = _load_manifest(ROOT / "modules" / "python_core.json")
    np_mod = _load_manifest(ROOT / "modules" / "numpy.json")
    pil_mod = _load_manifest(ROOT / "modules" / "pillow.json")
    cv2_mod = _load_manifest(ROOT / "modules" / "cv2.json")
    assert pil_mod["depends_on"] == ["python_core", "numpy"]
    assert "bgr" not in json.dumps(pil_mod).lower()
    pipe_img = StrataPipeline.from_modules([py_core, np_mod, pil_mod, cv2_mod], has_llm=False)
    res_pil_gray = pipe_img.run("y = cv2::CV2_CVT_COLOR_BGR2GRAY(src=$img)", initial_env={
        "img": ObjectSignature(
            carrier="Image",
            typestate="pillow::mode_rgb",
            module="pillow",
            properties=(("channel_axis", -1), ("channel_count", 3), ("dtype", "uint8"), ("rank", 3), ("shape", ("H", "W", 3))),
        )
    })
    assert res_pil_gray.ok and res_pil_gray.coercion_count == 2
    assert "COLOR_RGB2BGR" in res_pil_gray.code and "COLOR_BGR2GRAY" in res_pil_gray.code

    # (d) ExternalCommandDriver on Rust core + analytics manifests (zero src/ edits)
    rust_core = _load_manifest(ROOT / "benchmarks" / "fixtures" / "multilang" / "rust" / "rust_core.json")
    rust_analytics = _load_manifest(ROOT / "benchmarks" / "fixtures" / "multilang" / "rust" / "rust_analytics.json")
    pipe_rust = StrataPipeline.from_modules([rust_core, rust_analytics], has_llm=False)
    assert isinstance(pipe_rust.language_driver, ExternalCommandDriver)
    assert isinstance(get_language_driver(pipe_rust.language_spec), ExternalCommandDriver)
    assert pipe_rust.language_driver.name == "rust"
    elab_ok = pipe_rust.language_driver.elaborate_code(
        "```rust\nfn main() { let x: i64 = 42; }\n```",
        universe_index=None,
        coercion_graph=pipe_rust.coercion_graph,
        lattice=pipe_rust.lattice,
    )
    assert elab_ok.ok and "let x: i64 = 42;" in elab_ok.code
    elab_bad = pipe_rust.language_driver.elaborate_code(
        "```rust\nfn main() { unsafe { std::ptr::null::<i32>().read(); } }\n```",
        universe_index=None,
        coercion_graph=pipe_rust.coercion_graph,
        lattice=pipe_rust.lattice,
    )
    assert not elab_bad.ok and elab_bad.refusal_kind == "SECURITY_VIOLATION"

    # (e) Explicit closed_verified vs open_assisted + bounded 2-level typed skeleton synthesis
    def _bow_demo(texts: List[str], **_k: Any) -> List[List[float]]:
        vocab = ["mean", "array", "mean_arr"]
        return [[1.0 if w in t.lower() else 0.01 for w in vocab] for t in texts]

    skel_calls: List[str] = []

    def _gen_skel(u: str, schema: Any = None, sp: str = "", **_k: Any) -> str:
        skel_calls.append(sp)
        if "Design a typed architectural skeleton" in sp:
            return (
                "```python\n"
                "import numpy as np\n"
                "def compute_center(xs):\n"
                "    # STRATA_HOLE(body: return mean of xs as float)\n"
                "    return ans\n"
                "```"
            )
        if "Fill hole `body`" in u:
            return "```python\narr = np.asarray(xs, dtype=float)\nans = float(np.mean(arr))\n```"
        raise AssertionError(f"Unexpected prompt in skeleton test: {sp[:80]}")

    # closed_verified refuses OOD without calling skeleton/J2 elaboration
    pipe_closed = StrataPipeline.from_modules(
        [py_core, np_mod],
        has_llm=True,
        embed_fn=_bow_demo,
        enable_bidirectional_elaboration=True,
        generate_fn=lambda *_a, **_k: json.dumps(
            {
                "assets": {},
                "required_modules": [],
                "terms": [{"id": "n1", "kind": "call", "intent": "synthesize alien flux", "inputs": [], "outputs": ["r"], "params": {}}],
                "deliverable": "r",
            }
        ),
    )
    res_closed = pipe_closed.run("synthesize alien flux", synthesis_mode="closed_verified", execute=False)
    assert not res_closed.ok and res_closed.certificate_tier == "REFUSED"

    # open_assisted with enable_skeleton_decomposition fills STRATA_HOLE and reaches BOUNDARY_VERIFIED
    pipe_skel = StrataPipeline.from_modules(
        [py_core, np_mod],
        has_llm=True,
        embed_fn=_bow_demo,
        enable_bidirectional_elaboration=True,
        generate_fn=_gen_skel,
    )
    res_skel = pipe_skel.run(
        "Compute mean of xs",
        synthesis_mode="open_assisted",
        enable_skeleton_decomposition=True,
        execute=False,
    )
    assert res_skel.ok and res_skel.certificate_tier == "BOUNDARY_VERIFIED"
    assert "np.mean" in res_skel.code
    assert len(skel_calls) == 2

    # (f) Union[int, str] Type-to-GBNF functor (zero Axis hardcode), Driver-isolated core_calculus/hole_synthesizer, & Shannon-MDL weights
    import math
    from categorical_planner import CategoricalPlanner
    from core_calculus import validate_core_expr
    from frontends.neural_frontend import _slot_to_nullable_json_schema
    from hole_synthesizer import synthesize_typed_hole
    from language_backend import get_language_backend

    pd_text = (ROOT / "modules" / "pandas.json").read_text(encoding="utf-8")
    assert '"carrier": "Axis"' not in pd_text
    assert _slot_to_nullable_json_schema({"carrier": "Union[int, str]"}) == {
        "type": ["integer", "string", "null"]
    }

    py_core_res = validate_core_expr("x > 0", {"x"})
    assert py_core_res.ok and py_core_res.inferred_carrier == "bool"

    rust_manifest = ModuleManifest(**rust_core)
    rust_be = get_language_backend(rust_manifest.language_spec)
    rs_ok = validate_core_expr("x > 0", {"x"}, backend=rust_be)
    assert rs_ok.ok and rs_ok.free_vars == ("x",)
    rs_bad = validate_core_expr("x = 1", {"x"}, backend=rust_be)
    assert not rs_bad.ok
    rs_hole = synthesize_typed_hole(
        {"bound_vars": ["x"], "expected_carrier": "bool", "description": "positive x"},
        {"limit": "i64"},
        "keep x > 0",
        lattice=pipe_rust.lattice,
        backend=rust_be,
    )
    assert rs_hole is not None and rs_hole.ok and "bool(" not in rs_hole.expr

    mdl_planner = CategoricalPlanner(
        pipe_rust.coercion_graph,
        pipe_rust.lattice,
        morphisms=list(pipe_rust.morphisms),
    )
    expected_t2 = math.log(float(max(2, len(pipe_rust.morphisms))) + 1.0)
    assert abs(mdl_planner.lambda_t2 - expected_t2) < 1e-9
    expected_prereq = mdl_planner.mdl_coercion_weight * math.log(
        float(max(2, mdl_planner._prereq_pool_size)) + 1.0
    )
    assert abs(mdl_planner.lambda_prereq - expected_prereq) < 1e-9
    assert abs(mdl_planner.lambda_ctx - math.log(4.0)) < 1e-9
    mdl_planner.derive(
        ProgramTerm(
            source_mode="slm_compiled",
            raw_prompt="test context mdl",
            initial_context={"a": "RustVec", "b": "RustVec", "c": "RustVec"},
            terms=[IntentTerm(id="n1", kind="call", intent="sum", inputs=["a"], outputs=["y"])],
        ),
        {"n1": []},
        initial_env={
            "a": ObjectSignature(carrier="RustVec"),
            "b": ObjectSignature(carrier="RustVec"),
            "c": ObjectSignature(carrier="RustVec"),
        },
    )
    assert abs(mdl_planner.lambda_ctx - math.log(2.0 * (3.0 + 1.0))) < 1e-9


def test_connects_explicit_preserves_coerced_and_prereq_bridged_inputs() -> None:
    """Functorial dataflow connectivity preserves explicit inputs rewritten through coercions/prereqs."""
    from categorical_planner import CategoricalPlanner
    from coercion_graph import CoercionSubcategory, PrerequisiteGraph
    from intent_ir import IntentTerm, ProgramTerm
    from morphism_retriever import CandidateMatch
    from schema import ModuleManifest
    from type_system import CarrierLattice

    manifest_dict = {
        "module": "demo_conn",
        "imports": ["python_core"],
        "morphisms": [
            {
                "morphism_id": "DEMO_MAKE_A",
                "module_name": "demo_conn",
                "docstring": "Produce handle A.",
                "code_template": "{out} = make_a()",
                "domain": {},
                "codomain": {
                    "out": {
                        "carrier": "DemoA",
                        "typestate": "demo_conn::raw_a",
                        "value_class": "data",
                        "resource_mode": "value",
                        "slot_role": "data_output",
                    }
                },
                "primary_codomain_slot": "out",
                "effects": [],
                "mutation_type": "pure",
            },
            {
                "morphism_id": "DEMO_COERCE_A_TO_B",
                "module_name": "demo_conn",
                "docstring": "Lossless coercion from DemoA to DemoB.",
                "code_template": "{b} = to_b({a})",
                "domain": {
                    "a": {
                        "carrier": "DemoA",
                        "typestate": "demo_conn::raw_a",
                        "value_class": "data",
                        "resource_mode": "value",
                        "slot_role": "data_input",
                    }
                },
                "codomain": {
                    "b": {
                        "carrier": "DemoB",
                        "typestate": "demo_conn::ready_b",
                        "value_class": "data",
                        "resource_mode": "value",
                        "slot_role": "data_output",
                    }
                },
                "primary_domain_slot": "a",
                "primary_codomain_slot": "b",
                "effects": [],
                "mutation_type": "pure",
                "coercion_spec": {"is_coercion": True, "lossy": False},
            },
            {
                "morphism_id": "DEMO_CONSUME_B",
                "module_name": "demo_conn",
                "docstring": "Consume DemoB cleanly.",
                "code_template": "{res} = consume_b({b})",
                "domain": {
                    "b": {
                        "carrier": "DemoB",
                        "typestate": "demo_conn::ready_b",
                        "value_class": "data",
                        "resource_mode": "value",
                        "slot_role": "data_input",
                    }
                },
                "codomain": {
                    "res": {
                        "carrier": "str",
                        "typestate": "demo_conn::done",
                        "value_class": "data",
                        "resource_mode": "value",
                        "slot_role": "data_output",
                    }
                },
                "primary_domain_slot": "b",
                "primary_codomain_slot": "res",
                "effects": [],
                "mutation_type": "pure",
            },
            {
                "morphism_id": "DEMO_DISTRACTOR_B",
                "module_name": "demo_conn",
                "docstring": "Consumes nothing directly.",
                "code_template": "{res} = distractor({tag})",
                "domain": {
                    "tag": {
                        "carrier": "str",
                        "value_class": "literal",
                        "resource_mode": "value",
                        "required": False,
                        "default_value": "x",
                    }
                },
                "codomain": {
                    "res": {
                        "carrier": "str",
                        "typestate": "demo_conn::done",
                        "value_class": "data",
                        "resource_mode": "value",
                        "slot_role": "data_output",
                    }
                },
                "primary_codomain_slot": "res",
                "effects": [],
                "mutation_type": "pure",
            },
        ],
    }
    mod = ModuleManifest(**manifest_dict)
    m_map = {m.morphism_id: m for m in mod.morphisms}
    lat = CarrierLattice()
    cg = CoercionSubcategory.build(mod.morphisms, lat)
    pg = PrerequisiteGraph.build(mod.morphisms, lat)
    planner = CategoricalPlanner(cg, lat, prerequisite_graph=pg, morphisms=mod.morphisms)

    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="make A and consume B",
        terms=[
            IntentTerm(id="n1", kind="call", intent="make A", inputs=[], outputs=["x"]),
            IntentTerm(id="n2", kind="call", intent="consume B", inputs=["x"], outputs=["y"]),
        ],
        deliverable="y",
    )
    cands = {
        "n1": [CandidateMatch(morphism=m_map["DEMO_MAKE_A"], morphism_id="DEMO_MAKE_A", module="demo_conn", score=0.95, match_mode="dense_bm25")],
        "n2": [
            CandidateMatch(morphism=m_map["DEMO_CONSUME_B"], morphism_id="DEMO_CONSUME_B", module="demo_conn", score=0.92, match_mode="dense_bm25"),
            CandidateMatch(morphism=m_map["DEMO_DISTRACTOR_B"], morphism_id="DEMO_DISTRACTOR_B", module="demo_conn", score=0.80, match_mode="dense_bm25"),
        ],
    }
    res = planner.derive(prog, cands)
    assert res.ok and res.chosen_derivation is not None
    step_ids = [s.morphism_id for s in res.chosen_derivation.steps]
    assert "DEMO_CONSUME_B" in step_ids
    assert "DEMO_COERCE_A_TO_B" in step_ids
    assert "DEMO_DISTRACTOR_B" not in step_ids


def _ceg_test_embed(texts: List[str], **_kw: Any) -> List[List[float]]:
    import hashlib
    import math
    import re

    dim = 64
    out: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dim
        toks = re.findall(r"[a-z0-9]+", (text or "").lower())
        for tok in toks:
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


def test_ceg_ppc_completes_omitted_parametric_protocol_step() -> None:
    """CEG-PPC splices omitted ROBOGUARD_ARM_TRAJECTORY and runs Stage-2 verbatim grounding -> CERTIFIED_SMC."""
    import json
    from frontends.neural_frontend import SchemaBindResult
    from intent_ir import TermArg
    from strata_pipeline import StrataPipeline

    mods = [json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8"))]
    mods.append(json.loads((ROOT / "benchmarks" / "fixtures" / "heldout_roboguard" / "roboguard.json").read_text(encoding="utf-8")))

    prompt = (
        "init controller 'CELL-H2' with max torque 24.0 Nm, verify interlock with clearance 15.0 mm "
        "and safety token 'TOK-H2', arm trajectory to waypoint 'WELD-SEAM-3' with torque 12.0 Nm, "
        "execute motion, log audit trail to 'cell_h2_audit.log', and release controller"
    )

    def _gen_omitting_arm(*args, **kw):
        sch = args[1] if len(args) > 1 else kw.get("schema")
        if isinstance(sch, dict) and "entailed" in (sch.get("properties") or {}):
            return json.dumps({"entailed": True, "mismatch_reason": ""})
        return json.dumps({
            "assets": {"cell_h2_audit.log": "cell_h2_audit.log"},
            "required_modules": ["roboguard"],
            "terms": [
                {
                    "id": "n1",
                    "kind": "call",
                    "intent": "init controller CELL-H2 with max torque 24.0 Nm",
                    "inputs": [],
                    "outputs": ["ctrl"],
                    "params": {"controller_id": "CELL-H2", "max_torque_nm": 24.0},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n2",
                    "kind": "call",
                    "intent": "verify interlock with clearance 15.0 mm and safety token TOK-H2",
                    "inputs": ["ctrl"],
                    "outputs": ["interlock"],
                    "params": {"clearance_mm": 15.0, "safety_token": "TOK-H2"},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n3",
                    "kind": "call",
                    "intent": "execute motion",
                    "inputs": ["interlock"],
                    "outputs": ["receipt"],
                    "params": {},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n4",
                    "kind": "call",
                    "intent": "log audit trail to cell_h2_audit.log",
                    "inputs": ["receipt"],
                    "outputs": ["log_out"],
                    "params": {"log_path": "cell_h2_audit.log"},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n5",
                    "kind": "call",
                    "intent": "release controller",
                    "inputs": ["ctrl"],
                    "outputs": ["done"],
                    "params": {},
                    "module_hint": "roboguard",
                },
            ],
            "deliverable": "done",
        })

    stage2_calls = []

    def _mock_stage2(prog_arg, cands_arg, **kw):
        stage2_calls.append([t.id for t in prog_arg.terms])
        updated_terms = []
        for t in prog_arg.terms:
            if t.id.startswith("_proto_"):
                new_p = dict(t.params)
                new_p["waypoint_tag"] = TermArg(value="WELD-SEAM-3", provenance="prompt", value_class="literal")
                new_p["torque_nm"] = TermArg(value=12.0, provenance="prompt", value_class="literal")
                updated_terms.append(t.model_copy(update={"params": new_p}))
            else:
                updated_terms.append(t)
        return SchemaBindResult(program=prog_arg.model_copy(update={"terms": updated_terms}), warnings=[], invoked=True)

    pipe = StrataPipeline.from_modules(
        mods,
        has_llm=True,
        embed_fn=_ceg_test_embed,
        generate_fn=_gen_omitting_arm,
        schema_bind_fn=_mock_stage2,
    )
    res = pipe.run(prompt, synthesis_mode="closed_verified", execute=False)
    assert res.ok and res.certificate_tier == "CERTIFIED_SMC"
    assert "roboguard.arm_trajectory" in res.code
    assert "'WELD-SEAM-3'" in res.code
    assert any(any(tid.startswith("_proto_") for tid in call_ids) for call_ids in stage2_calls)


def test_ceg_ppc_completes_cross_module_carrier_protocol_step() -> None:
    """PrerequisiteGraph + CEG-PPC bridge ThermalCulture(bioreactorx) -> DataFrame(pandas) cleanly."""
    import json
    from frontends.neural_frontend import SchemaBindResult
    from strata_pipeline import StrataPipeline

    mods = [
        json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "modules" / "numpy.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "modules" / "pandas.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "benchmarks" / "fixtures" / "heldout_bioreactorx" / "bioreactorx.json").read_text(encoding="utf-8")),
    ]
    prompt = (
        "open vessel 'BIO-101' with volume 75.0 liters, inoculate culture with strain 'K12-OPT' at density 0.3, "
        "regulate thermal jacket to 36.5 C, export batch log to 'bio_101.log', and sterilize vessel"
    )

    def _gen_bx(*args, **kw):
        sch = args[1] if len(args) > 1 else kw.get("schema")
        if isinstance(sch, dict) and "entailed" in (sch.get("properties") or {}):
            return json.dumps({"entailed": True, "mismatch_reason": ""})
        return json.dumps({
            "assets": {"bio_101.log": "bio_101.log"},
            "required_modules": ["bioreactorx", "pandas"],
            "terms": [
                {
                    "id": "n1",
                    "kind": "call",
                    "intent": "open vessel BIO-101 volume 75.0 liters",
                    "inputs": [],
                    "outputs": ["vessel"],
                    "params": {"batch_id": "BIO-101", "volume_l": 75.0},
                    "module_hint": "bioreactorx",
                },
                {
                    "id": "n2",
                    "kind": "call",
                    "intent": "inoculate culture strain K12-OPT density 0.3",
                    "inputs": ["vessel"],
                    "outputs": ["culture"],
                    "params": {"strain": "K12-OPT", "density_od": 0.3},
                    "module_hint": "bioreactorx",
                },
                {
                    "id": "n3",
                    "kind": "call",
                    "intent": "regulate thermal jacket to 36.5 C",
                    "inputs": ["culture"],
                    "outputs": ["thermal"],
                    "params": {"target_c": 36.5},
                    "module_hint": "bioreactorx",
                },
                {
                    "id": "n4",
                    "kind": "call",
                    "intent": "export batch log to bio_101.log",
                    "inputs": ["thermal"],
                    "outputs": ["log_file"],
                    "params": {"out_path": "bio_101.log"},
                    "module_hint": "bioreactorx",
                },
                {
                    "id": "n5",
                    "kind": "call",
                    "intent": "sterilize vessel",
                    "inputs": ["vessel"],
                    "outputs": ["done"],
                    "params": {},
                    "module_hint": "bioreactorx",
                },
            ],
            "deliverable": "done",
        })

    pipe = StrataPipeline.from_modules(
        mods,
        has_llm=True,
        embed_fn=_ceg_test_embed,
        generate_fn=_gen_bx,
        schema_bind_fn=lambda prog_arg, cands_arg, **kw: SchemaBindResult(program=prog_arg, warnings=[], invoked=False),
    )
    res = pipe.run(prompt, synthesis_mode="closed_verified", execute=False)
    assert res.ok and res.certificate_tier == "CERTIFIED_SMC"
    assert "bioreactorx.harvest_summary" in res.code


def test_ceg_ppc_refuses_under_specified_when_bridge_param_absent() -> None:
    """When omitted bridge parameter is absent from prompt, Stage-2 abstains and planner refuses UNDER_SPECIFIED."""
    import json
    from frontends.neural_frontend import SchemaBindResult
    from strata_pipeline import StrataPipeline

    mods = [json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8"))]
    mods.append(json.loads((ROOT / "benchmarks" / "fixtures" / "heldout_roboguard" / "roboguard.json").read_text(encoding="utf-8")))
    prompt = "init controller 'CELL-H2', verify interlock 'TOK-H2', execute motion, release controller"

    def _gen_missing_wp(*_args, **_kw):
        return json.dumps({
            "assets": {},
            "required_modules": ["roboguard"],
            "terms": [
                {
                    "id": "n1",
                    "kind": "call",
                    "intent": "init controller",
                    "inputs": [],
                    "outputs": ["ctrl"],
                    "params": {"controller_id": "CELL-H2"},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n2",
                    "kind": "call",
                    "intent": "verify interlock",
                    "inputs": ["ctrl"],
                    "outputs": ["interlock"],
                    "params": {"safety_token": "TOK-H2"},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n3",
                    "kind": "call",
                    "intent": "execute motion",
                    "inputs": ["interlock"],
                    "outputs": ["receipt"],
                    "params": {},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n4",
                    "kind": "call",
                    "intent": "release controller",
                    "inputs": ["ctrl"],
                    "outputs": ["done"],
                    "params": {},
                    "module_hint": "roboguard",
                },
            ],
            "deliverable": "done",
        })

    pipe = StrataPipeline.from_modules(
        mods,
        has_llm=True,
        embed_fn=_ceg_test_embed,
        generate_fn=_gen_missing_wp,
        schema_bind_fn=lambda prog_arg, cands_arg, **kw: SchemaBindResult(program=prog_arg, warnings=[], invoked=False),
    )
    res = pipe.run(prompt, synthesis_mode="closed_verified", execute=False)
    assert not res.ok
    assert res.certificate_tier == "REFUSED"
    assert res.refusal_kind == "UNDER_SPECIFIED"


def test_ceg_ppc_refuses_ambiguous_tied_protocol_bridges() -> None:
    """Theorem 4: Equal-cost sibling parametric prerequisite bridges are strictly refused."""
    import json
    from frontends.neural_frontend import SchemaBindResult
    from strata_pipeline import StrataPipeline

    core_mod = json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8"))
    tied_mod = {
        "module": "tied_fsm",
        "imports": ["python_core"],
        "morphisms": [
            {
                "morphism_id": "TIED_START",
                "module_name": "tied_fsm",
                "docstring": "Start FSM state.",
                "code_template": "{st} = tied_fsm.start(fsm_id={fsm_id})",
                "domain": {
                    "fsm_id": {"carrier": "str", "value_class": "literal", "resource_mode": "value", "required": True},
                },
                "codomain": {
                    "st": {"carrier": "FsmToken", "typestate": "tied_fsm::state_a", "value_class": "data", "resource_mode": "value"}
                },
                "primary_domain_slot": "fsm_id",
                "primary_codomain_slot": "st",
                "effects": [],
                "mutation_type": "pure",
            },
            {
                "morphism_id": "TIED_PATH_ALPHA",
                "module_name": "tied_fsm",
                "docstring": "Alpha transition requiring tag_alpha.",
                "code_template": "{st} = tied_fsm.alpha({st}, tag_alpha={tag_alpha})",
                "domain": {
                    "st": {"carrier": "FsmToken", "typestate": "tied_fsm::state_a", "value_class": "data", "resource_mode": "value"},
                    "tag_alpha": {"carrier": "str", "value_class": "literal", "resource_mode": "value", "required": True},
                },
                "codomain": {
                    "st": {"carrier": "FsmToken", "typestate": "tied_fsm::state_b", "value_class": "data", "resource_mode": "value"}
                },
                "primary_domain_slot": "st",
                "primary_codomain_slot": "st",
                "effects": [],
                "mutation_type": "pure",
                "prerequisite_safe": True,
            },
            {
                "morphism_id": "TIED_PATH_BETA",
                "module_name": "tied_fsm",
                "docstring": "Beta transition requiring tag_beta.",
                "code_template": "{st} = tied_fsm.beta({st}, tag_beta={tag_beta})",
                "domain": {
                    "st": {"carrier": "FsmToken", "typestate": "tied_fsm::state_a", "value_class": "data", "resource_mode": "value"},
                    "tag_beta": {"carrier": "str", "value_class": "literal", "resource_mode": "value", "required": True},
                },
                "codomain": {
                    "st": {"carrier": "FsmToken", "typestate": "tied_fsm::state_b", "value_class": "data", "resource_mode": "value"}
                },
                "primary_domain_slot": "st",
                "primary_codomain_slot": "st",
                "effects": [],
                "mutation_type": "pure",
                "prerequisite_safe": True,
            },
            {
                "morphism_id": "TIED_FINISH",
                "module_name": "tied_fsm",
                "docstring": "Finish fsm from state_b.",
                "code_template": "{out} = tied_fsm.finish({st})",
                "domain": {
                    "st": {"carrier": "FsmToken", "typestate": "tied_fsm::state_b", "value_class": "data", "resource_mode": "value"}
                },
                "codomain": {
                    "out": {"carrier": "str", "typestate": "tied_fsm::done", "value_class": "data", "resource_mode": "value"}
                },
                "primary_domain_slot": "st",
                "primary_codomain_slot": "out",
                "effects": [],
                "mutation_type": "pure",
            },
        ],
    }

    prompt = "start fsm 'FSM-1' with tag 'A1', finish fsm"

    def _gen_tied(*_args, **_kw):
        return json.dumps({
            "assets": {},
            "required_modules": ["tied_fsm"],
            "terms": [
                {"id": "n1", "kind": "call", "intent": "start fsm", "inputs": [], "outputs": ["tok"], "params": {"fsm_id": "FSM-1"}, "module_hint": "tied_fsm"},
                {"id": "n2", "kind": "call", "intent": "finish fsm", "inputs": ["tok"], "outputs": ["out"], "params": {}, "module_hint": "tied_fsm"},
            ],
            "deliverable": "out",
        })

    pipe = StrataPipeline.from_modules(
        [core_mod, tied_mod],
        has_llm=True,
        embed_fn=_ceg_test_embed,
        generate_fn=_gen_tied,
        schema_bind_fn=lambda prog_arg, cands_arg, **kw: SchemaBindResult(program=prog_arg, warnings=[], invoked=False),
    )
    res = pipe.run(prompt, synthesis_mode="closed_verified", execute=False)
    assert not res.ok and res.certificate_tier == "REFUSED"


def test_prerequisite_stage2_verbatim_grounding_binds_prompt_optional_config() -> None:
    """Implicit is_prerequisite=True steps get optional prompt parameters grounded verbatim (monotonic fallback)."""
    import json
    from frontends.neural_frontend import SchemaBindResult
    from intent_ir import TermArg
    from strata_pipeline import StrataPipeline

    mods = [
        json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "modules" / "numpy.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "modules" / "pandas.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "benchmarks" / "fixtures" / "heldout_bioreactorx" / "bioreactorx.json").read_text(encoding="utf-8")),
    ]
    prompt = (
        "open vessel 'BIO-101' with volume 75.0 liters, inoculate culture with strain 'K12-OPT' at density 0.3, "
        "regulate thermal jacket to 36.5 C, export batch log to 'bio_101.log', and sterilize vessel in mode 'fed_batch'"
    )

    def _gen_bx(*args, **kw):
        sch = args[1] if len(args) > 1 else kw.get("schema")
        if isinstance(sch, dict) and "entailed" in (sch.get("properties") or {}):
            return json.dumps({"entailed": True, "mismatch_reason": ""})
        return json.dumps({
            "assets": {"bio_101.log": "bio_101.log"},
            "required_modules": ["bioreactorx", "pandas"],
            "terms": [
                {
                    "id": "n1",
                    "kind": "call",
                    "intent": "open vessel BIO-101 volume 75.0 liters",
                    "inputs": [],
                    "outputs": ["vessel"],
                    "params": {"batch_id": "BIO-101", "volume_l": 75.0},
                    "module_hint": "bioreactorx",
                },
                {
                    "id": "n2",
                    "kind": "call",
                    "intent": "inoculate culture strain K12-OPT density 0.3",
                    "inputs": ["vessel"],
                    "outputs": ["culture"],
                    "params": {"strain": "K12-OPT", "density_od": 0.3},
                    "module_hint": "bioreactorx",
                },
                {
                    "id": "n3",
                    "kind": "call",
                    "intent": "regulate thermal jacket to 36.5 C",
                    "inputs": ["culture"],
                    "outputs": ["thermal"],
                    "params": {"target_c": 36.5},
                    "module_hint": "bioreactorx",
                },
                {
                    "id": "n4",
                    "kind": "call",
                    "intent": "export batch log to bio_101.log",
                    "inputs": ["thermal"],
                    "outputs": ["log_file"],
                    "params": {"out_path": "bio_101.log"},
                    "module_hint": "bioreactorx",
                },
                {
                    "id": "n5",
                    "kind": "call",
                    "intent": "sterilize vessel",
                    "inputs": ["vessel"],
                    "outputs": ["done"],
                    "params": {},
                    "module_hint": "bioreactorx",
                },
            ],
            "deliverable": "done",
        })

    pbind_seen = []

    def _stage2_prereq(prog_arg, cands_arg, **kw):
        upd = []
        for t in prog_arg.terms:
            if t.id.startswith("_pbind_"):
                pbind_seen.append(t.id)
                if "fed_batch" in prog_arg.raw_prompt:
                    np = dict(t.params)
                    np["mode"] = TermArg(value="fed_batch", provenance="prompt", value_class="enum")
                    upd.append(t.model_copy(update={"params": np}))
                    continue
            upd.append(t)
        return SchemaBindResult(program=prog_arg.model_copy(update={"terms": upd}), warnings=[], invoked=True)

    pipe = StrataPipeline.from_modules(
        mods,
        has_llm=True,
        embed_fn=_ceg_test_embed,
        generate_fn=_gen_bx,
        schema_bind_fn=_stage2_prereq,
    )
    res_fed = pipe.run(prompt, synthesis_mode="closed_verified", execute=False)
    assert res_fed.ok and res_fed.certificate_tier == "CERTIFIED_SMC"
    assert pbind_seen
    assert "mode='fed_batch'" in res_fed.code

    pbind_seen.clear()
    prompt_default = prompt.replace(" in mode 'fed_batch'", "")
    res_def = pipe.run(prompt_default, synthesis_mode="closed_verified", execute=False)
    assert res_def.ok and res_def.certificate_tier == "CERTIFIED_SMC"
    assert "mode='batch'" in res_def.code


def test_semantic_entailment_passes_full_chain_without_truncation() -> None:
    """_verify_semantic_entailment includes every non-coercion step (>4) with matched subgoal intents."""
    import json
    from types import SimpleNamespace
    from categorical_planner import DerivationStep
    from coercion_graph import ObjectSignature
    from intent_ir import IntentTerm
    from strata_pipeline import StrataPipeline

    captured: List[str] = []
    py_core = json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8"))
    pipe = StrataPipeline.from_modules(
        [py_core],
        has_llm=True,
        generate_fn=lambda msg, *_a, **_k: (captured.append(msg) or '{"entailed": true, "mismatch_reason": null}'),
    )
    steps = [
        DerivationStep(
            intent_term_id=f"n{i}",
            morphism=SimpleNamespace(morphism_id=f"M_{i}", docstring=f"Do stage {i}.", domain={}),
            morphism_id=f"M_{i}",
            is_coercion=False,
            domain_wiring={},
            output_var=f"v{i}",
            codomain_sig=ObjectSignature(carrier="str"),
            step_cost=0.1,
        )
        for i in range(1, 7)
    ]
    terms_by_id = {f"n{i}": IntentTerm(id=f"n{i}", intent=f"subgoal {i}", outputs=[f"v{i}"]) for i in range(1, 7)}
    ok, _ = pipe._verify_semantic_entailment("complete 6-stage pipeline", steps, term_by_id=terms_by_id)
    assert ok and len(captured) == 1
    assert "5. M_5()" in captured[0] and "6. M_6()" in captured[0]
    assert "subgoal 6" in captured[0]


def test_ceg_ppc_blocks_cross_term_prompt_literal_reuse() -> None:
    """Stage-2 literal multiset conservation forbids CEG-PPC bridge from stealing 'CELL-R9' owned by n1."""
    import json
    from frontends.neural_frontend import SchemaGroundedBinder
    from strata_pipeline import StrataPipeline

    mods = [
        json.loads((ROOT / "modules" / "python_core.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "benchmarks" / "fixtures" / "heldout_roboguard" / "roboguard.json").read_text(encoding="utf-8")),
    ]
    prompt = (
        "init controller 'CELL-R9' with max torque 20.0 Nm, arm trajectory to waypoint 'HOME' with torque 10.0 Nm, "
        "execute motion, and release controller"
    )

    def _gen(user_msg: str, schema=None, sys_msg: str = "", **_kw) -> str:
        if "Target operation steps and slots" in user_msg:
            return json.dumps({
                "_proto_n2_1": {
                    "clearance_mm": {"value": 25.0, "span": "20.0 Nm"},
                    "safety_token": {"value": "CELL-R9", "span": "CELL-R9"},
                }
            })
        return json.dumps({
            "assets": {},
            "required_modules": ["roboguard"],
            "terms": [
                {
                    "id": "n1",
                    "kind": "call",
                    "intent": "init controller CELL-R9 with max torque 20.0 Nm",
                    "inputs": [],
                    "outputs": ["ctrl"],
                    "params": {"controller_id": "CELL-R9", "max_torque_nm": 20.0},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n2",
                    "kind": "call",
                    "intent": "arm trajectory to waypoint HOME with torque 10.0 Nm",
                    "inputs": ["ctrl"],
                    "outputs": ["plan"],
                    "params": {"waypoint_tag": "HOME", "torque_nm": 10.0},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n3",
                    "kind": "call",
                    "intent": "execute motion",
                    "inputs": ["plan"],
                    "outputs": ["receipt"],
                    "params": {},
                    "module_hint": "roboguard",
                },
                {
                    "id": "n4",
                    "kind": "call",
                    "intent": "release controller",
                    "inputs": ["ctrl"],
                    "outputs": ["done"],
                    "params": {},
                    "module_hint": "roboguard",
                },
            ],
            "deliverable": "done",
        })

    binder = SchemaGroundedBinder(_gen)
    pipe = StrataPipeline.from_modules(
        mods,
        has_llm=True,
        embed_fn=_ceg_test_embed,
        generate_fn=_gen,
        schema_bind_fn=binder.bind,
    )
    res = pipe.run(prompt, synthesis_mode="closed_verified", execute=False)
    assert not res.ok
    assert res.certificate_tier == "REFUSED"
    assert res.refusal_kind == "UNDER_SPECIFIED"


def test_pandas_df_mul_rejects_opaque_sqlite_cursor() -> None:
    """Tightened PD_DF_MUL.other union carrier rejects opaque SQLiteCursor handles."""
    import json
    from coercion_graph import CarrierLattice, ObjectSignature, signatures_unify
    from schema import ModuleManifest

    pd_raw = json.loads((ROOT / "modules" / "pandas.json").read_text(encoding="utf-8"))
    sq_raw = json.loads((ROOT / "modules" / "sqlite3.json").read_text(encoding="utf-8"))
    pd_mod = ModuleManifest(**pd_raw)
    sq_mod = ModuleManifest(**sq_raw)

    type_parents = {}
    for mod in (pd_mod, sq_mod):
        for k, v in (mod.types or {}).items():
            kl = k.lower()
            for p in (v.get("parents") or ()):
                type_parents.setdefault(kl, set()).add(str(p).lower())
            if v.get("parent"):
                type_parents.setdefault(kl, set()).add(str(v["parent"]).lower())

    lat = CarrierLattice(type_parents=type_parents)
    mul_m = next(m for m in pd_mod.morphisms if m.morphism_id == "PD_DF_MUL")
    cur_m = next(m for m in sq_mod.morphisms if "cursor" in m.morphism_id.lower() and m.codomain)
    cursor_sig = ObjectSignature.from_slot(next(iter(cur_m.codomain.values())), "sqlite3")
    other_sig = ObjectSignature.from_slot(mul_m.domain["other"], "pandas")
    assert not signatures_unify(cursor_sig, other_sig, lat)









