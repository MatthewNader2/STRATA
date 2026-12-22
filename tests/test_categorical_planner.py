"""Soundness tests for CategoricalPlanner: linear/ambient resources, borrow DAG, control flow, formats, units, H0 gate."""
from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from strata_pipeline import StrataPipeline
from tests.conftest import ROOT_DIR


def _slot(carrier: str, **kw: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {"carrier": carrier}
    d.update(kw)
    return d


def _morph(mid: str, tmpl: str, dom: Dict[str, Any], cod: Dict[str, Any], **kw: Any) -> Dict[str, Any]:
    return {"morphism_id": mid, "docstring": mid.lower().replace("_", " "), "code_template": tmpl, "domain": dom, "codomain": cod, **kw}


def _py_core() -> Dict[str, Any]:
    return json.loads((ROOT_DIR / "modules" / "python_core.json").read_text(encoding="utf-8"))


def _lab_rig_module() -> Dict[str, Any]:
    open_ts = {"typestate": "lab::open"}
    return {
        "module": "lab",
        "morphisms": [
            _morph("OPEN_RIG", "{rig} = open_rig()", {}, {"rig": _slot("Rig", resource_mode="acquire", **open_ts)}),
            _morph("READ_RIG", "{val} = read_rig({rig})", {"rig": _slot("Rig", resource_mode="borrow", **open_ts)}, {"val": _slot("int")}),
            _morph("DERIVE_VIEW", "{view} = derive_view({rig})", {"rig": _slot("Rig", resource_mode="borrow", **open_ts)}, {"view": _slot("RigView", resource_mode="borrow")}),
            _morph("USE_VIEW", "{y} = use_view({view})", {"view": _slot("RigView", resource_mode="borrow")}, {"y": _slot("int")}),
            _morph("CLOSE_RIG", "close_rig({rig})", {"rig": _slot("Rig", resource_mode="release", **open_ts)}, {}),
            _morph("MAKE_PLAIN", "{p} = make_plain()", {}, {"p": _slot("Rig", **open_ts)}),
            _morph("MAKE_FLAG", "{f} = make_flag()", {}, {"f": _slot("bool")}),
            _morph("MAKE_ITEMS", "{items} = make_items()", {}, {"items": _slot("List[int]")}),
        ],
    }


def _ambient_module() -> Dict[str, Any]:
    def amb(mode: str) -> List[Dict[str, str]]:
        return [{"capability": "ctx::runtime", "mode": mode}]

    return {
        "module": "ctx",
        "morphisms": [
            _morph("INIT_CTX", "init_ctx()", {}, {}, ambient_effects=amb("acquire")),
            _morph("STEP_CTX", "step_ctx()", {}, {}, ambient_effects=amb("borrow")),
            _morph("SHUTDOWN_CTX", "shutdown_ctx()", {}, {}, ambient_effects=amb("release")),
        ],
    }


@pytest.fixture(scope="module")
def lab_pipe() -> StrataPipeline:
    return StrataPipeline.from_modules([_py_core(), _lab_rig_module()])


@pytest.fixture(scope="module")
def ctx_pipe() -> StrataPipeline:
    return StrataPipeline.from_modules([_py_core(), _ambient_module()])


def test_linear_resource_acquire_borrow_release_and_leak_refusal(lab_pipe) -> None:
    ok = lab_pipe.run("r = lab::OPEN_RIG()\nv = lab::READ_RIG(rig=$r)\nlab::CLOSE_RIG(rig=$r)")
    assert ok.ok and ok.derivation is not None and ok.derivation.open_resources == ()

    leak = lab_pipe.run("r = lab::OPEN_RIG()\nv = lab::READ_RIG(rig=$r)")
    assert not leak.ok and leak.refusal_kind == "UNCLOSED_RESOURCE"


def test_double_close_and_unacquired_close_refused(lab_pipe) -> None:
    dbl = lab_pipe.run("r = lab::OPEN_RIG()\nlab::CLOSE_RIG(rig=$r)\nlab::CLOSE_RIG(rig=$r)")
    assert not dbl.ok and dbl.refusal_kind == "UNCOMPOSABLE_TYPES"
    assert "use_after_release" in (dbl.error or "")

    unacq = lab_pipe.run("p = lab::MAKE_PLAIN()\nlab::CLOSE_RIG(rig=$p)")
    assert not unacq.ok and unacq.refusal_kind == "UNCOMPOSABLE_TYPES"


def test_borrow_dag_transitive_invalidation_straight_line_and_across_branch(lab_pipe) -> None:
    bad = lab_pipe.run(
        "r = lab::OPEN_RIG()\nv = lab::DERIVE_VIEW(rig=$r)\nlab::CLOSE_RIG(rig=$r)\ny = lab::USE_VIEW(view=$v)"
    )
    assert not bad.ok and bad.refusal_kind == "UNCOMPOSABLE_TYPES" and "dangling_borrow" in (bad.error or "")

    good = lab_pipe.run(
        "r = lab::OPEN_RIG()\nv = lab::DERIVE_VIEW(rig=$r)\ny = lab::USE_VIEW(view=$v)\nlab::CLOSE_RIG(rig=$r)"
    )
    assert good.ok

    bad_branch = lab_pipe.run(
        "c = lab::MAKE_FLAG()\nr = lab::OPEN_RIG()\n"
        "v = if ($c) { lab::DERIVE_VIEW(rig=$r) } else { lab::DERIVE_VIEW(rig=$r) }\n"
        "lab::CLOSE_RIG(rig=$r)\ny = lab::USE_VIEW(view=$v)"
    )
    assert not bad_branch.ok and bad_branch.refusal_kind == "UNCOMPOSABLE_TYPES"
    assert "dangling_borrow" in (bad_branch.error or "")


def test_branch_and_loop_resource_invariance(lab_pipe) -> None:
    asym = lab_pipe.run(
        "c = lab::MAKE_FLAG()\nr = lab::OPEN_RIG()\n"
        "if ($c) { lab::CLOSE_RIG(rig=$r) } else { x = lab::READ_RIG(rig=$r) }"
    )
    assert not asym.ok and asym.refusal_kind == "UNBALANCED_BRANCH_RESOURCES"

    outer_release = lab_pipe.run(
        "items = lab::MAKE_ITEMS()\nr = lab::OPEN_RIG()\nfor (it in $items) { lab::CLOSE_RIG(rig=$r) }"
    )
    assert not outer_release.ok and outer_release.refusal_kind == "UNBALANCED_LOOP_RESOURCES"

    inner = lab_pipe.run(
        "items = lab::MAKE_ITEMS()\nfor (it in $items) { i = lab::OPEN_RIG()\nlab::CLOSE_RIG(rig=$i) }"
    )
    assert inner.ok


def test_ambient_linear_capability_and_unit_codomain_sink(ctx_pipe) -> None:
    ok = ctx_pipe.run("ctx::INIT_CTX()\nctx::STEP_CTX()\nctx::SHUTDOWN_CTX()")
    assert ok.ok and ok.derivation is not None and ok.derivation.exit_ambient_tokens == ()
    for call in ("init_ctx()", "step_ctx()", "shutdown_ctx()"):
        assert call in ok.code
        assert f"= {call}" not in ok.code

    leak = ctx_pipe.run("ctx::INIT_CTX()\nctx::STEP_CTX()")
    assert not leak.ok and leak.refusal_kind == "UNCLOSED_RESOURCE"

    no_init = ctx_pipe.run("ctx::STEP_CTX()")
    assert not no_init.ok and no_init.refusal_kind == "UNCOMPOSABLE_TYPES"
    assert "ambient_not_acquired" in (no_init.error or "")

    dbl_rel = ctx_pipe.run("ctx::INIT_CTX()\nctx::SHUTDOWN_CTX()\nctx::SHUTDOWN_CTX()")
    assert not dbl_rel.ok and dbl_rel.refusal_kind == "UNCOMPOSABLE_TYPES"
    assert "ambient_not_acquired" in (dbl_rel.error or "")

    dbl_acq = ctx_pipe.run("ctx::INIT_CTX()\nctx::INIT_CTX()\nctx::SHUTDOWN_CTX()")
    assert not dbl_acq.ok and dbl_acq.refusal_kind == "UNCOMPOSABLE_TYPES"
    assert "ambient_already_acquired" in (dbl_acq.error or "")


def test_format_ontology_mismatch_and_unit_conversion_planning(profile0_pipeline) -> None:
    mismatch = profile0_pipeline.run('img = cv2::CV2_IMREAD(image_path=@"table.csv", flags=1)')
    assert not mismatch.ok and mismatch.refusal_kind == "FORMAT_MISMATCH"

    okfmt = profile0_pipeline.run('img = cv2::CV2_IMREAD(image_path=@"photo.jpeg", flags=1)', execute=False)
    assert okfmt.ok

    unit_mod = {
        "module": "cryo_unit_test",
        "units": {
            "K": {"symbol": "K", "dimension": "temperature", "scale_to_base": 1.0},
            "mK": {"symbol": "mK", "dimension": "temperature", "scale_to_base": 0.001},
            "nm": {"symbol": "nm", "dimension": "length", "scale_to_base": 1e-9},
        },
        "morphisms": [
            _morph(
                "SET_TEMP",
                "{out} = {temp_k}",
                {"temp_k": _slot("float", value_class="literal", unit="K")},
                {"out": _slot("float")},
            )
        ],
    }
    pipe = StrataPipeline.from_modules([_py_core(), unit_mod])
    conv = pipe.run('t = cryo_unit_test::SET_TEMP(temp_k="15 mK")', execute=False)
    assert conv.ok and "0.015" in conv.code
    bad = pipe.run('t = cryo_unit_test::SET_TEMP(temp_k="15 nm")', execute=False)
    assert not bad.ok and bad.refusal_kind == "UNIT_MISMATCH"


def test_uninstantiated_free_codomain_variable_rejected() -> None:
    bad_mod = {
        "module": "bad_mod",
        "morphisms": [_morph("BAD_POLY", "{out} = []", {}, {"out": _slot("List[U]")})],
    }
    pipe = StrataPipeline.from_modules([_py_core(), bad_mod])
    res = pipe.run("x = bad_mod::BAD_POLY()", execute=False)
    assert not res.ok and res.refusal_kind == "UNCOMPOSABLE_TYPES"
    assert "uninstantiated_codomain_var(U)" in (res.error or "")


def test_calibrated_h0_ood_gate_rejects_out_of_universe(compiled_universe) -> None:
    stage1 = {
        "assets": {},
        "required_modules": [],
        "terms": [
            {"id": "n1", "intent": "deploy terraform aws vpc cluster", "module_hint": None,
             "inputs": [], "outputs": ["d1"], "params": {}}
        ],
        "deliverable": "d1",
        "ambiguities": [],
    }

    def gen(prompt, schema=None, system_prompt="", **kw):
        return json.dumps(stage1)

    def embed(texts, *, mode="document"):
        vec = [1.0, 0.0, 0.0, 0.0] if mode == "document" else [0.0, 1.0, 0.0, 0.0]
        return [list(vec) for _ in texts]

    pipe = StrataPipeline.from_compiled_universe(
        compiled_universe, has_llm=True, generate_fn=gen, embed_fn=embed
    )
    res = pipe.run("deploy terraform aws vpc cluster")
    assert not res.ok and res.refusal_kind == "OUT_OF_UNIVERSE"


def test_embedder_discovery_prefers_retrieval_metadata_and_idf_lex_override(tmp_path, monkeypatch) -> None:
    import inference as inf_mod
    from intent_ir import IntentTerm
    from morphism_retriever import MorphismRetriever

    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir()
    plain = emb_dir / "aaa-plain"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"num_hidden_layers": 12, "hidden_size": 768}), encoding="utf-8")

    retr = emb_dir / "zzz-retrieval"
    retr.mkdir()
    (retr / "config.json").write_text(
        json.dumps({"num_hidden_layers": 6, "hidden_size": 512, "default_task": "retrieval"}), encoding="utf-8"
    )
    (retr / "config_sentence_transformers.json").write_text(
        json.dumps({"prompts": {"retrieval": "query: "}}), encoding="utf-8"
    )

    monkeypatch.setattr(inf_mod, "MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(inf_mod.settings, "embedder_model", "auto")
    monkeypatch.setattr(inf_mod.settings, "embedder_task", None)
    monkeypatch.setattr(inf_mod.settings, "preferred_embedders", ())
    assert inf_mod.select_optimal_embedder() == "zzz-retrieval"

    # Build 25-morphism corpus where "output" and "data" are high-DF boilerplate (15/25 = 60% > 10%)
    morphs: List[Dict[str, Any]] = [
        {
            "morphism_id": f"BOILERPLATE_OP_{i}",
            "module_name": "core",
            "docstring": "output data buffer value",
            "code_template": f"op_{i}()",
            "domain": {},
            "codomain": {},
        }
        for i in range(15)
    ] + [
        {
            "morphism_id": f"NEUTRAL_OP_{i}",
            "module_name": "core",
            "docstring": f"unrelated step {i}",
            "code_template": f"noop_{i}()",
            "domain": {},
            "codomain": {},
        }
        for i in range(9)
    ] + [
        {
            "morphism_id": "FIT_ZERNIKE_INTERFEROGRAM",
            "module_name": "optics",
            "docstring": "fit zernike polynomials to phase interferogram",
            "code_template": "{z} = fit_zernike()",
            "domain": {},
            "codomain": {},
        }
    ]

    def embed(texts, *, mode="document"):
        out = []
        for t in texts:
            if mode == "document":
                out.append([1.0, 0.0, 0.0, 0.0])
            else:
                # 0.34 cosine: below dense threshold (0.38), above lex_dense_floor (0.30)
                out.append([0.34, 0.94, 0.0, 0.0])
        return out

    retriever = MorphismRetriever(morphs, embed_fn=embed, ood_dense_threshold=0.38, ood_lex_override_coverage=0.80)
    boiler_res = retriever.retrieve_term_with_diagnostics(IntentTerm(id="n1", intent="output data"), "slm_compiled")
    assert boiler_res.ood_rejected

    rare_res = retriever.retrieve_term_with_diagnostics(IntentTerm(id="n1", intent="zernike interferogram"), "slm_compiled")
    assert not rare_res.ood_rejected
    assert rare_res.candidates[0].morphism_id == "FIT_ZERNIKE_INTERFEROGRAM"


def test_filepath_subtyping_str_slot_union_and_grounding_safety() -> None:
    from morphism_retriever import MorphismRetriever

    core = _py_core()
    sail_mod = {
        "module": "sail",
        "formats": {"csv": {"format_id": "csv", "modality": "tabular", "extensions": [".csv"]}},
        "morphisms": [
            _morph("SAIL_MAKE_LOG", "{log} = make_sail_log()", {}, {"log": _slot("SailLog")}),
            _morph(
                "SAIL_EXPORT_LOG",
                "export_sail_log({log_data}, {out_path})",
                {
                    "log_data": _slot("SailLog"),
                    "out_path": _slot("str", value_class="literal", required=True),
                },
                {},
            ),
            _morph(
                "SAIL_NO_STR_SINK",
                "sink_sail_log({log_data})",
                {"log_data": _slot("SailLog")},
                {},
            ),
            _morph(
                "SAIL_LOAD_CSV",
                "{df} = load_csv({src})",
                {"src": _slot("File[Tabular, CSV]", value_class="external_asset", required=True)},
                {"df": _slot("DataFrame")},
            ),
        ],
    }

    morphs_list = list(sail_mod["morphisms"])

    def embed(texts, *, mode="document"):
        out = []
        for t in texts:
            tl = t.lower()
            if "sail_export_log" in tl or "export sail log" in tl:
                out.append([1.0, 0.0, 0.0])
            elif "sail_make_log" in tl or "make sail log" in tl:
                out.append([0.0, 1.0, 0.0])
            elif "load_csv" in tl:
                out.append([0.9, 0.4, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out

    def rerank(query, docs):
        q_low = query.lower()
        scores = []
        for d in docs:
            if "export sail log" in q_low and "SAIL_EXPORT_LOG" in d:
                scores.append(0.95)
            elif "make sail log" in q_low and "SAIL_MAKE_LOG" in d:
                scores.append(0.95)
            elif "sink sail log" in q_low and "SAIL_NO_STR_SINK" in d:
                scores.append(0.95)
            else:
                scores.append(0.40)
        return scores

    # Retrieval union must preserve SAIL_EXPORT_LOG (0 external_asset slots) even when asset_only=True triggers
    from intent_ir import IntentTerm
    retr = MorphismRetriever(morphs_list, lattice=StrataPipeline.from_modules([core, sail_mod]).lattice, embed_fn=embed, rerank_fn=rerank)
    r_res = retr.retrieve_term_with_diagnostics(
        IntentTerm(id="n1", intent="export sail log", inputs=["dst"]),
        "slm_compiled",
        requires_asset_slot=True,
        asset_paths=["sail_log.csv"],
    )
    assert not r_res.ood_rejected
    assert r_res.candidates[0].morphism_id == "SAIL_EXPORT_LOG"

    # End-to-end FilePath <: str positive case
    ok_stage1 = {
        "assets": {"dst": "sail_log.csv"},
        "required_modules": [],
        "terms": [
            {"id": "n1", "intent": "make sail log", "module_hint": "sail", "inputs": [], "outputs": ["lg"], "params": {}},
            {"id": "n2", "intent": "export sail log", "module_hint": "sail", "inputs": ["lg", "dst"], "outputs": ["done"], "params": {}},
        ],
        "deliverable": "done",
        "ambiguities": [],
    }
    pipe = StrataPipeline.from_modules(
        [core, sail_mod],
        has_llm=True,
        generate_fn=lambda *a, **kw: json.dumps(ok_stage1),
        embed_fn=embed,
        rerank_fn=rerank,
    )
    res_ok = pipe.run('create sail log and export to "sail_log.csv"')
    assert res_ok.ok and "export_sail_log(lg, 'sail_log.csv')" in res_ok.code

    # Sink with ZERO external_asset and ZERO eligible str slots must still reject unused asset
    bad_sink_stage1 = {
        "assets": {"dst": "sail_log.csv"},
        "required_modules": [],
        "terms": [
            {"id": "n1", "intent": "make sail log", "module_hint": "sail", "inputs": [], "outputs": ["lg"], "params": {}},
            {"id": "n2", "intent": "sink sail log", "module_hint": "sail", "inputs": ["lg", "dst"], "outputs": ["done"], "params": {}},
        ],
        "deliverable": "done",
        "ambiguities": [],
    }
    pipe_bad = StrataPipeline.from_modules(
        [core, {"module": "sail", "morphisms": [sail_mod["morphisms"][0], sail_mod["morphisms"][2]]}],
        has_llm=True,
        generate_fn=lambda *a, **kw: json.dumps(bad_sink_stage1),
        embed_fn=embed,
        rerank_fn=rerank,
    )
    res_bad = pipe_bad.run('create sail log and export to "sail_log.csv"')
    assert not res_bad.ok and "unused_external_asset" in (res_bad.error or "")


def test_non_english_grounded_required_module_refuses_unavailable_domain(compiled_universe) -> None:
    stage1 = {
        "assets": {},
        "required_modules": ["pytorch"],
        "terms": [
            {"id": "n1", "intent": "ejecutar tensor", "module_hint": "pytorch", "inputs": [], "outputs": ["t1"], "params": {}}
        ],
        "deliverable": "t1",
        "ambiguities": [],
    }
    pipe = StrataPipeline.from_compiled_universe(
        compiled_universe,
        has_llm=True,
        generate_fn=lambda *a, **kw: json.dumps(stage1),
        embed_fn=lambda texts, mode="document": [[1.0, 0.0] for _ in texts],
    )
    # Prompt has zero English prepositions ("using", "with", "in"), only grounded module name
    res = pipe.run("utilizando pytorch, ejecutar tensor")
    assert not res.ok and res.refusal_kind == "UNAVAILABLE_DOMAIN"

    # Unloaded underscore module hallucination ("cryo_vessel") must NOT match two-word prose ("open cryo vessel")
    stage1_halluc = {
        "assets": {},
        "required_modules": ["cryo_vessel"],
        "terms": [
            {"id": "n1", "intent": "open cryo vessel", "module_hint": "cryopulse", "inputs": [], "outputs": ["v1"], "params": {}}
        ],
        "deliverable": "v1",
        "ambiguities": [],
    }
    core = _py_core()
    cryo_mod = json.loads((ROOT_DIR / "benchmarks" / "fixtures" / "cryopulse" / "cryopulse.json").read_text(encoding="utf-8"))
    pipe_cryo = StrataPipeline.from_modules(
        [core, cryo_mod],
        has_llm=True,
        generate_fn=lambda *a, **kw: json.dumps(stage1_halluc),
        embed_fn=lambda texts, mode="document": [[1.0, 0.0] if "open_cryo_vessel" in t.lower() or "open cryo vessel" in t.lower() else [0.0, 1.0] for t in texts],
    )
    # Only test domain_constraint did NOT fail with UNAVAILABLE_DOMAIN on cryo_vessel; leak closure triggers UNCLOSED_RESOURCE
    res_cryo = pipe_cryo.run("open cryo vessel 'DR-1'")
    assert res_cryo.refusal_kind != "UNAVAILABLE_DOMAIN"


def test_orphan_prompt_grounded_asset_conservation() -> None:
    core = _py_core()
    lut_mod = {
        "module": "lut",
        "formats": {"ael": {"format_id": "ael", "modality": "lut", "extensions": [".ael"]}},
        "morphisms": [
            _morph(
                "LUT_EXPORT",
                "export_lut({out_path})",
                {"out_path": _slot("File[LUT, AEL]", value_class="external_asset", required=True, slot_role="egress_asset")},
                {},
            )
        ],
    }
    # Asset in top-level assets={"out_f": "zernike_n2.ael"} omitted from n1.inputs -> binds via orphan conservation
    stage1_orphan = {
        "assets": {"out_f": "zernike_n2.ael"},
        "required_modules": [],
        "terms": [{"id": "n1", "intent": "export lut", "module_hint": "lut", "inputs": [], "outputs": ["done"], "params": {}}],
        "deliverable": "done",
        "ambiguities": [],
    }
    def embed_lut(texts, *, mode="document"):
        return [
            [1.0, 0.0] if ("lut_export" in t.lower() or "export lut" in t.lower()) else [0.0, 1.0]
            for t in texts
        ]

    pipe = StrataPipeline.from_modules(
        [core, lut_mod],
        has_llm=True,
        generate_fn=lambda *a, **kw: json.dumps(stage1_orphan),
        embed_fn=embed_lut,
    )
    res_ok = pipe.run('export phase lut to "zernike_n2.ael"')
    assert res_ok.ok and "export_lut('zernike_n2.ael')" in res_ok.code

    # Empty assets={} still strictly refuses MISSING_EXTERNAL_ASSET
    stage1_missing = {
        "assets": {},
        "required_modules": [],
        "terms": [{"id": "n1", "intent": "export lut", "module_hint": "lut", "inputs": [], "outputs": ["done"], "params": {}}],
        "deliverable": "done",
        "ambiguities": [],
    }
    pipe_empty = StrataPipeline.from_modules(
        [core, lut_mod],
        has_llm=True,
        generate_fn=lambda *a, **kw: json.dumps(stage1_missing),
        embed_fn=embed_lut,
    )
    res_miss = pipe_empty.run("export phase lut")
    assert not res_miss.ok and res_miss.refusal_kind == "MISSING_EXTERNAL_ASSET"


def test_filepath_to_str_coercion_requires_term_ownership() -> None:
    """Program-wide orphan assets must NOT coerce into an unrelated term's required str config slot."""
    from categorical_planner import _check_config_slots_feasible
    from intent_ir import IntentTerm, TermArg

    m_cfg = _morph(
        "COIL_ENERGIZE",
        "{ch} = energize({v}, rail_id={rail_id})",
        {
            "v": _slot("Vessel", value_class="data", required=True),
            "rail_id": _slot("str", value_class="literal", required=True, slot_role="config"),
        },
        {"ch": _slot("Channel")},
    )
    # 1. Unrelated term with NO reference to 'out_f' must refuse UNDER_SPECIFIED
    t_unowned = IntentTerm(id="n1", kind="call", intent="energize coil", inputs=["v"], outputs=["ch"], params={})
    ok_unowned, rkind, _, _ = _check_config_slots_feasible(
        t_unowned,
        m_cfg,
        "slm_compiled",
        wired_slots={"v"},
        grounded_assets={"out_f": "red09.cym"},
    )
    assert not ok_unowned and rkind == "UNDER_SPECIFIED"

    # 2. Term that explicitly owns the asset via term.inputs STILL coerces via FilePath <: str
    t_owned_inp = IntentTerm(
        id="n2",
        kind="call",
        intent="export telemetry",
        inputs=["v", "out_f"],
        outputs=["ch"],
        params={},
    )
    ok_inp, _, _, pcnt_inp = _check_config_slots_feasible(
        t_owned_inp,
        m_cfg,
        "slm_compiled",
        wired_slots={"v"},
        grounded_assets={"out_f": "geo03.hfx"},
    )
    assert ok_inp and pcnt_inp == 1

    # 3. Term that explicitly owns the asset via external_asset param STILL coerces via FilePath <: str
    t_owned_param = IntentTerm(
        id="n3",
        kind="call",
        intent="export telemetry",
        inputs=["v"],
        outputs=["ch"],
        params={"dest": TermArg(value="geo03.hfx", provenance="prompt", value_class="external_asset")},
    )
    ok_param, _, _, pcnt_param = _check_config_slots_feasible(
        t_owned_param,
        m_cfg,
        "slm_compiled",
        wired_slots={"v"},
        grounded_assets={"out_f": "geo03.hfx"},
    )
    assert ok_param and pcnt_param == 1


def test_container_endofunctor_fmap_lifting_composition_and_purity_guard() -> None:
    fn_mod = {
        "module": "fn_ops",
        "morphisms": [
            _morph("MK_FLOATS", "{xs} = [1.0, 2.0, 3.0]", {}, {"xs": _slot("List[float]")}),
            _morph("MK_OPT_SOME", "{x} = 3.0", {}, {"x": _slot("Optional[float]")}),
            _morph("MK_OPT_NONE", "{x} = None", {}, {"x": _slot("Optional[float]")}),
            _morph("DOUBLE", "{out} = (2.0 * {x})", {"x": _slot("float")}, {"out": _slot("float")}),
            _morph("SHIFT_ONE", "{out} = ({x} + 1.0)", {"x": _slot("float")}, {"out": _slot("float")}),
            _morph(
                "MUTATE_VAL",
                "{out} = ({x} + 1.0)",
                {"x": _slot("float")},
                {"out": _slot("float")},
                mutation_type="in_place",
            ),
            _morph(
                "ACQ_VAL",
                "{out} = ({x} + 1.0)",
                {"x": _slot("float", resource_mode="acquire")},
                {"out": _slot("float")},
            ),
        ],
    }
    pipe = StrataPipeline.from_modules([_py_core(), fn_mod])

    # 1. List[float] lifted across DOUBLE and functor composition fmap(SHIFT_ONE) o fmap(DOUBLE)
    res_list = pipe.run("xs = fn_ops::MK_FLOATS()\nys = fn_ops::DOUBLE(x=$xs)\nzs = fn_ops::SHIFT_ONE(x=$ys)")
    assert res_list.ok and "[(" in res_list.code and "for _el in xs]" in res_list.code
    ns: Dict[str, Any] = {}
    exec(compile(res_list.code, "<fmap_list>", "exec"), ns)
    assert ns["ys"] == [2.0, 4.0, 6.0]
    assert ns["zs"] == [3.0, 5.0, 7.0]

    # 2. Optional[float] lifted cleanly handling both 3.0 and None
    res_some = pipe.run("x = fn_ops::MK_OPT_SOME()\ny = fn_ops::DOUBLE(x=$x)")
    assert res_some.ok and "is not None else None" in res_some.code
    ns_some: Dict[str, Any] = {}
    exec(compile(res_some.code, "<fmap_some>", "exec"), ns_some)
    assert ns_some["y"] == 6.0

    res_none = pipe.run("x = fn_ops::MK_OPT_NONE()\ny = fn_ops::DOUBLE(x=$x)")
    assert res_none.ok and "is not None else None" in res_none.code
    ns_none: Dict[str, Any] = {}
    exec(compile(res_none.code, "<fmap_none>", "exec"), ns_none)
    assert ns_none["y"] is None

    # 3. Purity & linearity guards refuse in_place / resource_mode!=value morphisms from fmap lifting
    res_mut = pipe.run("xs = fn_ops::MK_FLOATS()\ny = fn_ops::MUTATE_VAL(x=$xs)")
    assert not res_mut.ok and res_mut.refusal_kind == "UNCOMPOSABLE_TYPES"

    res_acq = pipe.run("xs = fn_ops::MK_FLOATS()\ny = fn_ops::ACQ_VAL(x=$xs)")
    assert not res_acq.ok and res_acq.refusal_kind == "UNCOMPOSABLE_TYPES"


def test_open_context_gamma0_and_closed_monoidal_lambda_term() -> None:
    from language_backend import get_language_backend
    from schema import LanguageSpec

    ctx_mod = {
        "module": "ctx_ops",
        "morphisms": [
            _morph(
                "SCALE_ALL",
                "{out} = [(_el * {factor}) for _el in {xs}]",
                {
                    "xs": _slot("List[float]"),
                    "factor": _slot("float", value_class="literal"),
                },
                {"out": _slot("List[float]")},
            ),
        ],
    }
    pipe = StrataPipeline.from_modules([_py_core(), ctx_mod])

    # Unseeded context must still reject unknown variable cleanly
    res_missing = pipe.run("out = ctx_ops::SCALE_ALL(xs=$xs, factor=$scale)")
    assert not res_missing.ok and res_missing.refusal_kind == "FORMAL_SYNTAX_ERROR"

    # 1. Open-context Gamma_0 seeding allows direct wiring of pre-bound variables
    res_open = pipe.run(
        "out = ctx_ops::SCALE_ALL(xs=$xs, factor=$scale)",
        initial_env={"xs": "List[float]", "scale": "float"},
    )
    assert res_open.ok, res_open.error
    ns_open: Dict[str, Any] = {"xs": [1.0, 2.5], "scale": 4.0}
    exec(compile(res_open.code, "<open_ctx>", "exec"), ns_open)
    assert ns_open["out"] == [4.0, 10.0]

    # 2. Closed-monoidal LambdaTerm wraps executable function with params, defaults & return
    res_fn = pipe.run(
        "out = ctx_ops::SCALE_ALL(xs=$xs, factor=$scale)",
        initial_env={"xs": "List[float]", "scale": "float"},
        function_name="scale_items",
        function_params=["xs", "scale"],
        function_defaults={"scale": 2.0},
    )
    assert res_fn.ok, res_fn.error
    assert "def scale_items(xs, scale=2.0):" in res_fn.code
    assert "return out" in res_fn.code
    ns_fn: Dict[str, Any] = {}
    exec(compile(res_fn.code, "<lambda_term>", "exec"), ns_fn)
    assert ns_fn["scale_items"]([1.5, 3.0]) == [3.0, 6.0]
    assert ns_fn["scale_items"]([1.5, 3.0], scale=3.0) == [4.5, 9.0]

    # 3. Language-agnostic LambdaTerm header & return formatting for brace languages
    rust_spec = LanguageSpec(
        name="rust_demo",
        function_keyword="fn",
        block_suffix=" {",
        return_keyword="return",
        statement_terminator=";",
    )
    rust_backend = get_language_backend(rust_spec)
    assert rust_backend.format_function_header("compute", ["a", "scale"], {"scale": 2.0}) == "fn compute(a, scale=2.0) {"
    assert rust_backend.format_return_statement("out") == "return out;"


def test_gamma0_carrier_entry_prototype_unifies_with_module_typestates(compiled_universe) -> None:
    pipe = StrataPipeline.from_compiled_universe(compiled_universe)
    assert pipe._carrier_prototypes["ndarray"].typestate == "numpy::nd_tensor"
    assert pipe._carrier_prototypes["dataframe"].typestate == "pandas::raw"

    res_np = pipe.run(
        "out = numpy::NUMPY_ARGMAX(array=$a)",
        initial_env={"a": "ndarray"},
    )
    assert res_np.ok, res_np.error
    assert "np.argmax(a" in res_np.code

    res_pd = pipe.run(
        "df_out = pandas::PD_FILLNA_CONST(df=$df, value=0.0)",
        initial_env={"df": "DataFrame"},
    )
    assert res_pd.ok, res_pd.error
    assert "df.fillna(value=0.0)" in res_pd.code


def test_pure_value_cse_deduplicates_identical_calls_but_preserves_stateful_or_distinct_calls() -> None:
    from categorical_planner import CandidateDerivation, DerivationStep
    from coercion_graph import ObjectSignature
    from derivation_lowerer import lower_and_emit
    from intent_ir import IntentTerm, ProgramTerm, TermArg
    from schema import MorphismSpec

    m_pure = MorphismSpec(
        morphism_id="F_PURE",
        docstring="pure calculation",
        code_template="{out} = calc({k})",
        domain={"k": _slot("int", value_class="literal")},
        codomain={"out": _slot("int")},
        mutation_type="pure",
    )
    m_pair = MorphismSpec(
        morphism_id="COMBINE_PAIR",
        docstring="combine pair",
        code_template="{out} = combine({a}, {b})",
        domain={"a": _slot("int"), "b": _slot("int")},
        codomain={"out": _slot("int")},
        mutation_type="pure",
    )
    m_io = MorphismSpec(
        morphism_id="F_IO",
        docstring="io calculation",
        code_template="{out} = io_calc({k})",
        domain={"k": _slot("int", value_class="literal")},
        codomain={"out": _slot("int")},
        mutation_type="io",
    )

    sig_int = ObjectSignature(carrier="int")
    prog_dup = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="dup pure",
        terms=[
            IntentTerm(id="n1", kind="call", intent="f", outputs=["v1"], params={"k": TermArg(value=5, provenance="prompt")}),
            IntentTerm(id="n2", kind="call", intent="f", outputs=["v2"], params={"k": TermArg(value=5, provenance="prompt")}),
            IntentTerm(id="n3", kind="call", intent="pair", inputs=["v1", "v2"], outputs=["v3"]),
        ],
        deliverable="v3",
    )
    deriv_dup = CandidateDerivation(
        steps=(
            DerivationStep(kind="call", intent_term_id="n1", morphism_id="F_PURE", morphism=m_pure, is_coercion=False, domain_wiring={}, output_var="v1", codomain_sig=sig_int, step_cost=0.1),
            DerivationStep(kind="call", intent_term_id="n2", morphism_id="F_PURE", morphism=m_pure, is_coercion=False, domain_wiring={}, output_var="v2", codomain_sig=sig_int, step_cost=0.1),
            DerivationStep(kind="call", intent_term_id="n3", morphism_id="COMBINE_PAIR", morphism=m_pair, is_coercion=False, domain_wiring={"a": "v1", "b": "v2"}, output_var="v3", codomain_sig=sig_int, step_cost=0.1),
        ),
        total_cost=0.3,
        posterior_prob=1.0,
    )
    res_dup = lower_and_emit(deriv_dup, prog_dup)
    assert res_dup.ok, res_dup.error
    assert res_dup.code.count("calc(5)") == 1
    assert "combine(v1, v1)" in res_dup.code

    # Distinct params must not collapse
    prog_diff = prog_dup.model_copy(
        update={
            "terms": [
                IntentTerm(id="n1", kind="call", intent="f", outputs=["v1"], params={"k": TermArg(value=5, provenance="prompt")}),
                IntentTerm(id="n2", kind="call", intent="f", outputs=["v2"], params={"k": TermArg(value=7, provenance="prompt")}),
                IntentTerm(id="n3", kind="call", intent="pair", inputs=["v1", "v2"], outputs=["v3"]),
            ]
        }
    )
    res_diff = lower_and_emit(deriv_dup, prog_diff)
    assert res_diff.ok and res_diff.code.count("calc(") == 2

    # IO / non-pure calls must never collapse even with identical args
    deriv_io = CandidateDerivation(
        steps=(
            DerivationStep(kind="call", intent_term_id="n1", morphism_id="F_IO", morphism=m_io, is_coercion=False, domain_wiring={}, output_var="v1", codomain_sig=sig_int, step_cost=0.1),
            DerivationStep(kind="call", intent_term_id="n2", morphism_id="F_IO", morphism=m_io, is_coercion=False, domain_wiring={}, output_var="v2", codomain_sig=sig_int, step_cost=0.1),
            DerivationStep(kind="call", intent_term_id="n3", morphism_id="COMBINE_PAIR", morphism=m_pair, is_coercion=False, domain_wiring={"a": "v1", "b": "v2"}, output_var="v3", codomain_sig=sig_int, step_cost=0.1),
        ),
        total_cost=0.3,
        posterior_prob=1.0,
    )
    res_io = lower_and_emit(deriv_io, prog_dup)
    assert res_io.ok and res_io.code.count("io_calc(5)") == 2


def test_allow_model_estimated_scalars_flag_and_asset_honesty_guard() -> None:
    from frontends.neural_frontend import SchemaGroundedBinder

    ops_mod = {
        "module": "demo_cv",
        "morphisms": [
            _morph(
                "MAKE_BUF",
                "{buf} = make_buf()",
                {},
                {"buf": _slot("Image")},
            ),
            _morph(
                "OPEN_BUF",
                "{buf} = open_buf({path})",
                {"path": _slot("str", value_class="external_asset")},
                {"buf": _slot("Image")},
            ),
            _morph(
                "APPLY_BLUR",
                "{out} = apply_blur({buf}, {ksize})",
                {
                    "buf": _slot("Image"),
                    "ksize": _slot("int", value_class="literal", invariants=["positive"]),
                },
                {"out": _slot("Image")},
            ),
        ],
    }

    def _stage1_gen(prompt: str, schema: Dict[str, Any], sys_prompt: str, **_kw: Any) -> str:
        if "load missing file" in prompt:
            return json.dumps({
                "assets": {},
                "required_modules": ["demo_cv"],
                "terms": [
                    {"id": "n1", "intent": "OPEN_BUF", "module_hint": "demo_cv", "inputs": [], "outputs": ["b"], "params": {}},
                ],
                "deliverable": "b",
                "ambiguities": [],
            })
        return json.dumps({
            "assets": {},
            "required_modules": ["demo_cv"],
            "terms": [
                {"id": "n1", "intent": "MAKE_BUF", "module_hint": "demo_cv", "inputs": [], "outputs": ["b"], "params": {}},
                {"id": "n2", "intent": "APPLY_BLUR", "module_hint": "demo_cv", "inputs": ["b"], "outputs": ["out"], "params": {}},
            ],
            "deliverable": "out",
            "ambiguities": [],
        })

    def _mk_stage2(proposed_val: Any, *, propose_asset: bool = False):
        def _stage2_gen(_prompt: str, _schema: Dict[str, Any], _sys: str) -> str:
            if propose_asset:
                return json.dumps({"n1": {"path": "invented.png"}})
            return json.dumps({"n2": {"ksize": proposed_val}})
        return _stage2_gen

    def _embed(texts: List[str], **_kw: Any) -> List[List[float]]:
        vecs: List[List[float]] = []
        for t in texts:
            tl = t.lower()
            vecs.append([
                1.0 if "make_buf" in tl or "make buf" in tl else 0.0,
                1.0 if "apply_blur" in tl or "apply blur" in tl else 0.0,
                1.0 if "open_buf" in tl or "open buf" in tl else 0.0,
            ])
        return vecs

    # 1. Strict default (allow_model_estimated_scalars=False) refuses omitted required scalar
    pipe_strict = StrataPipeline.from_modules(
        [_py_core(), ops_mod],
        has_llm=True,
        generate_fn=_stage1_gen,
        embed_fn=_embed,
        schema_bind_fn=SchemaGroundedBinder(_mk_stage2(5)).bind,
        allow_model_estimated_scalars=False,
    )
    r_strict = pipe_strict.run("create buffer and blur it without specifying ksize")
    assert not r_strict.ok and r_strict.refusal_kind == "UNDER_SPECIFIED"

    # 2. Opt-in allow_model_estimated_scalars=True accepts refinement-valid estimated scalar
    pipe_est = StrataPipeline.from_modules(
        [_py_core(), ops_mod],
        has_llm=True,
        generate_fn=_stage1_gen,
        embed_fn=_embed,
        schema_bind_fn=SchemaGroundedBinder(_mk_stage2(5)).bind,
        allow_model_estimated_scalars=True,
    )
    r_est = pipe_est.run("create buffer and blur it without specifying ksize")
    assert r_est.ok, r_est.error
    assert "apply_blur(b, 5)" in r_est.code
    assert r_est.lowered_steps[-1].param_provenance.get("ksize") == "MODEL_ESTIMATED"

    # 3. Refinement-violating estimated scalar is still rejected cleanly
    pipe_bad = StrataPipeline.from_modules(
        [_py_core(), ops_mod],
        has_llm=True,
        generate_fn=_stage1_gen,
        embed_fn=_embed,
        schema_bind_fn=SchemaGroundedBinder(_mk_stage2(-3)).bind,
        allow_model_estimated_scalars=True,
    )
    r_bad = pipe_bad.run("create buffer and blur it without specifying ksize")
    assert not r_bad.ok and r_bad.refusal_kind == "UNDER_SPECIFIED"

    # 4. External assets can NEVER be estimated even when allow_model_estimated_scalars=True
    pipe_asset = StrataPipeline.from_modules(
        [_py_core(), ops_mod],
        has_llm=True,
        generate_fn=_stage1_gen,
        embed_fn=_embed,
        schema_bind_fn=SchemaGroundedBinder(_mk_stage2(None, propose_asset=True)).bind,
        allow_model_estimated_scalars=True,
    )
    r_asset = pipe_asset.run("load missing file without naming path")
    assert not r_asset.ok and r_asset.refusal_kind == "MISSING_EXTERNAL_ASSET"


def test_dotted_morphism_prefix_resolves_to_loaded_module() -> None:
    bfcl_mod = {
        "module": "bfcl_tools",
        "morphisms": [
            _morph(
                "prob_dist.binomial",
                "{result} = prob_dist.binomial(n={n}, p={p})",
                {"n": _slot("int", value_class="literal"), "p": _slot("float", value_class="literal")},
                {"result": _slot("float")},
            )
        ],
    }

    def _gen(_prompt: str, _schema: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": ["prob_dist"],
            "terms": [
                {
                    "id": "n1",
                    "intent": "prob_dist.binomial",
                    "module_hint": "prob_dist",
                    "inputs": [],
                    "outputs": ["res"],
                    "params": {"n": 10, "p": 0.5},
                }
            ],
            "deliverable": "res",
            "ambiguities": [],
        })

    def _emb(texts: List[str], **_kw: Any) -> List[List[float]]:
        return [[1.0] for _ in texts]

    pipe = StrataPipeline.from_modules([_py_core(), bfcl_mod], has_llm=True, generate_fn=_gen, embed_fn=_emb)
    res = pipe.run("compute prob_dist binomial probability for n=10 p=0.5")
    assert res.ok, res.error
    assert "prob_dist.binomial(n=10, p=0.5)" in res.code


def test_phase11_gamma0_symbol_separation_and_graded_effect_bracketing(compiled_universe) -> None:
    np_mod = json.loads((ROOT_DIR / "modules" / "numpy.json").read_text(encoding="utf-8"))
    pg_mod = json.loads((ROOT_DIR / "modules" / "pygame.json").read_text(encoding="utf-8"))
    pg_mids = {m["morphism_id"]: m for m in pg_mod["morphisms"]}

    # 1. Stage-1 emits symbol string 'a' inside params["array"] for ndarray data slot -> must wire symbol `a`, never literal `'a'`
    def _gen_np(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": [],
            "terms": [
                {
                    "id": "n1",
                    "intent": "reshape array two dimensional rows cols",
                    "module_hint": "numpy",
                    "inputs": [],
                    "outputs": ["result"],
                    "params": {"array": "a", "rows": 2, "cols": 2},
                }
            ],
            "deliverable": "result",
            "ambiguities": [],
        })

    def _emb_np(texts: List[str], **_kw: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for tx in texts:
            tl = tx.lower()
            is_r2d = ("numpy_reshape_2d" in tl) or ("rows" in tl and "cols" in tl)
            out.append([1.0 if is_r2d else 0.1, 0.1])
        return out

    pipe_np = StrataPipeline.from_modules(
        [_py_core(), np_mod],
        has_llm=True,
        generate_fn=_gen_np,
        embed_fn=_emb_np,
        rerank_fn=lambda _q, docs: [0.95 if "NUMPY_RESHAPE_2D" in d else 0.2 for d in docs],
    )
    res_np = pipe_np.run("reshape a to 2 by 2", initial_env={"a": "ndarray"})
    assert res_np.ok, res_np.error
    assert "np.reshape(a, (2, 2))" in res_np.code
    assert "'a'" not in res_np.code

    def _emb_fixed(texts: List[str], **_kw: Any) -> List[List[float]]:
        return [[1.0] for _ in texts]

    # 2. Graded effect handler in slm_compiled mode auto-acquires pygame::font and auto-releases at exit;
    #    formal_syntax remains strict and refuses missing explicit acquire.
    font_sub_mod = {
        "module": "pygame",
        "typestates": pg_mod.get("typestates"),
        "types": pg_mod.get("types"),
        "morphisms": [
            pg_mids["PYGAME_FONT_INIT"],
            pg_mids["PYGAME_FONT_SYSFONT"],
            pg_mids["PYGAME_FONT_QUIT"],
        ],
    }

    def _gen_font(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": ["pygame"],
            "terms": [
                {
                    "id": "n1",
                    "intent": "create system font",
                    "module_hint": "pygame",
                    "inputs": [],
                    "outputs": ["f1"],
                    "params": {"name": "arial", "size": 24, "bold": False, "italic": False},
                }
            ],
            "deliverable": "f1",
            "ambiguities": [],
        })

    pipe_pg = StrataPipeline.from_modules(
        [_py_core(), font_sub_mod],
        has_llm=True,
        generate_fn=_gen_font,
        embed_fn=_emb_fixed,
    )
    res_pg = pipe_pg.run("create arial font size 24")
    assert res_pg.ok, res_pg.error
    assert "pygame.font.init()" in res_pg.code
    assert "pygame.font.SysFont(" in res_pg.code
    assert "pygame.font.quit()" in res_pg.code

    pipe_pg_formal = StrataPipeline.from_modules([_py_core(), font_sub_mod])
    res_pg_formal = pipe_pg_formal.run('f1 = pygame::PYGAME_FONT_SYSFONT(name="arial", size=24)')
    assert not res_pg_formal.ok and "ambient_not_acquired" in (res_pg_formal.error or "")


def test_phase12_parametric_prerequisite_and_lifo_cleanup(compiled_universe) -> None:
    sq_mod = json.loads((ROOT_DIR / "modules" / "sqlite3.json").read_text(encoding="utf-8"))
    cryo_mod = json.loads((ROOT_DIR / "benchmarks" / "fixtures" / "cryopulse" / "cryopulse.json").read_text(encoding="utf-8"))

    def _emb_sq(texts: List[str], **_kw: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for tx in texts:
            tl = tx.lower()
            out.append([
                1.0 if "connect" in tl or "open" in tl else 0.0,
                1.0 if "execute" in tl or "sql" in tl else 0.0,
                1.0 if "close" in tl else 0.0,
                1.0 if "vessel" in tl or "open_cryo" in tl else 0.0,
                1.0 if "squid" in tl or "flux trace" in tl else 0.0,
            ])
        return out

    # 1. SQLITE_CONNECT_URI -> (auto SQLITE_CURSOR) -> SQLITE_EXECUTE -> (LIFO auto SQLITE_CURSOR_CLOSE) -> SQLITE_CLOSE
    def _gen_sq(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {"db": ":memory:"},
            "required_modules": ["sqlite3"],
            "terms": [
                {"id": "n1", "intent": "open sqlite connection uri", "module_hint": "sqlite3", "inputs": ["db"], "outputs": ["conn"], "params": {"uri": ":memory:"}},
                {"id": "n2", "intent": "execute sql query", "module_hint": "sqlite3", "inputs": ["conn"], "outputs": ["res"], "params": {"sql": "SELECT 1"}},
                {"id": "n3", "intent": "close sqlite connection", "module_hint": "sqlite3", "inputs": ["conn"], "outputs": ["done"], "params": {}},
            ],
            "deliverable": "res",
            "ambiguities": [],
        })

    def _rerank_sq(q: str, docs: List[str]) -> List[float]:
        ql = q.lower()
        scores: List[float] = []
        for d in docs:
            if "connect" in ql and "SQLITE_CONNECT_URI" in d:
                scores.append(0.96)
            elif "execute" in ql and "SQLITE_EXECUTE" in d and "SQLITE_EXECUTE_PARAMS" not in d and "SQLITE_EXECUTEMANY" not in d:
                scores.append(0.96)
            elif "close" in ql and "SQLITE_CLOSE" in d and "SQLITE_CURSOR_CLOSE" not in d:
                scores.append(0.96)
            else:
                scores.append(0.2)
        return scores

    from gevr_sandbox import GEVRSandbox

    pipe_sq = StrataPipeline.from_modules(
        [_py_core(), sq_mod],
        has_llm=True,
        generate_fn=_gen_sq,
        embed_fn=_emb_sq,
        rerank_fn=_rerank_sq,
    )
    res_sq = pipe_sq.run('open sqlite ":memory:", execute "SELECT 1", and close connection')
    assert res_sq.ok, res_sq.error
    assert ".cursor()" in res_sq.code
    assert ".execute('SELECT 1')" in res_sq.code
    assert res_sq.code.index(".close()") < res_sq.code.rindex(".close()")
    sb_res = GEVRSandbox().execute(res_sq.code)
    assert sb_res["success"] is True, sb_res

    # 2. Parametric prerequisite bridge (CRYOPULSE_ENERGIZE_FLUX_COIL needs required rail_id) -> strict UNDER_SPECIFIED when omitted
    def _gen_cryo(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": ["cryopulse"],
            "terms": [
                {"id": "n1", "intent": "open cryo vessel", "module_hint": "cryopulse", "inputs": [], "outputs": ["v1"], "params": {"chamber_tag": "DR-1"}},
                {"id": "n2", "intent": "sample squid flux", "module_hint": "cryopulse", "inputs": ["v1"], "outputs": ["tr"], "params": {}},
                {"id": "n3", "intent": "vent cryo vessel", "module_hint": "cryopulse", "inputs": ["v1"], "outputs": ["done"], "params": {}},
            ],
            "deliverable": "tr",
            "ambiguities": [],
        })

    def _rerank_cryo(q: str, docs: List[str]) -> List[float]:
        ql = q.lower()
        scores: List[float] = []
        for d in docs:
            if "open" in ql and "CRYOPULSE_OPEN_CRYO_VESSEL" in d:
                scores.append(0.96)
            elif "sample" in ql and "CRYOPULSE_SAMPLE_SQUID_FLUX" in d:
                scores.append(0.96)
            elif "vent" in ql and "CRYOPULSE_VENT_CRYO_VESSEL" in d:
                scores.append(0.96)
            else:
                scores.append(0.2)
        return scores

    pipe_cryo = StrataPipeline.from_modules(
        [_py_core(), cryo_mod],
        has_llm=True,
        generate_fn=_gen_cryo,
        embed_fn=lambda texts, **_kw: [[1.0] for _ in texts],
        rerank_fn=_rerank_cryo,
    )
    res_cryo = pipe_cryo.run("open cryo vessel 'DR-1', sample squid flux, vent vessel")
    assert not res_cryo.ok and res_cryo.refusal_kind == "UNDER_SPECIFIED", (res_cryo.refusal_kind, res_cryo.error)
    assert "rail_id" in (res_cryo.error or "")


def test_phase12_products_and_ccc_optics_compiled(compiled_universe) -> None:
    pipe = StrataPipeline.from_compiled_universe(compiled_universe)
    assert pipe._carrier_prototypes["axes"].typestate == "matplotlib::axes_initialized"

    res_shape = pipe.run("s = numpy::NUMPY_SHAPE(array=$a)", initial_env={"a": "ndarray"})
    assert res_shape.ok and "s = a.shape" in res_shape.code

    res_cmp = pipe.run(
        'b = python_core::PYTHON_COMPARE(lhs=$x, op="==", rhs=$y)',
        initial_env={"x": "int", "y": "int"},
    )
    assert res_cmp.ok and "x == y" in res_cmp.code

    res_fn = pipe.run('fn_h = control_flow::CF_FUNCTION_DEF(fn_name="f", arg_names="x")')
    assert res_fn.ok and "def f(x):" in res_fn.code


def test_phase13_hm_lambda_target_var_product_return_and_raii_move(lab_pipe, compiled_universe) -> None:
    # 1. NL RAII closes user-opened linear rig when not returned, while formal_syntax keeps UNCLOSED_RESOURCE
    def _gen_rig(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": ["lab"],
            "terms": [
                {"id": "n1", "intent": "open rig", "module_hint": "lab", "inputs": [], "outputs": ["r"], "params": {}},
                {"id": "n2", "intent": "read rig", "module_hint": "lab", "inputs": ["r"], "outputs": ["val"], "params": {}},
            ],
            "deliverable": "val",
            "ambiguities": [],
        })

    nl_lab = StrataPipeline.from_modules(
        [_py_core(), _lab_rig_module()],
        has_llm=True,
        generate_fn=_gen_rig,
        embed_fn=lambda texts, **_kw: [[1.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.95 if (("open" in q and "OPEN_RIG" in d) or ("read" in q and "READ_RIG" in d)) else 0.2 for d in docs],
    )
    res_raii = nl_lab.run("open rig and read rig")
    assert res_raii.ok, res_raii.error
    assert "close_rig(r)" in res_raii.code

    res_formal = lab_pipe.run("r = lab::OPEN_RIG()\nval = lab::READ_RIG(rig=$r)")
    assert not res_formal.ok and res_formal.refusal_kind == "UNCLOSED_RESOURCE"

    # 2. HM lambda parameter unification + target_var + product return_vars on compiled universe
    def _gen_df(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": ["pandas"],
            "terms": [
                {"id": "n1", "intent": "drop missing rows", "module_hint": "pandas", "inputs": ["df"], "outputs": ["clean"], "params": {}},
                {"id": "n2", "intent": "describe dataframe", "module_hint": "pandas", "inputs": ["clean"], "outputs": ["summary"], "params": {}},
            ],
            "deliverable": "summary",
            "ambiguities": [],
        })

    def _rerank_df(q: str, docs: List[str]) -> List[float]:
        ql = q.lower()
        return [
            0.96 if (("drop" in ql and "PD_DROPNA" in d) or ("describe" in ql and "PD_DESCRIBE" in d)) else 0.1
            for d in docs
        ]

    nl_pipe = StrataPipeline.from_compiled_universe(
        compiled_universe,
        has_llm=True,
        generate_fn=_gen_df,
        embed_fn=lambda texts, **_kw: [[1.0] for _ in texts],
        rerank_fn=_rerank_df,
    )
    # Unannotated lambda param `df` instantiates cleanly as DataFrame via HM unification
    fn_res = nl_pipe.run(
        "drop missing rows from df and describe df",
        function_name="task_func",
        function_params=["df"],
        return_vars=["clean", "summary"],
    )
    assert fn_res.ok, fn_res.error
    assert "def task_func(df):" in fn_res.code
    assert "return clean, summary" in fn_res.code

    # Script target_var binds terminal output symbol `result = summary`
    sc_res = nl_pipe.run(
        "drop missing rows from df and describe df",
        initial_env={"df": "DataFrame"},
        target_var="result",
        synthesis_mode="judgment1_only",
    )
    assert sc_res.ok, sc_res.error
    assert "result = summary" in sc_res.code

    # 3. Terminal-object unit prerequisite (1 -> Figure x Axes) + move semantics preserving fig when ax returned
    from coercion_graph import ObjectSignature

    def _gen_plot(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": ["matplotlib"],
            "terms": [
                {"id": "n1", "intent": "plot x y line chart", "module_hint": "matplotlib", "inputs": ["x", "y"], "outputs": ["ax"], "params": {}},
            ],
            "deliverable": "ax",
            "ambiguities": [],
        })

    plot_pipe = StrataPipeline.from_compiled_universe(
        compiled_universe,
        has_llm=True,
        generate_fn=_gen_plot,
        embed_fn=lambda texts, **_kw: [[1.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.97 if "matplotlib_ax_plot" in d else 0.1 for d in docs],
    )
    p_res = plot_pipe.run(
        "plot x against y",
        initial_env={
            "x": ObjectSignature(carrier="ndarray", properties=(("dtype", "float64"), ("rank", 1))),
            "y": ObjectSignature(carrier="ndarray", properties=(("dtype", "float64"), ("rank", 1))),
        },
        function_name="make_plot",
        function_params=["x", "y"],
        synthesis_mode="judgment1_only",
    )
    assert p_res.ok, p_res.error
    assert "plt.subplots" in p_res.code
    assert "plt.close(" not in p_res.code  # fig ownership transferred via returned ax


def test_phase14_core_calculus_expr_and_cegis_verifier(compiled_universe) -> None:
    from core_calculus import validate_core_expr

    # 1. Core calculus security & scoping
    bad_dunder = validate_core_expr("x.__class__", {"x"})
    assert not bad_dunder.ok
    bad_call = validate_core_expr("__import__('os')", {"x"})
    assert not bad_call.ok
    bad_free = validate_core_expr("y + 1", {"x"})
    assert not bad_free.ok
    assert not validate_core_expr("lambda col: col / col.sum()", set()).ok
    np_pure = set(compiled_universe.pure_methods_by_module.get("numpy", ()))
    good_lam = validate_core_expr("lambda col: col / col.sum()", set(), extra_pure_methods=np_pure)
    assert good_lam.ok and good_lam.inferred_carrier.startswith("Callable")

    # 2. End-to-end kind="expr" inside ProgramTerm + open compound symbol tuple in params
    def _gen_expr(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": ["numpy"],
            "terms": [
                {"id": "n1", "kind": "expr", "intent": "row count", "inputs": ["a"], "outputs": ["rows"], "expr": "a.shape[0]"},
                {"id": "n2", "kind": "call", "intent": "reshape array", "module_hint": "numpy", "inputs": ["a"], "outputs": ["out"], "params": {"new_shape": ["rows", "m"]}},
            ],
            "deliverable": "out",
            "ambiguities": [],
        })

    expr_pipe = StrataPipeline.from_compiled_universe(
        compiled_universe,
        has_llm=True,
        generate_fn=_gen_expr,
        embed_fn=lambda texts, **_kw: [[1.0] for _ in texts],
        rerank_fn=lambda q, docs: [0.97 if "NUMPY_RESHAPE_ND" in d else 0.1 for d in docs],
    )
    e_res = expr_pipe.run(
        "reshape a to (rows, m)",
        initial_env={"a": "ndarray", "m": "int"},
        target_var="result",
        synthesis_mode="judgment1_only",
    )
    assert e_res.ok, e_res.error
    assert "rows = a.shape[0]" in e_res.code
    assert "[rows, m]" in e_res.code
    assert "result = out" in e_res.code

    # 3. Optional CEGIS candidate_verifier disambiguates tied AMBIGUITY candidates
    amb_mod = {
        "module": "amb",
        "typestates": {"module": "amb", "states": []},
        "morphisms": [
            {
                "morphism_id": "AMB_A",
                "module_name": "amb",
                "docstring": "compute metric alpha",
                "code_template": "{out} = alpha({x})",
                "dependencies": [],
                "domain": {"x": {"carrier": "int", "typestate": "any", "accepted_states": [], "properties": {}, "property_polymorphic": False, "invariants": [], "value_class": "data", "resource_mode": "value", "required": True}},
                "codomain": {"out": {"carrier": "int", "typestate": "any", "accepted_states": [], "properties": {}, "property_polymorphic": False, "invariants": [], "value_class": "data", "resource_mode": "value"}},
                "effects": [],
                "mutation_type": "pure",
            },
            {
                "morphism_id": "AMB_B",
                "module_name": "amb",
                "docstring": "compute metric beta",
                "code_template": "{out} = beta({x})",
                "dependencies": [],
                "domain": {"x": {"carrier": "int", "typestate": "any", "accepted_states": [], "properties": {}, "property_polymorphic": False, "invariants": [], "value_class": "data", "resource_mode": "value", "required": True}},
                "codomain": {"out": {"carrier": "int", "typestate": "any", "accepted_states": [], "properties": {}, "property_polymorphic": False, "invariants": [], "value_class": "data", "resource_mode": "value"}},
                "effects": [],
                "mutation_type": "pure",
            },
        ],
    }

    def _gen_amb(_p: str, _s: Dict[str, Any], _sys: str, **_kw: Any) -> str:
        return json.dumps({
            "assets": {},
            "required_modules": ["amb"],
            "terms": [{"id": "n1", "intent": "compute metric", "module_hint": "amb", "inputs": ["x"], "outputs": ["y"], "params": {}}],
            "deliverable": "y",
            "ambiguities": [],
        })

    amb_pipe = StrataPipeline.from_modules(
        [_py_core(), amb_mod],
        has_llm=True,
        generate_fn=_gen_amb,
        embed_fn=lambda texts, **_kw: [[1.0] for _ in texts],
        rerank_fn=lambda _q, docs: [0.95 for _ in docs],
    )
    amb_fail = amb_pipe.run("compute metric on x", initial_env={"x": "int"}, synthesis_mode="judgment1_only")
    assert not amb_fail.ok and amb_fail.refusal_kind == "AMBIGUITY"
    amb_ok = amb_pipe.run(
        "compute metric on x",
        initial_env={"x": "int"},
        candidate_verifier=lambda code: "beta(" in code,
        synthesis_mode="judgment1_only",
    )
    assert amb_ok.ok and "y = beta(x)" in amb_ok.code
