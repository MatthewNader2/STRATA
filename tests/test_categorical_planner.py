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
