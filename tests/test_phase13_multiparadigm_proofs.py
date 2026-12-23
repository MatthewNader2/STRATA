"""Phase 13 proof suite: 4 radically different paradigms purely from declarative JSON manifests (zero src/ edits)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, List

from src.assurance import (
    LINEAR_RESOURCES_VERIFIED,
    SECURITY_CLEAN,
    SYNTAX_VALID,
    TYPES_VERIFIED,
    AssuranceLattice,
    AssuranceVector,
)
from src.certificates import verify_certificate
from src.intent_ir import IntentTerm, ProgramTerm, TermArg
from src.schema import ModuleManifest
from src.strata_pipeline import StrataPipeline

MULTILANG_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures" / "multilang"


def _load_manifest(rel_path: str) -> ModuleManifest:
    raw = json.loads((MULTILANG_DIR / rel_path).read_text(encoding="utf-8"))
    return ModuleManifest(**raw)


def test_paradigm1_rust_lifetimes_closures_linear_and_live_rustc() -> None:
    rust_core = _load_manifest("rust/rust_core.json")
    rust_lt = _load_manifest("rust/rust_lifetimes.json")
    pipe = StrataPipeline.from_modules([rust_core, rust_lt])

    # 1. 'static <: 'session succeeds with 0 coercions & certifies active_axes=["lifetime"]
    res_static = pipe.run(
        "s = rust_lifetimes::RUST_SLICE_STATIC()\n"
        "val = rust_lifetimes::RUST_READ_SESSION_SLICE(slice=$s)",
        execute=False,
    )
    assert res_static.ok, f"Expected static->session pass: {res_static.refusal_kind} {res_static.error}"
    assert res_static.certificate_tier == "CERTIFIED_SMC"
    assert res_static.coercion_count == 0
    assert res_static.derivation is not None
    assert "lifetime" in res_static.derivation.active_axes
    assert res_static.certificate is not None
    rust_frag_spec = rust_core.language_spec.model_copy(update={"syntax_check_cmd": None, "type_check_cmd": None})
    v_static = verify_certificate(
        res_static.certificate,
        modules=[rust_core, rust_lt],
        language_spec=rust_frag_spec,
        require_certified=True,
    )
    assert v_static.ok and v_static.strict_certified

    # 2. 'local </: 'session is statically rejected
    res_local = pipe.run(
        "s = rust_lifetimes::RUST_SLICE_LOCAL()\n"
        "val = rust_lifetimes::RUST_READ_SESSION_SLICE(slice=$s)",
        execute=False,
    )
    assert not res_local.ok
    assert res_local.refusal_kind == "UNCOMPOSABLE_TYPES"

    # 3. 1st-order Rust closure lowering (|x| ...)
    prog_closure = ProgramTerm(
        raw_prompt="apply rust closure to integer",
        terms=[
            IntentTerm(
                id="cb",
                kind="lambda",
                intent="double integer",
                lambda_params={"x": "i64"},
                body=[
                    IntentTerm(
                        id="dbl",
                        kind="call",
                        intent="RUST_DOUBLE_I64",
                        module_hint="rust_lifetimes",
                        inputs=["x"],
                        outputs=["y"],
                        params={},
                    )
                ],
                outputs=["cb"],
                return_carrier="i64",
            ),
            IntentTerm(
                id="call_map",
                kind="call",
                intent="RUST_MAP_INT_CLOSURE",
                module_hint="rust_lifetimes",
                inputs=["cb"],
                outputs=["res"],
                params={
                    "val": TermArg(value=21, value_class="literal"),
                },
            ),
        ],
        deliverable="res",
        source_mode="formal_syntax",
    )
    res_cb = pipe.run("rust closure", program_override=prog_closure, execute=False)
    assert res_cb.ok, f"Rust closure failed: {res_cb.refusal_kind} {res_cb.error}"
    assert res_cb.certificate_tier == "CERTIFIED_SMC"
    assert res_cb.derivation is not None and res_cb.derivation.max_order == 1
    assert "|" in res_cb.code or "fn cb(x)" in res_cb.code

    # 4. Unclosed non-deliverable RustBuf linear handle is statically rejected
    res_leak = pipe.run(
        "rb = rust_core::RUST_BUF_OPEN(capacity=16)\n"
        "s = rust_lifetimes::RUST_SLICE_STATIC()\n"
        "val = rust_lifetimes::RUST_READ_SESSION_SLICE(slice=$s)",
        execute=False,
    )
    assert not res_leak.ok
    assert res_leak.refusal_kind == "UNCLOSED_RESOURCE"

    # 5. Live rustc JSON CEGIS earns COMPILER_VERIFIED and replays strictly
    if shutil.which("rustc") is not None:
        calls: List[str] = []

        def _rust_slm(user_msg: str, _schema: Any, _sys_msg: str, **_kw: Any) -> str:
            calls.append(str(user_msg))
            if len(calls) == 1:
                return '```rust\npub fn borrow_len(s: &[i64]) -> usize { let x: i64 = "bad"; s.len() }\n```'
            return "```rust\npub fn borrow_len(s: &[i64]) -> usize { s.len() }\n```"

        pipe_tc = StrataPipeline.from_modules(
            [rust_core, rust_lt],
            has_llm=True,
            generate_fn=_rust_slm,
            enable_bidirectional_elaboration=True,
            max_elaboration_repairs=2,
        )
        res_tc = pipe_tc.run(
            "write a rust function borrow_len(s: &[i64]) -> usize returning slice length",
            synthesis_mode="elaboration",
            execute=False,
        )
        assert res_tc.ok and res_tc.certificate_tier == "COMPILER_VERIFIED"
        assert len(calls) == 2 and "E0308" in calls[1]
        assert res_tc.certificate is not None
        v_tc = verify_certificate(
            res_tc.certificate,
            modules=[rust_core, rust_lt],
            require_certified=True,
        )
        assert v_tc.ok and v_tc.strict_certified
        assert v_tc.checks.get("compiler_replay") is True


def test_paradigm2_ts_react_higher_order_ui_and_effect_rows() -> None:
    ts_mod = _load_manifest("ts_react/ts_react.json")
    pipe = StrataPipeline.from_modules([ts_mod])

    # 1. 1st-order UI callback lowering: (evt) => dispatchClick(evt);
    prog_1st = ProgramTerm(
        raw_prompt="render button with click handler",
        terms=[
            IntentTerm(
                id="h1",
                kind="lambda",
                intent="dispatch click",
                lambda_params={"evt": "ClickEvent"},
                body=[
                    IntentTerm(
                        id="d1",
                        kind="call",
                        intent="TS_REACT_DISPATCH_CLICK",
                        module_hint="ts_react",
                        inputs=["evt"],
                        outputs=["_"],
                        params={},
                    )
                ],
                outputs=["h1"],
                return_carrier="void",
            ),
            IntentTerm(
                id="btn",
                kind="call",
                intent="TS_REACT_ON_CLICK",
                module_hint="ts_react",
                inputs=["h1"],
                outputs=["node"],
                params={
                    "label": TermArg(value="Submit", value_class="literal"),
                },
            ),
        ],
        deliverable="node",
        source_mode="formal_syntax",
    )
    res_1st = pipe.run(
        "render ui button",
        program_override=prog_1st,
        allowed_effect_rows=["pure", "dom", "state"],
        execute=False,
    )
    assert res_1st.ok, f"TS/React 1st-order failed: {res_1st.refusal_kind} {res_1st.error}"
    assert res_1st.certificate_tier == "CERTIFIED_SMC"
    assert "=>" in res_1st.code or "function h1(evt)" in res_1st.code
    assert res_1st.derivation is not None
    assert "dom" in res_1st.derivation.effect_rows
    assert "state" in res_1st.derivation.effect_rows
    assert res_1st.certificate is not None
    v_1st = verify_certificate(res_1st.certificate, modules=[ts_mod], require_certified=True)
    assert v_1st.ok and v_1st.strict_certified

    # 2. 2nd-order middleware combinator: max_order == 2
    prog_2nd = ProgramTerm(
        raw_prompt="wrap click handler with audit middleware",
        terms=[
            IntentTerm(
                id="base_h",
                kind="lambda",
                intent="base click handler",
                lambda_params={"evt": "ClickEvent"},
                body=[
                    IntentTerm(
                        id="d2",
                        kind="call",
                        intent="TS_REACT_DISPATCH_CLICK",
                        module_hint="ts_react",
                        inputs=["evt"],
                        outputs=["_"],
                        params={},
                    )
                ],
                outputs=["base_h"],
                return_carrier="void",
            ),
            IntentTerm(
                id="mw",
                kind="lambda",
                intent="audit middleware",
                lambda_params={"inner": "ClickEvent -> void"},
                body=[
                    IntentTerm(
                        id="aw",
                        kind="call",
                        intent="TS_REACT_AUDIT_WRAPPER",
                        module_hint="ts_react",
                        inputs=["inner"],
                        outputs=["out_cb"],
                        params={},
                    )
                ],
                outputs=["mw"],
                return_carrier="ClickEvent -> void",
            ),
            IntentTerm(
                id="wrapped",
                kind="call",
                intent="TS_REACT_WRAP_HANDLER",
                module_hint="ts_react",
                inputs=["mw", "base_h"],
                outputs=["final_h"],
                params={},
            ),
            IntentTerm(
                id="btn2",
                kind="call",
                intent="TS_REACT_ON_CLICK",
                module_hint="ts_react",
                inputs=["final_h"],
                outputs=["ui"],
                params={
                    "label": TermArg(value="Save", value_class="literal"),
                },
            ),
        ],
        deliverable="ui",
        source_mode="formal_syntax",
    )
    res_2nd = pipe.run(
        "render audited ui button",
        program_override=prog_2nd,
        allowed_effect_rows=["pure", "dom", "state"],
        execute=False,
    )
    assert res_2nd.ok, f"TS/React 2nd-order failed: {res_2nd.refusal_kind} {res_2nd.error}"
    assert res_2nd.derivation is not None and res_2nd.derivation.max_order == 2
    assert res_2nd.certificate is not None
    v_2nd = verify_certificate(res_2nd.certificate, modules=[ts_mod], require_certified=True)
    assert v_2nd.ok and v_2nd.strict_certified

    # 3. Effect row violation: "net" disallowed under ["pure", "dom", "state"]
    res_net = pipe.run(
        'node = ts_react::TS_REACT_FETCH_REMOTE(endpoint="/api/view")',
        allowed_effect_rows=["pure", "dom", "state"],
        execute=False,
    )
    assert not res_net.ok
    assert res_net.refusal_kind == "EFFECT_ROW_VIOLATION"


def test_paradigm3_wasm_stack_depth_monoid_and_linear_memory() -> None:
    wasm_mod = _load_manifest("wasm/wasm_core.json")
    pipe = StrataPipeline.from_modules([wasm_mod])

    # 1. Shallow stack (depth 2 <= 4) with balanced alloc/borrow/free -> CERTIFIED_SMC
    res_ok = pipe.run(
        "mem = wasm_core::WASM_MEM_ALLOC()\n"
        "val = wasm_core::WASM_COMPUTE_SHALLOW(mem=$mem)\n"
        "out = wasm_core::WASM_EMIT_BOUNDED(val=$val)\n"
        "done = wasm_core::WASM_MEM_FREE(mem=$mem)",
        execute=False,
    )
    assert res_ok.ok, f"Expected Wasm shallow pass: {res_ok.refusal_kind} {res_ok.error}"
    assert res_ok.certificate_tier == "CERTIFIED_SMC"
    assert res_ok.derivation is not None
    assert "stack_depth" in res_ok.derivation.active_axes
    assert res_ok.certificate is not None
    v_ok = verify_certificate(res_ok.certificate, modules=[wasm_mod], require_certified=True)
    assert v_ok.ok and v_ok.strict_certified

    # 2. Deep stack overflow (depth 8 > 4) -> statically rejected
    res_overflow = pipe.run(
        "mem = wasm_core::WASM_MEM_ALLOC()\n"
        "val = wasm_core::WASM_COMPUTE_DEEP(mem=$mem)\n"
        "out = wasm_core::WASM_EMIT_BOUNDED(val=$val)\n"
        "done = wasm_core::WASM_MEM_FREE(mem=$mem)",
        execute=False,
    )
    assert not res_overflow.ok
    assert res_overflow.refusal_kind == "UNCOMPOSABLE_TYPES"

    # 3. Missing linear memory free -> UNCLOSED_RESOURCE
    res_leak = pipe.run(
        "mem = wasm_core::WASM_MEM_ALLOC()\n"
        "val = wasm_core::WASM_COMPUTE_SHALLOW(mem=$mem)\n"
        "out = wasm_core::WASM_EMIT_BOUNDED(val=$val)",
        execute=False,
    )
    assert not res_leak.ok
    assert res_leak.refusal_kind == "UNCLOSED_RESOURCE"


def test_paradigm4_ifc_taint_noninterference_and_audited_declassify() -> None:
    ifc_mod = _load_manifest("ifc/ifc_policy.json")
    pipe = StrataPipeline.from_modules([ifc_mod])

    # 1. public -> secret flows directly with 0 coercions
    res_up = pipe.run(
        "r = ifc_policy::IFC_READ_PUBLIC()\n"
        "out = ifc_policy::IFC_WRITE_SECRET_SINK(rec=$r)",
        execute=False,
    )
    assert res_up.ok, f"Expected public->secret pass: {res_up.refusal_kind} {res_up.error}"
    assert res_up.certificate_tier == "CERTIFIED_SMC"
    assert res_up.coercion_count == 0
    assert res_up.derivation is not None
    assert "sec_level" in res_up.derivation.active_axes

    # 2. Non-interference: secret -> public with coercions disabled is rejected
    pipe_no_coerce = StrataPipeline.from_modules([ifc_mod], max_coercion_hops=0)
    res_block = pipe_no_coerce.run(
        "r = ifc_policy::IFC_READ_SECRET()\n"
        "out = ifc_policy::IFC_WRITE_PUBLIC_SINK(rec=$r)",
        execute=False,
    )
    assert not res_block.ok
    assert res_block.refusal_kind == "UNCOMPOSABLE_TYPES"

    # 3. Audited declassification: secret -> public inserts 1-hop IFC_DECLASSIFY coercion
    res_dec = pipe.run(
        "r = ifc_policy::IFC_READ_SECRET()\n"
        "out = ifc_policy::IFC_WRITE_PUBLIC_SINK(rec=$r)",
        execute=False,
    )
    assert res_dec.ok, f"Expected audited declassify pass: {res_dec.refusal_kind} {res_dec.error}"
    assert res_dec.certificate_tier == "CERTIFIED_SMC"
    assert res_dec.coercion_count == 1
    assert res_dec.derivation is not None
    assert "sec_level" in res_dec.derivation.active_axes
    assert "audit" in res_dec.derivation.effect_rows
    assert "egress" in res_dec.derivation.effect_rows
    assert res_dec.certificate is not None
    v_dec = verify_certificate(res_dec.certificate, modules=[ifc_mod], require_certified=True)
    assert v_dec.ok and v_dec.strict_certified


def test_cross_paradigm_assurance_composition() -> None:
    rust_core = _load_manifest("rust/rust_core.json")
    rust_lt = _load_manifest("rust/rust_lifetimes.json")
    ts_mod = _load_manifest("ts_react/ts_react.json")
    wasm_mod = _load_manifest("wasm/wasm_core.json")
    ifc_mod = _load_manifest("ifc/ifc_policy.json")

    r_rust = StrataPipeline.from_modules([rust_core, rust_lt]).run(
        "s = rust_lifetimes::RUST_SLICE_STATIC()\n"
        "val = rust_lifetimes::RUST_READ_SESSION_SLICE(slice=$s)",
        execute=False,
    )
    r_ts = StrataPipeline.from_modules([ts_mod]).run(
        'node = ts_react::TS_REACT_FETCH_REMOTE(endpoint="/api/ping")',
        allowed_effect_rows=["net"],
        execute=False,
    )
    r_wasm = StrataPipeline.from_modules([wasm_mod]).run(
        "mem = wasm_core::WASM_MEM_ALLOC()\n"
        "val = wasm_core::WASM_COMPUTE_SHALLOW(mem=$mem)\n"
        "out = wasm_core::WASM_EMIT_BOUNDED(val=$val)\n"
        "done = wasm_core::WASM_MEM_FREE(mem=$mem)",
        execute=False,
    )
    r_ifc = StrataPipeline.from_modules([ifc_mod]).run(
        "r = ifc_policy::IFC_READ_SECRET()\n"
        "out = ifc_policy::IFC_WRITE_PUBLIC_SINK(rec=$r)",
        execute=False,
    )
    for res in (r_rust, r_ts, r_wasm, r_ifc):
        assert res.ok and res.assurance_vector is not None

    vecs = [AssuranceVector.from_dict(r.assurance_vector) for r in (r_rust, r_ts, r_wasm, r_ifc)]
    composed = AssuranceLattice.compose_sequential(vecs)
    assert not composed.refused
    assert composed.canonical_tier() == "CERTIFIED_SMC"
    for req in (SYNTAX_VALID, SECURITY_CLEAN, TYPES_VERIFIED, LINEAR_RESOURCES_VERIFIED):
        assert req in composed.obligations
