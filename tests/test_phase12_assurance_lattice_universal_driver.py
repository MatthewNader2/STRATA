"""Phase 12 micro-tests: assurance tier lattice, universal compiler diagnostic driver & certificate replay."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, List

import pytest

from src.assurance import (
    BOUNDARY_VERIFIED,
    COMPILER_TYPECHECKED,
    LINEAR_RESOURCES_VERIFIED,
    OPEN_WORLD,
    SECURITY_CLEAN,
    SYNTAX_VALID,
    TYPESTATE_VERIFIED,
    TYPES_VERIFIED,
    UNIVERSE_CLOSED,
    AssuranceLattice,
    AssuranceVector,
)
from src.certificates import seal_certificate_hash, verify_certificate
from src.coercion_graph import CarrierLattice
from src.drivers.external_driver import (
    ExternalCommandDriver,
    classify_compiler_refusal_kind,
    parse_compiler_diagnostics,
)
from src.schema import LanguageSpec, ModuleManifest, MorphismSpec, SlotSpec
from src.strata_pipeline import StrataPipeline

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_assurance_lattice_algebraic_laws_and_canonical_projection() -> None:
    bot = AssuranceLattice.bottom()
    smc = AssuranceLattice.for_smc_derivation(
        active_axes=("carrier", "properties", "typestate", "invariants", "effect_context", "ifc_level"),
        max_order=2,
        extra_obligations=("IFC_NONINTERFERENCE",),
    )
    comp = AssuranceLattice.for_compiler_verified(extra_obligations=("BORROW_CHECKED",))
    bnd = AssuranceLattice.for_boundary_verified()
    ow = AssuranceLattice.from_tier("OPEN_WORLD_UNVERIFIED")
    syn = AssuranceLattice.from_tier("SYNTAX_ONLY")

    # Reflexivity, bottom element, antisymmetry, transitivity
    for x in (bot, smc, comp, bnd, ow, syn):
        assert bot.leq(x)
        assert x.leq(x)
        assert x.join(x) == x
        assert x.meet(x) == x
        assert x.join(bot) == x
        assert x.meet(bot) == bot

    # Commutativity & associativity of join / meet
    assert smc.join(comp) == comp.join(smc)
    assert smc.meet(comp) == comp.meet(smc)
    assert smc.join(comp).join(bnd) == smc.join(comp.join(bnd))
    assert smc.meet(comp).meet(bnd) == smc.meet(comp.meet(bnd))

    # Antisymmetry
    a = AssuranceVector(obligations=frozenset({SYNTAX_VALID, SECURITY_CLEAN}))
    b = AssuranceVector(obligations=frozenset({SECURITY_CLEAN, SYNTAX_VALID}))
    assert a.leq(b) and b.leq(a) and a == b

    # Transitivity
    assert syn.leq(ow) and ow.leq(ow.join(bnd)) and syn.leq(ow.join(bnd))

    # Compositional meet across SMC and COMPILER_VERIFIED retains shared obligations
    composed = AssuranceLattice.compose_sequential([smc, comp])
    assert not composed.refused
    assert SYNTAX_VALID in composed.obligations
    assert SECURITY_CLEAN in composed.obligations
    assert UNIVERSE_CLOSED not in composed.obligations
    assert AssuranceLattice.compose_sequential([smc, bot]).refused

    # Round-trip & custom obligations
    d = smc.to_dict()
    assert d["canonical_tier"] == "CERTIFIED_SMC"
    assert "EXTRA_AXES_VERIFIED" in d["obligations"]
    assert "IFC_NONINTERFERENCE" in d["obligations"]
    assert AssuranceVector.from_dict(d) == smc

    # Canonical tier projection across all 6 tiers
    assert bot.canonical_tier() == "REFUSED"
    assert smc.canonical_tier() == "CERTIFIED_SMC"
    assert comp.canonical_tier() == "COMPILER_VERIFIED"
    assert bnd.canonical_tier() == "BOUNDARY_VERIFIED"
    assert ow.canonical_tier() == "OPEN_WORLD_UNVERIFIED"
    assert syn.canonical_tier() == "SYNTAX_ONLY"
    assert AssuranceVector(obligations=frozenset({TYPES_VERIFIED, TYPESTATE_VERIFIED, LINEAR_RESOURCES_VERIFIED})).canonical_tier() == "REFUSED"
    assert AssuranceVector(obligations=frozenset({BOUNDARY_VERIFIED})).canonical_tier() == "BOUNDARY_VERIFIED"
    assert AssuranceVector(obligations=frozenset({SYNTAX_VALID, OPEN_WORLD})).canonical_tier() == "OPEN_WORLD_UNVERIFIED"


def test_language_spec_defaults_are_language_neutral() -> None:
    neutral = LanguageSpec(name="acme")
    assert neutral.null_literal == "null"
    assert neutral.bool_literals == ["true", "false"]
    assert neutral.method_receiver_names == []
    assert neutral.noop_statement == ""
    assert neutral.block_suffix == ""
    assert neutral.import_keywords == []
    assert neutral.from_import_keywords == []
    assert neutral.type_check_cmd is None
    assert neutral.diagnostic_format == "text"

    py_data = json.loads((ROOT_DIR / "modules" / "python_core.json").read_text(encoding="utf-8"))
    py_spec = LanguageSpec(**py_data["language_spec"])
    assert py_spec.null_literal == "None"
    assert py_spec.bool_literals == ["True", "False"]
    assert py_spec.noop_statement == "pass"
    assert py_spec.block_suffix == ":"
    assert "import" in py_spec.import_keywords
    assert "from" in py_spec.from_import_keywords


def test_compiler_diagnostic_parsing_json_and_text() -> None:
    rustc_stderr = "\n".join([
        json.dumps({"level": "warning", "message": "unused variable: z", "code": {"code": "unused_variables"}, "spans": [{"is_primary": True, "line_start": 2, "column_start": 9}]}),
        json.dumps({"level": "error", "message": "mismatched types: expected `i64`, found `&str`", "code": {"code": "E0308"}, "spans": [{"is_primary": True, "line_start": 3, "column_start": 18}]}),
        json.dumps({"level": "error", "message": "aborting due to 1 previous error", "code": None, "spans": []}),
    ])
    diags = parse_compiler_diagnostics("", rustc_stderr, fmt="json")
    assert len(diags) == 1
    assert diags[0].code == "E0308"
    assert diags[0].line == 3 and diags[0].column == 18
    assert "L3:18 [E0308]" in diags[0].format_short()
    assert classify_compiler_refusal_kind(diags) == "TYPE_MISMATCH"

    lsp_json = json.dumps({
        "severity": 1,
        "code": "TS2322",
        "message": "Type 'string' is not assignable to type 'number'.",
        "range": {"start": {"line": 4, "character": 7}},
    })
    lsp_diags = parse_compiler_diagnostics(lsp_json, "", fmt="json")
    assert len(lsp_diags) == 1
    assert lsp_diags[0].line == 5 and lsp_diags[0].column == 8
    assert classify_compiler_refusal_kind(lsp_diags) == "TYPE_MISMATCH"

    text_err = "candidate.c:4:10: error: expected ';' after expression"
    t_diags = parse_compiler_diagnostics("", text_err, fmt="text")
    assert len(t_diags) == 1
    assert t_diags[0].line == 4 and t_diags[0].column == 10
    assert classify_compiler_refusal_kind(t_diags) == "SYNTAX_ERROR"


@pytest.mark.skipif(shutil.which("rustc") is None, reason="rustc not installed")
def test_live_rustc_cegis_elaboration_earns_compiler_verified_and_verifies_cert() -> None:
    rust_data = json.loads(
        (ROOT_DIR / "benchmarks" / "fixtures" / "multilang" / "rust" / "rust_core.json").read_text(encoding="utf-8")
    )
    rust_mod = ModuleManifest(**rust_data)
    assert rust_mod.language_spec is not None
    assert rust_mod.language_spec.type_check_cmd is not None

    seen_feedback: List[str] = []

    def _mock_slm(user_msg: str, _schema: Any, _sys_msg: str, **_kw: Any) -> str:
        seen_feedback.append(str(user_msg))
        if len(seen_feedback) == 1:
            return '```rust\npub fn add_one(x: i64) -> i64 { let y: i64 = "bad"; x + y }\n```'
        return "```rust\npub fn add_one(x: i64) -> i64 { let y: i64 = 1; x + y }\n```"

    pipe = StrataPipeline.from_modules(
        [rust_mod],
        has_llm=True,
        generate_fn=_mock_slm,
        enable_bidirectional_elaboration=True,
        max_elaboration_repairs=2,
    )
    res = pipe.run(
        "write a rust function add_one(x: i64) -> i64 that adds 1 to x",
        synthesis_mode="elaboration",
        execute=False,
    )
    assert res.ok, f"Expected COMPILER_VERIFIED success, got: {res.refusal_kind} {res.error}"
    assert len(seen_feedback) == 2
    assert "E0308" in seen_feedback[1]
    assert res.certificate_tier == "COMPILER_VERIFIED"
    assert res.assurance_vector is not None
    assert COMPILER_TYPECHECKED in res.assurance_vector["obligations"]
    assert SECURITY_CLEAN in res.assurance_vector["obligations"]
    assert res.certificate is not None

    v_ok = verify_certificate(res.certificate, modules=[rust_mod], require_certified=True)
    assert v_ok.ok and v_ok.strict_certified
    assert v_ok.checks.get("compiler_replay") is True
    assert v_ok.checks.get("assurance_vector_consistent") is True

    # Tamper with emitted code -> must fail closed.
    bad_code_cert = dict(res.certificate)
    bad_code_cert["code"] = 'pub fn add_one(x: i64) -> i64 { "tampered" }'
    v_bad = verify_certificate(bad_code_cert, modules=[rust_mod], require_certified=True)
    assert not v_bad.ok and not v_bad.strict_certified

    # Tamper with assurance_vector tier -> must fail closed.
    bad_av_cert = dict(res.certificate)
    tampered_av = dict(bad_av_cert["assurance_vector"])
    tampered_av["obligations"] = [SYNTAX_VALID]
    bad_av_cert["assurance_vector"] = tampered_av
    bad_av_cert = seal_certificate_hash(bad_av_cert)
    v_av_bad = verify_certificate(bad_av_cert, modules=[rust_mod], require_certified=True)
    assert not v_av_bad.ok
    assert "ASSURANCE_VECTOR_TIER_MISMATCH" in v_av_bad.errors


@pytest.mark.skipif(shutil.which("clang") is None, reason="clang not installed")
def test_live_clang_c_driver_and_allowlist_security() -> None:
    c_spec = LanguageSpec(
        name="c",
        file_extension=".c",
        driver="external",
        ast_backend="lexical",
        fence_aliases=["c"],
        line_comment="//",
        type_check_cmd=["clang", "-fsyntax-only", "{src}"],
        diagnostic_format="text",
    )
    drv = ExternalCommandDriver(c_spec)

    good = drv.elaborate_code(
        "```c\nint add(int a, int b) { return a + b; }\n```",
        universe_index=None,
        coercion_graph=None,
        lattice=None,
    )
    assert good.ok and good.certificate_tier == "COMPILER_VERIFIED"

    bad = drv.elaborate_code(
        '```c\nint add(int a) { int x = "bad"; return a + *x; }\n```',
        universe_index=None,
        coercion_graph=None,
        lattice=None,
    )
    assert not bad.ok
    assert bad.refusal_kind in ("TYPE_MISMATCH", "COMPILER_ERROR")
    assert bad.diagnostics

    # Allowlist security: shell binary and absolute path must be rejected before execution.
    for bad_cmd in (["sh", "-c", "echo hi"], ["/usr/bin/clang", "-fsyntax-only", "{src}"]):
        bad_spec = LanguageSpec(
            name="c",
            file_extension=".c",
            driver="external",
            type_check_cmd=bad_cmd,
        )
        ok_tc, diags_tc, ran_tc = ExternalCommandDriver(bad_spec).type_check("int x = 1;")
        assert not ok_tc and ran_tc
        assert diags_tc and diags_tc[0].code == "ALLOWLIST"


def test_certificate_v1_embeds_assurance_vector_active_axes_and_dynamic_budget() -> None:
    op = MorphismSpec(
        morphism_id="ACME_ID",
        module_name="acme_cert",
        docstring="Identity morphism.",
        code_template="{out} = acme_id({x})",
        dependencies=[],
        domain={"x": SlotSpec(carrier="int", value_class="data", required=True)},
        codomain={"out": SlotSpec(carrier="int", value_class="data")},
        mutation_type="pure",
    )
    pipe = StrataPipeline(morphisms=[op], lattice=CarrierLattice())
    res = pipe.run("out = acme_cert::ACME_ID(x=7)", execute=False)
    assert res.ok and res.certificate is not None
    cert = res.certificate
    assert "assurance_vector" in cert
    assert "active_axes" in cert
    assert "dynamic_budget" in cert
    assert cert["assurance_vector"]["canonical_tier"] == "CERTIFIED_SMC"

    v = verify_certificate(cert, morphisms=[op], require_certified=True)
    assert v.ok and v.strict_certified
    assert v.checks.get("assurance_vector_consistent") is True
    assert v.assurance_vector is not None

    mismatch = dict(cert)
    mismatch["assurance_vector"] = AssuranceLattice.from_tier("SYNTAX_ONLY").to_dict()
    mismatch = seal_certificate_hash(mismatch)
    vm = verify_certificate(mismatch, morphisms=[op], require_certified=False)
    assert not vm.ok
    assert "ASSURANCE_VECTOR_TIER_MISMATCH" in vm.errors
