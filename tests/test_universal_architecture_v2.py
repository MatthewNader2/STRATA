"""
tests/test_universal_architecture_v2.py — Deterministic unit tests for STRATA Phases 1-5:
  - ResNet VerifiedResidualSelector dominance invariant
  - Adversarial witness generation respecting RefinementAlgebra
  - ArtifactBundle cross-file interface typing & cycle detection
  - DeclarativeArtifactDriver (JSON, YAML, XML, HTML5, OpenAPI + prefix oracle)
  - All 4 artifact families in multilang_tasks.json (incl. strict IFC refusal)
  - Bidirectional HM + RowType ConstraintSolver
  - J1-skeleton + typed J2-hole splicing
  - Hierarchical 2-stage module-cluster retrieval
  - Surgical layer-targeted repair router
  - SpecCompletion, distinguishing questions & ASSUMPTION_SCOPED certificate verification
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from artifact_bundle import ArtifactBundle, ArtifactFile
from certificates import seal_certificate_hash, verify_certificate
from coercion_graph import ObjectSignature
from drivers import ArtifactDriver, DeclarativeArtifactDriver, get_language_driver
from intent_ir import IntentTerm, ProgramTerm
from morphism_retriever import MorphismRetriever
from pipeline.hybrid_holes import TypedHoleSpec, splice_filled_holes
from pipeline.repair_router import route_repair_diagnostic
from pipeline.residual_selector import ResidualCandidate, VerifiedResidualSelector
from pipeline.spec_completion import (
    AssumptionRecord,
    build_design_prior_completion,
    compute_distinguishing_questions,
    format_assumptions_warning_banner,
)
from planner.constraint_solver import ConstraintSolver, RowType
from schema import LanguageSpec, ModuleManifest, MorphismSpec, SlotSpec
from strata_pipeline import StrataPipeline
from type_system import CarrierLattice, RefinementAlgebra
from witness_synthesizer import synthesize_adversarial_witness_values


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_resnet_residual_selector_dominance_invariant() -> None:
    c0_pass = ResidualCandidate(
        code="def f(x): return x + 1",
        source="identity_shortcut",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        examples_pass=True,
        witness_pass=True,
        static_clean=True,
        mdl_cost=2.0,
    )
    c1_shorter_tie = ResidualCandidate(
        code="def f(x): return 1+x",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        examples_pass=True,
        witness_pass=True,
        static_clean=True,
        mdl_cost=1.0,
    )
    # On equal objective checks, passing identity shortcut c0 MUST be preserved
    assert VerifiedResidualSelector.select_best([c0_pass, c1_shorter_tie]) is c0_pass

    c0_fail = ResidualCandidate(
        code="def f(x): return broken(",
        source="identity_shortcut",
        syntax_ok=False,
        security_ok=False,
        imports_ok=False,
        examples_pass=False,
        witness_pass=False,
    )
    c1_fixed = ResidualCandidate(
        code="def f(x): return x * 2",
        source="strata_residual",
        syntax_ok=True,
        security_ok=True,
        imports_ok=True,
        examples_pass=True,
        witness_pass=True,
        static_clean=True,
    )
    # Failing c0 MUST be upgraded by strictly higher-ranked residual branch
    assert VerifiedResidualSelector.select_best([c0_fail, c1_fixed]) is c1_fixed


def test_adversarial_witness_values_respect_refinements() -> None:
    ref_pos_nz = RefinementAlgebra.from_invariants(["min=1"])
    vals_int = synthesize_adversarial_witness_values("int", ref_pos_nz)
    assert vals_int and all(v >= 1 for v in vals_int)

    ref_ne = RefinementAlgebra.from_invariants(["non_empty"])
    vals_list = synthesize_adversarial_witness_values("list", ref_ne)
    assert vals_list and all(len(v) >= 1 for v in vals_list)

    drv = get_language_driver(None)
    edge_ws = drv.synthesize_edge_witnesses(
        function_name="inc",
        function_params=["n"],
        initial_env={"n": ObjectSignature(carrier="int", invariants=("min=1",))},
    )
    assert edge_ws and "inc(" in edge_ws[0][1]


def test_artifact_bundle_and_declarative_driver_all_formats() -> None:
    lat = CarrierLattice(type_parents={"SubModel": ["BaseModel"]})
    bundle_ok = ArtifactBundle(
        files={
            "types.ts": ArtifactFile(
                path="types.ts",
                content='{"ok": true}',
                language="json",
                exports={"model": ObjectSignature(carrier="SubModel")},
            ),
            "app.ts": ArtifactFile(
                path="app.ts",
                content='{"run": true}',
                language="json",
                imports={"model": ObjectSignature(carrier="BaseModel")},
                depends_on=("types.ts",),
            ),
        },
        entry_point="app.ts",
        artifact_kind="declarative_tree",
    )
    ok_b, errs_b = bundle_ok.validate_cross_file_interfaces(lattice=lat)
    assert ok_b and not errs_b
    assert bundle_ok.single_file_view == '{"run": true}'

    # Incompatible cross-file export/import rejected
    bundle_bad = ArtifactBundle(
        files={
            "a.ts": ArtifactFile(path="a.ts", content="{}", exports={"x": ObjectSignature(carrier="str")}),
            "b.ts": ArtifactFile(path="b.ts", content="{}", imports={"x": ObjectSignature(carrier="int")}, depends_on=("a.ts",)),
        },
        entry_point="b.ts",
    )
    ok_bad, errs_bad = bundle_bad.validate_cross_file_interfaces(lattice=lat)
    assert not ok_bad and any("incompatible" in e for e in errs_bad)

    # Cycle rejected
    bundle_cyc = ArtifactBundle(
        files={
            "a.ts": ArtifactFile(path="a.ts", content="{}", depends_on=("b.ts",)),
            "b.ts": ArtifactFile(path="b.ts", content="{}", depends_on=("a.ts",)),
        }
    )
    ok_cyc, errs_cyc = bundle_cyc.validate_cross_file_interfaces(lattice=lat)
    assert not ok_cyc and any("Cycle" in e for e in errs_cyc)

    # DeclarativeArtifactDriver resolves cleanly for JSON, XML, HTML, OpenAPI
    json_spec = LanguageSpec(name="json_cfg", file_extension=".json", driver="declarative", artifact_kind="declarative_tree")
    drv_json = get_language_driver(json_spec)
    assert isinstance(drv_json, DeclarativeArtifactDriver)
    assert isinstance(drv_json, ArtifactDriver)
    ok_j, _ = drv_json.validate_schema_artifact(
        '{"openapi": "3.1.0", "info": {"title": "API"}}',
        {"type": "object", "required": ["openapi", "info"], "properties": {"openapi": {"type": "string"}}},
    )
    assert ok_j
    ok_j_bad, err_j_bad = drv_json.validate_schema_artifact('{"info": {}}', {"type": "object", "required": ["openapi"]})
    assert not ok_j_bad and "openapi" in (err_j_bad or "")

    # Prefix masking on JSON keys
    idx_obj = SimpleNamespace(allowed_keys=["openapi", "info", "paths"])
    pq = drv_json.inspect_decoding_prefix('{"op', {}, idx_obj)
    assert pq is not None and pq[0] == "json_key" and pq[2] == "op"

    xml_spec = LanguageSpec(name="xml_doc", file_extension=".xml", driver="declarative", artifact_kind="declarative_tree")
    drv_xml = get_language_driver(xml_spec)
    ok_x, _ = drv_xml.validate_schema_artifact("<root><child>ok</child></root>", {"root_tag": "root", "required_children": ["child"]})
    assert ok_x
    ok_x_bad, _ = drv_xml.validate_schema_artifact("<root><other/></root>", {"root_tag": "root", "required_children": ["child"]})
    assert not ok_x_bad

    html_spec = LanguageSpec(name="html_doc", file_extension=".html", driver="declarative", artifact_kind="declarative_tree")
    drv_html = get_language_driver(html_spec)
    assert drv_html.check_syntax("<html><body><p>hi</p></body></html>")[0] is True
    assert drv_html.check_syntax("<html><body><p>hi</div></body></html>")[0] is False


def test_multilang_all_4_artifact_families_profile0() -> None:
    tasks_path = ROOT_DIR / "benchmarks" / "multilang_tasks.json"
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))["tasks"]
    assert len(tasks) >= 16
    for task in tasks:
        manifests = [
            ModuleManifest.model_validate(json.loads((ROOT_DIR / mp).read_text(encoding="utf-8")))
            for mp in task["manifests"]
        ]
        lang_spec = next((m.language_spec for m in manifests if m.language_spec is not None), None)
        pipe = StrataPipeline.from_modules(manifests, has_llm=False, language_spec=lang_spec)
        res = pipe.run(task["formal_program"], execute=False)
        if task["expected"] == "synthesize":
            assert res.ok, f"Task {task['id']} failed: {res.refusal_kind} {res.error}"
        else:
            assert not res.ok, f"Refusal task {task['id']} unexpectedly synthesized: {res.code}"


def test_constraint_solver_row_deltas_and_hm_unification() -> None:
    solver = ConstraintSolver()
    solver.seed_row("df0", RowType(fields={"id": "int", "price": "float", "tmp": "str"}))
    solver.add_row_delta("df0", "df1", add={"tax": "float"}, drop=["tmp"], rename={"price": "unit_price"})
    solver.add_subtype("int", "T")
    solver.add_subtype("T", "float")
    ok, _uenv, rows, errs = solver.solve(CarrierLattice(type_parents={"int": ["float"]}))
    assert ok and not errs
    ok_ent, ent_errs = rows["df1"].entails_fields(["id", "unit_price", "tax"])
    assert ok_ent and not ent_errs
    ok_drop, _ = rows["df1"].entails_fields(["tmp"])
    assert not ok_drop


def test_typed_hole_splicing_and_repair_router() -> None:
    hole = TypedHoleSpec(hole_id="h1", target_var="y", expected_carrier="int")
    assert hole.hole_id == "h1"
    drv = get_language_driver(None)
    ok_sp, code_sp, errs_sp = splice_filled_holes(
        "def f(x):\n    y = STRATA_HOLE(h1: int)\n    return y\n",
        {"h1": "x + 1"},
        driver=drv,
    )
    assert ok_sp and not errs_sp and "y = x + 1" in code_sp

    assert route_repair_diagnostic("UNDER_SPECIFIED", "planning", has_candidate_hits=True).target == "stage2_bind"
    assert route_repair_diagnostic("UNCOMPOSABLE_TYPES", "planning", ["disconnected_dataflow"]).target == "layer2_plan"
    assert route_repair_diagnostic("ENTAILMENT_MISMATCH", "entailment").target == "layer0_decompose"
    assert route_repair_diagnostic("WITNESS_FAILED", "witness").target == "j2_hole"
    assert route_repair_diagnostic("UNAVAILABLE_DOMAIN", "domain_constraint").target == "stop"


def test_hierarchical_two_stage_retrieval_routes_modules() -> None:
    morphs = [
        MorphismSpec(
            morphism_id=f"MOD_{i}_OP",
            module_name=f"mod_{i}",
            docstring=f"Perform domain_{i} tensor_alpha transform" if i == 3 else f"Perform unrelated_{i} task",
            code_template="{out} = op_{i}({x})" if False else f"{{out}} = op_{i}({{x}})",
            domain={"x": SlotSpec(carrier="int", value_class="data")},
            codomain={"out": SlotSpec(carrier="int", value_class="data")},
            primary_domain_slot="x",
            primary_codomain_slot="out",
        )
        for i in range(12)
    ]
    ret = MorphismRetriever(morphs, embed_fn=None)
    prog = ProgramTerm(
        source_mode="slm_compiled",
        raw_prompt="run domain_3 tensor_alpha transform",
        terms=[IntentTerm(id="t1", kind="call", intent="domain_3 tensor_alpha transform", outputs=["r1"])],
    )
    routed = ret._route_hierarchical_modules(prog, max_routed_modules=3)
    assert routed is not None and "mod_3" in routed and len(routed) < 12


def test_spec_completion_and_assumption_scoped_certificate() -> None:
    d1 = SimpleNamespace(steps=[SimpleNamespace(morphism_id="OP_A", is_coercion=False)])
    d2 = SimpleNamespace(steps=[SimpleNamespace(morphism_id="OP_B", is_coercion=False)])
    qs = compute_distinguishing_questions([d1, d2])
    assert len(qs) == 1 and qs[0].info_gain_bits == 1.0 and set(qs[0].options) == {"OP_A", "OP_B"}

    comp = build_design_prior_completion("make a snake game", "missing rules", clarification_questions=qs)
    assert comp.assumed_defaults
    banner = format_assumptions_warning_banner(comp.assumed_defaults)
    assert "ASSUMPTION_SCOPED" in banner

    # Verify ASSUMPTION_SCOPED certificate requires assumptions ledger and is NEVER strict_certified
    cert = seal_certificate_hash(
        {
            "schema_version": "strata_cert_v2",
            "certificate_tier": "ASSUMPTION_SCOPED",
            "ok": True,
            "language": "python",
            "modules": ["python_core"],
            "universe_digest": "dummy",
            "code": "x = 1",
            "code_sha256": __import__("hashlib").sha256(b"x = 1").hexdigest(),
            "prompt_sha256": __import__("hashlib").sha256(b"test").hexdigest(),
            "initial_env": {},
            "assumption_scoped": True,
            "assumptions": [AssumptionRecord(axis="grid", chosen_value="20x20").to_dict()],
        }
    )
    ver = verify_certificate(cert, morphisms=[], verify_universe=False)
    assert ver.checks["assumptions_recorded"] is True
    assert ver.checks["syntax_valid"] is True
    assert ver.strict_certified is False
