"""Deterministic tests for 4-component ObjectSignature unification, strict layout, and CoercionSubcategory."""
from __future__ import annotations

from pathlib import Path

from coercion_graph import (
    CoercionSubcategory,
    ObjectSignature,
    instantiate_signature,
    signatures_unify,
)
from type_system import CarrierLattice, UnificationEnv


def test_strict_layout_rejects_unverified_none_rank_and_allows_rank_polymorphic() -> None:
    lat = CarrierLattice()
    prod_none = ObjectSignature(carrier="ndarray", property_polymorphic=False)
    cons_poly = ObjectSignature(carrier="ndarray", property_polymorphic=True)
    prod_bgr = ObjectSignature(carrier="ndarray", properties=(("channel_count", 3), ("rank", 3)))
    cons_2d = ObjectSignature(carrier="ndarray", properties=(("channel_count", 1), ("rank", 2)))

    assert signatures_unify(prod_none, cons_2d, lat, strict_layout=True) is False
    # property_polymorphic is a CONSUMER property (top of property algebra): accepts any producer property, incl. unverified
    assert signatures_unify(prod_none, cons_poly, lat, strict_layout=True) is True
    assert signatures_unify(prod_bgr, cons_poly, lat, strict_layout=True) is True
    assert signatures_unify(prod_bgr, cons_2d, lat, strict_layout=True) is False


def test_cross_port_unification_and_free_codomain_var_rejection() -> None:
    lat = CarrierLattice(type_variances={"list": ["="]})

    uenv = UnificationEnv()
    assert signatures_unify(ObjectSignature(carrier="List[int]"), ObjectSignature(carrier="List[T]"), lat, uenv=uenv)
    assert signatures_unify(ObjectSignature(carrier="int"), ObjectSignature(carrier="T"), lat, uenv=uenv)
    inst, free = instantiate_signature(ObjectSignature(carrier="T"), uenv)
    assert inst.carrier == "int" and free == set()

    uenv2 = UnificationEnv()
    assert signatures_unify(ObjectSignature(carrier="List[int]"), ObjectSignature(carrier="List[T]"), lat, uenv=uenv2)
    assert not signatures_unify(ObjectSignature(carrier="str"), ObjectSignature(carrier="T"), lat, uenv=uenv2)

    _, free_u = instantiate_signature(ObjectSignature(carrier="List[U]"), UnificationEnv())
    assert free_u == {"U"}


def test_coercion_subcategory_discovery_tiers_and_allowed_modules(compiled_universe) -> None:
    lat = CarrierLattice(
        type_parents=compiled_universe.type_parents,
        state_parents=compiled_universe.state_parents,
        top_types=compiled_universe.top_types,
        type_variances=compiled_universe.type_variances,
        variadic_variances=compiled_universe.variadic_variances,
        formats=compiled_universe.formats,
        property_schema=compiled_universe.property_schema,
        effect_grades=compiled_universe.effect_grades,
    )
    cg = CoercionSubcategory.build(compiled_universe.morphisms, lat)
    assert len(cg.edges) >= 16

    src_bgr = ObjectSignature(
        carrier="ndarray",
        typestate="numpy::color_bgr",
        module="cv2",
        properties=(("channel_axis", -1), ("channel_count", 3), ("dtype", "uint8"), ("rank", 3)),
        invariants=("dtype=uint8",),
    )
    dst_gray = ObjectSignature(
        carrier="ndarray",
        typestate="numpy::gray",
        module="cv2",
        properties=(("dtype", "uint8"), ("rank", 2)),
        invariants=("dtype=uint8",),
    )

    bgr_to_gray = cg.find_coercions(src_bgr, dst_gray, max_hops=3)
    assert bgr_to_gray
    assert any(p.morphism_ids == ("CV2_CVT_COLOR_BGR2GRAY",) for p in bgr_to_gray)

    src_pil = ObjectSignature(
        carrier="Image",
        typestate="pillow::mode_rgb",
        module="pillow",
        properties=(("channel_axis", -1), ("channel_count", 3), ("dtype", "uint8"), ("rank", 3), ("shape", ("H", "W", 3))),
    )
    pil_to_gray = cg.find_coercions(src_pil, dst_gray, max_hops=3)
    assert pil_to_gray
    assert any(
        p.morphism_ids == ("PILLOW_RGB_TO_NDARRAY_RGB_ORDER", "CV2_CVT_COLOR_RGB2BGR", "CV2_CVT_COLOR_BGR2GRAY")
        for p in pil_to_gray
    )

    assert cg.find_coercions(src_pil, dst_gray, max_hops=3, allowed_modules={"cv2"}) == []

    lossless_paths = cg.find_coercions(src_pil, dst_gray, max_hops=3, allow_lossy=False)
    for path in lossless_paths:
        assert all(not edge.lossy and not edge.requires_intent for edge in path.edges)


def test_coercion_endpoint_key_prevents_layout_collision(compiled_universe) -> None:
    sig_3ch = ObjectSignature(
        carrier="ndarray",
        typestate="numpy::color_bgr",
        module="cv2",
        properties=(("channel_axis", -1), ("channel_count", 3), ("dtype", "uint8"), ("rank", 3)),
        invariants=("dtype=uint8",),
    )
    sig_unshaped = ObjectSignature(carrier="ndarray", typestate="numpy::color_bgr", module="cv2")
    assert sig_3ch.endpoint_key() != sig_unshaped.endpoint_key()

    lat = CarrierLattice(
        type_parents=compiled_universe.type_parents,
        state_parents=compiled_universe.state_parents,
        top_types=compiled_universe.top_types,
        type_variances=compiled_universe.type_variances,
        variadic_variances=compiled_universe.variadic_variances,
        formats=compiled_universe.formats,
        property_schema=compiled_universe.property_schema,
        effect_grades=compiled_universe.effect_grades,
    )
    cg_plain = CoercionSubcategory.build(compiled_universe.morphisms, lat)
    cg_pre = CoercionSubcategory.build(
        compiled_universe.morphisms,
        lat,
        precomputed_paths=compiled_universe.precomputed_coercion_paths,
    )

    dst_gray = ObjectSignature(
        carrier="ndarray",
        typestate="numpy::gray",
        module="cv2",
        properties=(("dtype", "uint8"), ("rank", 2)),
        invariants=("dtype=uint8",),
    )
    plain_ids = [p.morphism_ids for p in cg_plain.find_coercions(sig_3ch, dst_gray, max_hops=3)]
    pre_ids = [p.morphism_ids for p in cg_pre.find_coercions(sig_3ch, dst_gray, max_hops=3)]
    assert plain_ids[0] == ("CV2_CVT_COLOR_BGR2GRAY",)
    assert pre_ids[0] == ("CV2_CVT_COLOR_BGR2GRAY",)
    assert plain_ids == pre_ids


def test_groupoid_core_isomorphisms_and_planner_round_trip_cancellation() -> None:
    import json
    import pytest
    from schema import CoercionSpec
    from strata_pipeline import StrataPipeline
    from tests.conftest import ROOT_DIR

    with pytest.raises(ValueError, match="Tier-1 lossless"):
        CoercionSpec(is_coercion=True, is_isomorphism=True, lossy=True)

    rgb_sig = {"carrier": "ndarray", "typestate": "img::rgb", "value_class": "data", "resource_mode": "value"}
    bgr_sig = {"carrier": "ndarray", "typestate": "img::bgr", "value_class": "data", "resource_mode": "value"}
    img_mod = {
        "module": "img",
        "morphisms": [
            {
                "morphism_id": "MK_RGB",
                "docstring": "make rgb image",
                "code_template": "{out} = mk_rgb()",
                "domain": {},
                "codomain": {"out": rgb_sig},
            },
            {
                "morphism_id": "RGB2BGR",
                "docstring": "convert rgb to bgr",
                "code_template": "{out} = rgb2bgr({x})",
                "domain": {"x": rgb_sig},
                "codomain": {"out": bgr_sig},
                "coercion_spec": {"is_coercion": True, "is_isomorphism": True, "inverse_morphism_id": "BGR2RGB"},
            },
            {
                "morphism_id": "BGR2RGB",
                "docstring": "convert bgr to rgb",
                "code_template": "{out} = bgr2rgb({x})",
                "domain": {"x": bgr_sig},
                "codomain": {"out": rgb_sig},
                "coercion_spec": {"is_coercion": True, "is_isomorphism": True},
            },
            {
                "morphism_id": "USE_RGB",
                "docstring": "consume rgb image",
                "code_template": "{y} = use_rgb({img})",
                "domain": {"img": rgb_sig},
                "codomain": {"y": {"carrier": "int"}},
            },
        ],
    }

    py_core = json.loads((ROOT_DIR / "modules" / "python_core.json").read_text(encoding="utf-8"))
    pipe = StrataPipeline.from_modules([py_core, img_mod])
    cg = pipe.coercion_graph
    assert cg.is_isomorphism("RGB2BGR") and cg.is_isomorphism("BGR2RGB")
    assert cg.inverse_of("RGB2BGR") == "BGR2RGB"
    assert cg.inverse_of("BGR2RGB") == "RGB2BGR"
    assert ("BGR2RGB", "RGB2BGR") in cg.groupoid_core_pairs()
    assert cg.cancel_round_trip(["RGB2BGR", "BGR2RGB"]) == ()

    # Path search must not traverse f^-1 o f
    src_obj = ObjectSignature.from_slot(rgb_sig, "img")
    paths = cg.find_coercions(src_obj, src_obj, max_hops=3)
    assert [p.morphism_ids for p in paths] == [()]

    # End-to-end derivation cancels BGR2RGB(RGB2BGR(x)) and wires USE_RGB(img=x) directly
    res = pipe.run("x = img::MK_RGB()\ny = img::RGB2BGR(x=$x)\nz = img::USE_RGB(img=$y)")
    assert res.ok and res.coercion_count == 0
    assert "bgr2rgb" not in res.code
    assert "z = use_rgb(x)" in res.code


def test_phase12_schema_meta_natural_transformation_and_iso_roundtrip_contraction() -> None:
    from categorical_planner import CandidateDerivation, DerivationStep
    from derivation_lowerer import lower_and_emit
    from intent_ir import IntentTerm, ProgramTerm
    from schema import MorphismSpec, SlotSpec
    from type_system import CarrierLattice

    lat = CarrierLattice(
        type_variances={"Box": ["+"], "Vec": ["+"]},
        property_schema={"columns": {"law": "superset_of"}},
    )
    # 1. Axis-2 property algebra superset_of check
    prod_df = ObjectSignature.from_slot(
        SlotSpec(carrier="DataFrame", properties={"columns": ["id", "price"]}), "pandas"
    )
    cons_ok = ObjectSignature.from_slot(
        SlotSpec(carrier="DataFrame", properties={"columns": ["id"]}), "pandas"
    )
    cons_missing = ObjectSignature.from_slot(
        SlotSpec(carrier="DataFrame", properties={"columns": ["missing_col"]}), "pandas"
    )
    cons_no_meta = ObjectSignature.from_slot(SlotSpec(carrier="DataFrame"), "pandas")
    assert signatures_unify(prod_df, cons_ok, lat) is True
    assert signatures_unify(prod_df, cons_missing, lat) is False
    assert signatures_unify(prod_df, cons_no_meta, lat) is True

    # 2. Natural Transformation auto-registered as Tier-1 polymorphic coercion Box[T] -> Vec[T]
    nat_m = MorphismSpec(
        morphism_id="BOX_TO_VEC",
        module_name="core",
        code_template="{y} = box_to_vec({x})",
        domain={"x": SlotSpec(carrier="Box[T]", value_class="data")},
        codomain={"y": SlotSpec(carrier="Vec[T]", value_class="data")},
        is_natural_transformation=True,
    )
    cg = CoercionSubcategory.build([nat_m], lat)
    src_box = ObjectSignature(carrier="Box[int]")
    dst_vec = ObjectSignature(carrier="Vec[int]")
    paths = cg.find_coercions(src_box, dst_vec, max_hops=1, allow_lossy=False)
    assert paths and paths[0].morphism_ids == ("BOX_TO_VEC",)

    # 3. Groupoid round-trip contraction in lower_and_emit via MorphismSpec.inverse_of
    m_enc = MorphismSpec(
        morphism_id="ENC_ISO",
        module_name="iso",
        code_template="{out} = enc_iso({x})",
        domain={"x": SlotSpec(carrier="int")},
        codomain={"out": SlotSpec(carrier="bytes")},
        inverse_of="DEC_ISO",
    )
    m_dec = MorphismSpec(
        morphism_id="DEC_ISO",
        module_name="iso",
        code_template="{out} = dec_iso({x})",
        domain={"x": SlotSpec(carrier="bytes")},
        codomain={"out": SlotSpec(carrier="int")},
        inverse_of="ENC_ISO",
    )
    m_use = MorphismSpec(
        morphism_id="USE_INT",
        module_name="iso",
        code_template="{out} = use_int({v})",
        domain={"v": SlotSpec(carrier="int")},
        codomain={"out": SlotSpec(carrier="int")},
    )
    steps = (
        DerivationStep(None, m_enc, "ENC_ISO", False, {"x": "x0"}, "v1", ObjectSignature(carrier="bytes"), 0.1),
        DerivationStep(None, m_dec, "DEC_ISO", False, {"x": "v1"}, "v2", ObjectSignature(carrier="int"), 0.1),
        DerivationStep("n3", m_use, "USE_INT", False, {"v": "v2"}, "res", ObjectSignature(carrier="int"), 0.1),
    )
    prog = ProgramTerm(
        source_mode="formal_syntax",
        raw_prompt="x0",
        initial_context={"x0": "int"},
        terms=[IntentTerm(id="n3", intent="USE_INT", inputs=["v2"], outputs=["res"])],
        deliverable="res",
    )
    lowered = lower_and_emit(CandidateDerivation(steps=steps, total_cost=0.3), prog)
    assert lowered.ok, lowered.error
    assert "enc_iso" not in lowered.code and "dec_iso" not in lowered.code
    assert "res = use_int(x0)" in lowered.code


def test_unit_prerequisite_graph_excludes_external_assets_and_handles_ambiguity() -> None:
    from coercion_graph import PrerequisiteGraph
    from universe_db import ensure_universe_compiled, load_compiled_universe

    db_p = Path(__file__).resolve().parent.parent / "modules" / "universe.db"
    ensure_universe_compiled(modules_dir=str(db_p.parent), db_path=str(db_p))
    compiled = load_compiled_universe(db_p)
    pg = PrerequisiteGraph.build(compiled.morphisms, compiled.to_lattice() if hasattr(compiled, "to_lattice") else CarrierLattice(
        type_parents=compiled.type_parents,
        state_parents=compiled.state_parents,
        top_types=compiled.top_types,
        type_variances=compiled.type_variances,
        variadic_variances=compiled.variadic_variances,
        formats=compiled.formats,
    ))
    unit_mids = {ue.morphism_id for ue in pg.unit_edges}
    assert "matplotlib_plt_subplots_single" in unit_mids
    assert "PD_READ_CSV" not in unit_mids
    assert "CV2_IMREAD" not in unit_mids
    assert "NUMPY_RANDOM_NORMAL" not in unit_mids

    axes_edges = pg.find_unit_prerequisites(ObjectSignature(carrier="Axes", typestate="any", module="matplotlib"))
    assert len(axes_edges) == 1 and axes_edges[0].morphism_id == "matplotlib_plt_subplots_single"
    est_edges = pg.find_unit_prerequisites(ObjectSignature(carrier="Estimator", typestate="sklearn::unfit_estimator", module="sklearn"))
    assert est_edges == []  # ambiguous 4 estimators never guessed


def test_free_symbol_static_audit() -> None:
    from scripts.audit_modules import audit_directory, find_unbound_template_symbols

    rep = audit_directory(Path(__file__).resolve().parent.parent / "modules", include_fixtures=True)
    assert rep["schema_errors"] == []
    assert rep["totals"].get("morphisms_unbound_symbols", 0) == 0

    free, syn = find_unbound_template_symbols({
        "code_template": "{out} = UnimportedClass().fit({x})",
        "dependencies": ["sklearn.svm"],
    })
    assert syn is None and free == ["UnimportedClass"]
