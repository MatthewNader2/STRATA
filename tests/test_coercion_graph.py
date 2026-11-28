"""Deterministic tests for 4-component ObjectSignature unification, strict layout, and CoercionSubcategory."""
from __future__ import annotations

from coercion_graph import (
    CoercionSubcategory,
    ObjectSignature,
    instantiate_signature,
    signatures_unify,
)
from type_system import CarrierLattice, UnificationEnv


def test_strict_layout_rejects_unverified_none_rank_and_allows_rank_polymorphic() -> None:
    lat = CarrierLattice()
    prod_none = ObjectSignature(carrier="ndarray", rank=None, rank_polymorphic=False)
    cons_poly = ObjectSignature(carrier="ndarray", rank=None, rank_polymorphic=True)
    prod_bgr = ObjectSignature(carrier="ndarray", rank=3, channel_count=3)
    cons_2d = ObjectSignature(carrier="ndarray", rank=2, channel_count=1)

    assert signatures_unify(prod_none, cons_2d, lat, strict_layout=True) is False
    # rank_polymorphic is a CONSUMER property (top of layout): accepts any producer rank, incl. unverified None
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
    )
    cg = CoercionSubcategory.build(compiled_universe.morphisms, lat)
    assert len(cg.edges) >= 16

    src_bgr = ObjectSignature(
        carrier="ndarray", typestate="numpy::color_bgr", module="cv2", rank=3, dtype="uint8",
        channel_count=3, channel_axis=-1, invariants=("dtype=uint8",),
    )
    dst_gray = ObjectSignature(
        carrier="ndarray", typestate="numpy::gray", module="cv2", rank=2, dtype="uint8",
        invariants=("dtype=uint8",),
    )

    bgr_to_gray = cg.find_coercions(src_bgr, dst_gray, max_hops=3)
    assert bgr_to_gray
    assert any(p.morphism_ids == ("CV2_CVT_COLOR_BGR2GRAY",) for p in bgr_to_gray)

    src_pil = ObjectSignature(
        carrier="Image", typestate="pillow::mode_rgb", module="pillow", rank=3, shape=("H", "W", 3), dtype="uint8",
        channel_count=3, channel_axis=-1,
    )
    pil_to_gray = cg.find_coercions(src_pil, dst_gray, max_hops=3)
    assert pil_to_gray
    assert any(p.morphism_ids == ("PILLOW_RGB_TO_NDARRAY_BGR_ORDER", "CV2_CVT_COLOR_BGR2GRAY") for p in pil_to_gray)

    assert cg.find_coercions(src_pil, dst_gray, max_hops=3, allowed_modules={"cv2"}) == []

    lossless_paths = cg.find_coercions(src_pil, dst_gray, max_hops=3, allow_lossy=False)
    for path in lossless_paths:
        assert all(not edge.lossy and not edge.requires_intent for edge in path.edges)


def test_coercion_endpoint_key_prevents_layout_collision(compiled_universe) -> None:
    sig_3ch = ObjectSignature(
        carrier="ndarray", typestate="numpy::color_bgr", module="cv2", rank=3, dtype="uint8",
        channel_count=3, channel_axis=-1, invariants=("dtype=uint8",),
    )
    sig_unshaped = ObjectSignature(carrier="ndarray", typestate="numpy::color_bgr", module="cv2", rank=None)
    assert sig_3ch.endpoint_key() != sig_unshaped.endpoint_key()

    lat = CarrierLattice(
        type_parents=compiled_universe.type_parents,
        state_parents=compiled_universe.state_parents,
        top_types=compiled_universe.top_types,
        type_variances=compiled_universe.type_variances,
        variadic_variances=compiled_universe.variadic_variances,
        formats=compiled_universe.formats,
    )
    cg_plain = CoercionSubcategory.build(compiled_universe.morphisms, lat)
    cg_pre = CoercionSubcategory.build(
        compiled_universe.morphisms,
        lat,
        precomputed_paths=compiled_universe.precomputed_coercion_paths,
    )

    dst_gray = ObjectSignature(
        carrier="ndarray", typestate="numpy::gray", module="cv2", rank=2, dtype="uint8",
        invariants=("dtype=uint8",),
    )
    plain_ids = [p.morphism_ids for p in cg_plain.find_coercions(sig_3ch, dst_gray, max_hops=3)]
    pre_ids = [p.morphism_ids for p in cg_pre.find_coercions(sig_3ch, dst_gray, max_hops=3)]
    assert plain_ids[0] == ("CV2_CVT_COLOR_BGR2GRAY",)
    assert pre_ids[0] == ("CV2_CVT_COLOR_BGR2GRAY",)
    assert plain_ids == pre_ids
