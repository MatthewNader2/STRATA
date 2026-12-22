"""Deterministic unit and soundness tests for STRATA CarrierLattice, RefinementAlgebra, UnitAlgebra, and Format Ontology."""
from __future__ import annotations

import math

from pydantic import ValidationError
import pytest

from schema import FormatSpec, SlotSpec, UnitSpec
from strata_pipeline import StrataPipeline
from type_system import (
    REFINEMENT_SAT,
    REFINEMENT_UNDECIDED,
    REFINEMENT_UNSAT,
    CarrierLattice,
    PropertyAlgebra,
    RefinementAlgebra,
    UnitAlgebra,
    UnificationEnv,
    format_carrier,
    join_indexed_product,
    parse_carrier,
    unify_indexed_product,
)


def test_declarative_variance_invariance_and_contravariance() -> None:
    lat = CarrierLattice(
        type_parents={"dog": {"animal"}, "int": {"float"}},
        type_variances={
            "list": ["="],
            "dict": ["=", "="],
            "set": ["="],
            "sequence": ["+"],
            "file": ["+", "+"],
            "callable": ["-", "+"],
        },
        variadic_variances={"tuple": "+"},
    )

    assert not lat.is_subtype("List[dog]", "List[animal]")
    assert lat.is_subtype("List[dog]", "List[dog]")
    assert not lat.is_subtype("Dict[str, dog]", "Dict[str, animal]")
    assert not lat.is_subtype("Set[dog]", "Set[animal]")

    assert lat.is_subtype("Sequence[dog]", "Sequence[animal]")
    assert not lat.is_subtype("Sequence[animal]", "Sequence[dog]")

    assert lat.is_subtype("Tuple[dog, int]", "Tuple[animal, float]")
    assert not lat.is_subtype("Tuple[animal, int]", "Tuple[dog, float]")

    assert lat.is_subtype("Callable[[animal], dog]", "Callable[[dog], animal]")
    assert not lat.is_subtype("Callable[[dog], animal]", "Callable[[animal], dog]")

    assert lat.is_subtype("Optional[dog]", "Optional[animal]")
    assert lat.is_subtype("Union[dog, int]", "Union[animal, float]")

    # Undeclared parametric constructors default soundly to invariant
    assert not lat.is_subtype("CustomBox[dog]", "CustomBox[animal]")
    assert lat.is_subtype("CustomBox[dog]", "CustomBox[dog]")


def test_poset_lub_multi_parent_and_unification_env() -> None:
    lat = CarrierLattice(
        type_parents={
            "cat": {"mammal", "pet"},
            "dog": {"mammal", "pet"},
            "mammal": {"animal"},
            "pet": {"entity"},
            "animal": {"entity"},
            "int": {"float"},
        },
        type_variances={"list": ["="]},
    )

    assert lat.join_carriers("cat", "dog") in ("mammal", "pet")

    uenv = UnificationEnv()
    assert lat.is_subtype_with_env("int", "T", uenv)
    assert lat.is_subtype_with_env("float", "T", uenv)
    sub_t, free_t = uenv.substitute_carrier(parse_carrier("T"))
    assert format_carrier(sub_t) == "float" and free_t == set()

    uenv2 = UnificationEnv()
    assert lat.is_subtype_with_env("List[int]", "List[T]", uenv2)
    assert not lat.is_subtype_with_env("List[float]", "List[T]", uenv2)

    _, free_u = UnificationEnv().substitute_carrier(parse_carrier("List[U]"))
    assert free_u == {"U"}

    assert unify_indexed_product(["H", "W", 3], [480, 640, 3]) is True
    assert unify_indexed_product(["N", "N"], [3, 4]) is False
    j_hw = join_indexed_product([480, 640, 3], [240, 320, 3])
    assert j_hw == (None, None, 3)

    from schema import PropertyLawSpec
    schema_p = {"cols": PropertyLawSpec(law="superset_of")}
    assert PropertyAlgebra.unify_properties({"cols": ["a", "b"]}, {"cols": ["a"]}, schema_p, None) is True
    assert PropertyAlgebra.unify_properties({"cols": ["a"]}, {"cols": ["a", "b"]}, schema_p, None) is False


def test_cycle_detection_and_namespaced_typestates(compiled_universe) -> None:
    cyc = CarrierLattice(type_parents={"a": {"b"}, "b": {"a"}})
    assert len(cyc.validate_acyclic()) >= 1
    with pytest.raises(ValueError, match="Cycle"):
        StrataPipeline([], cyc)

    cyc_states = CarrierLattice(state_parents={"dom::s1": {"dom::s2"}, "dom::s2": {"dom::s1"}})
    assert len(cyc_states.validate_acyclic()) >= 1

    compiled_lat = CarrierLattice(
        compiled_universe.type_parents,
        compiled_universe.state_parents,
        compiled_universe.top_types,
    )
    assert compiled_lat.validate_acyclic() == []

    ts_lat = CarrierLattice(state_parents={"mod_a::sub_open": {"mod_a::open"}})
    assert ts_lat.is_state_compatible("mod_a::sub_open", "mod_a::open") is True
    assert ts_lat.is_state_compatible("mod_a::open", "mod_b::open") is False
    assert ts_lat.is_state_compatible("any", "mod_a::open") is False
    assert ts_lat.is_state_compatible("mod_a::open", "any") is True


def test_tri_valued_refinement_algebra_and_bottom_rejection() -> None:
    assert RefinementAlgebra.from_invariants(["ge=10", "le=5"]).unsatisfiable is True
    assert RefinementAlgebra.from_invariants(["odd", "even"]).unsatisfiable is True
    assert RefinementAlgebra.from_invariants(["positive", "negative"]).unsatisfiable is True

    with pytest.raises(ValidationError):
        SlotSpec(carrier="int", invariants=["ge=10", "le=5"])

    cases = [
        (["positive"], 1, -1),
        (["positive"], 2, 0),
        (["negative"], -1, 0),
        (["non_negative"], 0, -1),
        (["nonzero"], -2, 0),
        (["odd"], 3, 4),
        (["even"], 4, 3),
        (["divisible_by(3)"], 9, 10),
        (["gt=0"], 1, 0),
        (["ge=1"], 1, 0),
        (["lt=10"], 9, 10),
        (["le=10"], 10, 11),
        (["eq=5"], 5, 4),
        (["ne=0"], 1, 0),
        (["range=[1,5]"], 3, 6),
        (["non_empty"], "a", ""),
        (["len_min=2"], [1, 2], [1]),
        (["len_max=3"], [1, 2, 3], [1, 2, 3, 4]),
        (["finite"], 1.5, float("nan")),
    ]
    for invs, sat_val, unsat_val in cases:
        alg = RefinementAlgebra.from_invariants(invs)
        st_sat, _ = alg.evaluate_literal(sat_val)
        st_unsat, _ = alg.evaluate_literal(unsat_val)
        assert st_sat == REFINEMENT_SAT, f"Expected SAT for {invs} on {sat_val!r}, got {st_sat}"
        assert st_unsat == REFINEMENT_UNSAT, f"Expected UNSAT for {invs} on {unsat_val!r}, got {st_unsat}"

    r_opaque = RefinementAlgebra.from_invariants(["custom_magic_predicate"])
    st_opq, _ = r_opaque.evaluate_literal(5)
    assert st_opq == REFINEMENT_UNDECIDED
    assert RefinementAlgebra.from_invariants(["positive"]).entails_status(r_opaque) == REFINEMENT_UNDECIDED
    assert RefinementAlgebra.from_invariants(["positive"]).entails(r_opaque) is False

    assert (
        RefinementAlgebra.from_invariants(["ge=5"]).entails_status(
            RefinementAlgebra.from_invariants(["positive"])
        )
        == REFINEMENT_SAT
    )
    assert not RefinementAlgebra.from_invariants(["positive"]).entails(
        RefinementAlgebra.from_invariants(["ge=5"])
    )


def test_unit_algebra_conversions_and_dimension_safety() -> None:
    ua = UnitAlgebra(
        {
            "K": UnitSpec(symbol="K", dimension="temperature", scale_to_base=1.0),
            "mK": UnitSpec(symbol="mK", dimension="temperature", scale_to_base=1e-3),
            "C": UnitSpec(symbol="C", dimension="temperature", scale_to_base=1.0, offset_to_base=273.15),
            "m": UnitSpec(symbol="m", dimension="length", scale_to_base=1.0),
            "nm": UnitSpec(symbol="nm", dimension="length", scale_to_base=1e-9),
        }
    )

    ok1, val1, err1 = ua.convert(15.0, "mK", "K")
    assert ok1 and err1 is None and val1 is not None and math.isclose(val1, 0.015, rel_tol=1e-9, abs_tol=1e-12)

    ok2, val2, err2 = ua.coerce_value("15 mK", "K")
    assert ok2 and err2 is None and math.isclose(float(val2), 0.015, rel_tol=1e-9, abs_tol=1e-12)

    ok3, val3, err3 = ua.coerce_value("0 C", "K")
    assert ok3 and err3 is None and math.isclose(float(val3), 273.15, rel_tol=1e-9, abs_tol=1e-12)

    ok_bad, val_bad, err_bad = ua.convert(10.0, "nm", "K")
    assert not ok_bad and val_bad is None and bool(err_bad)


def test_declarative_format_ontology_and_file_carrier() -> None:
    lat = CarrierLattice(
        formats={
            "image": FormatSpec(format_id="image", modality="image"),
            "jpeg": FormatSpec(
                format_id="jpeg",
                modality="image",
                parent_format="image",
                extensions=[".jpg", ".jpeg"],
            ),
            "png": FormatSpec(
                format_id="png",
                modality="image",
                parent_format="image",
                extensions=[".png"],
            ),
            "tabular": FormatSpec(format_id="tabular", modality="tabular"),
            "csv": FormatSpec(
                format_id="csv",
                modality="tabular",
                parent_format="tabular",
                extensions=[".csv"],
            ),
        },
        type_variances={"file": ["+", "+"]},
    )

    assert [f.format_id for f in lat.resolve_path_formats("photo.jpeg")] == ["jpeg"]
    assert lat.is_subtype("jpeg", "image") is True

    assert lat.path_satisfies_file_carrier("photo.jpeg", "File[Image, JPEG]") is True
    assert lat.path_satisfies_file_carrier("photo.jpeg", "File[Image, Image]") is True
    assert lat.path_satisfies_file_carrier("photo.jpeg", "File[Tabular, CSV]") is False

    assert lat.is_subtype("File[Image, JPEG]", "File[Image, Image]") is True
    assert lat.is_subtype("File[Tabular, CSV]", "File[Image, Image]") is False
