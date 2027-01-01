from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (str(ROOT_DIR / "src"), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from schema import AxisAlgebraSpec, EffectGrade, ModuleManifest
from strata_pipeline import StrataPipeline
from tools.compile_universe import compile_database
from type_system import (
    AxisAlgebra,
    CarrierLattice,
    EffectRowAlgebra,
    ShapeAlgebra,
)
from universe_db import load_compiled_universe


def _n_axis_test_manifest() -> dict:
    return {
        "module": "sec_wasm",
        "version": "1.0.0",
        "is_core": True,
        "axis_schema": {
            "taint": {
                "law": "poset",
                "direction": "covariant",
                "parents": {
                    "public": ["internal"],
                    "internal": ["secret"],
                },
            },
            "lifetime": {
                "law": "poset",
                "direction": "covariant",
                "parents": {
                    "static": ["session"],
                    "session": ["frame"],
                },
            },
            "stack_depth": {
                "law": "monoid_add",
                "order": "le",
                "identity": 0,
            },
            "capabilities": {
                "law": "row_subset",
            },
        },
        "effect_row_vocabulary": ["state", "dom", "net"],
        "types": {
            "any": {"parent": None, "kind": "top"},
            "str": {"parent": "any"},
            "void": {"parent": "any", "kind": "void"},
        },
        "morphisms": [
            {
                "morphism_id": "READ_PUBLIC",
                "module_name": "sec_wasm",
                "docstring": "Read public text value.",
                "code_template": "{out} = read_public()",
                "domain": {},
                "codomain": {
                    "out": {
                        "carrier": "str",
                        "axes": {
                            "taint": "public",
                            "lifetime": "static",
                            "stack_depth": 1,
                            "capabilities": ["read", "audit"],
                        },
                    }
                },
                "effect_rows": ["state"],
            },
            {
                "morphism_id": "READ_SECRET",
                "module_name": "sec_wasm",
                "docstring": "Read secret text value.",
                "code_template": "{out} = read_secret()",
                "domain": {},
                "codomain": {
                    "out": {
                        "carrier": "str",
                        "axes": {
                            "taint": "secret",
                            "lifetime": "session",
                            "stack_depth": 2,
                            "capabilities": ["read", "audit"],
                        },
                    }
                },
                "effect_rows": ["state", "net"],
            },
            {
                "morphism_id": "LOG_SECRET",
                "module_name": "sec_wasm",
                "docstring": "Store secret value in secret enclave.",
                "code_template": "log_secret({x})",
                "domain": {
                    "x": {
                        "carrier": "str",
                        "axes": {
                            "taint": "secret",
                            "lifetime": "frame",
                            "stack_depth": 4,
                            "capabilities": ["read"],
                        },
                    }
                },
                "codomain": {"out": {"carrier": "void"}},
                "effect_rows": ["state"],
            },
            {
                "morphism_id": "PUBLISH_PUBLIC",
                "module_name": "sec_wasm",
                "docstring": "Publish public value externally.",
                "code_template": "publish_public({x})",
                "domain": {
                    "x": {
                        "carrier": "str",
                        "axes": {
                            "taint": "public",
                            "lifetime": "frame",
                            "stack_depth": 4,
                            "capabilities": ["read"],
                        },
                    }
                },
                "codomain": {"out": {"carrier": "void"}},
                "effect_rows": ["dom"],
            },
            {
                "morphism_id": "DECLASSIFY",
                "module_name": "sec_wasm",
                "docstring": "Explicit audited declassification coercion from secret to public.",
                "code_template": "{out} = declassify({x})",
                "domain": {
                    "x": {
                        "carrier": "str",
                        "axes": {"taint": "secret"},
                    }
                },
                "codomain": {
                    "out": {
                        "carrier": "str",
                        "axes": {
                            "taint": "public",
                            "lifetime": "static",
                            "stack_depth": 1,
                            "capabilities": ["read", "audit"],
                        },
                    }
                },
                "coercion_spec": {
                    "is_coercion": True,
                    "delta_axes": ["axis:taint"],
                    "cost_tier": 2.0,
                    "lossy": True,
                    "requires_intent": False,
                },
                "effect_rows": ["state"],
            },
        ],
    }


def test_axis_algebra_all_six_laws_join_and_compose():
    schema = {
        "frame": AxisAlgebraSpec(law="equality"),
        "taint": AxisAlgebraSpec(law="poset", direction="covariant", parents={"public": ["internal"], "internal": ["secret"]}),
        "contra": AxisAlgebraSpec(law="poset", direction="contravariant", parents={"base": ["sub"]}),
        "eff": AxisAlgebraSpec(law="row_union"),
        "caps": AxisAlgebraSpec(law="row_subset"),
        "stack": AxisAlgebraSpec(law="monoid_add", order="le"),
        "tier": AxisAlgebraSpec(law="monoid_max", order="ge"),
    }
    assert AxisAlgebra.unify_axes({"frame": "world"}, {"frame": "WORLD"}, schema) is True
    assert AxisAlgebra.unify_axes({"frame": "world"}, {"frame": "local"}, schema) is False
    assert AxisAlgebra.unify_axes({"taint": "public"}, {"taint": "secret"}, schema) is True
    assert AxisAlgebra.unify_axes({"taint": "secret"}, {"taint": "public"}, schema) is False
    assert AxisAlgebra.unify_axes({"contra": "sub"}, {"contra": "base"}, schema) is True
    assert AxisAlgebra.unify_axes({"contra": "base"}, {"contra": "sub"}, schema) is False
    assert AxisAlgebra.unify_axes({"eff": ["state"]}, {"eff": ["state", "io"]}, schema) is True
    assert AxisAlgebra.unify_axes({"eff": ["state", "net"]}, {"eff": ["state"]}, schema) is False
    assert AxisAlgebra.unify_axes({"caps": ["r", "w"]}, {"caps": ["r"]}, schema) is True
    assert AxisAlgebra.unify_axes({"caps": ["r"]}, {"caps": ["r", "w"]}, schema) is False
    assert AxisAlgebra.unify_axes({"stack": 3}, {"stack": 4}, schema) is True
    assert AxisAlgebra.unify_axes({"stack": 5}, {"stack": 4}, schema) is False
    assert AxisAlgebra.unify_axes({"tier": 4}, {"tier": 2}, schema) is True
    assert AxisAlgebra.unify_axes({"tier": 1}, {"tier": 2}, schema) is False

    joined = AxisAlgebra.join_axes(
        {"taint": "public", "eff": ["state"], "caps": ["r", "w"], "stack": 2, "frame": "world"},
        {"taint": "internal", "eff": ["io"], "caps": ["w", "x"], "stack": 5, "frame": "local"},
        schema,
    )
    assert joined["taint"] == "internal"
    assert joined["eff"] == ["io", "state"]
    assert joined["caps"] == ["w"]
    assert joined["stack"] == 5.0
    assert "frame" not in joined

    composed = AxisAlgebra.compose_axes(
        {"stack": 2, "tier": 3, "eff": ["state"], "caps": ["r", "w"]},
        {"stack": 4, "tier": 7, "eff": ["dom"], "caps": ["w"]},
        schema,
    )
    assert composed["stack"] == 6.0
    assert composed["tier"] == 7.0
    assert composed["eff"] == ["dom", "state"]
    assert composed["caps"] == ["w"]

    assert EffectRowAlgebra.from_legacy_grade(EffectGrade.PURE) == ()
    assert EffectRowAlgebra.from_legacy_grade(EffectGrade.EXTERNAL_IO) == ("alloc", "mutating", "external_io")


def test_dynamic_9_axis_pipeline_and_effect_row_sandboxing():
    default_compiled = load_compiled_universe(ROOT_DIR / "modules" / "universe.db")
    default_lat = CarrierLattice(
        type_parents=default_compiled.type_parents,
        state_parents=default_compiled.state_parents,
        axis_schema=default_compiled.axis_schema,
    )
    assert default_lat.active_axis_count(default_compiled.morphisms) == 5

    pipe = StrataPipeline.from_modules([_n_axis_test_manifest()])
    assert pipe.lattice.active_axis_count(pipe.morphisms) == 9
    assert pipe.lattice.active_axis_names(pipe.morphisms) == ("capabilities", "lifetime", "stack_depth", "taint")

    # Covariant public -> secret succeeds with 0 coercions.
    r_ok = pipe.run("READ_PUBLIC() |> LOG_SECRET()", execute=False)
    assert r_ok.ok, r_ok.error
    assert r_ok.coercion_count == 0
    assert r_ok.derivation.effect_rows == ("state",)
    assert r_ok.derivation.active_axes == ("capabilities", "lifetime", "stack_depth", "taint")

    # secret -> public auto-bridges ONLY via explicit DECLASSIFY coercion (delta axis:taint).
    r_decl = pipe.run("READ_SECRET() |> PUBLISH_PUBLIC()", execute=False)
    assert r_decl.ok, r_decl.error
    assert r_decl.coercion_count == 1
    assert "declassify(" in r_decl.code
    assert r_decl.derivation.effect_rows == ("dom", "net", "state")

    # Without DECLASSIFY coercion, secret -> public must be statically refused!
    no_coerc_mod = _n_axis_test_manifest()
    no_coerc_mod["morphisms"] = [m for m in no_coerc_mod["morphisms"] if m["morphism_id"] != "DECLASSIFY"]
    pipe_strict = StrataPipeline.from_modules([no_coerc_mod])
    r_blocked = pipe_strict.run("READ_SECRET() |> PUBLISH_PUBLIC()", execute=False)
    assert r_blocked.ok is False

    # Effect-row sandboxing: state-only policy accepts READ_PUBLIC |> LOG_SECRET and refuses READ_SECRET |> LOG_SECRET.
    r_eff_ok = pipe.run("READ_PUBLIC() |> LOG_SECRET()", execute=False, allowed_effect_rows=["state"])
    assert r_eff_ok.ok, r_eff_ok.error
    r_eff_bad = pipe.run("READ_SECRET() |> LOG_SECRET()", execute=False, allowed_effect_rows=["state"])
    assert r_eff_bad.ok is False
    assert r_eff_bad.refusal_kind == "EFFECT_ROW_VIOLATION"


def test_shape_algebra_nd_reduce_permute_and_kway_einsum():
    s5 = ShapeAlgebra.parse("(B, 3, 16, 32, 64)")
    assert s5 is not None

    red = ShapeAlgebra.reduce(s5, axes=(2, -1), keepdims=False)
    assert red is not None and red.format() == "Shape[B, 3, 32]"
    red_k = ShapeAlgebra.reduce(s5, axes=(2, 4), keepdims=True)
    assert red_k is not None and red_k.format() == "Shape[B, 3, 1, 32, 1]"
    assert ShapeAlgebra.reduce(s5, axes=(5,)) is None
    assert ShapeAlgebra.reduce(s5, axes=(1, 1)) is None

    perm = ShapeAlgebra.permute(s5, order=(0, 4, 1, 2, 3))
    assert perm is not None and perm.format() == "Shape[B, 64, 3, 16, 32]"
    perm_rev = ShapeAlgebra.permute(s5)
    assert perm_rev is not None and perm_rev.format() == "Shape[64, 32, 16, 3, B]"
    assert ShapeAlgebra.permute(s5, order=(0, 0, 1, 2, 3)) is None

    # 3-way symbolic Einstein contraction.
    s_a = ShapeAlgebra.parse("(B, M, K)")
    s_b = ShapeAlgebra.parse("(B, K, L)")
    s_c = ShapeAlgebra.parse("(B, L, N)")
    out_3, _ = ShapeAlgebra.einsum_contract("bij,bjk,bkl->bil", [s_a, s_b, s_c])
    assert out_3 is not None and out_3.format() == "Shape[B, M, N]"

    # Conv-style 4D contraction + concrete dimension unification.
    s_x = ShapeAlgebra.parse("(B, 16, H, W)")
    s_w = ShapeAlgebra.parse("(32, 16)")
    out_conv, _ = ShapeAlgebra.einsum_contract("bchw,oc->bohw", [s_x, s_w])
    assert out_conv is not None and out_conv.format() == "Shape[B, 32, H, W]"

    # Ellipsis batch broadcasting.
    s_e1 = ShapeAlgebra.parse("(2, 4, M, K)")
    s_e2 = ShapeAlgebra.parse("(1, 4, K, N)")
    out_ell, _ = ShapeAlgebra.einsum_contract("...mk,...kn->...mn", [s_e1, s_e2])
    assert out_ell is not None and out_ell.format() == "Shape[2, 4, M, N]"

    # Mismatched contracted dimension fails cleanly.
    s_bad = ShapeAlgebra.parse("(B, 99, L)")
    bad_res, _ = ShapeAlgebra.einsum_contract("bmk,bkl->bml", [s_x, s_bad])
    assert bad_res is None


def test_sqlite_roundtrip_preserves_axis_schema_slot_axes_and_effect_rows(tmp_path: Path):
    mods_dir = tmp_path / "mods"
    mods_dir.mkdir()
    manifest = _n_axis_test_manifest()
    ModuleManifest(**manifest)
    (mods_dir / "sec_wasm.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    db_path = tmp_path / "universe.db"
    compile_database(output_db=str(db_path), modules_dir=str(mods_dir))
    loaded = load_compiled_universe(db_path)

    assert set(loaded.axis_schema.keys()) == {"taint", "lifetime", "stack_depth", "capabilities"}
    assert loaded.axis_schema["taint"].law == "poset"
    by_id = {m["morphism_id"]: m for m in loaded.morphisms}
    assert by_id["READ_SECRET"]["effect_rows"] == ["state", "net"]
    assert by_id["READ_PUBLIC"]["codomain"]["out"]["axes"]["taint"] == "public"

    pipe = StrataPipeline.from_compiled_universe(loaded)
    assert pipe.lattice.active_axis_count(pipe.morphisms) == 9
    res = pipe.run("READ_PUBLIC() |> LOG_SECRET()", execute=False, allowed_effect_rows=["state"])
    assert res.ok, res.error
