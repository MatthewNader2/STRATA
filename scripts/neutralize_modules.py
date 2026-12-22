#!/usr/bin/env python3
"""
scripts/neutralize_modules.py — Module-neutral canonical manifest normalizer & validator.

Checks and normalizes module plugin manifests (`modules/*.json` and optional fixtures)
to strict canonical `ModuleManifest` (`extra="forbid"`) using purely schema-driven rules:
  1. Infers `imports` deterministically from morphism dependencies, qualified typestates,
     and loaded `is_core` foundational modules.
  2. Strips non-canonical legacy fields and dotted noise invariants generically.
  3. Canonicalizes 5-axis slots (`layout`, `value_class`, `resource_mode`, `invariants`)
     and validates strict `ModuleManifest` conformance before writing (or under `--check`).
"""
from __future__ import annotations

import argparse
import ast
import copy
import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from schema import (  # noqa: E402
    AmbientEffectSpec,
    CoercionSpec,
    ConditionPredicate,
    FormatSpec,
    LanguageSpec,
    ModuleManifest,
    PolymorphicPropagationSchema,
    PropertyLawSpec,
    RuntimeSetupSchema,
    TOP_CARRIERS,
    TypestateDefinition,
    UnitSpec,
    derive_value_class,
    is_literal_config_carrier,
)
from type_system import CarrierLattice  # noqa: E402

_CANONICAL_PROPERTY_LAW_KEYS: Tuple[str, ...] = tuple(PropertyLawSpec.model_fields.keys())
_CANONICAL_PREDICATE_KEYS: Tuple[str, ...] = tuple(ConditionPredicate.model_fields.keys())
_CANONICAL_COERCION_KEYS: Tuple[str, ...] = tuple(CoercionSpec.model_fields.keys())
_CANONICAL_POLY_KEYS: Tuple[str, ...] = tuple(PolymorphicPropagationSchema.model_fields.keys())
_CANONICAL_TS_DEF_KEYS: Tuple[str, ...] = tuple(TypestateDefinition.model_fields.keys())
_CANONICAL_RUNTIME_KEYS: Tuple[str, ...] = tuple(RuntimeSetupSchema.model_fields.keys())
_CANONICAL_LANG_KEYS: Tuple[str, ...] = tuple(LanguageSpec.model_fields.keys())
_CANONICAL_FORMAT_KEYS: Tuple[str, ...] = tuple(FormatSpec.model_fields.keys())
_CANONICAL_UNIT_KEYS: Tuple[str, ...] = tuple(UnitSpec.model_fields.keys())
_CANONICAL_AMBIENT_KEYS: Tuple[str, ...] = tuple(AmbientEffectSpec.model_fields.keys())
_VALID_VALUE_CLASSES: Set[str] = {"data", "literal", "external_asset", "identifier", "enum"}
_VALID_RESOURCE_MODES: Set[str] = {"value", "acquire", "borrow", "release"}
_NOISE_INVARIANTS: Set[str] = {
    "primary",
    "optional",
    "scalar",
    "estimator",
    "collection",
    "const",
}


def _is_dotted_type_noise_invariant(inv_l: str) -> bool:
    """Detect dotted package/class type tags (e.g. pkg.type) mistakenly stored in invariants."""
    if "." not in inv_l or any(ch in inv_l for ch in "=<>:()"):
        return False
    parts = inv_l.split(".")
    return len(parts) >= 2 and all(seg.isidentifier() for seg in parts)


def _clean_invariants(raw_invs: Any) -> List[str]:
    """Strip legacy role/tag noise tokens from slot invariants."""
    out: List[str] = []
    for raw in (raw_invs or ()):
        s = str(raw or "").strip()
        if not s:
            continue
        sl = s.lower()
        if sl in _NOISE_INVARIANTS or _is_dotted_type_noise_invariant(sl):
            continue
        out.append(s)
    return out


def _parse_dep_roots(deps: List[Any]) -> Set[str]:
    roots: Set[str] = set()
    for raw in deps or ():
        s = str(raw or "").strip()
        if not s:
            continue
        if not s.startswith(("import ", "from ")):
            s = f"import {s}"
        try:
            tree = ast.parse(s)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots.add(alias.name.split(".", 1)[0].strip().lower())
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".", 1)[0].strip().lower())
    return roots


def _derive_resource_mode(
    slot: Dict[str, Any],
    side: str,
    morph: Dict[str, Any],
    incoming_handle_types: Set[str],
) -> str:
    if "structure_kind" not in slot and "abstract_type" not in slot:
        existing_rm = str(slot.get("resource_mode") or "value").strip().lower()
        return existing_rm if existing_rm in _VALID_RESOURCE_MODES else "value"

    sk = str(slot.get("structure_kind") or "").strip().lower()
    at = str(slot.get("abstract_type") or "").strip().lower()
    is_handle = (sk == "handle") or (at == "handle")
    if not is_handle:
        return "value"

    t_low = str(slot.get("type_name") or slot.get("carrier") or "").strip().lower()
    mid_low = str(morph.get("morphism_id") or "").strip().lower()
    stage = int(morph.get("stage") or 2)
    mut = str(morph.get("mutation_type") or "").strip().lower()

    if side == "domain":
        is_release = (
            stage == 3
            or mut in ("cleanup", "release", "close")
            or any(mid_low.endswith(sfx) for sfx in ("_quit", "_close", "_release", "_destroy", "_free", ".close", ".quit"))
        )
        return "release" if is_release else "borrow"

    if stage == 1 or (t_low and t_low not in incoming_handle_types):
        return "acquire"
    return "borrow"


def _canonicalize_properties(sv: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    raw_props = dict(sv.get("properties") or {}) if isinstance(sv.get("properties"), dict) else {}
    raw_layout = sv.get("layout") if isinstance(sv.get("layout"), dict) else {}
    sc = sv.get("shape_contract") if isinstance(sv.get("shape_contract"), dict) else {}
    raw_meta = sv.get("schema_meta") if isinstance(sv.get("schema_meta"), dict) else {}

    for k in ("rank", "shape", "dtype", "channel_count", "channel_axis", "length"):
        if k not in raw_props or raw_props[k] is None:
            v = raw_layout.get(k)
            if v is not None:
                raw_props[k] = v
    if "rank" not in raw_props and sc.get("ndim") is not None:
        raw_props["rank"] = sc["ndim"]
    if "shape" not in raw_props and sc.get("shape") is not None:
        raw_props["shape"] = sc["shape"]
    if "dtype" not in raw_props and sv.get("element_type") is not None:
        raw_props["dtype"] = sv["element_type"]
    for mk, mv in raw_meta.items():
        if mk not in ("isotropic_scalar_broadcast", "hole_spec", "properties") and mk not in raw_props and mv is not None:
            raw_props[mk] = mv

    clean_props = {str(k).strip().lower(): v for k, v in raw_props.items() if str(k).strip() and v is not None}
    poly = bool(
        sv.get(
            "property_polymorphic",
            raw_layout.get("rank_polymorphic", sc.get("rank_polymorphic", False)),
        )
    )
    return clean_props, poly


def _canonicalize_slot(
    sv: Dict[str, Any],
    side: str,
    morph: Dict[str, Any],
    incoming_handle_types: Set[str],
) -> Dict[str, Any]:
    raw_vc = str(sv.get("value_class") or "").strip().lower()
    resource_mode = _derive_resource_mode(sv, side, morph, incoming_handle_types)
    props, prop_poly = _canonicalize_properties(sv)
    carrier = str(sv.get("carrier") or sv.get("type_name") or sv.get("type") or "any").strip()
    role_val = str(sv.get("slot_role") if sv.get("slot_role") is not None else (sv.get("role") or "")).strip().lower()
    if (
        raw_vc == "data"
        and role_val in ("config", "configuration", "literal_parameter", "parameter", "dim_size")
        and resource_mode == "value"
        and is_literal_config_carrier(carrier)
    ):
        value_class = "literal"
    else:
        value_class = raw_vc if raw_vc in _VALID_VALUE_CLASSES else derive_value_class(sv)

    typestate = str(sv.get("typestate") or sv.get("state") or "any").strip()
    accepted_states = [
        str(s).strip()
        for s in (sv.get("accepted_states") or ())
        if str(s or "").strip()
    ]
    invariants = _clean_invariants(sv.get("invariants"))

    clean_slot: Dict[str, Any] = {
        "carrier": carrier,
        "typestate": typestate,
        "accepted_states": accepted_states,
        "properties": props,
        "property_polymorphic": prop_poly,
        "invariants": invariants,
        "value_class": value_class,
        "resource_mode": resource_mode,
        "required": bool(sv.get("required", True)),
    }

    if "default_value" in sv and sv["default_value"] is not None:
        clean_slot["default_value"] = sv["default_value"]
    elif "default" in sv and sv["default"] is not None:
        clean_slot["default_value"] = sv["default"]

    if sv.get("enum_values") is not None:
        clean_slot["enum_values"] = list(sv["enum_values"])

    if sv.get("description") is not None:
        clean_slot["description"] = sv["description"]

    role = sv.get("slot_role") if sv.get("slot_role") is not None else sv.get("role")
    if role is not None and str(role).strip():
        clean_slot["slot_role"] = str(role).strip()

    if sv.get("io_direction") is not None and str(sv["io_direction"]).strip():
        clean_slot["io_direction"] = str(sv["io_direction"]).strip()

    if sv.get("module") is not None and str(sv["module"]).strip():
        clean_slot["module"] = str(sv["module"]).strip().lower()

    if sv.get("unit") is not None and str(sv["unit"]).strip():
        clean_slot["unit"] = str(sv["unit"]).strip()

    raw_quals = [str(q).strip() for q in (sv.get("qualifier_tags") or ()) if str(q or "").strip()]
    if raw_quals:
        clean_slot["qualifier_tags"] = raw_quals

    if bool(sv.get("isotropic_scalar_broadcast", False)):
        clean_slot["isotropic_scalar_broadcast"] = True
    if sv.get("isotropic_arity") is not None:
        clean_slot["isotropic_arity"] = sv["isotropic_arity"]
    if sv.get("mutates_property") is not None:
        clean_slot["mutates_property"] = sv["mutates_property"]
    if sv.get("hole_spec") is not None:
        clean_slot["hole_spec"] = sv["hole_spec"]
    if sv.get("record_fields") is not None:
        clean_slot["record_fields"] = sv["record_fields"]

    return clean_slot


def _canonicalize_effects(raw_effs: Any, raw_postconds: Any) -> List[Any]:
    out: List[Any] = []
    seen: Set[str] = set()
    for item in list(raw_effs or ()) + list(raw_postconds or ()):
        if isinstance(item, dict):
            cleaned = {k: item[k] for k in _CANONICAL_PREDICATE_KEYS if k in item}
            if not cleaned:
                continue
            key = json.dumps(cleaned, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                out.append(cleaned)
        elif isinstance(item, str):
            s = item.strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _canonicalize_morphism(morph: Dict[str, Any], mod: str) -> Dict[str, Any]:
    dom_slots = morph.get("domain") or {}
    incoming_handle_types: Set[str] = set()
    if isinstance(dom_slots, dict):
        for sv in dom_slots.values():
            if not isinstance(sv, dict):
                continue
            sk = str(sv.get("structure_kind") or "").strip().lower()
            at = str(sv.get("abstract_type") or "").strip().lower()
            if sk == "handle" or at == "handle" or str(sv.get("resource_mode") or "").strip().lower() in ("borrow", "release", "acquire"):
                t_low = str(sv.get("carrier") or sv.get("type_name") or "").strip().lower()
                if t_low:
                    incoming_handle_types.add(t_low)

    clean_domain: Dict[str, Dict[str, Any]] = {}
    if isinstance(dom_slots, dict):
        for sname, sval in dom_slots.items():
            if isinstance(sval, dict):
                clean_domain[str(sname)] = _canonicalize_slot(sval, "domain", morph, incoming_handle_types)

    cod_slots = morph.get("codomain") or {}
    clean_codomain: Dict[str, Dict[str, Any]] = {}
    if isinstance(cod_slots, dict):
        for sname, sval in cod_slots.items():
            if isinstance(sval, dict):
                clean_codomain[str(sname)] = _canonicalize_slot(sval, "codomain", morph, incoming_handle_types)

    tmpl_parts = [str(morph.get("code_template") or "")]
    raw_tmpls = morph.get("code_templates")
    if isinstance(raw_tmpls, dict):
        tmpl_parts.extend(str(v or "") for v in raw_tmpls.values())
    tmpl_txt = "\n".join(tmpl_parts)

    deps: List[str] = []
    seen_deps: Set[str] = set()
    for raw_dep in list(morph.get("dependencies") or ()) + list(morph.get("imports") or ()):
        s = str(raw_dep or "").strip()
        if s and "." in s and not s.startswith(("import ", "from ")):
            pkg, leaf = s.rsplit(".", 1)
            if pkg and leaf.isidentifier() and f"{leaf}." in tmpl_txt and f"{s}." not in tmpl_txt:
                s = f"from {pkg} import {leaf}"
        if s and s not in seen_deps:
            seen_deps.add(s)
            deps.append(s)

    mut = str(morph.get("mutation_type") or "pure").strip().lower() or "pure"
    if mut == "immutable":
        mut = "pure"

    mid_str = str(morph.get("morphism_id") or "").strip()
    eff_list = _canonicalize_effects(morph.get("effects"), morph.get("postconditions"))
    for s_clean in clean_domain.values():
        if s_clean.get("value_class") != "external_asset":
            continue
        cur_role = str(s_clean.get("slot_role") or "").strip().lower()
        if cur_role in ("destination", "source_data", "data_input"):
            continue
        ts_raw = str(s_clean.get("typestate") or "").strip().lower()
        bare_ts = ts_raw.split("::", 1)[-1] if "::" in ts_raw else ts_raw
        if bare_ts == "destination_path":
            mod_v = s_clean.pop("module", None)
            s_clean["slot_role"] = "destination"
            if mod_v is not None:
                s_clean["module"] = mod_v

    amb_list = [
        {k: ae[k] for k in _CANONICAL_AMBIENT_KEYS if k in ae}
        for ae in (morph.get("ambient_effects") or ())
        if isinstance(ae, dict) and ae.get("capability")
    ]

    clean_morph: Dict[str, Any] = {
        "morphism_id": mid_str,
        "module_name": str(morph.get("module_name") or mod).strip().lower(),
        "docstring": str(morph.get("docstring") or morph.get("doc") or "").strip(),
        "code_template": str(morph.get("code_template") or ""),
        "code_templates": dict(morph.get("code_templates") or {}),
        "dependencies": deps,
        "domain": clean_domain,
        "codomain": clean_codomain,
        "primary_domain_slot": morph.get("primary_domain_slot"),
        "primary_codomain_slot": morph.get("primary_codomain_slot"),
        "effects": eff_list,
        "mutation_type": mut,
        "is_context_manager": bool(morph.get("is_context_manager", False)),
    }
    if morph.get("inverse_of") is not None and str(morph["inverse_of"]).strip():
        clean_morph["inverse_of"] = str(morph["inverse_of"]).strip()
    if bool(morph.get("is_natural_transformation", False)):
        clean_morph["is_natural_transformation"] = True
    if morph.get("prerequisite_safe"):
        clean_morph["prerequisite_safe"] = True
    if bool(morph.get("is_synthetic_fixture", False)):
        clean_morph["is_synthetic_fixture"] = True
    if amb_list:
        clean_morph["ambient_effects"] = amb_list

    cs = morph.get("coercion_spec")
    if isinstance(cs, dict) and cs:
        clean_morph["coercion_spec"] = {k: cs[k] for k in _CANONICAL_COERCION_KEYS if k in cs}

    pp = morph.get("polymorphic_propagation")
    if isinstance(pp, dict) and pp:
        clean_morph["polymorphic_propagation"] = {k: pp[k] for k in _CANONICAL_POLY_KEYS if k in pp}

    return clean_morph


def _canonicalize_typestates(raw_ts: Any, mod: str) -> Optional[Dict[str, Any]]:
    if raw_ts is None:
        return None
    if isinstance(raw_ts, list):
        items = raw_ts
        ts_dict: Dict[str, Any] = {"module": mod}
    elif isinstance(raw_ts, dict):
        items = raw_ts.get("states") or []
        ts_dict = dict(raw_ts)
    else:
        return None

    clean_states: List[Any] = []
    for entry in items:
        if isinstance(entry, str) and entry.strip():
            clean_states.append(entry.strip())
        elif isinstance(entry, dict) and entry.get("name"):
            clean_states.append({k: entry[k] for k in _CANONICAL_TS_DEF_KEYS if k in entry})

    return {
        "module": str(ts_dict.get("module") or mod).strip().lower(),
        "states": clean_states,
        "transitions": list(ts_dict.get("transitions") or []),
        "initial_state": ts_dict.get("initial_state"),
        "terminal_states": list(ts_dict.get("terminal_states") or []),
    }


def _canonicalize_types(raw_types: Any) -> Dict[str, Any]:
    if isinstance(raw_types, dict):
        return {str(k): v for k, v in raw_types.items() if str(k).strip()}
    if isinstance(raw_types, list):
        out: Dict[str, Any] = {}
        for entry in raw_types:
            if not isinstance(entry, dict):
                continue
            tname = str(entry.get("name") or entry.get("type_name") or "").strip()
            if not tname:
                continue
            out[tname] = {k: v for k, v in entry.items() if k not in ("name", "type_name")}
        return out
    return {}


def _canonicalize_manifest(data: Dict[str, Any], mod: str, imports_list: List[str]) -> Dict[str, Any]:
    raw_morphs = data.get("morphisms") or []
    clean_morphs = [_canonicalize_morphism(m, mod) for m in raw_morphs if isinstance(m, dict)]

    clean_manifest: Dict[str, Any] = {
        "module": mod,
        "version": str(data.get("version") or "0.1.0-alpha"),
        "description": str(data.get("description") or ""),
        "is_core": bool(data.get("is_core", False)),
        "imports": imports_list,
        "types": _canonicalize_types(data.get("types")),
        "top_types": [str(x) for x in (data.get("top_types") or ()) if str(x or "").strip()],
        "typestates": _canonicalize_typestates(data.get("typestates"), mod),
        "morphisms": clean_morphs,
    }

    raw_formats = data.get("formats")
    if isinstance(raw_formats, dict) and raw_formats:
        clean_formats: Dict[str, Any] = {}
        for fk, fv in raw_formats.items():
            if isinstance(fv, dict):
                item = {k: fv[k] for k in _CANONICAL_FORMAT_KEYS if k in fv}
                item.setdefault("format_id", str(fk))
                clean_formats[str(fk)] = item
        if clean_formats:
            clean_manifest["formats"] = clean_formats

    raw_units = data.get("units")
    if isinstance(raw_units, dict) and raw_units:
        clean_units: Dict[str, Any] = {}
        for uk, uv in raw_units.items():
            if isinstance(uv, dict):
                item = {k: uv[k] for k in _CANONICAL_UNIT_KEYS if k in uv}
                item.setdefault("symbol", str(uk))
                clean_units[str(uk)] = item
        if clean_units:
            clean_manifest["units"] = clean_units

    rs = data.get("runtime_setup")
    if isinstance(rs, dict):
        clean_manifest["runtime_setup"] = {k: rs[k] for k in _CANONICAL_RUNTIME_KEYS if k in rs}

    ls = data.get("language_spec")
    if isinstance(ls, dict):
        clean_manifest["language_spec"] = {k: ls[k] for k in _CANONICAL_LANG_KEYS if k in ls}

    raw_aliases = [str(x).strip().lower() for x in (data.get("aliases") or ()) if str(x or "").strip()]
    if raw_aliases:
        clean_manifest["aliases"] = list(dict.fromkeys(raw_aliases))

    raw_traits = data.get("trait_instances")
    if isinstance(raw_traits, list) and raw_traits:
        clean_manifest["trait_instances"] = list(raw_traits)

    if "depends_on" in data:
        clean_manifest["depends_on"] = [
            str(x).strip().lower() for x in (data.get("depends_on") or ()) if str(x or "").strip()
        ]

    raw_ps = data.get("property_schema")
    if isinstance(raw_ps, dict) and raw_ps:
        clean_ps = {
            str(pk): {k: pv[k] for k in _CANONICAL_PROPERTY_LAW_KEYS if k in pv}
            for pk, pv in raw_ps.items()
            if isinstance(pv, dict)
        }
        if clean_ps:
            clean_manifest["property_schema"] = clean_ps

    raw_eg = data.get("effect_grades")
    if isinstance(raw_eg, dict) and raw_eg:
        clean_manifest["effect_grades"] = dict(raw_eg)

    raw_pm = data.get("pure_methods")
    if isinstance(raw_pm, list) and raw_pm:
        clean_manifest["pure_methods"] = [str(x).strip() for x in raw_pm if str(x or "").strip()]

    ModuleManifest(**clean_manifest)
    return clean_manifest


def _collect_module_files(include_fixtures: bool) -> List[Path]:
    files = sorted(glob.glob(str(ROOT / "modules" / "*.json")))
    if include_fixtures:
        files.extend(sorted(glob.glob(str(ROOT / "benchmarks" / "fixtures" / "*" / "*.json"))))
    seen: Set[Path] = set()
    all_files: List[Path] = []
    for f in files:
        p = Path(f).resolve()
        if p not in seen:
            seen.add(p)
            all_files.append(p)
    return all_files


def neutralize_all(*, check: bool = False, include_fixtures: bool = True) -> int:
    all_files = _collect_module_files(include_fixtures=include_fixtures)
    parsed: List[Tuple[Path, str, Dict[str, Any], Dict[str, Any]]] = []
    known_modules: Set[str] = set()
    core_modules: List[str] = []
    mod_dep_counts: Dict[str, Dict[str, int]] = {}

    for p in all_files:
        orig_data = json.loads(p.read_text(encoding="utf-8"))
        data = copy.deepcopy(orig_data)
        mod = str(data.get("module") or p.stem).strip().lower()
        known_modules.add(mod)
        if bool(data.get("is_core", False)):
            core_modules.append(mod)
        counts: Dict[str, int] = {}
        for m in data.get("morphisms") or []:
            deps = list(m.get("dependencies") or ()) + list(m.get("imports") or ())
            for r in _parse_dep_roots(deps):
                counts[r] = counts.get(r, 0) + 1
        mod_dep_counts[mod] = counts
        parsed.append((p, mod, orig_data, data))

    pkg_to_mod: Dict[str, str] = {m: m for m in known_modules}
    for mod, counts in mod_dep_counts.items():
        foreign_only = {r: cnt for r, cnt in counts.items() if r not in pkg_to_mod}
        if foreign_only:
            top_pkg = max(foreign_only, key=lambda r: (foreign_only[r], r))
            if counts.get(mod, 0) == 0 and foreign_only[top_pkg] >= max(1, sum(foreign_only.values()) // 2):
                pkg_to_mod[top_pkg] = mod

    prepared: List[Tuple[Path, str, Dict[str, Any], Dict[str, Any]]] = []
    for p, mod, orig_data, data in parsed:
        is_core = bool(data.get("is_core", False))
        foreign_imports: Set[str] = set()
        if not is_core:
            for core_mod in core_modules:
                if core_mod != mod:
                    foreign_imports.add(core_mod)
            for existing_imp in data.get("imports") or ():
                imp_l = str(existing_imp or "").strip().lower()
                if imp_l and imp_l != mod and imp_l in known_modules:
                    foreign_imports.add(imp_l)

        for morph in data.get("morphisms") or []:
            all_deps = list(morph.get("dependencies") or ()) + list(morph.get("imports") or ())
            for root in _parse_dep_roots(all_deps):
                owner = pkg_to_mod.get(root)
                if owner and owner != mod:
                    foreign_imports.add(owner)
            for side in ("domain", "codomain"):
                slots = morph.get(side) or {}
                if not isinstance(slots, dict):
                    continue
                for sv in slots.values():
                    if not isinstance(sv, dict):
                        continue
                    for s_key in ("typestate", "state"):
                        sv_str = str(sv.get(s_key) or "").strip().lower()
                        if "::" in sv_str:
                            pref = sv_str.split("::", 1)[0].strip().lower()
                            if pref and pref != mod and pref in known_modules:
                                foreign_imports.add(pref)
                    for acc_s in sv.get("accepted_states") or ():
                        sv_str = str(acc_s or "").strip().lower()
                        if "::" in sv_str:
                            pref = sv_str.split("::", 1)[0].strip().lower()
                            if pref and pref != mod and pref in known_modules:
                                foreign_imports.add(pref)

        imports_list = [] if is_core else sorted(foreign_imports)
        clean_manifest = _canonicalize_manifest(data, mod, imports_list)
        prepared.append((p, mod, orig_data, clean_manifest))

    modules_dir = (ROOT / "modules").resolve()
    global_mod_map: Dict[str, Dict[str, Any]] = {}
    dir_mod_map: Dict[Tuple[Path, str], Dict[str, Any]] = {}
    for p, mod, _, cm in prepared:
        dir_mod_map[(p.resolve().parent, mod)] = cm
        if p.resolve().parent == modules_dir:
            global_mod_map[mod] = cm
    for p, mod, _, cm in prepared:
        if mod not in global_mod_map:
            global_mod_map[mod] = cm

    updated_count = 0
    drift_count = 0
    total_morphisms = 0

    for p, mod, orig_data, clean_manifest in prepared:
        closure_manifests: List[Dict[str, Any]] = [clean_manifest]
        seen_mods: Set[str] = {mod}
        queue: List[str] = [str(imp).strip().lower() for imp in (clean_manifest.get("imports") or ()) if str(imp).strip()]
        p_dir = p.resolve().parent
        while queue:
            imp_mod = queue.pop(0)
            if imp_mod in seen_mods:
                continue
            seen_mods.add(imp_mod)
            imp_manifest = dir_mod_map.get((p_dir, imp_mod)) or global_mod_map.get(imp_mod)
            if not imp_manifest:
                continue
            closure_manifests.append(imp_manifest)
            for sub_imp in imp_manifest.get("imports") or ():
                sub_l = str(sub_imp).strip().lower()
                if sub_l and sub_l not in seen_mods:
                    queue.append(sub_l)

        type_parents: Dict[str, Set[str]] = {}
        top_types: Set[str] = set()
        released_carriers: Set[str] = set()
        state_layout_specs: Dict[str, Tuple[Optional[str], int]] = {}

        for cm in closure_manifests:
            cm_mod = str(cm.get("module") or "").strip().lower()
            for t in (cm.get("top_types") or ()):
                tl = str(t or "").strip().lower()
                if tl:
                    top_types.add(tl)
            raw_types = cm.get("types")
            t_items = [(str(k), v) for k, v in raw_types.items()] if isinstance(raw_types, dict) else []
            for tname, tdef in t_items:
                tn = tname.strip().lower()
                if not tn:
                    continue
                type_parents.setdefault(tn, set())
                if isinstance(tdef, dict):
                    if tdef.get("parent"):
                        type_parents[tn].add(str(tdef["parent"]).strip().lower())
                    for p_it in (tdef.get("parents") or ()):
                        ps = str(p_it or "").strip().lower()
                        if ps:
                            type_parents[tn].add(ps)
            for morph in cm.get("morphisms") or []:
                for sv in (morph.get("domain") or {}).values():
                    if isinstance(sv, dict) and str(sv.get("resource_mode") or "").lower() == "release":
                        c_l = str(sv.get("carrier") or "").strip().lower()
                        if c_l and c_l not in TOP_CARRIERS:
                            released_carriers.add(c_l)

            ts_b = cm.get("typestates")
            if isinstance(ts_b, dict):
                ts_mod = str(ts_b.get("module") or cm_mod).strip().lower()
                for s_entry in ts_b.get("states") or ():
                    if isinstance(s_entry, dict) and s_entry.get("name"):
                        nd = (s_entry.get("properties") or {}).get("ndim")
                        if isinstance(nd, int) and not isinstance(nd, bool):
                            sname = str(s_entry["name"]).strip().lower()
                            sc_raw = s_entry.get("carrier_type")
                            sc_l = str(sc_raw).strip().lower() if sc_raw else None
                            state_layout_specs[f"{ts_mod}::{sname}"] = (sc_l, nd)
                            if ts_mod == mod:
                                state_layout_specs[sname] = (sc_l, nd)

        lattice = CarrierLattice(type_parents=type_parents, top_types=top_types)

        def _is_releasable(carrier_str: Any) -> bool:
            c_l = str(carrier_str or "").strip().lower()
            if not c_l or c_l in TOP_CARRIERS:
                return False
            if c_l in released_carriers:
                return True
            return any(
                anc != "any" and anc not in TOP_CARRIERS and anc in released_carriers
                for anc in lattice.type_ancestors(c_l)
            )

        for morph in clean_manifest.get("morphisms") or []:
            dom_slots = morph.get("domain") or {}
            cod_slots = morph.get("codomain") or {}
            has_handle_in = any(
                isinstance(sv, dict) and str(sv.get("resource_mode") or "").lower() in ("acquire", "borrow")
                for sv in dom_slots.values()
            )
            has_releasable_out = any(
                isinstance(sv, dict)
                and str(sv.get("resource_mode") or "").lower() == "acquire"
                and _is_releasable(sv.get("carrier"))
                for sv in cod_slots.values()
            )
            for sv in list(dom_slots.values()) + list(cod_slots.values()):
                if not isinstance(sv, dict):
                    continue
                carrier_l = str(sv.get("carrier") or "").strip().lower()
                props = sv.get("properties")
                if isinstance(props, dict) and not sv.get("property_polymorphic"):
                    st_raw = str(sv.get("typestate") or "").strip().lower()
                    st_qual = st_raw if "::" in st_raw else f"{mod}::{st_raw}"
                    spec = state_layout_specs.get(st_raw) or state_layout_specs.get(st_qual)
                    if spec is not None:
                        exp_carrier, exp_ndim = spec
                        if exp_carrier is None or exp_carrier == carrier_l:
                            props["rank"] = exp_ndim
            for sv in cod_slots.values():
                if isinstance(sv, dict) and str(sv.get("resource_mode") or "").lower() == "acquire":
                    if not _is_releasable(sv.get("carrier")):
                        sv["resource_mode"] = "borrow" if (has_handle_in or has_releasable_out) else "value"

        ModuleManifest(**clean_manifest)
        total_morphisms += len(clean_manifest["morphisms"])
        rel = p.relative_to(ROOT)
        if check:
            if orig_data != clean_manifest:
                drift_count += 1
                print(f"[neutralize:check] DRIFT: {rel} differs from canonical schema form.")
        else:
            p.write_text(json.dumps(clean_manifest, indent=2) + "\n", encoding="utf-8")
            updated_count += 1
            print(f"[neutralize] {rel}: imports={clean_manifest['imports']} morphisms={len(clean_manifest['morphisms'])}")

    if check:
        if drift_count:
            print(f"\n[neutralize:check] FAIL: {drift_count} manifest(s) need canonical normalization.")
            return 1
        print(f"[neutralize:check] OK: All {len(prepared)} module manifests are canonical & idempotent ({total_morphisms} morphisms).")
        return 0

    print(f"\n[neutralize] Completed: {updated_count} module manifests normalized ({total_morphisms} total validated morphisms).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Normalize or verify canonical STRATA module manifests.")
    parser.add_argument("--check", action="store_true", help="Verify manifests are canonical & idempotent without modifying files")
    parser.add_argument("--include-fixtures", action="store_true", help="Include benchmark fixture modules under benchmarks/fixtures/*/*.json")
    args = parser.parse_args()
    return neutralize_all(check=bool(args.check), include_fixtures=bool(args.include_fixtures))


if __name__ == "__main__":
    raise SystemExit(main())
