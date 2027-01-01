#!/usr/bin/env python3
"""
scripts/lint_modules.py — Strict Canonical CI Linter for STRATA Module Manifests.

Enforces:
  1. Zero legacy/non-canonical keys on raw module, morphism, slot, and layout dicts prior to validation.
  2. Strict Pydantic `ModuleManifest` (`extra="forbid"`) conformance across all manifests.
  3. Atomic `code_template` rules (no inline imports; non-combinators limited to <= 2 statements, no inline def/walrus).
  4. Consistency of optional positional arguments (`required=False`, `default_value=None`) against live Python signatures.
  5. Typestate registration (including transitive `imports`), `LayoutContract` integrity, `expected_rank`, and literal `slot_role`.
"""
from __future__ import annotations

import argparse
import ast
import glob
import importlib
import inspect
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from schema import (  # noqa: E402
    AmbientEffectSpec,
    FormatSpec,
    ModuleManifest,
    MorphismSpec,
    PropertyLawSpec,
    SlotSpec,
    TOP_STATES,
    UnitSpec,
)
from type_system import CarrierLattice, RefinementAlgebra  # noqa: E402

CANONICAL_MANIFEST_KEYS: Set[str] = set(ModuleManifest.model_fields.keys())
CANONICAL_MORPHISM_KEYS: Set[str] = set(MorphismSpec.model_fields.keys())
CANONICAL_SLOT_KEYS: Set[str] = set(SlotSpec.model_fields.keys())
CANONICAL_PROPERTY_LAW_KEYS: Set[str] = set(PropertyLawSpec.model_fields.keys())
CANONICAL_FORMAT_KEYS: Set[str] = set(FormatSpec.model_fields.keys())
CANONICAL_UNIT_KEYS: Set[str] = set(UnitSpec.model_fields.keys())
CANONICAL_AMBIENT_KEYS: Set[str] = set(AmbientEffectSpec.model_fields.keys())
UNIVERSAL_STATES: Set[str] = set(TOP_STATES)
FORBIDDEN_NOISE_INVARIANTS: Set[str] = {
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


def _check_raw_canonical_keys(raw_data: Any, rel_path: str) -> List[str]:
    """Verify raw JSON contains zero legacy keys before Pydantic normalizers run."""
    errs: List[str] = []
    if not isinstance(raw_data, dict):
        return [f"[{rel_path}] Root JSON value must be an object"]

    extra_manifest = sorted(set(raw_data.keys()) - CANONICAL_MANIFEST_KEYS)
    if extra_manifest:
        errs.append(f"[{rel_path}] Non-canonical manifest key(s): {extra_manifest}")
    if "types" in raw_data and raw_data["types"] is not None and not isinstance(raw_data["types"], dict):
        errs.append(f"[{rel_path}] 'types' must be an object mapping type_name -> spec (legacy list format forbidden)")
    if "formats" in raw_data and raw_data["formats"] is not None:
        if not isinstance(raw_data["formats"], dict):
            errs.append(f"[{rel_path}] 'formats' must be an object mapping format_id -> FormatSpec")
        else:
            for fk, fv in raw_data["formats"].items():
                if not isinstance(fv, dict):
                    errs.append(f"[{rel_path}] formats.{fk} must be an object")
                else:
                    extra_f = sorted(set(fv.keys()) - CANONICAL_FORMAT_KEYS)
                    if extra_f:
                        errs.append(f"[{rel_path}] formats.{fk}: non-canonical key(s): {extra_f}")
    if "units" in raw_data and raw_data["units"] is not None:
        if not isinstance(raw_data["units"], dict):
            errs.append(f"[{rel_path}] 'units' must be an object mapping symbol -> UnitSpec")
        else:
            for uk, uv in raw_data["units"].items():
                if not isinstance(uv, dict):
                    errs.append(f"[{rel_path}] units.{uk} must be an object")
                else:
                    extra_u = sorted(set(uv.keys()) - CANONICAL_UNIT_KEYS)
                    if extra_u:
                        errs.append(f"[{rel_path}] units.{uk}: non-canonical key(s): {extra_u}")

    for idx, morph in enumerate(raw_data.get("morphisms") or ()):
        if not isinstance(morph, dict):
            errs.append(f"[{rel_path}] Morphism[{idx}] must be an object")
            continue
        mid = str(morph.get("morphism_id") or f"morphism_{idx}")
        extra_morph = sorted(set(morph.keys()) - CANONICAL_MORPHISM_KEYS)
        if extra_morph:
            errs.append(f"[{rel_path}] {mid}: non-canonical morphism key(s): {extra_morph}")
        for ae in morph.get("ambient_effects") or ():
            if not isinstance(ae, dict):
                errs.append(f"[{rel_path}] {mid}.ambient_effects entries must be objects")
            else:
                extra_ae = sorted(set(ae.keys()) - CANONICAL_AMBIENT_KEYS)
                if extra_ae:
                    errs.append(f"[{rel_path}] {mid}.ambient_effects: non-canonical key(s): {extra_ae}")
        for side in ("domain", "codomain"):
            slots = morph.get(side) or {}
            if not isinstance(slots, dict):
                errs.append(f"[{rel_path}] {mid}.{side} must be an object")
                continue
            for sname, sval in slots.items():
                if not isinstance(sval, dict):
                    errs.append(f"[{rel_path}] {mid}.{side}:{sname} must be an object")
                    continue
                extra_slot = sorted(set(sval.keys()) - CANONICAL_SLOT_KEYS)
                if extra_slot:
                    errs.append(f"[{rel_path}] {mid}.{side}:{sname}: non-canonical slot key(s): {extra_slot}")
                raw_carrier = str(sval.get("carrier") or "").strip().lower()
                if raw_carrier == "literal":
                    errs.append(
                        f"[{rel_path}] {mid}.{side}:{sname}: bare unparameterized carrier 'Literal' is forbidden; use a concrete runtime carrier (e.g. 'str') with enum_values"
                    )
    return errs


def _build_morphism_ns(morphism: Any) -> Dict[str, Any]:
    """Resolve morphism's declared `dependencies` import statements dynamically via importlib."""
    ns: Dict[str, Any] = {}
    for raw_dep in (getattr(morphism, "dependencies", None) or ()):
        dep_str = str(raw_dep or "").strip()
        if not dep_str:
            continue
        if not dep_str.startswith(("import ", "from ")):
            dep_str = f"import {dep_str}"
        try:
            dep_ast = ast.parse(dep_str)
        except SyntaxError:
            continue
        for node in ast.walk(dep_ast):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    try:
                        mod = importlib.import_module(alias.name)
                        if alias.asname:
                            ns[alias.asname] = mod
                        else:
                            top_pkg = alias.name.split(".", 1)[0]
                            try:
                                ns[top_pkg] = importlib.import_module(top_pkg)
                            except Exception:
                                pass
                            ns[alias.name] = mod
                    except Exception:
                        pass
            elif isinstance(node, ast.ImportFrom) and node.module:
                try:
                    mod = importlib.import_module(node.module)
                except Exception:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bind_name = alias.asname or alias.name
                    if hasattr(mod, alias.name):
                        ns[bind_name] = getattr(mod, alias.name)
                    else:
                        try:
                            ns[bind_name] = importlib.import_module(f"{node.module}.{alias.name}")
                        except Exception:
                            pass
    return ns


def _resolve_type_class_from_ns(ns: Dict[str, Any], type_hint: str) -> Optional[Any]:
    if not type_hint:
        return None
    clean_hint = type_hint.split("::", 1)[-1].split("[", 1)[0].strip()
    if not clean_hint:
        return None
    hint_low = clean_hint.lower()

    if clean_hint in ns and isinstance(ns[clean_hint], type):
        return ns[clean_hint]
    for obj in ns.values():
        if isinstance(obj, type) and obj.__name__.lower() == hint_low:
            return obj
        if hasattr(obj, "__dict__"):
            direct = getattr(obj, clean_hint, None)
            if isinstance(direct, type):
                return direct
            for attr_val in vars(obj).values():
                if isinstance(attr_val, type) and attr_val.__name__.lower() == hint_low:
                    return attr_val
    return None


def _resolve_call_target(morphism: Any) -> Tuple[Optional[Any], Optional[ast.Call], bool]:
    code = (morphism.code_template or "").strip()
    mid = morphism.morphism_id or ""
    san = re.sub(r"\{([a-zA-Z0-9_]+)\}", r"_P_\1_", code)
    try:
        parsed_ast = ast.parse(san)
    except Exception:
        return None, None, False
    calls = [n for n in ast.walk(parsed_ast) if isinstance(n, ast.Call)]
    if not calls:
        return None, None, False

    if "." in mid and " " not in mid:
        parts = mid.split(".")
        for k in range(len(parts), 0, -1):
            try:
                m = importlib.import_module(".".join(parts[:k]))
                obj: Any = m
                for a in parts[k:]:
                    obj = getattr(obj, a)
                if callable(obj):
                    return obj, calls[0], False
            except Exception:
                pass

    ns = _build_morphism_ns(morphism)
    for c in calls:
        if isinstance(c.func, ast.Name):
            obj = ns.get(c.func.id)
            if callable(obj):
                return obj, c, False
        elif isinstance(c.func, ast.Attribute):
            if isinstance(c.func.value, ast.Name) and c.func.value.id.startswith("_P_") and c.func.value.id.endswith("_"):
                sname = c.func.value.id[3:-1]
                smeta = (morphism.domain or {}).get(sname)
                tn = str(getattr(smeta, "carrier", "") or "").strip()
                cls = _resolve_type_class_from_ns(ns, tn) or _resolve_type_class_from_ns(ns, sname)
                if cls is not None and hasattr(cls, c.func.attr):
                    return getattr(cls, c.func.attr), c, True
            else:
                chain: List[str] = []
                cur: Any = c.func
                while isinstance(cur, ast.Attribute):
                    chain.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    chain.append(cur.id)
                    chain.reverse()
                    if chain[0] in ns:
                        obj = ns[chain[0]]
                        try:
                            for a in chain[1:]:
                                obj = getattr(obj, a)
                            if callable(obj):
                                return obj, c, False
                        except Exception:
                            pass
    return None, None, False


def _extract_state_decls(data: Dict[str, Any]) -> Tuple[Set[str], Dict[str, Dict[str, Any]]]:
    states_set: Set[str] = set()
    props_map: Dict[str, Dict[str, Any]] = {}
    ts_block = data.get("typestates")
    items: List[Any] = []
    if isinstance(ts_block, dict):
        items = list(ts_block.get("states", []) or [])
    elif isinstance(ts_block, list):
        items = list(ts_block)
    for s in items:
        if isinstance(s, dict) and s.get("name"):
            sname = str(s["name"]).strip().lower()
            sbare = sname.split("::", 1)[-1]
            states_set.add(sname)
            states_set.add(sbare)
            if isinstance(s.get("properties"), dict):
                props_map[sname] = s["properties"]
                props_map.setdefault(sbare, s["properties"])
        elif isinstance(s, str) and s.strip():
            sname = s.strip().lower()
            states_set.add(sname)
            states_set.add(sname.split("::", 1)[-1])
    return states_set, props_map


def _load_imported_module_dicts(
    manifest_path: Path,
    direct_imports: List[str],
) -> Dict[str, Dict[str, Any]]:
    search_dirs: List[Path] = []
    for d in (manifest_path.resolve().parent, REPO_ROOT / "modules"):
        if d.exists() and d not in search_dirs:
            search_dirs.append(d)

    mod_data_map: Dict[str, Dict[str, Any]] = {}
    for d in search_dirs:
        for fp in sorted(d.glob("*.json")):
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(raw, dict):
                mod_k = str(raw.get("module") or fp.stem).strip().lower()
                if mod_k and mod_k not in mod_data_map:
                    mod_data_map[mod_k] = raw

    imported: Dict[str, Dict[str, Any]] = {}
    queue: List[str] = [str(imp).strip().lower() for imp in (direct_imports or ()) if str(imp).strip()]
    visited: Set[str] = set()
    while queue:
        imp_mod = queue.pop(0)
        if imp_mod in visited:
            continue
        visited.add(imp_mod)
        raw = mod_data_map.get(imp_mod)
        if not raw:
            continue
        imported[imp_mod] = raw
        for sub_imp in raw.get("imports") or ():
            sub_k = str(sub_imp).strip().lower()
            if sub_k and sub_k not in visited:
                queue.append(sub_k)
    return imported


def _load_imported_typestates(
    imported_modules: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Set[str]], Dict[str, Dict[str, Dict[str, Any]]]]:
    imported_by_mod: Dict[str, Set[str]] = {}
    imported_props_by_mod: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for imp_mod, raw in imported_modules.items():
        st_set, p_map = _extract_state_decls(raw)
        imported_by_mod[imp_mod] = st_set
        imported_props_by_mod[imp_mod] = p_map
    return imported_by_mod, imported_props_by_mod


def _extract_module_lattice_edges(
    mod: str,
    raw_data: Dict[str, Any],
    type_parents: Dict[str, Set[str]],
    state_parents: Dict[str, Set[str]],
    top_types: Set[str],
) -> None:
    mod_l = str(mod or "").strip().lower()
    for t in (raw_data.get("top_types") or ()):
        tl = str(t or "").strip().lower()
        if tl:
            top_types.add(tl)

    raw_types = raw_data.get("types")
    type_items: List[Tuple[str, Any]] = []
    if isinstance(raw_types, dict):
        type_items = [(str(k), v) for k, v in raw_types.items()]

    for tname, tdef in type_items:
        tn = tname.strip().lower()
        if not tn:
            continue
        type_parents.setdefault(tn, set())
        if isinstance(tdef, dict):
            if tdef.get("parent"):
                type_parents[tn].add(str(tdef["parent"]).strip().lower())
            for p_item in (tdef.get("parents") or ()):
                ps = str(p_item or "").strip().lower()
                if ps:
                    type_parents[tn].add(ps)

    ts_block = raw_data.get("typestates")
    ts_mod = mod_l
    states_list: List[Any] = []
    if isinstance(ts_block, dict):
        ts_mod = str(ts_block.get("module") or mod_l).strip().lower()
        states_list = list(ts_block.get("states") or ())
    elif isinstance(ts_block, list):
        states_list = list(ts_block)

    def _qual_st(st_val: str) -> str:
        s = st_val.strip().lower()
        if not s or s in UNIVERSAL_STATES:
            return "any"
        return s if "::" in s or not ts_mod else f"{ts_mod}::{s}"

    for s_entry in states_list:
        if not isinstance(s_entry, dict) or not s_entry.get("name"):
            continue
        sn = _qual_st(str(s_entry["name"]))
        if sn == "any":
            continue
        state_parents.setdefault(sn, set())
        p_raw = s_entry.get("parent_state")
        if p_raw:
            ps = _qual_st(str(p_raw))
            if ps != "any":
                state_parents[sn].add(ps)
        for p_item in (s_entry.get("parent_states") or ()):
            ps = _qual_st(str(p_item))
            if ps != "any":
                state_parents[sn].add(ps)


def _extract_type_kinds(raw_types: Any) -> Dict[str, str]:
    type_kind_map: Dict[str, str] = {}
    if isinstance(raw_types, dict):
        for tk, tv in raw_types.items():
            if isinstance(tv, dict) and tv.get("kind"):
                type_kind_map[str(tk).strip().lower()] = str(tv["kind"]).strip().lower()
    return type_kind_map


def lint_module_file(path: str) -> List[str]:
    violations: List[str] = []
    rel_path = os.path.relpath(path, REPO_ROOT)

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"[{rel_path}] JSON decode error: {exc}"]

    raw_errs = _check_raw_canonical_keys(data, rel_path)
    if raw_errs:
        return raw_errs

    try:
        manifest = ModuleManifest(**data)
    except Exception as exc:
        return [f"[{rel_path}] ModuleManifest validation error: {exc}"]

    module_low = str(manifest.module or "").strip().lower()
    registered_states, state_props_map = _extract_state_decls(data)
    imported_modules = _load_imported_module_dicts(Path(path), list(dict.fromkeys(list(manifest.imports or ()) + list(manifest.depends_on or ()))))
    eff_ls = manifest.language_spec
    if eff_ls is None:
        for imp_raw in imported_modules.values():
            raw_ls = imp_raw.get("language_spec")
            if isinstance(raw_ls, dict):
                eff_ls = raw_ls
                break
    eff_backend = (
        getattr(eff_ls, "ast_backend", None)
        if not isinstance(eff_ls, dict)
        else eff_ls.get("ast_backend")
    )
    is_python_lang = eff_ls is None or str(eff_backend or "python_ast").strip().lower() == "python_ast"
    imported_by_mod, imported_props_by_mod = _load_imported_typestates(imported_modules)
    all_imported_states: Set[str] = set().union(*imported_by_mod.values()) if imported_by_mod else set()
    type_kind_map = _extract_type_kinds(manifest.types)

    lattice_tp: Dict[str, Set[str]] = {}
    lattice_sp: Dict[str, Set[str]] = {}
    lattice_tt: Set[str] = set()
    _extract_module_lattice_edges(module_low, data, lattice_tp, lattice_sp, lattice_tt)
    for imp_mod, imp_raw in imported_modules.items():
        _extract_module_lattice_edges(imp_mod, imp_raw, lattice_tp, lattice_sp, lattice_tt)
    for dag_err in CarrierLattice(
        type_parents=lattice_tp,
        state_parents=lattice_sp,
        top_types=lattice_tt,
        formats=manifest.formats,
    ).validate_acyclic():
        violations.append(f"[{rel_path}] DAG cycle violation: {dag_err}")

    for morph in manifest.morphisms:
        mid = morph.morphism_id
        is_combinator = str(morph.mutation_type or "").strip().lower() == "combinator"

        code = (morph.code_template or "").strip()
        if not code:
            violations.append(f"[{rel_path}] {mid}: empty code_template")
        elif is_python_lang:
            san = re.sub(r"\{([a-zA-Z0-9_]+)\}", r"_P_\1_", code)
            try:
                c_ast = ast.parse(san)
                if any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(c_ast)):
                    violations.append(f"[{rel_path}] {mid}: morphism code_template contains inline import (declare imports in 'dependencies')")
                if not is_combinator:
                    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(c_ast)):
                        violations.append(f"[{rel_path}] {mid}: library morphism code_template defines inline 'def'")
                    if len(c_ast.body) > 2:
                        violations.append(f"[{rel_path}] {mid}: library morphism code_template has {len(c_ast.body)} statements (max 2)")
                    if any(isinstance(n, ast.NamedExpr) for n in ast.walk(c_ast)):
                        violations.append(f"[{rel_path}] {mid}: library morphism code_template uses walrus operator ':='")
                    if any(
                        isinstance(n, ast.Subscript)
                        and isinstance(n.value, ast.Tuple)
                        and any(isinstance(sub, ast.Call) for sub in ast.walk(n.value))
                        for n in ast.walk(c_ast)
                    ):
                        violations.append(f"[{rel_path}] {mid}: library morphism code_template packs calls into subscripted tuple")
            except SyntaxError:
                pass

        obj, call_node, is_method = _resolve_call_target(morph)
        if obj is not None and call_node is not None:
            try:
                sig = inspect.signature(obj)
            except Exception:
                sig = None
            if sig is not None:
                params = list(sig.parameters.values())
                if is_method and params and params[0].name == "self":
                    params = params[1:]
                for idx, arg_node in enumerate(call_node.args):
                    if (
                        isinstance(arg_node, ast.Name)
                        and arg_node.id.startswith("_P_")
                        and arg_node.id.endswith("_")
                        and idx < len(params)
                    ):
                        sname = arg_node.id[3:-1]
                        sig_p = params[idx]
                        slot_obj = morph.domain.get(sname)
                        if (
                            slot_obj is not None
                            and not slot_obj.required
                            and slot_obj.default_value is None
                            and sig_p.default is inspect.Parameter.empty
                            and sig_p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                        ):
                            violations.append(
                                f"[{rel_path}] {mid}.domain:{sname}: required=False on positional arg '{sig_p.name}' with no default in inspect.signature"
                            )

        for side_lbl, slots in (("domain", morph.domain), ("codomain", morph.codomain)):
            for s_name, slot in slots.items():
                s_loc = f"[{rel_path}] {mid}.{side_lbl}:{s_name}"

                if slot.properties is not None and not isinstance(slot.properties, dict):
                    violations.append(f"{s_loc}: properties must be a dict")

                # Validate primary typestate & accepted_states declarations (own or transitive imports)
                state_checks = [("typestate", slot.typestate)] + [
                    ("accepted_states", acc_s) for acc_s in (slot.accepted_states or ())
                ]
                for field_lbl, raw_st in state_checks:
                    st_l = str(raw_st or "").strip().lower()
                    if not st_l or st_l in UNIVERSAL_STATES:
                        continue
                    if "::" in st_l:
                        st_mod, st_bare = (s.strip().lower() for s in st_l.split("::", 1))
                        if st_bare in UNIVERSAL_STATES:
                            continue
                        if st_mod == module_low:
                            if st_bare not in registered_states:
                                violations.append(f"{s_loc}: {field_lbl} '{raw_st}' is not registered in module typestates")
                        elif st_mod not in imported_by_mod or st_bare not in imported_by_mod[st_mod]:
                            violations.append(f"{s_loc}: {field_lbl} '{raw_st}' is not registered in declared imports")
                    elif st_l not in registered_states and st_l not in all_imported_states:
                        violations.append(f"{s_loc}: {field_lbl} '{raw_st}' is not registered in module typestates")

                carrier = str(slot.carrier or "").strip()
                carrier_low = carrier.lower()
                s_props = slot.properties if isinstance(slot.properties, dict) else {}
                rank = s_props.get("rank")
                is_poly = bool(slot.property_polymorphic)

                is_coll = (
                    type_kind_map.get(carrier_low) == "collection"
                    or carrier.startswith("List[")
                    or carrier_low in ("list", "sequence")
                )
                if is_coll and rank == 0:
                    violations.append(f"{s_loc}: collection carrier '{carrier}' cannot have properties.rank == 0")
                if is_coll and slot.resource_mode == "acquire":
                    violations.append(f"{s_loc}: collection carrier '{carrier}' cannot have resource_mode 'acquire'")

                ts_low = str(slot.typestate or "").strip().lower()
                ts_mod, ts_bare = (
                    (s.strip().lower() for s in ts_low.split("::", 1))
                    if "::" in ts_low
                    else (module_low, ts_low)
                )
                st_props = (
                    state_props_map.get(ts_bare)
                    if ts_mod == module_low
                    else imported_props_by_mod.get(ts_mod, {}).get(ts_bare)
                ) or {}
                expected_rank = st_props.get("expected_rank")
                if expected_rank is not None and not is_poly and rank != expected_rank:
                    violations.append(f"{s_loc}: typestate '{slot.typestate}' expects rank {expected_rank}, got {rank}")

                if side_lbl == "domain" and slot.required and slot.value_class == "literal":
                    if not (slot.slot_role and slot.slot_role.strip()):
                        violations.append(f"{s_loc}: required literal slot missing slot_role")

                for inv in (slot.invariants or ()):
                    inv_l = str(inv or "").strip().lower()
                    if inv_l in FORBIDDEN_NOISE_INVARIANTS or _is_dotted_type_noise_invariant(inv_l):
                        violations.append(f"{s_loc}: forbidden noise/legacy invariant {inv!r}")
                if slot.invariants:
                    ref_chk = RefinementAlgebra.from_invariants(slot.invariants)
                    if ref_chk.unsatisfiable:
                        violations.append(f"{s_loc}: unsatisfiable refinement invariants ({ref_chk.unsat_reason})")

        # Primary slot pointers must reference real keys in domain/codomain.
        if morph.primary_domain_slot is not None and morph.primary_domain_slot not in (morph.domain or {}):
            violations.append(f"[{rel_path}:{mid}] primary_domain_slot '{morph.primary_domain_slot}' not in domain")
        if morph.primary_codomain_slot is not None and morph.primary_codomain_slot not in (morph.codomain or {}):
            violations.append(f"[{rel_path}:{mid}] primary_codomain_slot '{morph.primary_codomain_slot}' not in codomain")

    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="STRATA Canonical Module Manifest CI Linter")
    parser.add_argument("--include-fixtures", action="store_true", help="Also lint held-out fixture modules under benchmarks/fixtures/*/*.json")
    args = parser.parse_args()

    module_files = sorted(glob.glob(str(REPO_ROOT / "modules" / "*.json")))
    if args.include_fixtures:
        fixture_files = sorted(glob.glob(str(REPO_ROOT / "benchmarks" / "fixtures" / "**" / "*.json"), recursive=True))
        seen = {str(Path(p).resolve()) for p in module_files}
        for fp in fixture_files:
            if str(Path(fp).resolve()) not in seen:
                module_files.append(fp)

    if not module_files:
        print("[lint_modules] ERROR: No module manifest files found in modules/*.json")
        return 1

    total_violations = 0
    print(f"[lint_modules] Linting {len(module_files)} module manifests...")
    for path in module_files:
        violations = lint_module_file(path)
        if violations:
            total_violations += len(violations)
            for v in violations:
                print(f"  VIOLATION: {v}")

    if total_violations > 0:
        print(f"\n[lint_modules] FAILED: {total_violations} violation(s) across {len(module_files)} manifest(s).")
        return 1
    print(f"\n[lint_modules] SUCCESS: All {len(module_files)} module manifests passed lint checks cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
