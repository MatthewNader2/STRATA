#!/usr/bin/env python3
"""
scripts/audit_modules.py — Universal Canonical & Module-Neutrality Auditor for modules/*.json.

Checks all module manifests for:
  1. Strict canonical `ModuleManifest` (`extra="forbid"`) conformance and zero legacy keys.
  2. Cross-module typestate collisions (same bare name with conflicting carrier/parent/properties).
  3. Undeclared slot typestates / accepted_states (resolved strictly via own or declared imports).
  4. Completeness of canonical 5-axis slot contracts (`carrier`, `typestate`, `accepted_states`,
     `layout`, `invariants`) plus `value_class` and `resource_mode`.
  5. Strict module neutrality: zero foreign module metadata leaks or undeclared foreign imports,
     with module alias resolution inferred dynamically from loaded dependencies (no module hardcodes).
"""
from __future__ import annotations

import argparse
import ast
import builtins
import collections
import glob
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from language_backend import LexicalLanguageBackend, _mask_placeholders  # noqa: E402
from schema import (  # noqa: E402
    ModuleManifest,
    MorphismSpec,
    PropertyLawSpec,
    SlotSpec,
    TOP_STATES,
    get_effect_kind,
)
from type_system import RefinementAlgebra  # noqa: E402

CANONICAL_MANIFEST_KEYS: Set[str] = set(ModuleManifest.model_fields.keys())
CANONICAL_MORPHISM_KEYS: Set[str] = set(MorphismSpec.model_fields.keys())
CANONICAL_SLOT_KEYS: Set[str] = set(SlotSpec.model_fields.keys())
CANONICAL_PROPERTY_LAW_KEYS: Set[str] = set(PropertyLawSpec.model_fields.keys())
VALID_VALUE_CLASSES: Set[str] = {"data", "literal", "external_asset", "identifier", "enum"}
VALID_RESOURCE_MODES: Set[str] = {"value", "acquire", "borrow", "release"}
UNIVERSAL_STATES: Set[str] = set(TOP_STATES)


BUILTIN_NAMES: Set[str] = set(dir(builtins))


def find_unbound_template_symbols(
    morph: Dict[str, Any],
    *,
    backend: LexicalLanguageBackend | None = None,
) -> Tuple[List[str], str | None]:
    """Verify Python-backed `code_template` has no free unbound symbols beyond imports/placeholders."""
    tmpl = str(morph.get("code_template") or "").strip()
    if not tmpl:
        return [], None
    masked, ph_map = _mask_placeholders(tmpl)
    try:
        tree = ast.parse(masked)
    except SyntaxError as exc:
        return [], f"SyntaxError: {exc.msg}"

    bound: Set[str] = set(ph_map.values()) | BUILTIN_NAMES
    for dep in (morph.get("dependencies") or ()):
        stmt = (
            backend.format_dependency_statement(str(dep or ""))
            if backend is not None
            else str(dep or "").strip()
        )
        if not stmt:
            continue
        if not stmt.startswith(("import ", "from ")):
            stmt = f"import {stmt}"
        try:
            dep_tree = ast.parse(stmt)
        except SyntaxError:
            continue
        for node in ast.walk(dep_tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    bound.add(al.asname or al.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom):
                for al in node.names:
                    if al.name != "*":
                        bound.add(al.asname or al.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
            bound.add(node.name)
        elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name:
            bound.add(node.name)

    free = sorted({
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in bound
    })
    return free, None


def _extract_meta_tokens(obj: Any) -> List[str]:
    tokens: List[str] = []
    if isinstance(obj, str):
        buf = "".join(ch if (ch.isalnum() or ch == "_") else " " for ch in obj.lower())
        tokens.extend(tok for tok in buf.split() if tok)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            tokens.extend(_extract_meta_tokens(item))
    elif isinstance(obj, dict):
        for v in obj.values():
            tokens.extend(_extract_meta_tokens(v))
    return tokens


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


def _build_dynamic_alias_map(parsed_manifests: List[Tuple[Path, Dict[str, Any]]]) -> Dict[str, str]:
    """Infer peer package aliases strictly from loaded module names and dependency roots."""
    known_modules: Set[str] = set()
    core_mods: Set[str] = set()
    mod_dep_counts: Dict[str, Dict[str, int]] = {}
    for p, raw in parsed_manifests:
        mod = str(raw.get("module") or p.stem).strip().lower()
        if not mod:
            continue
        known_modules.add(mod)
        morphs = [m for m in (raw.get("morphisms") or ()) if isinstance(m, dict)]
        is_combinator_only = bool(morphs) and all(
            str(m.get("mutation_type") or "").strip().lower() == "combinator" for m in morphs
        )
        if bool(raw.get("is_core", False)) or is_combinator_only:
            core_mods.add(mod)
        counts: Dict[str, int] = {}
        for m in morphs:
            for root in _parse_dep_roots(m.get("dependencies") or ()):
                counts[root] = counts.get(root, 0) + 1
        mod_dep_counts[mod] = counts

    alias_to_mod: Dict[str, str] = {}
    for mod in known_modules:
        if mod not in core_mods:
            alias_to_mod[mod] = mod

    for mod, counts in mod_dep_counts.items():
        if mod in core_mods or not counts:
            continue
        foreign_only = {r: cnt for r, cnt in counts.items() if r not in known_modules}
        if foreign_only:
            top_pkg = max(foreign_only, key=lambda r: (foreign_only[r], r))
            if counts.get(mod, 0) == 0 and foreign_only[top_pkg] >= max(1, sum(foreign_only.values()) // 2):
                alias_to_mod.setdefault(top_pkg, mod)
    return alias_to_mod


def _iter_slot_entries(morphism: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any]]]:
    entries: List[Tuple[str, str, Dict[str, Any]]] = []
    for side in ("domain", "codomain"):
        slots = morphism.get(side) or {}
        if isinstance(slots, dict):
            for sname, sval in slots.items():
                if isinstance(sval, dict):
                    entries.append((side, str(sname), sval))
    return entries


def audit_directory(
    modules_dir: Path,
    include_fixtures: bool = False,
) -> Dict[str, Any]:
    files = sorted(glob.glob(str(modules_dir / "*.json")))
    if include_fixtures:
        fixture_files = sorted(
            glob.glob(str(ROOT / "benchmarks" / "fixtures" / "**" / "*.json"), recursive=True)
        )
        seen_paths = {str(Path(p).resolve()) for p in files}
        for fp in fixture_files:
            if str(Path(fp).resolve()) not in seen_paths:
                files.append(fp)

    declared_by_module: Dict[str, Dict[str, Dict[str, Any]]] = {}
    state_defs_global: Dict[str, List[Tuple[str, Any, Any, Any]]] = collections.defaultdict(list)
    parsed_manifests: List[Tuple[Path, Dict[str, Any]]] = []
    schema_errors: List[str] = []

    for fpath in files:
        p = Path(fpath)
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            schema_errors.append(f"{p.name}: root JSON must be an object")
            continue

        extra_manifest = sorted(set(raw.keys()) - CANONICAL_MANIFEST_KEYS)
        if extra_manifest:
            schema_errors.append(f"{p.name}: non-canonical manifest key(s) {extra_manifest}")
        if "types" in raw and raw["types"] is not None and not isinstance(raw["types"], dict):
            schema_errors.append(f"{p.name}: 'types' must be dict, not {type(raw['types']).__name__}")

        try:
            ModuleManifest(**raw)
        except Exception as exc:
            schema_errors.append(f"{p.name}: {exc}")

        mod = str(raw.get("module") or p.stem).strip().lower()
        mod_states: Dict[str, Dict[str, Any]] = {}
        ts_block = raw.get("typestates") or {}
        states_list = ts_block.get("states", []) if isinstance(ts_block, dict) else []
        for entry in states_list:
            if isinstance(entry, dict) and entry.get("name"):
                sname = str(entry["name"]).strip().lower()
                sbare = sname.split("::", 1)[-1]
                mod_states[sname] = entry
                mod_states.setdefault(sbare, entry)
                state_defs_global[sname].append((
                    mod,
                    entry.get("carrier_type"),
                    entry.get("parent_state"),
                    entry.get("properties") or {},
                ))
            elif isinstance(entry, str) and entry.strip():
                sname = entry.strip().lower()
                sbare = sname.split("::", 1)[-1]
                mod_states[sname] = {"name": sname}
                mod_states.setdefault(sbare, {"name": sname})
                state_defs_global[sname].append((mod, None, None, {}))

        declared_by_module[mod] = mod_states
        parsed_manifests.append((p, raw))

    colliding_states: Dict[str, List[Tuple[str, Any, Any, Any]]] = {}
    for sname, defs in sorted(state_defs_global.items()):
        if len(defs) > 1:
            carriers = {str(d[1] or "").lower() for d in defs}
            parents = {str(d[2] or "").lower() for d in defs}
            props = {json.dumps(d[3], sort_keys=True) for d in defs}
            if len(carriers) > 1 or len(parents) > 1 or len(props) > 1:
                colliding_states[sname] = defs

    alias_to_peer = _build_dynamic_alias_map(parsed_manifests)
    deps_direct: Dict[str, List[str]] = {}
    aliases_by_mod: Dict[str, Set[str]] = {}
    prop_schema_by_mod: Dict[str, Set[str]] = {}
    effect_grades_by_mod: Dict[str, Set[str]] = {}
    known_mods: Set[str] = set()
    for p, raw in parsed_manifests:
        mod = str(raw.get("module") or p.stem).strip().lower()
        known_mods.add(mod)
        deps_direct[mod] = [str(x).strip().lower() for x in (raw.get("depends_on") or ()) if str(x).strip()]
        aliases_by_mod[mod] = {str(x).strip().lower() for x in (raw.get("aliases") or ()) if str(x).strip()}
        ps_raw = raw.get("property_schema") or {}
        prop_schema_by_mod[mod] = {str(k).strip().lower() for k in ps_raw.keys() if str(k).strip()} if isinstance(ps_raw, dict) else set()
        eg_raw = raw.get("effect_grades") or {}
        effect_grades_by_mod[mod] = {str(k).strip().lower() for k in eg_raw.keys() if str(k).strip()} if isinstance(eg_raw, dict) else set()

    # Check depends_on acyclicity & build transitive closure
    dep_errors: List[str] = []
    dep_closure: Dict[str, Set[str]] = {}
    dfs_state: Dict[str, int] = {}

    def _visit_dep(m_cur: str, stack: List[str]) -> None:
        st = dfs_state.get(m_cur, 0)
        if st == 2:
            return
        if st == 1:
            dep_errors.append(f"Cyclic depends_on detected: {' -> '.join(stack + [m_cur])}")
            return
        dfs_state[m_cur] = 1
        for d in deps_direct.get(m_cur, ()):
            if d not in known_mods:
                dep_errors.append(f"{m_cur}: declared depends_on '{d}' is not among loaded manifests")
            else:
                _visit_dep(d, stack + [m_cur])
        dfs_state[m_cur] = 2

    for mk in sorted(known_mods):
        _visit_dep(mk, [])
        seen_d: Set[str] = {mk}
        q_d = list(deps_direct.get(mk, ()))
        while q_d:
            cur_d = q_d.pop(0)
            if cur_d in known_mods and cur_d not in seen_d:
                seen_d.add(cur_d)
                q_d.extend(deps_direct.get(cur_d, ()))
        dep_closure[mk] = seen_d

    per_module_report: Dict[str, Dict[str, Any]] = {}
    totals: collections.Counter[str] = collections.Counter()

    for p, raw in parsed_manifests:
        mod = str(raw.get("module") or p.stem).strip().lower()
        morphisms = raw.get("morphisms") or []
        d_counts: collections.Counter[str] = collections.Counter()
        undeclared_samples: List[str] = []
        five_axis_slots = 0
        total_slots = 0
        raw_imports = raw.get("imports")
        lspec = raw.get("language_spec")
        if lspec is None:
            for dm in dep_closure.get(mod, ()):
                for _, raw_d in parsed_manifests:
                    if str(raw_d.get("module") or "").strip().lower() == dm and isinstance(raw_d.get("language_spec"), dict):
                        lspec = raw_d.get("language_spec")
                        break
                if lspec is not None:
                    break
        is_python_mod = not (isinstance(lspec, dict) and str(lspec.get("name") or "python").strip().lower() not in ("", "python"))
        mod_backend = LexicalLanguageBackend(lspec) if isinstance(lspec, dict) else None
        imports_declared = isinstance(raw_imports, list)
        allowed_foreign_modules: Set[str] = {mod, "python_core"}
        if imports_declared:
            allowed_foreign_modules.update(
                str(imp).strip().lower() for imp in raw_imports if str(imp).strip()
            )

        allowed_dep_mods: Set[str] = set(dep_closure.get(mod, {mod}))
        allowed_dep_ns: Set[str] = set(allowed_dep_mods) | {"trait"}
        for dm in allowed_dep_mods:
            allowed_dep_ns.update(aliases_by_mod.get(dm, ()))
        allowed_props: Set[str] = set()
        allowed_eff_kinds: Set[str] = set()
        for dm in allowed_dep_mods:
            allowed_props.update(prop_schema_by_mod.get(dm, ()))
            allowed_eff_kinds.update(effect_grades_by_mod.get(dm, ()))

        for morph in morphisms:
            if not isinstance(morph, dict):
                continue
            mid = str(morph.get("morphism_id") or "<unknown>")
            if is_python_mod:
                free_syms, syn_err = find_unbound_template_symbols(morph, backend=mod_backend)
                if syn_err:
                    d_counts["morphisms_unbound_symbols"] += 1
                    schema_errors.append(f"{p.name}:{mid}: template {syn_err}")
                elif free_syms:
                    d_counts["morphisms_unbound_symbols"] += 1
                    schema_errors.append(
                        f"{p.name}:{mid}: unbound template symbol(s) {free_syms} "
                        f"(deps={morph.get('dependencies') or []})"
                    )
            extra_morph = sorted(set(morph.keys()) - CANONICAL_MORPHISM_KEYS)
            if extra_morph:
                d_counts["legacy_morphism_keys"] += len(extra_morph)

            has_effects = isinstance(morph.get("effects"), list)
            mut = str(morph.get("mutation_type") or "").strip().lower()
            if not (has_effects and mut):
                d_counts["morphisms_missing_effects"] += 1
            for eff in (morph.get("effects") or ()):
                ek = get_effect_kind(eff)
                if ek and not (isinstance(eff, dict) and eff.get("effect_grade")) and ek not in allowed_eff_kinds:
                    d_counts["undeclared_effect_grades"] += 1
                    dep_errors.append(f"{p.name}:{mid}: effect_kind '{ek}' not declared in effect_grades of {sorted(allowed_dep_mods)}")

            for ae in (morph.get("ambient_effects") or ()):
                cap = str(ae.get("capability") or "").strip().lower() if isinstance(ae, dict) else ""
                if "::" in cap:
                    ns_p = cap.split("::", 1)[0].strip().lower()
                    if ns_p and ns_p not in allowed_dep_ns:
                        d_counts["deps_violations"] += 1
                        dep_errors.append(f"{p.name}:{mid}: ambient capability '{cap}' outside depends_on {sorted(allowed_dep_mods)}")

            cs = morph.get("coercion_spec")
            if cs is not None:
                d_counts["coercion_morphisms"] += 1
                if not isinstance(cs, dict) or not cs:
                    d_counts["coercions_missing_spec"] += 1

            dom_d = morph.get("domain") or {}
            cod_d = morph.get("codomain") or {}
            tmpl_str = str(morph.get("code_template") or "")
            if isinstance(dom_d, dict) and tmpl_str:
                for d_sn, d_sv in dom_d.items():
                    if not isinstance(d_sv, dict):
                        continue
                    d_vc = str(d_sv.get("value_class") or "").strip().lower()
                    d_car = str(d_sv.get("carrier") or "").strip().lower()
                    if (
                        d_vc == "external_asset"
                        and d_car not in ("str", "string")
                        and re.search(r"\{" + re.escape(str(d_sn)) + r"\}\s*\.", tmpl_str)
                    ):
                        d_counts["receiver_external_asset_violations"] += 1
                        schema_errors.append(
                            f"{p.name}:{mid}.{d_sn}: non-string carrier '{d_car}' marked external_asset "
                            f"is invoked as a method/attribute receiver in code_template"
                        )
            if not dom_d and mut == "pure" and isinstance(cod_d, dict):
                for cs_slot in cod_d.values():
                    if isinstance(cs_slot, dict) and str(cs_slot.get("resource_mode") or "").lower() in ("borrow", "release"):
                        d_counts["zero_in_pure_borrowed_handle"] += 1
                        break

            for _, sname, slot in _iter_slot_entries(morph):
                total_slots += 1
                extra_slot = sorted(set(slot.keys()) - CANONICAL_SLOT_KEYS)
                if extra_slot:
                    d_counts["legacy_slot_keys"] += len(extra_slot)

                vc = str(slot.get("value_class") or "").strip().lower()
                rm = str(slot.get("resource_mode") or "").strip().lower()
                if vc in VALID_VALUE_CLASSES:
                    d_counts["explicit_value_class_slots"] += 1
                else:
                    d_counts["invalid_value_class_slots"] += 1
                if rm in VALID_RESOURCE_MODES:
                    d_counts["explicit_resource_mode_slots"] += 1
                else:
                    d_counts["invalid_resource_mode_slots"] += 1

                if imports_declared:
                    state_refs: List[Any] = [slot.get("typestate")]
                    state_refs.extend(slot.get("accepted_states") or ())
                    for s_ref in state_refs:
                        s_ref_s = str(s_ref or "").strip().lower()
                        if "::" in s_ref_s:
                            mod_prefix = s_ref_s.split("::", 1)[0].strip().lower()
                            if mod_prefix and mod_prefix not in allowed_foreign_modules:
                                d_counts["undeclared_foreign_imports"] += 1

                carrier_val = slot.get("carrier")
                typestate_val = slot.get("typestate")
                props_val = slot.get("properties")
                invariants_val = slot.get("invariants")

                carrier_ok = isinstance(carrier_val, str) and bool(carrier_val.strip())
                typestate_ok = isinstance(typestate_val, str) and bool(typestate_val.strip())
                props_ok = props_val is None or isinstance(props_val, dict)
                invariants_ok = isinstance(invariants_val, list)

                # Dependency closure checks on namespaces and declared property_schema keys
                if "::" in str(carrier_val or ""):
                    c_ns = str(carrier_val).split("::", 1)[0].strip().lower()
                    if c_ns and c_ns not in allowed_dep_ns:
                        d_counts["deps_violations"] += 1
                        dep_errors.append(f"{p.name}:{mid}.{sname}: carrier '{carrier_val}' outside depends_on {sorted(allowed_dep_mods)}")
                for s_ref in [typestate_val] + list(slot.get("accepted_states") or ()):
                    s_ref_s = str(s_ref or "").strip().lower()
                    if "::" in s_ref_s:
                        s_ns = s_ref_s.split("::", 1)[0].strip().lower()
                        if s_ns and s_ns not in allowed_dep_ns:
                            d_counts["deps_violations"] += 1
                            dep_errors.append(f"{p.name}:{mid}.{sname}: state '{s_ref_s}' outside depends_on {sorted(allowed_dep_mods)}")
                if isinstance(props_val, dict):
                    for pk in props_val.keys():
                        pk_l = str(pk or "").strip().lower()
                        if pk_l and pk_l not in allowed_props:
                            d_counts["undeclared_property_keys"] += 1
                            dep_errors.append(f"{p.name}:{mid}.{sname}: property '{pk_l}' not declared in property_schema of {sorted(allowed_dep_mods)}")

                if invariants_ok and invariants_val:
                    ref_a = RefinementAlgebra.from_invariants(invariants_val)
                    if ref_a.unsatisfiable:
                        d_counts["slots_unsat_refinement"] += 1
                    if ref_a.unknown_predicates:
                        d_counts["slots_opaque_invariants"] += 1
                if not str(slot.get("description") or "").strip():
                    d_counts["slots_missing_description"] += 1

                if not carrier_ok:
                    d_counts["slots_empty_carrier"] += 1
                if not typestate_ok:
                    d_counts["slots_empty_typestate"] += 1
                if not props_ok:
                    d_counts["slots_invalid_properties"] += 1
                if not invariants_ok:
                    d_counts["slots_invalid_invariants"] += 1

                if typestate_ok:
                    tsv = str(typestate_val).strip().lower()
                    ts_bare = tsv.split("::", 1)[1] if "::" in tsv else tsv
                    if tsv not in UNIVERSAL_STATES and ts_bare not in UNIVERSAL_STATES:
                        if "::" in tsv:
                            ts_mod = tsv.split("::", 1)[0].strip().lower()
                            if ts_bare not in declared_by_module.get(ts_mod, {}):
                                d_counts["slots_undeclared_state"] += 1
                                if len(undeclared_samples) < 5:
                                    undeclared_samples.append(f"{mid}.{sname}:typestate={tsv}")
                        elif tsv not in declared_by_module.get(mod, {}):
                            d_counts["slots_undeclared_state"] += 1
                            if len(undeclared_samples) < 5:
                                undeclared_samples.append(f"{mid}.{sname}:typestate={tsv}")
                        if ts_bare in colliding_states and "::" not in tsv:
                            d_counts["unnamespaced_colliding_slots"] += 1

                for tok in _extract_meta_tokens(invariants_val):
                    tgt_mod = alias_to_peer.get(tok)
                    if tgt_mod and tgt_mod not in allowed_foreign_modules:
                        d_counts["foreign_module_metadata_leaks"] += 1

                if slot.get("accepted_states"):
                    d_counts["slots_with_accepted_states"] += 1

                if carrier_ok and typestate_ok and props_ok and invariants_ok and vc in VALID_VALUE_CLASSES and rm in VALID_RESOURCE_MODES:
                    five_axis_slots += 1

                car_low = str(carrier_val or "").strip().lower()
                if (car_low.startswith("list[") or car_low in ("list", "sequence")) and isinstance(props_val, dict) and props_val.get("rank") == 0:
                    d_counts["slots_sequence_marked_rank_zero"] += 1

        d_counts["total_morphisms"] = len(morphisms)
        d_counts["total_slots"] = total_slots
        d_counts["five_axis_slots"] = five_axis_slots
        d_counts["imports_declared"] = 1 if imports_declared else 0
        totals.update(d_counts)
        per_module_report[mod] = {
            "file": p.name,
            "imports_declared": imports_declared,
            "counts": dict(d_counts),
            "undeclared_samples": undeclared_samples,
        }

    # Strict carrier-lattice closure check: every non-primitive, non-type-var carrier head
    # must be declared in `types` (child or parent) across the audited module set.
    _PRIMS_AND_VARS = {
        "any", "object", "int", "float", "str", "bool", "bytes", "list", "dict",
        "tuple", "set", "frozenset", "none", "nonetype", "callable", "iterable",
        "sequence", "mapping", "number", "numeric", "array-like", "file_handle",
        "path", "type", "exception", "function", "void", "unit", "unknown",
        "slice", "range", "complex", "scalar", "string", "boolean", "integer",
        "comparable", "contextmanager", "t", "u", "v", "r", "s", "c", "a", "b", "k",
    }
    lattice_heads: Set[str] = set(_PRIMS_AND_VARS)
    for _p, data in parsed_manifests:
        tmap = data.get("types") or {}
        if isinstance(tmap, dict):
            for tk, tv in tmap.items():
                lattice_heads.add(str(tk).strip().lower())
                if isinstance(tv, str):
                    lattice_heads.add(tv.strip().lower())
                elif isinstance(tv, list):
                    for xp in tv:
                        lattice_heads.add(str(xp).strip().lower())
                elif isinstance(tv, dict):
                    if isinstance(tv.get("parent"), str):
                        lattice_heads.add(tv["parent"].strip().lower())
                    for xp in (tv.get("parents") or ()):
                        lattice_heads.add(str(xp).strip().lower())
        for tr_name in (data.get("top_types") or ()):
            lattice_heads.add(str(tr_name).strip().lower())

    def _unpack_carrier_heads(raw_c: Any) -> List[str]:
        cs = str(raw_c or "").strip()
        if not cs or (cs.startswith("[") and cs.endswith("]")):
            return []
        if "->" in cs or cs.lower().startswith("trait::"):
            return []
        mm_u = re.match(
            r"^(Union|Optional|List|Tuple|Dict|Set|Sequence|Iterable|Mapping|Callable|FrozenSet|Literal|File|ContextManager|Type)\[(.*)\]$",
            cs,
        )
        if mm_u:
            if mm_u.group(1) in ("Literal", "File"):
                return []
            inner = mm_u.group(2)
            parts: List[str] = []
            buf: List[str] = []
            depth = 0
            for ch in inner:
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                if ch == "," and depth == 0:
                    parts.append("".join(buf).strip())
                    buf = []
                else:
                    buf.append(ch)
            if buf:
                parts.append("".join(buf).strip())
            out_h: List[str] = []
            for pp in parts:
                out_h.extend(_unpack_carrier_heads(pp))
            return out_h
        return [cs]

    unlinked_carriers: List[str] = []
    for _p, data in parsed_manifests:
        mod_nm = str(data.get("module") or _p.stem).strip().lower()
        for m_obj in (data.get("morphisms") or ()):
            mid_s = str(m_obj.get("morphism_id") or "")
            for side_nm in ("domain", "codomain"):
                side_d = m_obj.get(side_nm) or {}
                if not isinstance(side_d, dict):
                    continue
                for sk_s, sv_d in side_d.items():
                    if not isinstance(sv_d, dict):
                        continue
                    for head_c in _unpack_carrier_heads(sv_d.get("carrier")):
                        if head_c == "..." or head_c.lower() in lattice_heads:
                            continue
                        unlinked_carriers.append(f"{mod_nm}:{mid_s}.{sk_s}({side_nm})={head_c!r}")

    return {
        "files_scanned": len(parsed_manifests),
        "schema_errors": schema_errors,
        "colliding_states": colliding_states,
        "dep_errors": dep_errors,
        "unlinked_carriers": unlinked_carriers,
        "totals": dict(totals),
        "per_module": per_module_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit modules/*.json for canonical 5-axis & neutrality integrity.")
    parser.add_argument("--modules-dir", type=Path, default=ROOT / "modules", help="Path to modules directory")
    parser.add_argument("--strict-five-axis", action="store_true", help="Fail if any slot lacks explicit canonical 5-axis fields")
    parser.add_argument("--strict-neutral", action="store_true", help="Fail on any legacy keys, undeclared foreign imports, collisions, or leaks")
    parser.add_argument("--strict-deps", action="store_true", help="Fail on any depends_on cycle, foreign namespace outside depends_on, undeclared property key, or undeclared effect grade")
    parser.add_argument("--strict-symbols", action="store_true", help="Fail if any Python template references unbound free symbols")
    parser.add_argument("--strict-lattice", action="store_true", help="Fail if any non-primitive domain/codomain carrier head is unlinked from `types`")
    parser.add_argument("--include-fixtures", action="store_true", help="Also audit held-out fixture modules under benchmarks/fixtures/*/*.json")
    parser.add_argument("--report-volume-crowding", action="store_true", help="Compute and report per-module V_sem, crowding density rho=N/V_sem, V_cat, marginal dV_sem/dN, and redundant pairs")
    parser.add_argument("--max-crowding-rho", type=float, default=5.0, help="Crowding threshold rho=N/V_sem above which a module is flagged for splitting or scheme factoring")
    parser.add_argument("--strict-crowding", action="store_true", help="Exit non-zero if any module exceeds --max-crowding-rho (requires --report-volume-crowding)")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args()

    rep = audit_directory(args.modules_dir, include_fixtures=args.include_fixtures)
    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        print(f"Scanned {rep['files_scanned']} module files")
        print(f"Schema errors: {len(rep['schema_errors'])}")
        for err in rep["schema_errors"]:
            print(f"  [SCHEMA ERROR] {err}")
        print(f"Dependency closure errors: {len(rep.get('dep_errors') or ())}")
        for derr in (rep.get("dep_errors") or ())[:25]:
            print(f"  [DEP ERROR] {derr}")
        print(f"Cross-module colliding typestates: {len(rep['colliding_states'])}")
        for st, defs in sorted(rep["colliding_states"].items()):
            print(f"  [COLLISION] {st}: {[d[0] for d in defs]}")
        unlinked = rep.get("unlinked_carriers") or []
        print(f"Unlinked carrier heads: {len(unlinked)}")
        for uc in unlinked[:25]:
            print(f"  [UNLINKED CARRIER] {uc}")
        print("Totals:", json.dumps(rep["totals"], sort_keys=True))
        print("\nPer-module summary:")
        for mod, info in sorted(rep["per_module"].items()):
            c = info["counts"]
            print(
                f"  {mod:14s} morphs={c.get('total_morphisms', 0):3d} "
                f"slots={c.get('total_slots', 0):3d} "
                f"5axis={c.get('five_axis_slots', 0):3d} "
                f"legacy={c.get('legacy_morphism_keys', 0) + c.get('legacy_slot_keys', 0):2d} "
                f"bad_imp={c.get('undeclared_foreign_imports', 0):2d} "
                f"leak={c.get('foreign_module_metadata_leaks', 0):2d} "
                f"undec_st={c.get('slots_undeclared_state', 0):2d} "
                f"miss_eff={c.get('morphisms_missing_effects', 0):2d} "
                f"opaq_inv={c.get('slots_opaque_invariants', 0):2d} "
                f"miss_desc={c.get('slots_missing_description', 0):3d} "
                f"coercions={c.get('coercion_morphisms', 0):2d}"
            )

    if rep["schema_errors"] or (args.strict_symbols and rep["totals"].get("morphisms_unbound_symbols", 0) > 0):
        return 1
    t = rep["totals"]
    if args.strict_five_axis:
        if (
            t.get("morphisms_unbound_symbols", 0) > 0
            or t.get("five_axis_slots", 0) < t.get("total_slots", 0)
            or t.get("slots_empty_carrier", 0) > 0
            or t.get("slots_empty_typestate", 0) > 0
            or t.get("slots_invalid_properties", 0) > 0
            or t.get("slots_invalid_invariants", 0) > 0
            or t.get("invalid_value_class_slots", 0) > 0
            or t.get("invalid_resource_mode_slots", 0) > 0
            or t.get("unnamespaced_colliding_slots", 0) > 0
            or t.get("slots_undeclared_state", 0) > 0
            or t.get("morphisms_missing_effects", 0) > 0
            or t.get("coercions_missing_spec", 0) > 0
            or t.get("slots_sequence_marked_rank_zero", 0) > 0
            or t.get("zero_in_pure_borrowed_handle", 0) > 0
            or t.get("slots_unsat_refinement", 0) > 0
            or t.get("slots_opaque_invariants", 0) > 0
            or t.get("receiver_external_asset_violations", 0) > 0
        ):
            return 2
    if args.strict_neutral:
        if (
            t.get("legacy_morphism_keys", 0) > 0
            or t.get("legacy_slot_keys", 0) > 0
            or t.get("undeclared_foreign_imports", 0) > 0
            or t.get("unnamespaced_colliding_slots", 0) > 0
            or t.get("foreign_module_metadata_leaks", 0) > 0
            or len(rep["colliding_states"]) > 0
        ):
            return 3
    if args.strict_deps:
        if (
            rep.get("dep_errors")
            or t.get("deps_violations", 0) > 0
            or t.get("undeclared_property_keys", 0) > 0
            or t.get("undeclared_effect_grades", 0) > 0
        ):
            return 4
    if args.strict_lattice and (rep.get("unlinked_carriers") or ()):
        return 5
    if args.report_volume_crowding:
        vol_rep = _compute_volume_crowding_report(
            args.modules_dir,
            include_fixtures=args.include_fixtures,
            max_rho=float(args.max_crowding_rho),
        )
        if args.json:
            print(json.dumps({"volume_crowding": vol_rep}, indent=2, sort_keys=True))
        else:
            print(f"\nVolume & Crowding Diagnostics (threshold rho > {args.max_crowding_rho:.2f}):")
            for mod_k, vm in sorted(
                vol_rep["per_module"].items(),
                key=lambda kv: kv[1]["crowding_rho"],
                reverse=True,
            ):
                flag = "  [FLAG: split/factor]" if vm["flagged"] else ""
                print(
                    f"  {mod_k:18s} N={int(vm['N']):3d} V_sem={vm['V_sem']:6.2f} "
                    f"rho={vm['crowding_rho']:5.2f} V_cat={vm['V_cat']:6.2f} "
                    f"dV/dN={vm['marginal_v_per_n']:5.3f}{flag}"
                )
            for mod_k, pairs in sorted(vol_rep["top_redundant_pairs"].items()):
                if not pairs:
                    continue
                print(f"  [REDUNDANT PAIRS: {mod_k}]")
                for sim_v, a_id, b_id in pairs[:5]:
                    print(f"    cos={sim_v:.3f}  {a_id}  <->  {b_id}")
        if args.strict_crowding and vol_rep["flagged_modules"]:
            return 6
    return 0


def _compute_volume_crowding_report(
    modules_dir: Path,
    *,
    include_fixtures: bool = False,
    max_rho: float = 5.0,
) -> Dict[str, Any]:
    """Compute per-module V_sem, crowding density rho=N/V_sem, V_cat, marginal dV/dN, and redundant pairs."""
    src_dir = ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from optimization.retrieval_opt import compute_module_volume_diagnostics

    files = sorted(modules_dir.glob("*.json"))
    if include_fixtures:
        files.extend(sorted((ROOT / "benchmarks" / "fixtures").glob("*/*.json")))

    all_morphs: List[Dict[str, Any]] = []
    all_docs: List[str] = []
    for fp in files:
        if fp.name in {"manifest.json", "index.json"}:
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        morphs = data.get("morphisms") or []
        if not isinstance(morphs, list) or not morphs:
            continue
        mod_k = str(data.get("module_name") or fp.stem).strip().lower()
        for m in morphs:
            if not isinstance(m, dict):
                continue
            mc = dict(m)
            mc["module_name"] = mod_k
            all_morphs.append(mc)
            all_docs.append(f"{mod_k} {mc.get('morphism_id', '')} {mc.get('docstring', '')}")

    return compute_module_volume_diagnostics(
        all_morphs,
        all_docs,
        dim=128,
        max_crowding_rho=float(max_rho),
    )


if __name__ == "__main__":
    raise SystemExit(main())
