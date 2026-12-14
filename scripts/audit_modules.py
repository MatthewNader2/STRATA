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
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from language_backend import LexicalLanguageBackend, _mask_placeholders  # noqa: E402
from schema import (  # noqa: E402
    LayoutContract,
    ModuleManifest,
    MorphismSpec,
    SlotSpec,
    TOP_STATES,
)
from type_system import RefinementAlgebra  # noqa: E402

CANONICAL_MANIFEST_KEYS: Set[str] = set(ModuleManifest.model_fields.keys())
CANONICAL_MORPHISM_KEYS: Set[str] = set(MorphismSpec.model_fields.keys())
CANONICAL_SLOT_KEYS: Set[str] = set(SlotSpec.model_fields.keys())
CANONICAL_LAYOUT_KEYS: Set[str] = set(LayoutContract.model_fields.keys())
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
        fixture_files = sorted(glob.glob(str(ROOT / "benchmarks" / "fixtures" / "*" / "*.json")))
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
        is_python_mod = not (isinstance(lspec, dict) and str(lspec.get("name") or "python").strip().lower() not in ("", "python"))
        mod_backend = LexicalLanguageBackend(lspec) if isinstance(lspec, dict) else None
        imports_declared = isinstance(raw_imports, list)
        allowed_foreign_modules: Set[str] = {mod, "python_core"}
        if imports_declared:
            allowed_foreign_modules.update(
                str(imp).strip().lower() for imp in raw_imports if str(imp).strip()
            )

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

            cs = morph.get("coercion_spec")
            if cs is not None:
                d_counts["coercion_morphisms"] += 1
                if not isinstance(cs, dict) or not cs:
                    d_counts["coercions_missing_spec"] += 1

            dom_d = morph.get("domain") or {}
            cod_d = morph.get("codomain") or {}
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
                layout_present = "layout" in slot
                layout_val = slot.get("layout")
                invariants_val = slot.get("invariants")

                carrier_ok = isinstance(carrier_val, str) and bool(carrier_val.strip())
                typestate_ok = isinstance(typestate_val, str) and bool(typestate_val.strip())
                layout_ok = layout_present and (
                    layout_val is None
                    or (isinstance(layout_val, dict) and set(layout_val.keys()) <= CANONICAL_LAYOUT_KEYS)
                )
                invariants_ok = isinstance(invariants_val, list)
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
                if not layout_ok:
                    d_counts["slots_invalid_layout"] += 1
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

                if carrier_ok and typestate_ok and layout_ok and invariants_ok and vc in VALID_VALUE_CLASSES and rm in VALID_RESOURCE_MODES:
                    five_axis_slots += 1

                car_low = str(carrier_val or "").strip().lower()
                if (car_low.startswith("list[") or car_low in ("list", "sequence")) and isinstance(layout_val, dict) and layout_val.get("rank") == 0:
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

    return {
        "files_scanned": len(parsed_manifests),
        "schema_errors": schema_errors,
        "colliding_states": colliding_states,
        "totals": dict(totals),
        "per_module": per_module_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit modules/*.json for canonical 5-axis & neutrality integrity.")
    parser.add_argument("--modules-dir", type=Path, default=ROOT / "modules", help="Path to modules directory")
    parser.add_argument("--strict-five-axis", action="store_true", help="Fail if any slot lacks explicit canonical 5-axis fields")
    parser.add_argument("--strict-neutral", action="store_true", help="Fail on any legacy keys, undeclared foreign imports, collisions, or leaks")
    parser.add_argument("--strict-symbols", action="store_true", help="Fail if any Python template references unbound free symbols")
    parser.add_argument("--include-fixtures", action="store_true", help="Also audit held-out fixture modules under benchmarks/fixtures/*/*.json")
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
        print(f"Cross-module colliding typestates: {len(rep['colliding_states'])}")
        for st, defs in sorted(rep["colliding_states"].items()):
            print(f"  [COLLISION] {st}: {[d[0] for d in defs]}")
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
            or t.get("slots_invalid_layout", 0) > 0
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
