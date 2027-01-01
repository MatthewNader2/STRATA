#!/usr/bin/env python3
"""
tools/compile_universe.py — Compact Schema v7 Compiler for STRATA Module Manifests.

Validates canonical module manifests against `ModuleManifest` (`extra="forbid"`),
validates DAG acyclicity and refinement satisfiability, checks code templates through
the module's `LanguageBackend`, writes all 12 normalized Schema v7 tables, and builds
precomputed lattice closures, LUB tables, coercion index paths, BM25 postings, and
the fast JSON snapshot bundle.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(PROJECT_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coercion_graph import CoercionSubcategory  # noqa: E402
from language_backend import get_language_backend  # noqa: E402
from morphism_retriever import MorphismRetriever  # noqa: E402
from schema import (  # noqa: E402
    UNIVERSAL_BOTTOM_SYMBOLS,
    FormatSpec,
    LanguageSpec,
    ModuleManifest,
    UnitSpec,
    normalize_typestate,
)
from type_system import CarrierLattice  # noqa: E402
from universe_db import (  # noqa: E402
    COMPILER_SCHEMA_VERSION,
    CompiledMorphismView,
    compact_morphism_dict,
    compute_modules_fingerprint,
    init_sqlite_db,
)

DB_PATH = os.path.join(PROJECT_ROOT, "modules", "universe.db")


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _resolve_module_files(modules_dir: Path, module_filter: Optional[List[str]]) -> List[Path]:
    files = sorted(Path(p) for p in glob.glob(str(modules_dir / "*.json")))
    files = [p for p in files if p.name not in {"manifest.json", "index.json"}]
    if module_filter:
        wanted = {m.strip().lower() for m in module_filter if m.strip()}
        files = [p for p in files if p.stem.lower() in wanted]
    return files


_NON_CARRIER_KIND_LABELS = {
    "", "any", "object", "top", "bottom", "void", "composite", "primitive",
    "value", "generic", "meta", "handle", "visual", "modality",
}


def _reachable_in_edges(graph: Dict[str, Set[str]], start: str, target: str) -> bool:
    if start == target:
        return True
    seen: Set[str] = {start}
    queue = [start]
    while queue:
        cur = queue.pop(0)
        for nxt in graph.get(cur, ()):
            if nxt == target:
                return True
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


def _extract_type_edges(manifest: ModuleManifest) -> List[Tuple[str, str]]:
    entries: List[Tuple[str, str]] = []
    adj: Dict[str, Set[str]] = {}
    raw_types = manifest.types
    if not isinstance(raw_types, dict):
        return entries
    kind_candidates: List[Tuple[str, str]] = []
    for name, meta in raw_types.items():
        if isinstance(meta, dict):
            parents = meta.get("parents")
            if isinstance(parents, list) and parents:
                for par in parents:
                    if par:
                        entries.append((str(name), str(par)))
                        adj.setdefault(str(name).strip().lower(), set()).add(str(par).strip().lower())
            else:
                par = meta.get("parent") or meta.get("parent_type") or ""
                if par:
                    entries.append((str(name), str(par)))
                    adj.setdefault(str(name).strip().lower(), set()).add(str(par).strip().lower())
            kind_raw = str(meta.get("kind") or "").strip().lower()
            if kind_raw and kind_raw not in _NON_CARRIER_KIND_LABELS and kind_raw != str(name).strip().lower():
                kind_candidates.append((str(name), kind_raw))
        elif isinstance(meta, list):
            for par in meta:
                if par:
                    entries.append((str(name), str(par)))
                    adj.setdefault(str(name).strip().lower(), set()).add(str(par).strip().lower())
        elif meta:
            entries.append((str(name), str(meta)))
            adj.setdefault(str(name).strip().lower(), set()).add(str(meta).strip().lower())
    for child, kind_par in kind_candidates:
        c_l = child.strip().lower()
        if not _reachable_in_edges(adj, kind_par, c_l) and kind_par not in adj.get(c_l, set()):
            entries.append((child, kind_par))
            adj.setdefault(c_l, set()).add(kind_par)
    return entries


def _extract_type_variances(manifest: ModuleManifest) -> List[Tuple[str, List[str], Optional[str]]]:
    out: Dict[str, Tuple[List[str], Optional[str]]] = {}
    if manifest.language_spec is not None:
        for head, v_list in (manifest.language_spec.generic_variance_defaults or {}).items():
            h_l = str(head or "").strip().lower()
            if h_l and isinstance(v_list, (list, tuple)):
                out[h_l] = ([str(x).strip() for x in v_list], None)

    raw_types = manifest.types
    if isinstance(raw_types, dict):
        for name, meta in raw_types.items():
            if not isinstance(meta, dict):
                continue
            h_l = str(name or "").strip().lower()
            if not h_l:
                continue
            raw_var = meta.get("variance") if meta.get("variance") is not None else meta.get("variances")
            raw_vv = meta.get("variadic_variance")
            v_list = [str(x).strip() for x in raw_var] if isinstance(raw_var, (list, tuple)) else out.get(h_l, ([], None))[0]
            vv_str = str(raw_vv).strip() if raw_vv is not None and str(raw_vv).strip() else out.get(h_l, ([], None))[1]
            if v_list or vv_str:
                out[h_l] = (v_list, vv_str)
    return [(k, v[0], v[1]) for k, v in sorted(out.items())]


def _rebuild_derived_indices(cur: sqlite3.Cursor, *, modules_fingerprint: Optional[str]) -> None:
    """
    Recompute `lattice_closure`, `lattice_lub`, `coercion_paths`, `bm25_index`, and the
    single-read `compiled_fast_bundle` JSON snapshot directly from all committed DB tables.
    """
    morph_dicts: List[Dict[str, Any]] = []
    morph_views: List[CompiledMorphismView] = []
    for mid, mod_name, morph_json in cur.execute(
        "SELECT morphism_id, module_name, morphism_json FROM morphisms ORDER BY morphism_id"
    ).fetchall():
        d = json.loads(morph_json)
        if not isinstance(d, dict):
            continue
        if mid and not d.get("morphism_id"):
            d["morphism_id"] = mid
        mod_l = str(mod_name or "").strip().lower()
        if mod_l and not d.get("module_name"):
            d["module_name"] = mod_l
        morph_dicts.append(d)
        morph_views.append(CompiledMorphismView(d))

    type_parents: Dict[str, Set[str]] = {}
    for t_name, p_type, mod_name in cur.execute(
        "SELECT type_name, parent_type, module_name FROM carrier_lattice"
    ).fetchall():
        t_l = str(t_name or "").strip().lower()
        p_l = str(p_type or "").strip().lower()
        mod_l = str(mod_name or "").strip().lower()
        if t_l and p_l:
            type_parents.setdefault(t_l, set()).add(p_l)
            if mod_l and "::" not in t_l:
                type_parents.setdefault(f"{mod_l}::{t_l}", set()).add(p_l)

    state_parents: Dict[str, Set[str]] = {}
    for s_name, s_parent, s_mod in cur.execute(
        "SELECT state_name, parent_state, module_name FROM typestates"
    ).fetchall():
        mod_l = str(s_mod or "").strip().lower()
        sn = normalize_typestate(str(s_name or ""), mod_l)
        sp = normalize_typestate(str(s_parent or ""), mod_l)
        if sn != "any" and sp != "any":
            state_parents.setdefault(sn, set()).add(sp)

    type_variances: Dict[str, List[str]] = {}
    variadic_variances: Dict[str, str] = {}
    for t_name, var_json, vv in cur.execute(
        "SELECT type_name, variances_json, variadic_variance FROM carrier_variances"
    ).fetchall():
        t_l = str(t_name or "").strip().lower()
        if not t_l:
            continue
        v_list = json.loads(var_json) if var_json else []
        if isinstance(v_list, list) and v_list:
            type_variances[t_l] = [str(x).strip() for x in v_list]
        if vv is not None and str(vv).strip():
            variadic_variances[t_l] = str(vv).strip()

    formats: Dict[str, FormatSpec] = {}
    formats_dump: Dict[str, Dict[str, Any]] = {}
    fo_cols = {row[1] for row in cur.execute("PRAGMA table_info(format_ontology)").fetchall()}
    sp_col_expr = "schema_probe_json" if "schema_probe_json" in fo_cols else "NULL"
    for fid, modality, parent_fmt, exts_json, mime_json, sp_json, desc in cur.execute(
        f"SELECT format_id, modality, parent_format, extensions_json, mime_types_json, {sp_col_expr}, description FROM format_ontology"
    ).fetchall():
        fid_s = str(fid or "").strip()
        if not fid_s:
            continue
        sp_raw = json.loads(sp_json) if sp_json else None
        fobj = FormatSpec(
            format_id=fid_s,
            modality=str(modality or "any"),
            parent_format=str(parent_fmt) if parent_fmt else None,
            extensions=list(json.loads(exts_json) if exts_json else ()),
            mime_types=list(json.loads(mime_json) if mime_json else ()),
            schema_probe=sp_raw if isinstance(sp_raw, dict) else None,
            description=str(desc) if desc is not None else None,
        )
        formats[fid_s.lower()] = fobj
        formats_dump[fid_s.lower()] = fobj.model_dump(mode="json")

    units_dump: Dict[str, Dict[str, Any]] = {}
    for sym, dim, sc, off, al_json, desc in cur.execute(
        "SELECT symbol, dimension, scale_to_base, offset_to_base, aliases_json, description FROM unit_algebra"
    ).fetchall():
        sym_s = str(sym or "").strip()
        if not sym_s:
            continue
        uobj = UnitSpec(
            symbol=sym_s,
            dimension=str(dim or ""),
            scale_to_base=float(sc),
            offset_to_base=float(off),
            aliases=list(json.loads(al_json) if al_json else ()),
            description=str(desc) if desc is not None else None,
        )
        units_dump[sym_s] = uobj.model_dump(mode="json")

    top_types: List[str] = []
    module_imports: Dict[str, List[str]] = {}
    module_depends_on: Dict[str, List[str]] = {}
    module_aliases: Dict[str, List[str]] = {}
    property_schema_dump: Dict[str, Dict[str, Any]] = {}
    axis_schema_dump: Dict[str, Dict[str, Any]] = {}
    effect_grades_dump: Dict[str, str] = {}
    pure_methods_by_module_dump: Dict[str, List[str]] = {}
    trait_instances: List[Dict[str, Any]] = []
    core_modules: Set[str] = set()
    module_runtime_setups: Dict[str, Dict[str, Any]] = {}
    language_spec_dump: Optional[Dict[str, Any]] = None
    mm_cols = {row[1] for row in cur.execute("PRAGMA table_info(module_metadata)").fetchall()}
    ax_col_expr = "axis_schema_json" if "axis_schema_json" in mm_cols else "'{}'"
    pm_col_expr = "pure_methods_json" if "pure_methods_json" in mm_cols else "'[]'"
    for (
        mod_name, is_core_val, imp_json, top_json, rs_json, ls_json,
        aliases_json, traits_json, deps_json, ps_json, ax_json, eg_json, pm_json
    ) in cur.execute(
        "SELECT module_name, is_core, imports_json, top_types_json, runtime_setup_json, language_spec_json, "
        f"aliases_json, trait_instances_json, depends_on_json, property_schema_json, {ax_col_expr}, effect_grades_json, {pm_col_expr} "
        "FROM module_metadata ORDER BY is_core DESC, module_name ASC"
    ).fetchall():
        mod_l = str(mod_name or "").strip().lower()
        if not mod_l:
            continue
        if bool(is_core_val):
            core_modules.add(mod_l)
        imps = json.loads(imp_json) if imp_json else []
        if isinstance(imps, list):
            module_imports[mod_l] = [str(x).strip().lower() for x in imps if str(x).strip()]
        deps_l = json.loads(deps_json) if deps_json else []
        if isinstance(deps_l, list):
            module_depends_on[mod_l] = [str(x).strip().lower() for x in deps_l if str(x).strip()]
        als = json.loads(aliases_json) if aliases_json else []
        if isinstance(als, list):
            module_aliases[mod_l] = [str(x).strip().lower() for x in als if str(x).strip()]
        ps_d = json.loads(ps_json) if ps_json else {}
        if isinstance(ps_d, dict):
            for pk, pobj in ps_d.items():
                pk_l = str(pk or "").strip().lower()
                if pk_l and isinstance(pobj, dict):
                    property_schema_dump[pk_l] = pobj
        ax_d = json.loads(ax_json) if ax_json else {}
        if isinstance(ax_d, dict):
            for ak, aobj in ax_d.items():
                ak_l = str(ak or "").strip().lower()
                if ak_l and isinstance(aobj, dict):
                    axis_schema_dump[ak_l] = aobj
        eg_d = json.loads(eg_json) if eg_json else {}
        if isinstance(eg_d, dict):
            for ek, ev in eg_d.items():
                ek_l = str(ek or "").strip().lower()
                if ek_l and ev:
                    effect_grades_dump[ek_l] = str(ev).strip().lower()
        pm_d = json.loads(pm_json) if pm_json else []
        if isinstance(pm_d, list) and pm_d:
            pure_methods_by_module_dump[mod_l] = [str(x).strip() for x in pm_d if str(x).strip()]
        t_insts = json.loads(traits_json) if traits_json else []
        if isinstance(t_insts, list):
            for ti in t_insts:
                if isinstance(ti, dict) and str(ti.get("carrier") or "").strip() and str(ti.get("trait") or "").strip():
                    trait_instances.append({
                        "carrier": str(ti["carrier"]).strip(),
                        "trait": str(ti["trait"]).strip(),
                        "module_hint": None if bool(is_core_val) else mod_l,
                        "priority": int(ti.get("priority", 10)),
                    })
        tts = json.loads(top_json) if top_json else []
        if isinstance(tts, list):
            for tt in tts:
                tt_l = str(tt or "").strip().lower()
                if tt_l and tt_l not in top_types:
                    top_types.append(tt_l)
        rs = json.loads(rs_json) if rs_json else None
        if isinstance(rs, dict):
            module_runtime_setups[mod_l] = rs
        if language_spec_dump is None and ls_json:
            ls_dict = json.loads(ls_json)
            if isinstance(ls_dict, dict):
                LanguageSpec(**ls_dict)
                language_spec_dump = ls_dict

    lattice = CarrierLattice(
        type_parents=type_parents,
        state_parents=state_parents,
        top_types=top_types,
        type_variances=type_variances,
        variadic_variances=variadic_variances,
        formats=formats,
        property_schema=property_schema_dump,
        axis_schema=axis_schema_dump,
        effect_grades=effect_grades_dump,
    )

    cur.execute("DELETE FROM lattice_closure")
    cur.execute("DELETE FROM lattice_lub")
    cur.execute("DELETE FROM coercion_paths")
    cur.execute("DELETE FROM bm25_index")

    all_type_heads = sorted(
        set(lattice.type_parents.keys())
        | {p for pars in lattice.type_parents.values() for p in pars}
    )
    pre_type_ancs: Dict[str, Dict[str, int]] = {}
    closure_rows: List[Tuple[str, str, str]] = []
    for th in all_type_heads:
        if not th:
            continue
        ancs = lattice.type_ancestors(th)
        pre_type_ancs[th] = ancs
        closure_rows.append(("type", th, _compact_json(ancs)))

    all_states = sorted(
        set(lattice.state_parents.keys())
        | {p for pars in lattice.state_parents.values() for p in pars}
    )
    pre_state_ancs: Dict[str, Dict[str, int]] = {}
    for st in all_states:
        if not st or st == "any":
            continue
        ancs = lattice.state_ancestors(st)
        pre_state_ancs[st] = ancs
        closure_rows.append(("state", st, _compact_json(ancs)))

    if closure_rows:
        cur.executemany(
            "INSERT OR REPLACE INTO lattice_closure (kind, node_name, ancestors_json) VALUES (?, ?, ?)",
            closure_rows,
        )

    bare_heads = sorted(
        th
        for th in all_type_heads
        if th and "::" not in th and th not in lattice.top_types and th not in UNIVERSAL_BOTTOM_SYMBOLS
    )
    lub_rows: List[Tuple[str, str, str]] = []
    pre_lub_list: List[List[str]] = []
    for i, a in enumerate(bare_heads):
        for b in bare_heads[i + 1 :]:
            lub = lattice.join_carriers(a, b)
            if lub and lub != "any":
                lub_rows.append((a, b, lub))
                if lub not in (a, b, "object"):
                    pre_lub_list.append([a, b, lub])
    if lub_rows:
        cur.executemany(
            "INSERT OR REPLACE INTO lattice_lub (type_a, type_b, lub_type) VALUES (?, ?, ?)",
            lub_rows,
        )

    cg = CoercionSubcategory.build(morph_views, lattice)
    src_endpoints: Dict[str, Any] = {}
    dst_endpoints: Dict[str, Any] = {}
    for edge in cg.edges:
        src_endpoints.setdefault(edge.src.endpoint_key(), edge.src)
        dst_endpoints.setdefault(edge.dst.endpoint_key(), edge.dst)

    coercion_rows: List[Tuple[str, str, int, str]] = []
    pre_coercion_list: List[List[Any]] = []
    for sk, s_sig in sorted(src_endpoints.items()):
        for dk, d_sig in sorted(dst_endpoints.items()):
            if sk == dk:
                continue
            for allow_lossy in (False, True):
                paths = cg.find_coercions(
                    s_sig, d_sig, max_hops=3, max_results=3, allow_lossy=allow_lossy
                )
                chains = [list(p.morphism_ids) for p in paths if p.hop_count > 0]
                if chains:
                    coercion_rows.append((sk, dk, 1 if allow_lossy else 0, _compact_json(chains)))
                    pre_coercion_list.append([sk, dk, allow_lossy, chains])
    if coercion_rows:
        cur.executemany(
            "INSERT OR REPLACE INTO coercion_paths (src_key, dst_key, allow_lossy, paths_json) VALUES (?, ?, ?, ?)",
            coercion_rows,
        )

    ret = MorphismRetriever(morph_views, lattice=lattice)
    docs_list: List[str] = []
    lens_list: List[int] = []
    tfs_list: List[Dict[str, int]] = []
    bm25_rows: List[Tuple[str, str, str, int, str]] = []
    for mid, doc, dl, tf in zip(ret._morphism_ids, ret._docs, ret._doc_lens, ret._doc_tfs):
        sha = hashlib.sha256(doc.encode("utf-8")).hexdigest()
        docs_list.append(doc)
        lens_list.append(int(dl))
        tfs_list.append(dict(tf))
        bm25_rows.append((mid, doc, sha, int(dl), _compact_json(tf)))
    if bm25_rows:
        cur.executemany(
            "INSERT OR REPLACE INTO bm25_index (morphism_id, doc_text, doc_sha256, doc_len, tf_json) "
            "VALUES (?, ?, ?, ?, ?)",
            bm25_rows,
        )

    # M0.4: Compute compile-time universe volume & crowding diagnostics (V_sem, rho, V_cat)
    module_volume_metrics: Dict[str, Dict[str, float]] = {}
    try:
        from optimization.retrieval_opt import compute_module_volume_diagnostics as _comp_mod_vol

        if morph_views:
            diag = _comp_mod_vol(morph_views, docs_list, dim=128)
            if diag.get("global"):
                module_volume_metrics["__global__"] = diag["global"]
            for mod_k, vm in (diag.get("per_module") or {}).items():
                module_volume_metrics[mod_k] = {
                    k: float(v) for k, v in vm.items() if isinstance(v, (int, float))
                }
    except Exception as _vol_exc:
        print(f"[compile_universe] warning: volume diagnostics skipped: {_vol_exc}", file=sys.stderr)

    now = time.time()
    cur.executemany(
        "INSERT OR REPLACE INTO universe_meta (key, value, timestamp) VALUES (?, ?, ?)",
        [
            ("compiler_schema", COMPILER_SCHEMA_VERSION, now),
            ("bm25_avg_dl", str(ret._avg_dl), now),
            ("bm25_oov_idf", str(ret._oov_idf), now),
            ("bm25_idf_json", _compact_json(ret._idf), now),
            ("bm25_df_json", _compact_json(ret._df), now),
            ("module_volume_metrics", _compact_json(module_volume_metrics), now),
        ],
    )
    if modules_fingerprint is not None:
        cur.execute(
            "INSERT OR REPLACE INTO universe_meta (key, value, timestamp) VALUES ('modules_fingerprint', ?, ?)",
            (modules_fingerprint, now),
        )

    bundle = {
        "schema_version": COMPILER_SCHEMA_VERSION,
        "modules_fingerprint": modules_fingerprint,
        "morphisms": [compact_morphism_dict(d) for d in morph_dicts],
        "type_parents": {k: sorted(v) for k, v in type_parents.items()},
        "state_parents": {k: sorted(v) for k, v in state_parents.items()},
        "top_types": top_types,
        "type_variances": type_variances,
        "variadic_variances": variadic_variances,
        "formats": formats_dump,
        "units": units_dump,
        "module_imports": module_imports,
        "module_depends_on": module_depends_on,
        "module_aliases": module_aliases,
        "property_schema": property_schema_dump,
        "axis_schema": axis_schema_dump,
        "effect_grades": effect_grades_dump,
        "pure_methods_by_module": pure_methods_by_module_dump,
        "module_volume_metrics": module_volume_metrics,
        "trait_instances": trait_instances,
        "core_modules": sorted(core_modules),
        "module_runtime_setups": module_runtime_setups,
        "language_spec": language_spec_dump,
        "precomputed_type_ancestors": pre_type_ancs,
        "precomputed_state_ancestors": pre_state_ancs,
        "precomputed_type_lubs": pre_lub_list,
        "precomputed_coercion_paths": pre_coercion_list,
        "precomputed_bm25": {
            "d": docs_list,
            "t": tfs_list,
            "l": lens_list,
            "i": ret._idf,
            "f": ret._df,
            "a": ret._avg_dl,
            "o": ret._oov_idf,
        },
    }
    cur.execute(
        "INSERT OR REPLACE INTO universe_meta (key, value, timestamp) VALUES ('compiled_fast_bundle', ?, ?)",
        (_compact_json(bundle), now),
    )


def compile_database(
    output_db: str = DB_PATH,
    module_filter: Optional[List[str]] = None,
    modules_dir: Optional[Union[str, Path]] = None,
) -> int:
    m_dir = Path(modules_dir) if modules_dir else (PROJECT_ROOT / "modules")
    module_files = _resolve_module_files(m_dir, module_filter)

    if not module_files:
        print(
            f"[compile_universe] No module files found in {m_dir}"
            + (f" for modules={module_filter}" if module_filter else "")
        )
        return 0

    out_path = Path(output_db)
    use_atomic = module_filter is None
    work_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}") if use_atomic else out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    init_sqlite_db(work_path, clean=use_atomic)

    parsed_manifests: List[Tuple[Path, ModuleManifest]] = []
    default_lang_spec: Optional[Any] = None
    core_lang_spec: Optional[Any] = None

    type_parents_chk: Dict[str, Set[str]] = {}
    state_parents_chk: Dict[str, Set[str]] = {}
    top_types_chk: List[str] = []
    formats_chk: Dict[str, Any] = {}

    for path in module_files:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
        manifest = ModuleManifest(**raw_data)
        parsed_manifests.append((path, manifest))
        mod = str(manifest.module or path.stem).strip().lower()
        for t_name, p_type in _extract_type_edges(manifest):
            tl = t_name.strip().lower()
            pl = p_type.strip().lower()
            if tl and pl:
                type_parents_chk.setdefault(tl, set()).add(pl)
                if mod and "::" not in tl:
                    type_parents_chk.setdefault(f"{mod}::{tl}", set()).add(pl)
        for tt in (manifest.top_types or ()):
            if str(tt or "").strip():
                top_types_chk.append(str(tt).strip().lower())
        if manifest.typestates is not None:
            for st in manifest.typestates.states:
                if not isinstance(st, str) and st.parent_state:
                    sn = normalize_typestate(st.name, mod)
                    sp = normalize_typestate(st.parent_state, mod)
                    if sn != "any" and sp != "any":
                        state_parents_chk.setdefault(sn, set()).add(sp)
        for fk, fobj in (manifest.formats or {}).items():
            formats_chk[str(fobj.format_id or fk).strip().lower()] = fobj
        if manifest.language_spec is not None:
            if manifest.is_core and core_lang_spec is None:
                core_lang_spec = manifest.language_spec
            elif default_lang_spec is None:
                default_lang_spec = manifest.language_spec

    dag_cycles = CarrierLattice(
        type_parents=type_parents_chk,
        state_parents=state_parents_chk,
        top_types=top_types_chk,
        formats=formats_chk,
    ).validate_acyclic()
    if dag_cycles:
        raise ValueError(f"Cyclic hierarchy detected while compiling universe: {'; '.join(dag_cycles)}")

    fallback_lang_spec = core_lang_spec or default_lang_spec

    written = 0
    types_written = 0
    typestates_written = 0
    warnings: List[str] = []

    fp_val = compute_modules_fingerprint(m_dir) if module_filter is None else None

    conn = sqlite3.connect(str(work_path))
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA mmap_size = 67108864;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        cur = conn.cursor()

        for path, manifest in parsed_manifests:
            mod = str(manifest.module or path.stem).strip().lower()
            if module_filter is not None:
                cur.execute("DELETE FROM morphisms WHERE module_name = ?", (mod,))
                cur.execute("DELETE FROM carrier_lattice WHERE module_name = ?", (mod,))
                cur.execute("DELETE FROM typestates WHERE module_name = ?", (mod,))
                cur.execute("DELETE FROM carrier_variances WHERE module_name = ?", (mod,))
                cur.execute("DELETE FROM format_ontology WHERE module_name = ?", (mod,))
                cur.execute("DELETE FROM unit_algebra WHERE module_name = ?", (mod,))
                cur.execute("DELETE FROM module_metadata WHERE module_name = ?", (mod,))

            rs_json = (
                _compact_json(manifest.runtime_setup.model_dump(mode="json"))
                if manifest.runtime_setup is not None
                else None
            )
            ls_json = (
                _compact_json(manifest.language_spec.model_dump(mode="json"))
                if manifest.language_spec is not None
                else None
            )
            ps_json = _compact_json({
                str(k).strip().lower(): v.model_dump(mode="json")
                for k, v in (manifest.property_schema or {}).items()
                if str(k).strip()
            })
            ax_json = _compact_json({
                str(k).strip().lower(): v.model_dump(mode="json")
                for k, v in (manifest.axis_schema or {}).items()
                if str(k).strip()
            })
            eg_json = _compact_json({
                str(k).strip().lower(): str(v).strip().lower()
                for k, v in (manifest.effect_grades or {}).items()
                if str(k).strip()
            })
            pm_json = _compact_json([
                str(x).strip() for x in (manifest.pure_methods or ()) if str(x).strip()
            ])
            cur.execute(
                "INSERT OR REPLACE INTO module_metadata "
                "(module_name, version, is_core, imports_json, top_types_json, runtime_setup_json, "
                "language_spec_json, aliases_json, trait_instances_json, depends_on_json, property_schema_json, axis_schema_json, effect_grades_json, pure_methods_json, description) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    mod,
                    manifest.version,
                    1 if manifest.is_core else 0,
                    _compact_json(list(manifest.imports or ())),
                    _compact_json(list(manifest.top_types or ())),
                    rs_json,
                    ls_json,
                    _compact_json(list(manifest.aliases or ())),
                    _compact_json([ti.model_dump(mode="json") for ti in (manifest.trait_instances or ())]),
                    _compact_json(list(manifest.depends_on or ())),
                    ps_json,
                    ax_json,
                    eg_json,
                    pm_json,
                    str(getattr(manifest, "description", "") or "").strip(),
                ),
            )

            for t_name, p_type in _extract_type_edges(manifest):
                cur.execute(
                    "INSERT OR REPLACE INTO carrier_lattice (type_name, parent_type, module_name) VALUES (?, ?, ?)",
                    (t_name, p_type, mod),
                )
                types_written += 1

            for t_name, v_list, vv_str in _extract_type_variances(manifest):
                cur.execute(
                    "INSERT OR REPLACE INTO carrier_variances (type_name, variances_json, variadic_variance, module_name) "
                    "VALUES (?, ?, ?, ?)",
                    (t_name, _compact_json(v_list), vv_str, mod),
                )

            for fk, fobj in (manifest.formats or {}).items():
                fid_s = str(fobj.format_id or fk).strip().lower()
                sp_json = (
                    _compact_json(fobj.schema_probe.model_dump(mode="json"))
                    if fobj.schema_probe is not None
                    else None
                )
                cur.execute(
                    "INSERT OR REPLACE INTO format_ontology "
                    "(format_id, modality, parent_format, extensions_json, mime_types_json, schema_probe_json, description, module_name) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        fid_s,
                        fobj.modality,
                        fobj.parent_format,
                        _compact_json(list(fobj.extensions or ())),
                        _compact_json(list(fobj.mime_types or ())),
                        sp_json,
                        fobj.description,
                        mod,
                    ),
                )

            for uk, uobj in (manifest.units or {}).items():
                sym_s = str(uobj.symbol or uk).strip()
                cur.execute(
                    "INSERT OR REPLACE INTO unit_algebra "
                    "(symbol, dimension, scale_to_base, offset_to_base, aliases_json, description, module_name) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        sym_s,
                        uobj.dimension,
                        float(uobj.scale_to_base),
                        float(uobj.offset_to_base),
                        _compact_json(list(uobj.aliases or ())),
                        uobj.description,
                        mod,
                    ),
                )

            if manifest.typestates is not None:
                for st in manifest.typestates.states:
                    if isinstance(st, str):
                        row_ts = (st, None, None, None, mod)
                    else:
                        props = st.properties or {}
                        row_ts = (
                            st.name,
                            st.parent_state,
                            st.carrier_type,
                            _compact_json(props) if props else None,
                            mod,
                        )
                    cur.execute(
                        "INSERT OR REPLACE INTO typestates "
                        "(state_name, parent_state, carrier_type, properties_json, module_name) "
                        "VALUES (?, ?, ?, ?, ?)",
                        row_ts,
                    )
                    typestates_written += 1

            backend = get_language_backend(manifest.language_spec or fallback_lang_spec)
            for morph in manifest.morphisms:
                tmpl = backend.select_morphism_template(morph)
                if not tmpl or not tmpl.strip():
                    warnings.append(f"{path.name}::{morph.morphism_id}: empty code_template")
                else:
                    ok, err = backend.validate_syntax(tmpl, allow_placeholders=True)
                    if not ok:
                        warnings.append(f"{path.name}::{morph.morphism_id}: {err}")

                morph_payload = morph.model_dump(mode="json")
                if not morph_payload.get("module_name"):
                    morph_payload["module_name"] = mod
                cur.execute(
                    "INSERT OR REPLACE INTO morphisms "
                    "(morphism_id, module_name, docstring, code_template, mutation_type, morphism_json) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        morph.morphism_id,
                        mod,
                        morph.docstring or "",
                        tmpl or "",
                        morph.mutation_type or "pure",
                        _compact_json(morph_payload),
                    ),
                )
                written += 1

        _rebuild_derived_indices(cur, modules_fingerprint=fp_val)
        conn.commit()
    except Exception:
        conn.close()
        if use_atomic:
            for sidecar in (work_path, Path(f"{work_path}-wal"), Path(f"{work_path}-shm")):
                try:
                    if sidecar.exists():
                        sidecar.unlink()
                except OSError:
                    pass
        raise
    else:
        conn.close()

    if use_atomic:
        os.replace(work_path, out_path)
        for sidecar in (Path(f"{work_path}-wal"), Path(f"{work_path}-shm")):
            try:
                if sidecar.exists():
                    sidecar.unlink()
            except OSError:
                pass

    print(
        f"[compile_universe] Schema v{COMPILER_SCHEMA_VERSION}: compiled {written} morphism(s), "
        f"{types_written} carrier edge(s), {typestates_written} typestate(s) from {len(module_files)} file(s) into {out_path}"
    )
    if warnings:
        print(f"[compile_universe] {len(warnings)} template warning(s):", file=sys.stderr)
        for w in warnings[:20]:
            print(f"  WARN {w}", file=sys.stderr)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=f"STRATA Universe Compiler (Schema v{COMPILER_SCHEMA_VERSION})")
    parser.add_argument("--output", type=str, default=DB_PATH)
    parser.add_argument("--modules", nargs="*", default=None)
    parser.add_argument("--dir", "--modules-dir", dest="modules_dir", type=str, default=None, help="Directory containing module JSON files")
    args = parser.parse_args()
    compile_database(output_db=args.output, module_filter=args.modules, modules_dir=args.modules_dir)


if __name__ == "__main__":
    main()
