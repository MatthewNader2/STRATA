"""
src/universe_db.py — Compact SQLite v7 schema, compiler fingerprint, and
CompiledUniverse fast/validated snapshot loader for STRATA.

Schema v7 stores 12 normalized tables (8 core schema tables + 4 precomputed index tables):
  1.  `universe_meta` (including optional single-read `compiled_fast_bundle` JSON)
  2.  `morphisms`
  3.  `carrier_lattice`
  4.  `typestates`
  5.  `module_metadata`
  6.  `carrier_variances`
  7.  `format_ontology`
  8.  `unit_algebra`
  9.  `lattice_closure`
  10. `lattice_lub`
  11. `coercion_paths`
  12. `bm25_index`
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass, field
import hashlib
import json
import logging

logger = logging.getLogger(__name__)
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

try:
    from .schema import (
        AxisAlgebraSpec,
        EffectGrade,
        FormatSpec,
        LanguageSpec,
        MorphismSpec,
        PropertyLawSpec,
        UnitSpec,
        derive_value_class,
        normalize_typestate,
        parse_effect_grade,
    )
except (ImportError, ValueError):
    from schema import (
        AxisAlgebraSpec,
        EffectGrade,
        FormatSpec,
        LanguageSpec,
        MorphismSpec,
        PropertyLawSpec,
        UnitSpec,
        derive_value_class,
        normalize_typestate,
        parse_effect_grade,
    )

COMPILER_SCHEMA_VERSION = "9"

_SLOT_EXACT_DEFAULTS: Dict[str, Any] = {
    "typestate": "any",
    "accepted_states": [],
    "properties": {},
    "property_polymorphic": False,
    "axes": {},
    "invariants": [],
    "value_class": "data",
    "resource_mode": "value",
    "required": True,
    "default_value": None,
    "enum_values": None,
    "description": None,
    "slot_role": None,
    "io_direction": None,
    "module": None,
    "unit": None,
    "qualifier_tags": [],
    "isotropic_scalar_broadcast": False,
    "isotropic_arity": None,
    "mutates_property": None,
    "hole_spec": None,
    "record_fields": None,
}

_SLOT_VIEW_DEFAULTS: Dict[str, Any] = dict(_SLOT_EXACT_DEFAULTS)

_COERCION_SPEC_DEFAULTS: Dict[str, Any] = {
    "is_coercion": False,
    "delta_axes": [],
    "cost_tier": None,
    "lossy": None,
    "requires_intent": False,
    "is_isomorphism": False,
    "inverse_morphism_id": None,
    "notes": None,
}

_MORPHISM_VIEW_DEFAULTS: Dict[str, Any] = {
    "module_name": "",
    "sub_namespace": None,
    "docstring": "",
    "code_template": "",
    "code_templates": {},
    "dependencies": [],
    "domain": {},
    "codomain": {},
    "primary_domain_slot": None,
    "primary_codomain_slot": None,
    "effects": [],
    "ambient_effects": [],
    "effect_rows": [],
    "allowed_effect_rows": None,
    "mutation_type": "pure",
    "coercion_spec": None,
    "polymorphic_propagation": None,
    "is_context_manager": False,
    "inverse_of": None,
    "is_natural_transformation": False,
    "prerequisite_safe": False,
    "requires_explicit_intent": False,
    "row_effect": None,
    "row_key_slots": [],
    "deprecated_replacement": None,
    "is_synthetic_fixture": False,
    "provenance": "compiled_manifest",
}


def _strip_dict_defaults(d: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if k in defaults and v == defaults[k]:
            continue
        out[k] = v
    return out


def compact_morphism_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Elide default-valued keys in a morphism dict for compact JSON snapshot serialization."""
    m = _strip_dict_defaults(d, _MORPHISM_VIEW_DEFAULTS)
    for io_key in ("domain", "codomain"):
        raw_map = m.get(io_key)
        if isinstance(raw_map, dict):
            comp_map: Dict[str, Any] = {}
            for sk, sv in raw_map.items():
                if isinstance(sv, dict):
                    s2 = _strip_dict_defaults(sv, _SLOT_EXACT_DEFAULTS)
                    comp_map[sk] = s2
                else:
                    comp_map[sk] = sv
            m[io_key] = comp_map
    return m


def _to_plain_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _to_plain_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_to_plain_value(v) for v in val]
    return val


def _dump_slot_with_defaults(sv: Dict[str, Any]) -> Dict[str, Any]:
    plain = _to_plain_value(sv)
    for k, dv in _SLOT_EXACT_DEFAULTS.items():
        if k not in plain:
            plain[k] = list(dv) if isinstance(dv, list) else (dict(dv) if isinstance(dv, dict) else dv)
    return plain


class CompiledSlotView(dict):
    """Lightweight dict-subclassed slot view compatible with both `dict` lookups and `SlotSpec` attributes."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        if name in _SLOT_VIEW_DEFAULTS:
            v = _SLOT_VIEW_DEFAULTS[name]
            return dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)
        raise AttributeError(name)

    def canonical_signature(self, default_module: str = "") -> Dict[str, Any]:
        """Return canonical module-namespaced signature dict matching `SlotSpec.canonical_signature`."""
        mod = str(self.get("module") or default_module or "").strip().lower()
        ts = normalize_typestate(self.get("typestate", "any"), mod)
        norm_acc = [
            normalize_typestate(s, mod)
            for s in (self.get("accepted_states") or ())
            if str(s or "").strip()
        ]
        props_raw = self.get("properties")
        props_dump = _to_plain_value(props_raw) if isinstance(props_raw, dict) else {}
        return {
            "carrier": str(self.get("carrier") or "any").strip(),
            "properties": props_dump,
            "property_polymorphic": bool(self.get("property_polymorphic", False)),
            "typestate": ts,
            "accepted_states": norm_acc,
            "invariants": list(self.get("invariants") or ()),
            "resource_mode": self.get("resource_mode", "value"),
            "value_class": self.get("value_class") or derive_value_class(self),
            "module": mod,
            "unit": self.get("unit"),
            "axes": _to_plain_value(self.get("axes")) if isinstance(self.get("axes"), dict) else {},
            "qualifier_tags": list(self.get("qualifier_tags") or ()),
            "isotropic_arity": self.get("isotropic_arity"),
            "mutates_property": self.get("mutates_property"),
            "hole_spec": dict(self["hole_spec"]) if isinstance(self.get("hole_spec"), dict) else None,
            "record_fields": dict(self["record_fields"]) if isinstance(self.get("record_fields"), dict) else None,
        }

    def model_dump(self, **kwargs: Any) -> Dict[str, Any]:
        if "carrier" in self:
            return _dump_slot_with_defaults(self)
        return _to_plain_value(self)


class CompiledMorphismView(dict):
    """Lightweight dict-subclassed morphism view preserving `MorphismSpec` API at C-dict speed."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if name in self:
            val = self[name]
            if name in ("domain", "codomain") and isinstance(val, dict):
                for sk, sv in val.items():
                    if isinstance(sv, dict) and not isinstance(sv, CompiledSlotView):
                        val[sk] = CompiledSlotView(sv)
                return val
            if name in ("coercion_spec", "polymorphic_propagation") and isinstance(val, dict) and not isinstance(val, CompiledSlotView):
                wrapped = CompiledSlotView(val)
                self[name] = wrapped
                return wrapped
            if name in ("ambient_effects", "effects") and isinstance(val, list):
                for idx, item in enumerate(val):
                    if isinstance(item, dict) and not isinstance(item, CompiledSlotView):
                        val[idx] = CompiledSlotView(item)
                return val
            return val
        if name in _MORPHISM_VIEW_DEFAULTS:
            return _MORPHISM_VIEW_DEFAULTS[name]
        raise AttributeError(name)

    @property
    def primary_input(self) -> Optional[CompiledSlotView]:
        dom = self.domain
        if not dom:
            return None
        pds = self.get("primary_domain_slot")
        if pds and pds in dom:
            return dom[pds]
        required = [s for s in dom.values() if getattr(s, "required", True)]
        if required:
            data_slots = [s for s in required if getattr(s, "value_class", "data") == "data"]
            return data_slots[0] if data_slots else required[0]
        return next(iter(dom.values()))

    @property
    def primary_output(self) -> Optional[CompiledSlotView]:
        cod = self.codomain
        if not cod:
            return None
        pcs = self.get("primary_codomain_slot")
        if pcs and pcs in cod:
            return cod[pcs]
        return next(iter(cod.values()))

    def model_dump(self, **kwargs: Any) -> Dict[str, Any]:
        plain = _to_plain_value(self)
        for k, dv in _MORPHISM_VIEW_DEFAULTS.items():
            if k not in plain:
                plain[k] = list(dv) if isinstance(dv, list) else (dict(dv) if isinstance(dv, dict) else dv)
        for io_key in ("domain", "codomain"):
            if isinstance(plain.get(io_key), dict):
                plain[io_key] = {
                    sk: _dump_slot_with_defaults(sv) if isinstance(sv, dict) else sv
                    for sk, sv in plain[io_key].items()
                }
        if isinstance(plain.get("coercion_spec"), dict):
            cs_d = dict(plain["coercion_spec"])
            for ck, cdv in _COERCION_SPEC_DEFAULTS.items():
                if ck not in cs_d:
                    cs_d[ck] = list(cdv) if isinstance(cdv, list) else cdv
            plain["coercion_spec"] = cs_d
        return plain

    def model_copy(self, *, deep: bool = False, update: Optional[Dict[str, Any]] = None) -> "CompiledMorphismView":
        d = copy.deepcopy(_to_plain_value(self)) if deep else dict(self)
        if update:
            d.update(update)
        return CompiledMorphismView(d)


def init_sqlite_db(db_path: Path, clean: bool = False) -> None:
    """Initialize compacted schema v7 (12 tables), recreating automatically on schema mismatch."""
    if clean and db_path.exists():
        os.remove(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA mmap_size = 67108864;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        cur = conn.cursor()

        existing_tables = {
            row[0]
            for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        expected_tables = {
            "universe_meta",
            "morphisms",
            "carrier_lattice",
            "typestates",
            "module_metadata",
            "carrier_variances",
            "format_ontology",
            "unit_algebra",
            "lattice_closure",
            "lattice_lub",
            "coercion_paths",
            "bm25_index",
        }
        needs_reset = bool(existing_tables) and not expected_tables.issubset(existing_tables)
        if not needs_reset and "morphisms" in existing_tables:
            m_cols = {row[1] for row in cur.execute("PRAGMA table_info(morphisms)").fetchall()}
            if "morphism_json" not in m_cols:
                needs_reset = True
        if not needs_reset and "module_metadata" in existing_tables:
            mm_cols = {row[1] for row in cur.execute("PRAGMA table_info(module_metadata)").fetchall()}
            if "aliases_json" not in mm_cols or "depends_on_json" not in mm_cols or "description" not in mm_cols:
                needs_reset = True

        if needs_reset:
            for tbl in (
                "morphisms",
                "carrier_lattice",
                "typestates",
                "module_metadata",
                "carrier_variances",
                "format_ontology",
                "unit_algebra",
                "lattice_closure",
                "lattice_lub",
                "coercion_paths",
                "bm25_index",
                "universe_meta",
                "nodes",
                "types",
                "domain_metadata",
                "_compilation_meta",
                "aliases",
                "artifact_readers",
                "structural_metadata",
            ):
                cur.execute(f"DROP TABLE IF EXISTS {tbl}")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS universe_meta (
                key       TEXT PRIMARY KEY,
                value     TEXT,
                timestamp REAL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS morphisms (
                morphism_id   TEXT PRIMARY KEY,
                module_name   TEXT NOT NULL,
                docstring     TEXT NOT NULL DEFAULT '',
                code_template TEXT NOT NULL DEFAULT '',
                mutation_type TEXT NOT NULL DEFAULT 'pure',
                morphism_json TEXT NOT NULL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_morphisms_module ON morphisms(module_name)")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS carrier_lattice (
                type_name   TEXT NOT NULL,
                parent_type TEXT NOT NULL,
                module_name TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (type_name, parent_type)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS typestates (
                state_name      TEXT NOT NULL,
                parent_state    TEXT,
                carrier_type    TEXT,
                properties_json TEXT,
                module_name     TEXT NOT NULL,
                PRIMARY KEY (state_name, module_name)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS module_metadata (
                module_name          TEXT PRIMARY KEY,
                version              TEXT NOT NULL DEFAULT '0.1.0-alpha',
                is_core              INTEGER NOT NULL DEFAULT 0,
                imports_json         TEXT NOT NULL DEFAULT '[]',
                top_types_json       TEXT NOT NULL DEFAULT '[]',
                runtime_setup_json   TEXT,
                language_spec_json   TEXT,
                aliases_json         TEXT NOT NULL DEFAULT '[]',
                trait_instances_json TEXT NOT NULL DEFAULT '[]',
                depends_on_json      TEXT NOT NULL DEFAULT '[]',
                property_schema_json TEXT NOT NULL DEFAULT '{}',
                axis_schema_json     TEXT NOT NULL DEFAULT '{}',
                effect_grades_json   TEXT NOT NULL DEFAULT '{}',
                pure_methods_json    TEXT NOT NULL DEFAULT '[]',
                description          TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS carrier_variances (
                type_name         TEXT PRIMARY KEY,
                variances_json    TEXT NOT NULL DEFAULT '[]',
                variadic_variance TEXT,
                module_name       TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS format_ontology (
                format_id       TEXT PRIMARY KEY,
                modality        TEXT NOT NULL,
                parent_format   TEXT,
                extensions_json TEXT NOT NULL DEFAULT '[]',
                mime_types_json   TEXT NOT NULL DEFAULT '[]',
                schema_probe_json TEXT,
                description       TEXT,
                module_name       TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS unit_algebra (
                symbol         TEXT PRIMARY KEY,
                dimension      TEXT NOT NULL,
                scale_to_base  REAL NOT NULL DEFAULT 1.0,
                offset_to_base REAL NOT NULL DEFAULT 0.0,
                aliases_json   TEXT NOT NULL DEFAULT '[]',
                description    TEXT,
                module_name    TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS lattice_closure (
                kind           TEXT NOT NULL,
                node_name      TEXT NOT NULL,
                ancestors_json TEXT NOT NULL,
                PRIMARY KEY (kind, node_name)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS lattice_lub (
                type_a   TEXT NOT NULL,
                type_b   TEXT NOT NULL,
                lub_type TEXT NOT NULL,
                PRIMARY KEY (type_a, type_b)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS coercion_paths (
                src_key     TEXT NOT NULL,
                dst_key     TEXT NOT NULL,
                allow_lossy INTEGER NOT NULL,
                paths_json  TEXT NOT NULL,
                PRIMARY KEY (src_key, dst_key, allow_lossy)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS bm25_index (
                morphism_id TEXT PRIMARY KEY,
                doc_text    TEXT NOT NULL,
                doc_sha256  TEXT NOT NULL,
                doc_len     INTEGER NOT NULL,
                tf_json     TEXT NOT NULL
            )
        """)
        conn.commit()


def compute_modules_fingerprint(modules_dir: Union[str, Path] = "modules") -> str:
    """Compute a fast SHA-256 fingerprint over all module JSON manifests in the directory."""
    md = Path(modules_dir)
    if not md.exists():
        return "MISSING"
    try:
        entries = sorted(
            [e for e in os.scandir(md) if e.is_file() and e.name.endswith(".json")],
            key=lambda x: x.name,
        )
    except OSError:
        return "MISSING"

    if not entries:
        return "EMPTY"

    h = hashlib.sha256()
    h.update(f"compiler:{COMPILER_SCHEMA_VERSION}".encode("utf-8"))
    for entry in entries:
        h.update(entry.name.encode("utf-8"))
        try:
            stat = entry.stat()
            h.update(f":{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
        except OSError:
            pass
    return h.hexdigest()


def get_stored_meta(db_path: Union[str, Path], key: str) -> Optional[str]:
    """Read one value from `universe_meta` (None when absent)."""
    target = Path(db_path)
    if not target.exists():
        return None
    try:
        with contextlib.closing(sqlite3.connect(str(target))) as conn:
            conn.execute("PRAGMA mmap_size = 67108864;")
            row = conn.execute("SELECT value FROM universe_meta WHERE key = ?", (key,)).fetchone()
            return row[0] if row else None
    except Exception:
        return None


def get_stored_fingerprint(db_path: Union[str, Path]) -> Optional[str]:
    """Retrieve the module compilation fingerprint recorded in the compiled universe DB."""
    return get_stored_meta(db_path, "modules_fingerprint")


def record_modules_fingerprint(db_path: Union[str, Path], fingerprint: str) -> None:
    """Record module compilation fingerprint and schema version in `universe_meta`."""
    try:
        with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            cur = conn.cursor()
            cur.execute("CREATE TABLE IF NOT EXISTS universe_meta (key TEXT PRIMARY KEY, value TEXT, timestamp REAL)")
            now = time.time()
            cur.execute(
                "INSERT OR REPLACE INTO universe_meta (key, value, timestamp) VALUES ('modules_fingerprint', ?, ?)",
                (fingerprint, now),
            )
            cur.execute(
                "INSERT OR REPLACE INTO universe_meta (key, value, timestamp) VALUES ('compiler_schema', ?, ?)",
                (COMPILER_SCHEMA_VERSION, now),
            )
            conn.commit()
    except (sqlite3.Error, OSError) as exc:
        logger.debug("[UNIVERSE_DB] Failed to record modules fingerprint in '%s': %s", db_path, exc)


def ensure_universe_compiled(modules_dir: Union[str, Path] = "modules", db_path: Union[str, Path] = "modules/universe.db") -> bool:
    """Ensure target universe database is up-to-date with module manifests."""
    modules_path = Path(modules_dir)
    target_db = Path(db_path)

    schema_ver_db: Optional[str] = None
    stored_fp: Optional[str] = None
    if target_db.exists():
        try:
            with contextlib.closing(sqlite3.connect(str(target_db))) as conn:
                conn.execute("PRAGMA mmap_size = 67108864;")
                rows = conn.execute(
                    "SELECT key, value FROM universe_meta WHERE key IN ('compiler_schema', 'modules_fingerprint')"
                ).fetchall()
                meta_map = {str(r[0]): r[1] for r in rows}
                schema_ver_db = meta_map.get("compiler_schema")
                stored_fp = meta_map.get("modules_fingerprint")
        except Exception:
            schema_ver_db = None
            stored_fp = None

    schema_current = schema_ver_db == COMPILER_SCHEMA_VERSION

    if target_db.exists() and schema_current:
        try:
            db_mtime = target_db.stat().st_mtime_ns
            dir_mtime = modules_path.stat().st_mtime_ns
            if db_mtime >= dir_mtime and stored_fp is not None:
                entries = [e for e in os.scandir(modules_path) if e.is_file() and e.name.endswith(".json")]
                if not entries and stored_fp == "EMPTY":
                    return False
                if entries and all(e.stat().st_mtime_ns <= db_mtime for e in entries):
                    return False
        except OSError:
            pass

    current_fp = compute_modules_fingerprint(modules_path)

    if target_db.exists() and schema_current and stored_fp is not None and stored_fp == current_fp:
        return False

    tmp_db = target_db.with_name(f".{target_db.name}.tmp.{os.getpid()}")
    try:
        if current_fp == "EMPTY":
            init_sqlite_db(tmp_db, clean=True)
            record_modules_fingerprint(tmp_db, current_fp)
            os.replace(tmp_db, target_db)
            return True

        print(f"[*] Module manifest update detected in '{modules_path}'. Auto-compiling universe database '{target_db}'...")
        root_dir = str(Path(__file__).resolve().parent.parent)
        try:
            from tools.compile_universe import compile_database
        except ImportError:
            if root_dir not in sys.path:
                sys.path.insert(0, root_dir)
            from tools.compile_universe import compile_database

        init_sqlite_db(tmp_db, clean=True)
        written = compile_database(output_db=str(tmp_db), module_filter=None, modules_dir=str(modules_path))
        record_modules_fingerprint(tmp_db, current_fp)
        with contextlib.closing(sqlite3.connect(str(tmp_db))) as _ckpt_conn:
            _ckpt_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        target_db.parent.mkdir(parents=True, exist_ok=True)
        for _old_sc in (Path(f"{target_db}-wal"), Path(f"{target_db}-shm")):
            try:
                if _old_sc.exists():
                    _old_sc.unlink()
            except OSError:
                pass
        os.replace(tmp_db, target_db)
        print(f"[*] Compilation Complete: {written} total verified morphisms compiled into '{target_db}'.")
        return True
    finally:
        for sidecar in (tmp_db, Path(f"{tmp_db}-wal"), Path(f"{tmp_db}-shm")):
            try:
                if sidecar.exists():
                    sidecar.unlink()
            except OSError:
                pass


@dataclass
class CompiledUniverse:
    """Compiled universe snapshot loaded from schema v7 storage (with optional precomputed indices)."""

    morphisms: List[Union[MorphismSpec, CompiledMorphismView]] = field(default_factory=list)
    type_parents: Dict[str, Set[str]] = field(default_factory=dict)
    state_parents: Dict[str, Set[str]] = field(default_factory=dict)
    top_types: List[str] = field(default_factory=list)
    type_variances: Dict[str, List[str]] = field(default_factory=dict)
    variadic_variances: Dict[str, str] = field(default_factory=dict)
    formats: Dict[str, FormatSpec] = field(default_factory=dict)
    units: Dict[str, UnitSpec] = field(default_factory=dict)
    module_imports: Dict[str, List[str]] = field(default_factory=dict)
    module_depends_on: Dict[str, List[str]] = field(default_factory=dict)
    module_aliases: Dict[str, List[str]] = field(default_factory=dict)
    property_schema: Dict[str, PropertyLawSpec] = field(default_factory=dict)
    axis_schema: Dict[str, AxisAlgebraSpec] = field(default_factory=dict)
    effect_grades: Dict[str, EffectGrade] = field(default_factory=dict)
    pure_methods_by_module: Dict[str, List[str]] = field(default_factory=dict)
    module_descriptions: Dict[str, str] = field(default_factory=dict)
    module_volume_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    trait_instances: List[Dict[str, Any]] = field(default_factory=list)
    core_modules: Set[str] = field(default_factory=set)
    module_runtime_setups: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    language_spec: Optional[LanguageSpec] = None
    schema_version: str = COMPILER_SCHEMA_VERSION
    modules_fingerprint: Optional[str] = None
    precomputed_type_ancestors: Dict[str, Dict[str, int]] = field(default_factory=dict)
    precomputed_state_ancestors: Dict[str, Dict[str, int]] = field(default_factory=dict)
    precomputed_type_lubs: Dict[Tuple[str, str], str] = field(default_factory=dict)
    precomputed_coercion_paths: Dict[Tuple[str, str, bool], List[Tuple[str, ...]]] = field(default_factory=dict)
    precomputed_bm25: Optional[Dict[str, Any]] = None

    @property
    def loaded_morphisms(self) -> Dict[str, Union[MorphismSpec, CompiledMorphismView]]:
        return {m.morphism_id: m for m in self.morphisms if getattr(m, "morphism_id", None)}


def _load_json_safe(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _universe_from_fast_bundle(
    bundle: Dict[str, Any],
    *,
    schema_version: str,
    modules_fingerprint: Optional[str],
) -> CompiledUniverse:
    morphisms = [CompiledMorphismView(d) for d in (bundle.get("morphisms") or ())]
    type_parents = {
        str(k): set(v)
        for k, v in (bundle.get("type_parents") or {}).items()
        if isinstance(v, list)
    }
    state_parents = {
        str(k): set(v)
        for k, v in (bundle.get("state_parents") or {}).items()
        if isinstance(v, list)
    }
    formats = {
        str(fk): FormatSpec(**fobj)
        for fk, fobj in (bundle.get("formats") or {}).items()
        if isinstance(fobj, dict)
    }
    units = {
        str(uk): UnitSpec(**uobj)
        for uk, uobj in (bundle.get("units") or {}).items()
        if isinstance(uobj, dict)
    }
    ls_raw = bundle.get("language_spec")
    language_spec = LanguageSpec(**ls_raw) if isinstance(ls_raw, dict) else None
    pre_lubs: Dict[Tuple[str, str], str] = {}
    for row in (bundle.get("precomputed_type_lubs") or ()):
        if isinstance(row, list) and len(row) == 3:
            pre_lubs[(str(row[0]), str(row[1]))] = str(row[2])
    pre_coercions: Dict[Tuple[str, str, bool], List[Tuple[str, ...]]] = {}
    for row in (bundle.get("precomputed_coercion_paths") or ()):
        if isinstance(row, list) and len(row) == 4:
            key = (str(row[0]), str(row[1]), bool(row[2]))
            pre_coercions[key] = [tuple(str(m) for m in ch) for ch in (row[3] or ())]

    raw_bm = bundle.get("precomputed_bm25")
    pre_bm25: Optional[Dict[str, Any]] = None
    if isinstance(raw_bm, dict):
        if "tfs_by_id" in raw_bm:
            pre_bm25 = raw_bm
        elif "t" in raw_bm and "l" in raw_bm and "d" in raw_bm:
            mids = [m.morphism_id for m in morphisms]
            pre_bm25 = {
                "docs_by_id": dict(zip(mids, raw_bm["d"])),
                "tfs_by_id": dict(zip(mids, raw_bm["t"])),
                "lens_by_id": dict(zip(mids, raw_bm["l"])),
                "idf": raw_bm.get("i") or {},
                "df": dict(raw_bm.get("f") or {}),
                "avg_dl": raw_bm.get("a") or 1.0,
                "oov_idf": raw_bm.get("o") or 1.0,
            }

    prop_schema = {
        str(pk).strip().lower(): PropertyLawSpec(**pobj)
        for pk, pobj in (bundle.get("property_schema") or {}).items()
        if str(pk).strip() and isinstance(pobj, dict)
    }
    ax_schema = {
        str(ak).strip().lower(): AxisAlgebraSpec(**aobj)
        for ak, aobj in (bundle.get("axis_schema") or {}).items()
        if str(ak).strip() and isinstance(aobj, dict)
    }
    eff_grades: Dict[str, EffectGrade] = {}
    for ek, ev in (bundle.get("effect_grades") or {}).items():
        ek_l = str(ek or "").strip().lower()
        pg = parse_effect_grade(ev)
        if ek_l and pg is not None:
            eff_grades[ek_l] = pg

    return CompiledUniverse(
        morphisms=morphisms,
        type_parents=type_parents,
        state_parents=state_parents,
        top_types=list(bundle.get("top_types") or ()),
        type_variances=dict(bundle.get("type_variances") or {}),
        variadic_variances=dict(bundle.get("variadic_variances") or {}),
        formats=formats,
        units=units,
        module_imports=dict(bundle.get("module_imports") or {}),
        module_depends_on=dict(bundle.get("module_depends_on") or {}),
        module_aliases=dict(bundle.get("module_aliases") or {}),
        property_schema=prop_schema,
        axis_schema=ax_schema,
        effect_grades=eff_grades,
        pure_methods_by_module=dict(bundle.get("pure_methods_by_module") or {}),
        module_volume_metrics=dict(bundle.get("module_volume_metrics") or {}),
        trait_instances=list(bundle.get("trait_instances") or ()),
        core_modules=set(bundle.get("core_modules") or ()),
        module_runtime_setups=dict(bundle.get("module_runtime_setups") or {}),
        language_spec=language_spec,
        schema_version=schema_version,
        modules_fingerprint=modules_fingerprint or bundle.get("modules_fingerprint"),
        precomputed_type_ancestors=dict(bundle.get("precomputed_type_ancestors") or {}),
        precomputed_state_ancestors=dict(bundle.get("precomputed_state_ancestors") or {}),
        precomputed_type_lubs=pre_lubs,
        precomputed_coercion_paths=pre_coercions,
        precomputed_bm25=pre_bm25,
    )


def load_compiled_universe(db_path: Union[str, Path], *, validate: bool = False) -> CompiledUniverse:
    """
    Load compiled universe snapshot from SQLite v7 storage.

    Fast path (`validate=False`) reads the precomputed JSON snapshot into lightweight
    `CompiledMorphismView` objects + precomputed closure/LUB/coercion/BM25 indices.
    Validation path (`validate=True`) reads all 12 normalized relational tables directly
    and validates every `MorphismSpec`.
    """
    target = Path(db_path)
    if not target.exists():
        raise FileNotFoundError(f"Compiled universe database not found: {target}")

    schema_version = COMPILER_SCHEMA_VERSION
    modules_fingerprint: Optional[str] = None
    meta_map: Dict[str, str] = {}

    with contextlib.closing(sqlite3.connect(str(target))) as conn:
        conn.execute("PRAGMA mmap_size = 67108864;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        cur = conn.cursor()

        if not validate:
            try:
                for k, v in cur.execute(
                    "SELECT key, value FROM universe_meta "
                    "WHERE key IN ('compiler_schema', 'modules_fingerprint', 'compiled_fast_bundle', 'module_volume_metrics')"
                ).fetchall():
                    if k is not None and v is not None:
                        meta_map[str(k)] = str(v)
                if "compiler_schema" in meta_map:
                    schema_version = meta_map["compiler_schema"]
                if "modules_fingerprint" in meta_map:
                    modules_fingerprint = meta_map["modules_fingerprint"]
                if schema_version == COMPILER_SCHEMA_VERSION and "compiled_fast_bundle" in meta_map:
                    bundle = json.loads(meta_map["compiled_fast_bundle"])
                    if isinstance(bundle, dict) and isinstance(bundle.get("morphisms"), list):
                        return _universe_from_fast_bundle(
                            bundle,
                            schema_version=schema_version,
                            modules_fingerprint=modules_fingerprint,
                        )
            except Exception:
                meta_map.clear()

        tables = {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        if "universe_meta" in tables:
            for k, v in cur.execute("SELECT key, value FROM universe_meta").fetchall():
                if k is not None and v is not None:
                    meta_map[str(k)] = str(v)
            if "compiler_schema" in meta_map:
                schema_version = meta_map["compiler_schema"]
            if "modules_fingerprint" in meta_map:
                modules_fingerprint = meta_map["modules_fingerprint"]

        morphisms: List[Union[MorphismSpec, CompiledMorphismView]] = []
        type_parents: Dict[str, Set[str]] = {}
        state_parents: Dict[str, Set[str]] = {}
        top_types: List[str] = []
        type_variances: Dict[str, List[str]] = {}
        variadic_variances: Dict[str, str] = {}
        formats: Dict[str, FormatSpec] = {}
        units: Dict[str, UnitSpec] = {}
        module_imports: Dict[str, List[str]] = {}
        module_depends_on: Dict[str, List[str]] = {}
        module_aliases: Dict[str, List[str]] = {}
        property_schema: Dict[str, PropertyLawSpec] = {}
        axis_schema: Dict[str, AxisAlgebraSpec] = {}
        effect_grades: Dict[str, EffectGrade] = {}
        trait_instances: List[Dict[str, Any]] = []
        core_modules: Set[str] = set()
        module_runtime_setups: Dict[str, Dict[str, Any]] = {}
        language_spec: Optional[LanguageSpec] = None
        pre_type_ancs: Dict[str, Dict[str, int]] = {}
        pre_state_ancs: Dict[str, Dict[str, int]] = {}
        pre_lubs: Dict[Tuple[str, str], str] = {}
        pre_coercions: Dict[Tuple[str, str, bool], List[Tuple[str, ...]]] = {}
        pre_bm25: Optional[Dict[str, Any]] = None

        _loads = json.loads

        if "morphisms" in tables:
            for mid, mod_name, morph_json in cur.execute(
                "SELECT morphism_id, module_name, morphism_json FROM morphisms ORDER BY morphism_id"
            ).fetchall():
                morph_dict = _load_json_safe(morph_json, None)
                if not isinstance(morph_dict, dict):
                    continue
                if mid and not morph_dict.get("morphism_id"):
                    morph_dict["morphism_id"] = mid
                mod_l = str(mod_name or "").strip().lower()
                if mod_l and not morph_dict.get("module_name"):
                    morph_dict["module_name"] = mod_l
                morphisms.append(MorphismSpec(**morph_dict))

        if "carrier_lattice" in tables:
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

        if "typestates" in tables:
            for s_name, s_parent, s_mod in cur.execute(
                "SELECT state_name, parent_state, module_name FROM typestates"
            ).fetchall():
                mod_l = str(s_mod or "").strip().lower()
                sn = normalize_typestate(str(s_name or ""), mod_l)
                sp = normalize_typestate(str(s_parent or ""), mod_l)
                if sn != "any" and sp != "any":
                    state_parents.setdefault(sn, set()).add(sp)

        if "carrier_variances" in tables:
            for t_name, var_json, vv in cur.execute(
                "SELECT type_name, variances_json, variadic_variance FROM carrier_variances"
            ).fetchall():
                t_l = str(t_name or "").strip().lower()
                if not t_l:
                    continue
                v_list = _load_json_safe(var_json, [])
                if isinstance(v_list, list) and v_list:
                    type_variances[t_l] = [str(x).strip() for x in v_list]
                if vv is not None and str(vv).strip():
                    variadic_variances[t_l] = str(vv).strip()

        if "format_ontology" in tables:
            fo_cols = {row[1] for row in cur.execute("PRAGMA table_info(format_ontology)").fetchall()}
            sp_expr = "schema_probe_json" if "schema_probe_json" in fo_cols else "NULL"
            for fid, modality, parent_fmt, exts_json, mime_json, sp_json, desc in cur.execute(
                f"SELECT format_id, modality, parent_format, extensions_json, mime_types_json, {sp_expr}, description FROM format_ontology"
            ).fetchall():
                fid_s = str(fid or "").strip()
                if not fid_s:
                    continue
                sp_raw = _load_json_safe(sp_json, None) if sp_json else None
                formats[fid_s.lower()] = FormatSpec(
                    format_id=fid_s,
                    modality=str(modality or "any"),
                    parent_format=str(parent_fmt) if parent_fmt else None,
                    extensions=list(_load_json_safe(exts_json, []) or ()),
                    mime_types=list(_load_json_safe(mime_json, []) or ()),
                    schema_probe=sp_raw if isinstance(sp_raw, dict) else None,
                    description=str(desc) if desc is not None else None,
                )

        if "unit_algebra" in tables:
            for sym, dim, sc, off, al_json, desc in cur.execute(
                "SELECT symbol, dimension, scale_to_base, offset_to_base, aliases_json, description FROM unit_algebra"
            ).fetchall():
                sym_s = str(sym or "").strip()
                if not sym_s:
                    continue
                units[sym_s] = UnitSpec(
                    symbol=sym_s,
                    dimension=str(dim or ""),
                    scale_to_base=float(sc),
                    offset_to_base=float(off),
                    aliases=list(_load_json_safe(al_json, []) or ()),
                    description=str(desc) if desc is not None else None,
                )

        if "module_metadata" in tables:
            mm_cols = {row[1] for row in cur.execute("PRAGMA table_info(module_metadata)").fetchall()}
            has_aliases_col = "aliases_json" in mm_cols
            has_traits_col = "trait_instances_json" in mm_cols
            has_deps_col = "depends_on_json" in mm_cols
            has_ps_col = "property_schema_json" in mm_cols
            has_ax_col = "axis_schema_json" in mm_cols
            has_eg_col = "effect_grades_json" in mm_cols
            has_pm_col = "pure_methods_json" in mm_cols
            has_desc_col = "description" in mm_cols
            aliases_expr = "aliases_json" if has_aliases_col else "'[]'"
            traits_expr = "trait_instances_json" if has_traits_col else "'[]'"
            deps_expr = "depends_on_json" if has_deps_col else "'[]'"
            ps_expr = "property_schema_json" if has_ps_col else "'{}'"
            ax_expr = "axis_schema_json" if has_ax_col else "'{}'"
            eg_expr = "effect_grades_json" if has_eg_col else "'{}'"
            pm_expr = "pure_methods_json" if has_pm_col else "'[]'"
            desc_expr = "description" if has_desc_col else "''"
            mm_sql = (
                f"SELECT module_name, is_core, imports_json, top_types_json, runtime_setup_json, language_spec_json, "
                f"{aliases_expr}, {traits_expr}, {deps_expr}, {ps_expr}, {ax_expr}, {eg_expr}, {pm_expr}, {desc_expr} "
                "FROM module_metadata ORDER BY is_core DESC, module_name ASC"
            )
            pure_methods_by_module: Dict[str, List[str]] = {}
            module_descriptions: Dict[str, str] = {}
            for mod_name, is_core_val, imp_json, top_json, rs_json, ls_json, aliases_json, traits_json, deps_json, ps_json, ax_json, eg_json, pm_json, desc_val in cur.execute(mm_sql).fetchall():
                mod_l = str(mod_name or "").strip().lower()
                if not mod_l:
                    continue
                if desc_val:
                    module_descriptions[mod_l] = str(desc_val).strip()
                if bool(is_core_val):
                    core_modules.add(mod_l)
                imps = _load_json_safe(imp_json, [])
                if isinstance(imps, list):
                    module_imports[mod_l] = [str(x).strip().lower() for x in imps if str(x).strip()]
                deps_l = _load_json_safe(deps_json, [])
                if isinstance(deps_l, list):
                    module_depends_on[mod_l] = [str(x).strip().lower() for x in deps_l if str(x).strip()]
                als = _load_json_safe(aliases_json, [])
                if isinstance(als, list):
                    module_aliases[mod_l] = [str(x).strip().lower() for x in als if str(x).strip()]
                ps_dict = _load_json_safe(ps_json, {})
                if isinstance(ps_dict, dict):
                    for pk, pobj in ps_dict.items():
                        pk_l = str(pk or "").strip().lower()
                        if pk_l and isinstance(pobj, dict):
                            property_schema[pk_l] = PropertyLawSpec(**pobj)
                ax_dict = _load_json_safe(ax_json, {})
                if isinstance(ax_dict, dict):
                    for ak, aobj in ax_dict.items():
                        ak_l = str(ak or "").strip().lower()
                        if ak_l and isinstance(aobj, dict):
                            axis_schema[ak_l] = AxisAlgebraSpec(**aobj)
                eg_dict = _load_json_safe(eg_json, {})
                if isinstance(eg_dict, dict):
                    for ek, ev in eg_dict.items():
                        ek_l = str(ek or "").strip().lower()
                        pg = parse_effect_grade(ev)
                        if ek_l and pg is not None:
                            effect_grades[ek_l] = pg
                pm_list = _load_json_safe(pm_json, [])
                if isinstance(pm_list, list) and pm_list:
                    pure_methods_by_module[mod_l] = [str(x).strip() for x in pm_list if str(x).strip()]
                t_insts = _load_json_safe(traits_json, [])
                if isinstance(t_insts, list):
                    for ti in t_insts:
                        if isinstance(ti, dict) and str(ti.get("carrier") or "").strip() and str(ti.get("trait") or "").strip():
                            trait_instances.append({
                                "carrier": str(ti["carrier"]).strip(),
                                "trait": str(ti["trait"]).strip(),
                                "module_hint": None if bool(is_core_val) else mod_l,
                                "priority": int(ti.get("priority", 10)),
                            })
                tts = _load_json_safe(top_json, [])
                if isinstance(tts, list):
                    for tt in tts:
                        tt_l = str(tt or "").strip().lower()
                        if tt_l and tt_l not in top_types:
                            top_types.append(tt_l)
                rs = _load_json_safe(rs_json, None)
                if isinstance(rs, dict):
                    module_runtime_setups[mod_l] = rs
                if language_spec is None and ls_json:
                    ls = _load_json_safe(ls_json, None)
                    if isinstance(ls, dict):
                        language_spec = LanguageSpec(**ls)

        if "lattice_closure" in tables:
            for kind_s, node_s, anc_json in cur.execute(
                "SELECT kind, node_name, ancestors_json FROM lattice_closure"
            ).fetchall():
                anc_d = _load_json_safe(anc_json, None)
                if not isinstance(anc_d, dict):
                    continue
                if kind_s == "type":
                    pre_type_ancs[str(node_s)] = {str(k): int(v) for k, v in anc_d.items()}
                elif kind_s == "state":
                    pre_state_ancs[str(node_s)] = {str(k): int(v) for k, v in anc_d.items()}

        if "lattice_lub" in tables:
            for ta, tb, lub_t in cur.execute("SELECT type_a, type_b, lub_type FROM lattice_lub").fetchall():
                if ta and tb and lub_t:
                    pre_lubs[(str(ta), str(tb))] = str(lub_t)

        if "coercion_paths" in tables:
            for sk, dk, al_i, pj in cur.execute(
                "SELECT src_key, dst_key, allow_lossy, paths_json FROM coercion_paths"
            ).fetchall():
                chains_raw = _load_json_safe(pj, None)
                if isinstance(chains_raw, list):
                    pre_coercions[(str(sk), str(dk), bool(al_i))] = [
                        tuple(str(m) for m in ch) for ch in chains_raw
                    ]

        if "bm25_index" in tables and "bm25_idf_json" in meta_map:
            docs_by_id: Dict[str, str] = {}
            tfs_by_id: Dict[str, Dict[str, int]] = {}
            lens_by_id: Dict[str, int] = {}
            doc_sha_by_id: Dict[str, str] = {}
            for b_mid, b_doc, b_sha, b_len, b_tf_json in cur.execute(
                "SELECT morphism_id, doc_text, doc_sha256, doc_len, tf_json FROM bm25_index"
            ).fetchall():
                mid_s = str(b_mid)
                docs_by_id[mid_s] = str(b_doc)
                doc_sha_by_id[mid_s] = str(b_sha)
                lens_by_id[mid_s] = int(b_len)
                tfs_by_id[mid_s] = _loads(b_tf_json)
            pre_bm25 = {
                "docs_by_id": docs_by_id,
                "doc_sha256_by_id": doc_sha_by_id,
                "lens_by_id": lens_by_id,
                "tfs_by_id": tfs_by_id,
                "idf": _load_json_safe(meta_map.get("bm25_idf_json"), {}),
                "df": _load_json_safe(meta_map.get("bm25_df_json"), {}),
                "avg_dl": float(meta_map.get("bm25_avg_dl") or 1.0),
                "oov_idf": float(meta_map.get("bm25_oov_idf") or 1.0),
            }

    return CompiledUniverse(
        morphisms=morphisms,
        type_parents=type_parents,
        state_parents=state_parents,
        top_types=top_types,
        type_variances=type_variances,
        variadic_variances=variadic_variances,
        formats=formats,
        units=units,
        module_imports=module_imports,
        module_depends_on=module_depends_on,
        module_aliases=module_aliases,
        property_schema=property_schema,
        axis_schema=axis_schema,
        effect_grades=effect_grades,
        pure_methods_by_module=pure_methods_by_module if "module_metadata" in tables else {},
        module_descriptions=module_descriptions if "module_metadata" in tables else {},
        module_volume_metrics=_load_json_safe(meta_map.get("module_volume_metrics"), {}),
        trait_instances=trait_instances,
        core_modules=core_modules,
        module_runtime_setups=module_runtime_setups,
        language_spec=language_spec,
        schema_version=schema_version,
        modules_fingerprint=modules_fingerprint,
        precomputed_type_ancestors=pre_type_ancs,
        precomputed_state_ancestors=pre_state_ancs,
        precomputed_type_lubs=pre_lubs,
        precomputed_coercion_paths=pre_coercions,
        precomputed_bm25=pre_bm25,
    )


__all__ = [
    "COMPILER_SCHEMA_VERSION",
    "CompiledSlotView",
    "CompiledMorphismView",
    "CompiledUniverse",
    "compute_modules_fingerprint",
    "ensure_universe_compiled",
    "get_stored_fingerprint",
    "get_stored_meta",
    "init_sqlite_db",
    "load_compiled_universe",
    "record_modules_fingerprint",
]
