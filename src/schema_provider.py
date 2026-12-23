"""
src/schema_provider.py — Declarative Read-Only Local Asset Schema Probe Registry.

Dispatches read-only structural inspection strictly from manifest-declared
`FormatSpec.schema_probe` descriptors resolved through `CarrierLattice.resolve_path_formats`.
Contains zero hardcoded file extensions, zero format identifiers, and zero domain property
names; manifests select a registered safe structural reader primitive by `kind` and declare
the target `property_name`.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse


_MAX_FIELDS = 128
_MAX_CATALOG_ENTRIES = 64
_MAX_JSON_BYTES = 65_536

ProbeKindReader = Callable[[Path, Any], Tuple[str, ...]]


def _spec_field(spec: Any, key: str, default: Any = None) -> Any:
    if spec is None:
        return default
    if isinstance(spec, dict):
        return spec.get(key, default)
    return getattr(spec, key, default)


class AssetSchemaProbeRegistry:
    """Registry mapping declarative `SchemaProbeSpec.kind` primitives to read-only readers."""

    def __init__(self) -> None:
        self._by_kind: Dict[str, ProbeKindReader] = {}

    def register_probe_kind(self, kind: str, reader_fn: ProbeKindReader) -> None:
        key = str(kind or "").strip().lower()
        if key:
            self._by_kind[key] = reader_fn

    def probe(
        self,
        asset_path: str,
        workspace_root: Optional[str] = None,
        *,
        lattice: Any = None,
    ) -> Dict[str, Tuple[str, ...]]:
        if lattice is None or not callable(getattr(lattice, "resolve_path_formats", None)):
            return {}
        path = _resolve_safe_path(asset_path, workspace_root=workspace_root)
        if path is None:
            return {}
        out: Dict[str, Tuple[str, ...]] = {}
        for fmt_obj in (lattice.resolve_path_formats(os.fspath(path)) or ()):
            probe_spec = _spec_field(fmt_obj, "schema_probe", None)
            if probe_spec is None:
                continue
            kind = str(_spec_field(probe_spec, "kind", "") or "").strip().lower()
            prop_name = str(_spec_field(probe_spec, "property_name", "") or "").strip()
            reader_fn = self._by_kind.get(kind)
            if not reader_fn or not prop_name or prop_name in out:
                continue
            try:
                values = tuple(str(v) for v in (reader_fn(path, probe_spec) or ()) if str(v))
            except Exception:
                continue
            if values:
                out[prop_name] = values
        return out


def _resolve_safe_path(raw_path: str, workspace_root: Optional[str] = None) -> Optional[Path]:
    s = str(raw_path or "").strip()
    if not s or "://" in s or s.startswith(":"):
        return None
    try:
        root_res = (Path(workspace_root) if workspace_root else Path.cwd()).resolve()
        cand = Path(s)
        if not cand.is_absolute():
            cand = root_res / cand
        resolved = cand.resolve(strict=True)
        try:
            resolved.relative_to(root_res)
        except ValueError:
            return None
        if not resolved.is_file():
            return None
        return resolved
    except (OSError, ValueError, RuntimeError):
        return None


def _read_delimited_header(path: Path, probe_spec: Any) -> Tuple[str, ...]:
    declared_delim = _spec_field(probe_spec, "delimiter", None)
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
        first_line = fh.readline()
        if not first_line:
            return ()
        delim = str(declared_delim) if declared_delim else ("\t" if "\t" in first_line and "," not in first_line else ",")
        reader = csv.reader([first_line], delimiter=delim)
        header = next(reader, None)
    if not header:
        return ()
    return tuple(str(c).strip() for c in header[:_MAX_FIELDS] if str(c).strip())


def _read_json_keys(path: Path, probe_spec: Any) -> Tuple[str, ...]:
    del probe_spec
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        raw = fh.read(_MAX_JSON_BYTES)
    obj = json.loads(raw)
    keys: List[str] = []
    if isinstance(obj, dict):
        keys = [str(k) for k in list(obj.keys())[:_MAX_FIELDS]]
    elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
        keys = [str(k) for k in list(obj[0].keys())[:_MAX_FIELDS]]
    return tuple(keys)


def _read_sqlite_catalog(path: Path, probe_spec: Any) -> Tuple[str, ...]:
    del probe_spec
    conn: Optional[sqlite3.Connection] = None
    try:
        quoted = urllib.parse.quote(os.fspath(path), safe="/:")
        uri = f"file:{quoted}?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT ?",
            (_MAX_CATALOG_ENTRIES,),
        ).fetchall()
        return tuple(str(r[0]) for r in rows if r and r[0])
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


DEFAULT_SCHEMA_PROBE_REGISTRY = AssetSchemaProbeRegistry()
DEFAULT_SCHEMA_PROBE_REGISTRY.register_probe_kind("delimited_header", _read_delimited_header)
DEFAULT_SCHEMA_PROBE_REGISTRY.register_probe_kind("json_keys", _read_json_keys)
DEFAULT_SCHEMA_PROBE_REGISTRY.register_probe_kind("sqlite_catalog", _read_sqlite_catalog)


def probe_local_asset_schema(
    asset_path: str,
    workspace_root: Optional[str] = None,
    *,
    lattice: Any = None,
    registry: Optional[AssetSchemaProbeRegistry] = None,
) -> Dict[str, Tuple[str, ...]]:
    """
    Read-only structural probe of a self-describing local asset file.
    Returns `{}` silently when `lattice` is absent, format has no `schema_probe`,
    or asset is unreadable/outside `workspace_root`.
    """
    reg = registry if registry is not None else DEFAULT_SCHEMA_PROBE_REGISTRY
    return reg.probe(asset_path, workspace_root=workspace_root, lattice=lattice)


def probe_program_asset_schemas(
    program: Any,
    workspace_root: Optional[str] = None,
    *,
    lattice: Any = None,
    registry: Optional[AssetSchemaProbeRegistry] = None,
) -> Dict[str, Dict[str, Tuple[str, ...]]]:
    """Probe all grounded external assets declared on a ProgramTerm."""
    assets_fn = getattr(program, "grounded_assets", None)
    if not callable(assets_fn):
        return {}
    grounded = assets_fn() or {}
    out: Dict[str, Dict[str, Tuple[str, ...]]] = {}
    for key, val in grounded.items():
        if val is None:
            continue
        props = probe_local_asset_schema(
            str(val),
            workspace_root=workspace_root,
            lattice=lattice,
            registry=registry,
        )
        if props:
            out[str(key)] = props
    return out


__all__ = [
    "AssetSchemaProbeRegistry",
    "DEFAULT_SCHEMA_PROBE_REGISTRY",
    "probe_local_asset_schema",
    "probe_program_asset_schemas",
]
