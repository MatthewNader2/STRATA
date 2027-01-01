"""
src/pipeline/schema_probing.py — Live read-only asset schema refinement before planning.

Wraps `schema_provider.probe_program_asset_schemas` to resolve local asset properties
(strictly from manifest-declared `FormatSpec.schema_probe` descriptors) inside
`workspace_root`, refine matching `ObjectSignature.properties` in `initial_env`, and
produce compact property hints for Stage-2 binding and Layer-2 planning.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

try:
    from ..coercion_graph import ObjectSignature
    from ..schema_provider import probe_program_asset_schemas
except (ImportError, ValueError):
    from coercion_graph import ObjectSignature
    from schema_provider import probe_program_asset_schemas


def apply_live_asset_schema_probes(
    program: Any,
    initial_env: Dict[str, ObjectSignature],
    *,
    lattice: Any,
    workspace_root: Optional[str] = None,
) -> Dict[str, Dict[str, Tuple[str, ...]]]:
    """
    Probe grounded local assets on `program` within `workspace_root` using manifest
    `FormatSpec.schema_probe` rules, updating `initial_env` in place with discovered
    structural properties (without overwriting caller-supplied properties).

    Returns `{asset_key: {property_name: (values...)}}` for Stage-2 / telemetry use.
    """
    if program is None or lattice is None:
        return {}
    probed = probe_program_asset_schemas(
        program,
        workspace_root=workspace_root,
        lattice=lattice,
    )
    if not probed:
        return {}

    for a_key, a_props in probed.items():
        if not a_props:
            continue
        cur_sig = initial_env.get(a_key)
        if cur_sig is not None:
            merged = dict(cur_sig.props_dict()) if hasattr(cur_sig, "props_dict") else dict(cur_sig.properties or ())
            for pk, pv in a_props.items():
                if pk not in merged:
                    merged[pk] = pv
            initial_env[a_key] = replace(
                cur_sig,
                properties=tuple(sorted(merged.items())),
            )
        else:
            initial_env[a_key] = ObjectSignature(
                carrier="any",
                properties=tuple(sorted(a_props.items())),
                property_polymorphic=True,
            )
    return probed


def format_probed_schema_hints(probed: Dict[str, Dict[str, Tuple[str, ...]]], *, max_items: int = 24) -> str:
    """Format compact structural schema hints discovered by live asset probing."""
    if not probed:
        return ""
    lines: list[str] = []
    for a_key in sorted(probed.keys()):
        props = probed[a_key]
        if not props:
            continue
        p_parts = []
        for pk in sorted(props.keys()):
            vals = list(props[pk][:max_items])
            p_parts.append(f"{pk}={vals!r}")
        lines.append(f"{a_key}: " + ", ".join(p_parts))
    return "\n".join(lines)


__all__ = ["apply_live_asset_schema_probes", "format_probed_schema_hints"]
