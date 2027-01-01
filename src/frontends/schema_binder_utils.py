"""
src/frontends/schema_binder_utils.py — Pure JSON-Schema helpers for Stage-2 slot binding.

Centralizes nullable schema merging and `{value, span}` evidence-span wrapping so
derived prompt values (e.g. worded numbers or relative spans) can cite exact verbatim
prompt substrings without relying on language-specific word lists.
"""
from __future__ import annotations

from typing import Any, Dict, List


def merge_nullable_schemas(s1: Dict[str, Any], s2: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two nullable slot JSON Schemas into a single permissive union schema."""
    if s1 == s2:
        return s1
    if "enum" in s1 and "enum" in s2:
        merged_enum = list(s1["enum"])
        for x in s2["enum"]:
            if x not in merged_enum:
                merged_enum.append(x)
        return {"enum": merged_enum}
    if "items" in s1 and "items" in s2 and isinstance(s1["items"], dict) and isinstance(s2["items"], dict):
        if "enum" in s1["items"] and "enum" in s2["items"]:
            merged_items_enum = list(s1["items"]["enum"])
            for x in s2["items"]["enum"]:
                if x not in merged_items_enum:
                    merged_items_enum.append(x)
            merged_arr: Dict[str, Any] = {
                "type": ["array", "null"],
                "maxItems": max(
                    int(s1.get("maxItems", 16) or 16),
                    int(s2.get("maxItems", 16) or 16),
                ),
                "items": {"enum": merged_items_enum},
            }
        else:
            it1 = s1["items"].get("type")
            it2 = s2["items"].get("type")
            if it1 and it2:
                ts1 = [it1] if isinstance(it1, str) else list(it1)
                ts2 = [it2] if isinstance(it2, str) else list(it2)
                u_it = list(dict.fromkeys(ts1 + ts2))
                merged_items: Dict[str, Any] = {"type": u_it[0] if len(u_it) == 1 else u_it}
            else:
                merged_items = {"type": ["string", "number", "integer", "boolean"]}
            merged_arr = {
                "type": ["array", "null"],
                "maxItems": max(
                    int(s1.get("maxItems", 16) or 16),
                    int(s2.get("maxItems", 16) or 16),
                ),
                "items": merged_items,
            }
        if s1.get("minItems") is not None and s2.get("minItems") is not None:
            merged_arr["minItems"] = min(int(s1["minItems"]), int(s2["minItems"]))
        return merged_arr
    t1 = s1.get("type")
    t2 = s2.get("type")
    if t1 and t2 and "items" not in s1 and "items" not in s2:
        types1 = [t1] if isinstance(t1, str) else list(t1)
        types2 = [t2] if isinstance(t2, str) else list(t2)
        union_t: List[str] = [t for t in dict.fromkeys(types1 + types2) if t != "null"]
        union_t.append("null")
        return {"type": union_t}
    branches: List[Dict[str, Any]] = []
    for cand in (s1, s2):
        if isinstance(cand, dict):
            sub_b = cand.get("anyOf")
            if isinstance(sub_b, list):
                for b in sub_b:
                    if isinstance(b, dict) and b not in branches:
                        branches.append(b)
            elif cand not in branches:
                branches.append(cand)
    return {"anyOf": branches} if branches else s1


def strip_null_from_schema(sch: Dict[str, Any]) -> Dict[str, Any]:
    """Return a non-nullable copy of a slot JSON Schema for evidence-span wrapping."""
    if not isinstance(sch, dict):
        return {"type": "string"}
    if "enum" in sch:
        opts = [x for x in (sch.get("enum") or ()) if x is not None]
        return {"enum": opts} if opts else {"type": "string"}
    any_of = sch.get("anyOf")
    if isinstance(any_of, list):
        non_null = [b for b in any_of if isinstance(b, dict) and b.get("type") != "null"]
        if len(non_null) == 1:
            return dict(non_null[0])
        if non_null:
            return {"anyOf": non_null}
    out = dict(sch)
    t = out.get("type")
    if isinstance(t, list):
        ts = [x for x in t if x != "null"]
        out["type"] = ts[0] if len(ts) == 1 else (ts or "string")
    elif t == "null":
        out["type"] = "string"
    return out


def is_boolean_slot_schema(sch: Dict[str, Any]) -> bool:
    """Return True iff the stripped non-null JSON Schema has type `boolean`."""
    return strip_null_from_schema(sch).get("type") == "boolean"


def wrap_evidence_span_schema(sch: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap a nullable slot schema into `null | {value, span}` for mandatory provenance."""
    val_sch = strip_null_from_schema(sch)
    return {
        "anyOf": [
            {"type": "null"},
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "value": val_sch,
                    "span": {"type": "string", "minLength": 1},
                },
                "required": ["value", "span"],
            },
        ]
    }


def wrap_optional_evidence_span_schema(sch: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap a nullable slot schema into `value | {value, span} | null` for derived scalars/enums."""
    val_sch = strip_null_from_schema(sch)
    return {
        "anyOf": [
            val_sch,
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "value": val_sch,
                    "span": {"type": "string", "minLength": 1},
                },
                "required": ["value", "span"],
            },
            {"type": "null"},
        ]
    }


__all__ = [
    "is_boolean_slot_schema",
    "merge_nullable_schemas",
    "strip_null_from_schema",
    "wrap_evidence_span_schema",
    "wrap_optional_evidence_span_schema",
]
