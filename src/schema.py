"""
src/schema.py — Canonical STRATA manifest, morphism, slot, and language specification schemas,
plus single-source structural type/state helpers shared across the unified engine.
"""
from __future__ import annotations

from enum import IntEnum
import sys
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


TOP_CARRIERS: Tuple[str, ...] = ("", "any", "object", "*", "top", "unknown", "generic", "\u22a4")
TOP_STATES: Tuple[str, ...] = ("", "any", "*", "default", "top", "unregistered", "unbound", "\u22a4")
UNIVERSAL_TOP_SYMBOLS: Tuple[str, ...] = ("any", "*", "top", "unknown", "generic", "\u22a4")
DEFAULT_STATE_SYMBOLS: Tuple[str, ...] = TOP_STATES
UNIVERSAL_BOTTOM_SYMBOLS: Tuple[str, ...] = ("never", "bottom", "\u22a5")
VOID_CARRIERS: Tuple[str, ...] = ("void", "unit", "none", "nonetype", "never", "bottom")
VOID_OR_EMPTY_CARRIERS: Tuple[str, ...] = ("", "void", "unit", "none", "nonetype", "never", "bottom")
SCALAR_CARRIER_BASES: Tuple[str, ...] = ("int", "integer", "float", "number", "scalar", "bool", "boolean", "str", "string")
CORE_STDLIB_MODULES: Tuple[str, ...] = tuple(
    sorted(str(m) for m in getattr(sys, "stdlib_module_names", ()) if not str(m).startswith("_"))
)


class EffectGrade(IntEnum):
    """Universal 4-grade algebraic effect semilattice: PURE < ALLOC < MUTATING < EXTERNAL_IO."""

    PURE = 0
    ALLOC = 1
    MUTATING = 2
    EXTERNAL_IO = 3


_EFFECT_GRADE_NAMES: Dict[str, EffectGrade] = {
    "pure": EffectGrade.PURE,
    "immutable": EffectGrade.PURE,
    "combinator": EffectGrade.PURE,
    "alloc": EffectGrade.ALLOC,
    "stateful_allocation": EffectGrade.ALLOC,
    "stateful": EffectGrade.ALLOC,
    "mutating": EffectGrade.MUTATING,
    "in_place": EffectGrade.MUTATING,
    "ambient_state": EffectGrade.MUTATING,
    "side_effect": EffectGrade.MUTATING,
    "sink": EffectGrade.MUTATING,
    "external_io": EffectGrade.EXTERNAL_IO,
    "io": EffectGrade.EXTERNAL_IO,
}


def parse_effect_grade(raw: Any) -> Optional[EffectGrade]:
    """Parse canonical effect grade token or integer into `EffectGrade`."""
    if isinstance(raw, EffectGrade):
        return raw
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw <= 3:
        return EffectGrade(raw)
    s = str(raw or "").strip().lower()
    if not s:
        return None
    return _EFFECT_GRADE_NAMES.get(s)


_CONFIG_SLOT_ROLES: Tuple[str, ...] = ("config", "configuration", "literal_parameter", "parameter")
_LITERAL_CARRIER_BASES: Tuple[str, ...] = ("int", "float", "bool", "str", "tuple")


def get_attr(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read attribute or dict key across schema objects, lightweight snapshots, and dicts."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    inner = getattr(obj, "signature", None)
    if inner is not None:
        if isinstance(inner, dict):
            return inner.get(key, default)
        if hasattr(inner, key):
            return getattr(inner, key)
    return default


def normalize_typestate(raw_state: Optional[str], module: str = "") -> str:
    """Normalize a typestate string to `'any'` or `'module::state'`."""
    st = str(raw_state or "any").strip().lower()
    if st in TOP_STATES:
        return "any"
    mod = str(module or "").strip().lower()
    if "::" not in st and mod:
        return f"{mod}::{st}"
    return st


def is_literal_config_carrier(carrier: Any) -> bool:
    """Return True iff `carrier` is a primitive or primitive-tuple configuration carrier."""
    raw = str(carrier or "").strip()
    if not raw:
        return False
    base = raw.split("[", 1)[0].strip().lower()
    if base not in _LITERAL_CARRIER_BASES:
        return False
    if base == "tuple" and "[" in raw and raw.endswith("]"):
        inner = raw[raw.find("[") + 1 : -1].strip()
        if not inner:
            return True
        allowed_elems = ("int", "float", "bool", "str", "...", "any", "number", "scalar")
        for part in inner.split(","):
            tok = part.strip().lower()
            if tok and tok not in allowed_elems:
                return False
    return True


def derive_value_class(slot: Any) -> str:
    """Derive canonical slot value_class ('data'|'literal'|'external_asset'|'identifier'|'enum')."""
    vc = get_attr(slot, "value_class", None)
    if isinstance(vc, str) and vc.strip():
        return vc.strip().lower()
    enum_vals = get_attr(slot, "enum_values", None)
    if enum_vals:
        return "enum"
    role = str(get_attr(slot, "slot_role", None) or "").strip().lower()
    res_mode = str(get_attr(slot, "resource_mode", "value") or "value").strip().lower()
    if role in _CONFIG_SLOT_ROLES and res_mode == "value":
        carrier = get_attr(slot, "carrier", None)
        if is_literal_config_carrier(carrier):
            return "literal"
    return "data"


def _looks_like_quantity_text(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return False
    if s[0] in ("+", "-"):
        s = s[1:].strip()
    return bool(s) and (s[0].isdigit() or (s[0] == "." and len(s) > 1 and s[1].isdigit()))


def _split_top_level_type_args(inner: str) -> List[str]:
    """Split type parameter list at bracket depth 0."""
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in inner:
        if ch in ("[", "("):
            depth += 1
        elif ch in ("]", ")") and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            item = "".join(cur).strip()
            if item:
                parts.append(item)
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _get_backend_helper(backend: Any = None) -> Any:
    if backend is not None:
        return backend
    try:
        from .language_backend import get_active_language_backend
    except (ImportError, ValueError):
        from language_backend import get_active_language_backend
    return get_active_language_backend()


def _parse_carrier_head(car_str: Any) -> str:
    try:
        from .type_system import parse_carrier
    except (ImportError, ValueError):
        from type_system import parse_carrier
    return parse_carrier(str(car_str or "")).head


def _value_compatible_for_carrier(
    val: Any,
    car_str: Any,
    slot_unit: Any = None,
    *,
    lattice: Any = None,
    backend: Any = None,
) -> bool:
    """Return True iff runtime value `val` is compatible with parameterized carrier `car_str`."""
    car = str(car_str or "").strip()
    if not car:
        return True
    b = _get_backend_helper(backend)
    head = _parse_carrier_head(car)
    canon = b.canonical_type_head(head, lattice)
    if canon in TOP_CARRIERS:
        return True
    if isinstance(val, str) and slot_unit and b._is_numeric_carrier(canon, lattice):
        return _looks_like_quantity_text(val)
    allow_lit = b._is_sequence_carrier(canon, lattice)
    ok, _ = b.coerce_value_to_carrier(val, car, lattice, allow_literal_parse=allow_lit)
    return ok


def _value_compatible_with_slot(
    val: Any,
    s_obj: Any,
    *,
    lattice: Any = None,
    backend: Any = None,
) -> bool:
    """Return True iff runtime value `val` is carrier-compatible with `s_obj`."""
    return _value_compatible_for_carrier(
        val,
        get_attr(s_obj, "carrier", None),
        slot_unit=get_attr(s_obj, "unit", None),
        lattice=lattice,
        backend=backend,
    )


def is_value_compatible_with_slot(
    val: Any,
    s_obj: Any,
    *,
    lattice: Any = None,
    backend: Any = None,
) -> bool:
    """Return True iff runtime value `val` is carrier-compatible with slot `s_obj`."""
    return _value_compatible_with_slot(val, s_obj, lattice=lattice, backend=backend)


def is_value_compatible_with_primitive_carrier(
    val: Any,
    s_obj: Any,
    *,
    lattice: Any = None,
    backend: Any = None,
) -> bool:
    """Enforce runtime compatibility on scalar/collection carriers while permitting opaque handles."""
    car = str(get_attr(s_obj, "carrier", None) or "").strip()
    if not car:
        return True
    b = _get_backend_helper(backend)
    head = _parse_carrier_head(car)
    canon = b.canonical_type_head(head, lattice)
    is_enforced = False
    if lattice is not None and getattr(lattice, "type_parents", None):
        is_enforced = canon not in TOP_CARRIERS and bool(
            lattice.is_subtype(canon, "scalar") or lattice.is_subtype(canon, "collection")
        )
    else:
        is_enforced = bool(
            b._is_bool_carrier(canon, lattice)
            or b._is_numeric_carrier(canon, lattice)
            or b._is_sequence_carrier(canon, lattice)
            or b._is_sub_head("str", canon, lattice)
            or b._is_sub_head("dict", canon, lattice)
            or canon in ("optional", "union")
        )
    if not is_enforced:
        return True
    return _value_compatible_with_slot(val, s_obj, lattice=lattice, backend=backend)


def align_term_params_to_domain(
    term_params: Dict[str, Any],
    raw_domain: Dict[str, Any],
    domain_slot_map: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Bind term configuration params to morphism domain slots strictly by exact name or template placeholder."""
    if not isinstance(term_params, dict) or not isinstance(raw_domain, dict) or not term_params or not raw_domain:
        return {}

    eligible: Dict[str, Any] = {}
    for pk, pv in term_params.items():
        val = get_attr(pv, "value", None)
        prov = str(get_attr(pv, "provenance", "") or "").strip().lower()
        vc_p = str(get_attr(pv, "value_class", "") or "").strip().lower()
        if val is not None and prov in ("prompt", "default") and vc_p != "external_asset":
            eligible[str(pk)] = pv
    if not eligible:
        return {}

    mapping: Dict[str, str] = {}
    used_pks: Set[str] = set()

    # Pass 1: exact domain slot name
    for sname, s_obj in raw_domain.items():
        s_str = str(sname)
        if s_str in eligible and s_str not in used_pks:
            if _value_compatible_with_slot(get_attr(eligible[s_str], "value", None), s_obj):
                mapping[s_str] = s_str
                used_pks.add(s_str)

    # Pass 2: exact template placeholder name
    if domain_slot_map:
        for sname, ph in domain_slot_map.items():
            s_str = str(sname)
            ph_str = str(ph)
            if (
                s_str not in mapping
                and s_str in raw_domain
                and ph_str in eligible
                and ph_str not in used_pks
                and _value_compatible_with_slot(get_attr(eligible[ph_str], "value", None), raw_domain[s_str])
            ):
                mapping[s_str] = ph_str
                used_pks.add(ph_str)

    return mapping


def _collapse_enum_token(s: str) -> str:
    return "".join(ch for ch in s.strip().lower() if ch not in ("_", "-", " "))


def _unwrap_quoted_enum(ev: Any) -> Any:
    if isinstance(ev, str):
        s = ev.strip()
        if len(s) >= 2 and ((s[0] == "'" and s[-1] == "'") or (s[0] == '"' and s[-1] == '"')):
            return s[1:-1]
    return ev


def canonicalize_enum_member(val: Any, enum_vals: Sequence[Any]) -> Tuple[bool, Any]:
    """
    Canonicalize a single candidate scalar against allowed `enum_vals` using:
    1. Exact / unwrapped-quote membership
    2. Casefolded & separator-normalized (`_`, `-`, whitespace) equality
    3. Separator-collapsed equality (`pet friendly` -> `pet_friendly`)
    """
    if not enum_vals:
        return True, val
    for ev in enum_vals:
        unw = _unwrap_quoted_enum(ev)
        if (val == ev and type(val) is type(ev)) or (val == unw and type(val) is type(unw)):
            return True, unw
    v_str = str(val).strip() if val is not None else ""
    v_low = v_str.lower()
    v_norm = " ".join(v_low.replace("_", " ").replace("-", " ").split())
    v_variants = {v_low, v_norm}

    for ev in enum_vals:
        unw = _unwrap_quoted_enum(ev)
        if str(unw) == v_str or str(ev).strip() == v_str:
            return True, unw
    for ev in enum_vals:
        unw = _unwrap_quoted_enum(ev)
        ev_low = str(unw).strip().lower()
        ev_norm = " ".join(ev_low.replace("_", " ").replace("-", " ").split())
        if ev_low in v_variants or ev_norm in v_variants:
            return True, unw
    v_col = _collapse_enum_token(v_str)
    if v_col:
        for ev in enum_vals:
            unw = _unwrap_quoted_enum(ev)
            if _collapse_enum_token(str(unw)) == v_col:
                return True, unw
    return False, val


def validate_enum_slot_value(
    val: Any,
    slot_or_enum_vals: Any,
    *,
    carrier: Optional[str] = None,
    lattice: Any = None,
    backend: Any = None,
) -> Tuple[bool, Any]:
    """
    Single source of truth for scalar and sequence-of-enum validation & canonicalization.
    Returns `(is_valid, canonicalized_value)`.
    """
    if isinstance(slot_or_enum_vals, (list, tuple, set)):
        enum_vals = list(slot_or_enum_vals)
        car_raw = str(carrier or "")
    else:
        enum_vals = list(get_attr(slot_or_enum_vals, "enum_values", None) or ())
        car_raw = str(carrier if carrier is not None else (get_attr(slot_or_enum_vals, "carrier", None) or ""))
    if not enum_vals:
        return True, val
    b = _get_backend_helper(backend)
    car_head = b.canonical_type_head(_parse_carrier_head(car_raw), lattice)
    is_seq_car = b._is_sequence_carrier(car_head, lattice)
    elem_car = ""
    if is_seq_car and "[" in car_raw and car_raw.endswith("]"):
        inner_parts = [p.strip() for p in _split_top_level_type_args(car_raw[car_raw.find("[") + 1 : -1]) if p.strip() != "..."]
        if len(set(inner_parts)) == 1:
            elem_car = inner_parts[0]
    if isinstance(val, (list, tuple)) and (is_seq_car or isinstance(val, list)):
        if len(val) == 0:
            return False, val
        out_items: List[Any] = []
        for el in val:
            ok_el, canon_el = canonicalize_enum_member(el, enum_vals)
            if not ok_el:
                return False, val
            if elem_car:
                ok_c, coerced_el = b.coerce_value_to_carrier(canon_el, elem_car, lattice)
                if ok_c:
                    canon_el = coerced_el
            out_items.append(canon_el)
        return True, (tuple(out_items) if isinstance(val, tuple) else out_items)
    if is_seq_car and isinstance(val, str):
        ok_s, canon_s = canonicalize_enum_member(val, enum_vals)
        if ok_s:
            if elem_car:
                ok_c, coerced_s = b.coerce_value_to_carrier(canon_s, elem_car, lattice)
                if ok_c:
                    canon_s = coerced_s
            return True, [canon_s]
        return False, val
    ok_res, canon_res = canonicalize_enum_member(val, enum_vals)
    if ok_res and car_raw:
        ok_c, coerced_res = b.coerce_value_to_carrier(canon_res, car_raw, lattice)
        if ok_c:
            canon_res = coerced_res
    return ok_res, canon_res


def _homogeneous_fixed_tuple_info(car: str, *, backend: Any = None, lattice: Any = None) -> Optional[Tuple[int, str]]:
    """Return `(arity, element_base)` when `car` is `tuple[T, T, ...]` with fixed arity >= 2."""
    raw = str(car or "").strip()
    if "[" not in raw or not raw.endswith("]"):
        return None
    b = _get_backend_helper(backend)
    if b.canonical_type_head(_parse_carrier_head(raw), lattice) != "tuple":
        return None
    inner = raw[raw.find("[") + 1 : -1].strip()
    if not inner or "..." in inner:
        return None
    parts = [b.canonical_type_head(p, lattice) for p in _split_top_level_type_args(inner) if p.strip()]
    if len(parts) < 2 or len(set(parts)) != 1:
        return None
    return len(parts), parts[0]


def _homogeneous_variadic_tuple_elem(car: str, *, backend: Any = None, lattice: Any = None) -> Optional[str]:
    """Return normalized `element_base` when `car` is variadic `tuple[T, ...]`."""
    raw = str(car or "").strip()
    if "[" not in raw or not raw.endswith("]"):
        return None
    b = _get_backend_helper(backend)
    if b.canonical_type_head(_parse_carrier_head(raw), lattice) != "tuple":
        return None
    inner = raw[raw.find("[") + 1 : -1].strip()
    if "..." not in inner:
        return None
    parts = [p.strip().lower() for p in _split_top_level_type_args(inner) if p.strip()]
    if len(parts) != 2 or parts[1] != "...":
        return None
    return b.canonical_type_head(parts[0], lattice)


def coerce_literal_for_slot(
    val: Any,
    s_obj: Any,
    *,
    unit_algebra: Any = None,
    lattice: Any = None,
    backend: Any = None,
) -> Any:
    """Perform exact schema-guided literal conversions via UnitAlgebra, CarrierLattice, and LanguageBackend."""
    if val is None or s_obj is None:
        return val
    slot_unit = get_attr(s_obj, "unit", None)
    if slot_unit and unit_algebra is not None:
        ok_u, conv_val, err_u = unit_algebra.coerce_value(val, slot_unit)
        if not ok_u:
            raise ValueError(err_u or f"Unit mismatch for slot expecting '{slot_unit}'")
        val = conv_val
    car = str(get_attr(s_obj, "carrier", None) or "").strip()
    b = _get_backend_helper(backend)

    enum_vals = get_attr(s_obj, "enum_values", None) or ()
    if enum_vals and derive_value_class(s_obj) == "enum":
        ok_e, canon_val = validate_enum_slot_value(
            val, enum_vals, carrier=car, lattice=lattice, backend=b
        )
        if ok_e:
            val = canon_val

    fixed_info = _homogeneous_fixed_tuple_info(car, backend=b, lattice=lattice)
    var_elem = _homogeneous_variadic_tuple_elem(car, backend=b, lattice=lattice) if fixed_info is None else None
    iso_arity = get_attr(s_obj, "isotropic_arity", None)
    arity = (
        fixed_info[0]
        if fixed_info is not None
        else (iso_arity if isinstance(iso_arity, int) and not isinstance(iso_arity, bool) and iso_arity >= 2 else None)
    )
    elem_base = fixed_info[1] if fixed_info is not None else var_elem
    allow_iso = bool(get_attr(s_obj, "isotropic_scalar_broadcast", False))
    if arity is not None and allow_iso and b.canonical_type_head(_parse_carrier_head(car), lattice) == "tuple":
        scalar_cand = val
        has_single = False
        if b._is_numeric_carrier(b.infer_value_carrier(val), lattice):
            has_single = True
        elif isinstance(val, (list, tuple)) and len(val) == 1:
            scalar_cand = val[0]
            has_single = True
        if has_single:
            if elem_base:
                ok_s, coerced_s = b.coerce_value_to_carrier(scalar_cand, elem_base, lattice)
                if ok_s:
                    scalar_cand = coerced_s
            return tuple([scalar_cand] * arity)

    ok_c, coerced = b.coerce_value_to_carrier(val, car, lattice, allow_literal_parse=True)
    return coerced if ok_c else val


def is_egress_asset_slot(slot: Any) -> bool:
    """Return True iff an external_asset slot designates a write/output destination path."""
    if derive_value_class(slot) != "external_asset":
        return False
    io_dir = str(get_attr(slot, "io_direction", None) or "").strip().lower()
    if io_dir in ("write", "read_write"):
        return True
    role = str(get_attr(slot, "slot_role", None) or "").strip().lower()
    return role in ("destination", "egress")


def get_effect_kind(eff: Any) -> str:
    """Return canonical normalized effect_kind from a ConditionPredicate, object, or dict."""
    if isinstance(eff, dict):
        raw = eff.get("effect_kind", "")
        if raw:
            return str(raw).strip().lower()
        if eff.get("property") == "effect_kind" and eff.get("value"):
            return str(eff.get("value")).strip().lower()
        return ""
    raw = getattr(eff, "effect_kind", "")
    if raw:
        return str(raw).strip().lower()
    if getattr(eff, "property", None) == "effect_kind" and getattr(eff, "value", None):
        return str(getattr(eff, "value")).strip().lower()
    return ""


def morphism_effect_grade(
    morphism: Any,
    effect_grade_map: Optional[Dict[str, EffectGrade]] = None,
) -> EffectGrade:
    """
    Compute semilattice join (max) of `EffectGrade` across a morphism's `mutation_type`
    and structured/tagged `effects` against the manifest-declared `effect_grade_map`.
    """
    raw_mut = str(get_attr(morphism, "mutation_type", "pure") or "pure").strip().lower()
    grade = parse_effect_grade(raw_mut)
    if grade is None:
        grade = EffectGrade.MUTATING if raw_mut else EffectGrade.PURE

    gmap = effect_grade_map or {}
    for eff in (get_attr(morphism, "effects", None) or ()):
        eg_raw = (
            eff.get("effect_grade")
            if isinstance(eff, dict)
            else getattr(eff, "effect_grade", None)
        )
        eg = parse_effect_grade(eg_raw)
        if eg is not None:
            if eg > grade:
                grade = eg
            continue
        ek = get_effect_kind(eff)
        if ek:
            mapped = gmap.get(ek)
            eg_m = parse_effect_grade(mapped) if mapped is not None else EffectGrade.MUTATING
            if eg_m is None:
                eg_m = EffectGrade.MUTATING
            if eg_m > grade:
                grade = eg_m
            continue
        if isinstance(eff, str):
            tag = eff.strip().lower()
            if tag and " " not in tag and tag in gmap:
                eg_t = parse_effect_grade(gmap[tag])
                if eg_t is not None and eg_t > grade:
                    grade = eg_t
    return grade


def is_coercion_morphism(morphism: Any) -> bool:
    """Return True iff `morphism` carries an explicit coercion_spec declaration."""
    if morphism is None:
        return False
    return get_attr(morphism, "coercion_spec", None) is not None


class SchemaProbeSpec(BaseModel):
    """Declarative read-only structural probe binding a FormatSpec to a registered probe kind."""
    model_config = ConfigDict(extra="forbid")

    kind: str
    property_name: str
    delimiter: Optional[str] = None


class FormatSpec(BaseModel):
    """Declarative media/file format node in the Universe Format Ontology."""
    model_config = ConfigDict(extra="forbid")

    format_id: str
    modality: str
    parent_format: Optional[str] = None
    extensions: List[str] = Field(default_factory=list)
    mime_types: List[str] = Field(default_factory=list)
    schema_probe: Optional[SchemaProbeSpec] = None
    description: Optional[str] = None


class UnitSpec(BaseModel):
    """Declarative physical or domain measurement unit for algebraic scalar conversions."""
    model_config = ConfigDict(extra="forbid")

    symbol: str
    dimension: str
    scale_to_base: float = 1.0
    offset_to_base: float = 0.0
    aliases: List[str] = Field(default_factory=list)
    description: Optional[str] = None


class AmbientEffectSpec(BaseModel):
    """Ambient singleton linear capability operation declared by a morphism."""
    model_config = ConfigDict(extra="forbid")

    capability: str
    mode: Literal["acquire", "borrow", "release"]
    idempotent: bool = False
    description: Optional[str] = None


class LanguageSpec(BaseModel):
    """Target-language syntax and runtime specification declared on a core module manifest."""
    model_config = ConfigDict(extra="forbid")

    name: str
    file_extension: str = ""
    ast_backend: str = "lexical"
    runtime: Optional[str] = None
    assignment_operator: str = "="
    statement_terminator: str = ""
    line_comment: str = "#"
    dependency_prefixes: List[str] = Field(default_factory=list)
    declaration_prefixes: List[str] = Field(default_factory=list)
    function_keyword: str = ""
    catch_keyword: str = ""
    subscript_open: str = "["
    subscript_close: str = "]"
    attr_separator: str = "."
    block_keywords: List[str] = Field(default_factory=list)
    sandbox_driver: Optional[str] = None
    forbidden_constructs: List[str] = Field(default_factory=list)
    forbidden_identifiers: List[str] = Field(default_factory=list)
    permitted_builtins: List[str] = Field(default_factory=list)
    variadic_markers: List[str] = Field(default_factory=list)
    null_literal: str = "null"
    bool_literals: List[str] = Field(default_factory=lambda: ["true", "false"])
    empty_collection_literals: List[str] = Field(default_factory=lambda: ["[]", "()"])
    method_receiver_names: List[str] = Field(default_factory=list)
    debug_builtins: List[str] = Field(default_factory=list)
    union_type_constructors: List[str] = Field(default_factory=lambda: ["Union"])
    noop_statement: str = ""
    return_keyword: str = "return"
    loop_keyword: str = "for"
    loop_in_keyword: str = "in"
    block_suffix: str = ""
    container_constructors: Dict[str, str] = Field(default_factory=dict)
    collection_append_templates: Dict[str, str] = Field(default_factory=dict)
    reserved_keywords: List[str] = Field(default_factory=list)
    import_keywords: List[str] = Field(default_factory=list)
    from_import_keywords: List[str] = Field(default_factory=list)
    alias_keyword: str = "as"
    literal_formatters: Dict[str, str] = Field(default_factory=dict)
    generic_variance_defaults: Dict[str, List[str]] = Field(default_factory=dict)
    functor_map_templates: Dict[str, str] = Field(default_factory=dict)
    type_aliases: Dict[str, str] = Field(default_factory=dict)
    driver: str = "lexical"
    fence_aliases: List[str] = Field(default_factory=list)
    syntax_check_cmd: Optional[List[str]] = None
    type_check_cmd: Optional[List[str]] = None
    diagnostic_format: str = "text"
    run_cmd: Optional[List[str]] = None
    import_template: str = ""
    sample_literals: Dict[str, str] = Field(default_factory=dict)
    lambda_template: str = ""
    logical_operators: List[str] = Field(default_factory=list)
    core_value_methods: List[str] = Field(default_factory=list)
    forbidden_builtins: List[str] = Field(default_factory=list)
    builtin_return_carriers: Dict[str, str] = Field(default_factory=dict)
    schema_guard_templates: Dict[str, str] = Field(default_factory=dict)
    iterable_carriers: List[str] = Field(default_factory=list)
    syntax_error_codes: List[str] = Field(default_factory=list)
    type_error_codes: List[str] = Field(default_factory=list)
    syntax_code_prefixes: List[str] = Field(default_factory=list)
    type_code_prefixes: List[str] = Field(default_factory=list)
    artifact_kind: str = "imperative"
    core_stdlib_modules: List[str] = Field(default_factory=list)


class ConditionPredicate(BaseModel):
    """Structured relational effect or postcondition predicate on a morphism."""
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = None
    property: Optional[str] = None
    operator: Optional[str] = "=="
    value: Optional[Any] = None
    expression: Optional[str] = None
    target: Optional[str] = None
    description: Optional[str] = None
    effect_kind: Optional[str] = None
    effect_grade: Optional[Literal["pure", "alloc", "mutating", "external_io"]] = None
    from_port: Optional[str] = None
    variable: Optional[str] = None
    state: Optional[str] = None
    predicate: Optional[str] = None


class TypestateDefinition(BaseModel):
    """Declared typestate entry inside a module typestate vocabulary."""
    model_config = ConfigDict(extra="forbid")

    name: str
    parent_state: Optional[str] = None
    carrier_type: Optional[str] = None
    description: Optional[str] = None
    properties: Dict[str, Any] = Field(default_factory=dict)


class AxisAlgebraSpec(BaseModel):
    """Manifest-declared algebraic law for an arbitrary extra fibered type axis."""
    model_config = ConfigDict(extra="forbid")

    law: Literal["equality", "poset", "row_union", "row_subset", "monoid_add", "monoid_max"] = "equality"
    parents: Dict[str, List[str]] = Field(default_factory=dict)
    direction: Literal["covariant", "contravariant"] = "covariant"
    order: Literal["le", "ge"] = "le"
    identity: Optional[Any] = None
    strict_absent: bool = False
    wildcards: List[str] = Field(default_factory=lambda: ["any", "*"])
    description: Optional[str] = None


class PropertyLawSpec(BaseModel):
    """Manifest-declared algebraic unification law for an Axis-2 structural property."""
    model_config = ConfigDict(extra="forbid")

    law: Literal["discrete_eq", "indexed_product", "shape", "superset_of", "poset_order"] = "discrete_eq"
    arity_property: Optional[str] = None
    order: Optional[Literal["ge", "le"]] = None
    parents: Dict[str, List[str]] = Field(default_factory=dict)
    strict_absent: Optional[bool] = None
    polymorphic_wildcards: List[str] = Field(default_factory=lambda: ["any", "*"])
    runtime_accessor: Optional[str] = None
    description: Optional[str] = None


class CoercionSpec(BaseModel):
    """Declared cost and information-loss properties for explicit coercion morphisms."""
    model_config = ConfigDict(extra="forbid")

    is_coercion: bool = False
    delta_axes: List[str] = Field(default_factory=list)
    cost_tier: Optional[float] = None
    lossy: Optional[bool] = None
    requires_intent: bool = False
    is_isomorphism: bool = False
    inverse_morphism_id: Optional[str] = None
    notes: Optional[str] = None

    @model_validator(mode="after")
    def _validate_isomorphism_tier1(self) -> "CoercionSpec":
        if self.is_isomorphism and (self.lossy is True or self.requires_intent is True):
            raise ValueError("Groupoid isomorphism coercions must be Tier-1 lossless (lossy!=True, requires_intent=False).")
        return self


class PolymorphicPropagationSchema(BaseModel):
    """Axis preservation annotations across polymorphic morphisms."""
    model_config = ConfigDict(extra="forbid")

    preserves_properties: bool = False
    preserved_property_keys: List[str] = Field(default_factory=list)
    preserves_axes: bool = False
    preserved_axis_keys: List[str] = Field(default_factory=list)
    preserves_typestate: bool = False
    row_delta: Optional[Dict[str, Any]] = None
    preserves_semantics: bool = False
    preserves_nominal: bool = False
    source_slot: Optional[str] = None


class TypestateVocabularySchema(BaseModel):
    """Module-level typestate vocabulary and state hierarchy."""
    model_config = ConfigDict(extra="forbid")

    module: str
    states: List[Union[str, TypestateDefinition]] = Field(default_factory=list)
    transitions: List[Dict[str, Any]] = Field(default_factory=list)
    initial_state: Optional[str] = None
    terminal_states: List[str] = Field(default_factory=list)


class RuntimeSetupSchema(BaseModel):
    """Declarative sandbox runtime preparation declared by a module manifest."""
    model_config = ConfigDict(extra="forbid")

    env_vars: Dict[str, str] = Field(default_factory=dict)
    pre_exec_hooks: List[str] = Field(default_factory=list)
    notes: Optional[str] = None


class SlotSpec(BaseModel):
    """Canonical 5-axis morphism domain/codomain slot specification."""
    model_config = ConfigDict(extra="forbid")

    carrier: str
    typestate: str = "any"
    accepted_states: List[str] = Field(default_factory=list)
    properties: Dict[str, Any] = Field(default_factory=dict)
    property_polymorphic: bool = False
    axes: Dict[str, Any] = Field(default_factory=dict)
    invariants: List[str] = Field(default_factory=list)
    value_class: Literal["data", "literal", "external_asset", "identifier", "enum"] = "data"
    resource_mode: Literal["value", "acquire", "borrow", "borrow_mut", "release"] = "value"
    required: bool = True
    default_value: Optional[Any] = None
    enum_values: Optional[List[Any]] = None
    description: Optional[str] = None
    slot_role: Optional[str] = None
    io_direction: Optional[Literal["read", "write", "read_write"]] = None
    module: Optional[str] = None
    unit: Optional[str] = None
    qualifier_tags: List[str] = Field(default_factory=list)
    isotropic_scalar_broadcast: bool = False
    isotropic_arity: Optional[int] = None
    mutates_property: Optional[str] = None
    hole_spec: Optional[Dict[str, Any]] = None
    record_fields: Optional[Dict[str, str]] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_shorthand(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        if not d.get("value_class"):
            d["value_class"] = derive_value_class(d)
        if d.get("accepted_states") is None:
            d["accepted_states"] = []
        if d.get("properties") is None:
            d["properties"] = {}
        if d.get("axes") is None:
            d["axes"] = {}
        if d.get("invariants") is None:
            d["invariants"] = []
        if d.get("qualifier_tags") is None:
            d["qualifier_tags"] = []
        return d

    @model_validator(mode="after")
    def _validate_refinements_satisfiable(self) -> "SlotSpec":
        if self.invariants:
            try:
                from .type_system import RefinementAlgebra
            except (ImportError, ValueError):
                from type_system import RefinementAlgebra
            ref = RefinementAlgebra.from_invariants(self.invariants)
            if ref.unsatisfiable:
                raise ValueError(f"Unsatisfiable slot invariants: {ref.unsat_reason}")
        return self

    def canonical_signature(self, default_module: str = "") -> Dict[str, Any]:
        """Return canonical module-namespaced signature dict for this slot."""
        mod = str(self.module or default_module or "").strip().lower()
        ts = normalize_typestate(self.typestate, mod)
        norm_acc = [
            normalize_typestate(s, mod)
            for s in (self.accepted_states or ())
            if str(s or "").strip()
        ]
        return {
            "carrier": str(self.carrier or "any").strip(),
            "properties": dict(self.properties or ()),
            "property_polymorphic": bool(self.property_polymorphic),
            "axes": dict(self.axes or ()),
            "typestate": ts,
            "accepted_states": norm_acc,
            "invariants": list(self.invariants or ()),
            "resource_mode": self.resource_mode,
            "value_class": self.value_class,
            "module": mod,
            "unit": self.unit,
            "qualifier_tags": list(self.qualifier_tags or ()),
            "isotropic_arity": self.isotropic_arity,
            "mutates_property": self.mutates_property,
            "hole_spec": dict(self.hole_spec) if isinstance(self.hole_spec, dict) else None,
            "record_fields": dict(self.record_fields) if isinstance(self.record_fields, dict) else None,
        }


class MorphismSpec(BaseModel):
    """Canonical typed morphism specification."""
    model_config = ConfigDict(extra="forbid")

    morphism_id: str
    module_name: str = ""
    sub_namespace: Optional[str] = None
    docstring: str = ""
    code_template: str = ""
    code_templates: Dict[str, str] = Field(default_factory=dict)
    dependencies: List[str] = Field(default_factory=list)
    domain: Dict[str, SlotSpec] = Field(default_factory=dict)
    codomain: Dict[str, SlotSpec] = Field(default_factory=dict)
    primary_domain_slot: Optional[str] = None
    primary_codomain_slot: Optional[str] = None
    effects: List[Union[ConditionPredicate, str, Dict[str, Any]]] = Field(default_factory=list)
    ambient_effects: List[AmbientEffectSpec] = Field(default_factory=list)
    effect_rows: List[str] = Field(default_factory=list)
    handled_effects: List[str] = Field(default_factory=list)
    allowed_effect_rows: Optional[List[str]] = None
    mutation_type: str = "pure"
    coercion_spec: Optional[CoercionSpec] = None
    polymorphic_propagation: Optional[PolymorphicPropagationSchema] = None
    is_context_manager: bool = False
    inverse_of: Optional[str] = None
    is_natural_transformation: bool = False
    prerequisite_safe: bool = False
    requires_explicit_intent: bool = False
    row_effect: Optional[str] = None
    row_key_slots: List[str] = Field(default_factory=list)
    deprecated_replacement: Optional[str] = None
    is_synthetic_fixture: bool = False
    provenance: str = "compiled_manifest"

    @field_validator("code_template", mode="before")
    @classmethod
    def validate_template_syntax(cls, v: Any) -> str:
        if v is None:
            return ""
        v_str = str(v)
        if not v_str.strip():
            return v_str
        try:
            from .language_backend import validate_placeholder_braces
        except ImportError:
            from language_backend import validate_placeholder_braces
        if not validate_placeholder_braces(v_str):
            raise ValueError(f"Unbalanced placeholder braces in code_template: {v_str}")
        return v_str

    def model_post_init(self, __context: Any) -> None:
        if not self.code_template and self.code_templates:
            try:
                from .language_backend import get_active_language_backend
            except ImportError:
                from language_backend import get_active_language_backend
            self.code_template = get_active_language_backend().select_morphism_template(self)

    @property
    def primary_input(self) -> Optional[SlotSpec]:
        if not self.domain:
            return None
        if self.primary_domain_slot and self.primary_domain_slot in self.domain:
            return self.domain[self.primary_domain_slot]
        required = [s for s in self.domain.values() if s.required]
        if required:
            data_slots = [s for s in required if s.value_class == "data"]
            return data_slots[0] if data_slots else required[0]
        return next(iter(self.domain.values()))

    @property
    def primary_output(self) -> Optional[SlotSpec]:
        if not self.codomain:
            return None
        if self.primary_codomain_slot and self.primary_codomain_slot in self.codomain:
            return self.codomain[self.primary_codomain_slot]
        return next(iter(self.codomain.values()))


class TraitInstanceDecl(BaseModel):
    """Declarative binding asserting a domain carrier implements an algebraic trait."""
    model_config = ConfigDict(extra="forbid")

    carrier: str
    trait: str
    priority: int = 10


class ModuleManifest(BaseModel):
    """Canonical single-file STRATA subcategory / module manifest schema."""
    model_config = ConfigDict(extra="forbid")

    module: str
    version: str = "0.1.0-alpha"
    description: str = ""
    is_core: bool = False
    aliases: List[str] = Field(default_factory=list)
    depends_on: List[str] = Field(default_factory=list)
    imports: List[str] = Field(default_factory=list)
    trait_instances: List[TraitInstanceDecl] = Field(default_factory=list)
    types: Dict[str, Any] = Field(default_factory=dict)
    top_types: List[str] = Field(default_factory=list)
    property_schema: Dict[str, PropertyLawSpec] = Field(default_factory=dict)
    axis_schema: Dict[str, AxisAlgebraSpec] = Field(default_factory=dict)
    effect_grades: Dict[str, Literal["pure", "alloc", "mutating", "external_io"]] = Field(default_factory=dict)
    effect_row_vocabulary: List[str] = Field(default_factory=list)
    pure_methods: List[str] = Field(default_factory=list)
    typestates: Optional[TypestateVocabularySchema] = None
    formats: Dict[str, FormatSpec] = Field(default_factory=dict)
    units: Dict[str, UnitSpec] = Field(default_factory=dict)
    runtime_setup: Optional[RuntimeSetupSchema] = None
    language_spec: Optional[LanguageSpec] = None
    morphisms: List[MorphismSpec] = Field(default_factory=list)

    @field_validator("types", mode="before")
    @classmethod
    def _normalize_types(cls, v: Any) -> Dict[str, Any]:
        if v is None:
            return {}
        if isinstance(v, list):
            raise ValueError(
                "ModuleManifest.types must be a dict mapping type_name -> spec; legacy list format is forbidden."
            )
        if isinstance(v, dict):
            return v
        raise ValueError(f"ModuleManifest.types must be a dict, got {type(v).__name__}.")

    @field_validator("formats", mode="before")
    @classmethod
    def _normalize_formats(cls, v: Any) -> Dict[str, Any]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError(f"ModuleManifest.formats must be a dict, got {type(v).__name__}.")
        out: Dict[str, Any] = {}
        for k, entry in v.items():
            if isinstance(entry, dict):
                item = dict(entry)
                item.setdefault("format_id", str(k))
                out[str(k)] = item
            else:
                out[str(k)] = entry
        return out

    @field_validator("units", mode="before")
    @classmethod
    def _normalize_units(cls, v: Any) -> Dict[str, Any]:
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError(f"ModuleManifest.units must be a dict, got {type(v).__name__}.")
        out: Dict[str, Any] = {}
        for k, entry in v.items():
            if isinstance(entry, dict):
                item = dict(entry)
                item.setdefault("symbol", str(k))
                out[str(k)] = item
            else:
                out[str(k)] = entry
        return out

    @field_validator("typestates", mode="before")
    @classmethod
    def _normalize_typestates(cls, v: Any) -> Optional[TypestateVocabularySchema]:
        if v is None or isinstance(v, TypestateVocabularySchema):
            return v
        if isinstance(v, dict):
            return TypestateVocabularySchema(**v)
        if isinstance(v, (list, tuple)):
            return TypestateVocabularySchema(module="generic", states=list(v))
        return None

    def model_post_init(self, __context: Any) -> None:
        if self.language_spec is not None:
            try:
                from .language_backend import get_language_backend
            except ImportError:
                from language_backend import get_language_backend
            backend = get_language_backend(self.language_spec)
            for morphism in self.morphisms:
                tmpl = backend.select_morphism_template(morphism)
                if tmpl:
                    ok, err = backend.validate_syntax(tmpl, allow_placeholders=True)
                    if not ok:
                        raise ValueError(
                            f"Invalid {self.language_spec.name} template in {morphism.morphism_id}: {tmpl}. Error: {err}"
                        )
