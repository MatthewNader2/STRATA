"""
src/schema.py — Canonical pre-alpha module-agnostic STRATA manifest, morphism, slot, and language specification schemas,
plus single-source structural type/state helpers shared across the unified engine.
"""
from __future__ import annotations

from typing import Any, Collection, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


TOP_CARRIERS: Tuple[str, ...] = ("", "any", "object", "*", "top", "unknown", "generic", "\u22a4")
TOP_STATES: Tuple[str, ...] = ("", "any", "*", "default", "top", "unregistered", "unbound", "\u22a4")
UNIVERSAL_TOP_SYMBOLS: Tuple[str, ...] = ("any", "*", "top", "unknown", "generic", "\u22a4")
DEFAULT_STATE_SYMBOLS: Tuple[str, ...] = TOP_STATES
UNIVERSAL_BOTTOM_SYMBOLS: Tuple[str, ...] = ("void", "unit", "never", "bottom", "\u22a5")

EXTENT_EFFECT_KINDS: Tuple[str, ...] = ("extent_mutation", "dedup", "schema_removal")
COMPONENT_CLEAN_EFFECT_KINDS: Tuple[str, ...] = ("clean", "component_transform")
DESTRUCTIVE_OR_CLEAN_EFFECT_KINDS: Tuple[str, ...] = ("clean", "dedup", "extent_mutation", "schema_removal")

_CONFIG_SLOT_ROLES: Tuple[str, ...] = ("config", "configuration", "literal_parameter", "parameter", "dim_size")
_LITERAL_CARRIER_BASES: Tuple[str, ...] = ("int", "float", "bool", "str", "tuple")
_ENFORCED_PRIMITIVE_CARRIER_BASES: Tuple[str, ...] = (
    "int", "integer", "float", "number", "bool", "boolean", "str", "string", "list", "tuple", "dict"
)
_NUMERIC_CARRIER_BASES: Tuple[str, ...] = ("int", "integer", "float", "number", "scalar")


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
    layout = get_attr(slot, "layout", None)
    rank = get_attr(layout, "rank", None)
    dtype = str(get_attr(layout, "dtype", None) or "").strip().lower()
    res_mode = str(get_attr(slot, "resource_mode", "value") or "value").strip().lower()
    if role in _CONFIG_SLOT_ROLES and res_mode == "value":
        carrier = get_attr(slot, "carrier", None)
        if is_literal_config_carrier(carrier) or (rank == 0 and dtype != "composite_record"):
            return "literal"
    return "data"


def _looks_like_quantity_text(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return False
    if s[0] in ("+", "-"):
        s = s[1:].strip()
    return bool(s) and (s[0].isdigit() or (s[0] == "." and len(s) > 1 and s[1].isdigit()))


def _value_compatible_with_slot(val: Any, s_obj: Any) -> bool:
    """Return True iff Python runtime value `val` is carrier-compatible with `s_obj`."""
    car = str(get_attr(s_obj, "carrier", None) or "").strip()
    base = car.split("[", 1)[0].strip().lower()
    if base in TOP_CARRIERS:
        return True
    if isinstance(val, bool):
        return base in ("bool", "boolean")
    if isinstance(val, (int, float)):
        if base in ("int", "integer"):
            return isinstance(val, int) or float(val).is_integer()
        if base == "axis":
            return isinstance(val, int) or float(val).is_integer()
        return base in ("float", "number", "scalar")
    if isinstance(val, str):
        if base in _NUMERIC_CARRIER_BASES and get_attr(s_obj, "unit", None):
            return _looks_like_quantity_text(val)
        return base in ("str", "string", "axis")
    if isinstance(val, (list, tuple)):
        return base in ("list", "tuple", "sequence", "array", "ndarray")
    if isinstance(val, dict):
        return base in ("dict", "mapping", "object")
    return True


def is_value_compatible_with_slot(val: Any, s_obj: Any) -> bool:
    """Return True iff Python runtime value `val` is carrier-compatible with slot `s_obj`."""
    return _value_compatible_with_slot(val, s_obj)


def is_value_compatible_with_primitive_carrier(val: Any, s_obj: Any) -> bool:
    """Enforce Python value compatibility on primitive/container carriers while permitting custom subtypes."""
    car = str(get_attr(s_obj, "carrier", None) or "").strip()
    base = car.split("[", 1)[0].strip().lower()
    if base not in _ENFORCED_PRIMITIVE_CARRIER_BASES:
        return True
    return _value_compatible_with_slot(val, s_obj)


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
    2. Casefolded & singular/plural normalization
    3. Underscore/hyphen/whitespace-collapsed equality (`pet friendly` -> `pet_friendly`)
    4. Unambiguous alphanumeric stem match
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
    if v_low.endswith("s") and len(v_low) > 2:
        v_variants.add(v_low[:-1])
    elif v_low:
        v_variants.add(v_low + "s")
    if v_norm.endswith("s") and len(v_norm) > 2:
        v_variants.add(v_norm[:-1])
    elif v_norm:
        v_variants.add(v_norm + "s")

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
    if len(v_norm) >= 4:
        stem_matches = []
        for ev in enum_vals:
            unw = _unwrap_quoted_enum(ev)
            ev_norm = " ".join(str(unw).strip().lower().replace("_", " ").replace("-", " ").split())
            if len(ev_norm) >= 4 and (v_norm.startswith(ev_norm) or ev_norm.startswith(v_norm)):
                stem_matches.append(unw)
        if len(stem_matches) == 1:
            return True, stem_matches[0]
    return False, val


def validate_enum_slot_value(
    val: Any,
    slot_or_enum_vals: Any,
    *,
    carrier: Optional[str] = None,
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
    car_low = car_raw.strip().lower()
    is_seq_car = car_low.startswith(("list", "tuple", "sequence", "array", "set"))
    if isinstance(val, (list, tuple)) and (is_seq_car or isinstance(val, list)):
        if len(val) == 0:
            return False, val
        out_items: List[Any] = []
        for el in val:
            ok_el, canon_el = canonicalize_enum_member(el, enum_vals)
            if not ok_el:
                return False, val
            out_items.append(canon_el)
        return True, (tuple(out_items) if isinstance(val, tuple) else out_items)
    if is_seq_car and isinstance(val, str):
        ok_s, canon_s = canonicalize_enum_member(val, enum_vals)
        if ok_s:
            return True, [canon_s]
        return False, val
    return canonicalize_enum_member(val, enum_vals)


def _homogeneous_fixed_tuple_info(car: str) -> Optional[Tuple[int, str]]:
    """Return `(arity, element_base)` when `car` is `tuple[T, T, ...]` with fixed arity >= 2."""
    raw = str(car or "").strip()
    if "[" not in raw or not raw.endswith("]"):
        return None
    head = raw.split("[", 1)[0].strip().lower()
    if head != "tuple":
        return None
    inner = raw[raw.find("[") + 1 : -1].strip()
    if not inner or "..." in inner:
        return None
    parts = [p.strip().lower() for p in inner.split(",") if p.strip()]
    if len(parts) < 2:
        return None
    norm_map = {"integer": "int", "number": "float", "boolean": "bool", "string": "str"}
    norm_parts = [norm_map.get(p, p) for p in parts]
    if len(set(norm_parts)) != 1:
        return None
    return len(norm_parts), norm_parts[0]


def coerce_literal_for_slot(
    val: Any,
    s_obj: Any,
    *,
    unit_algebra: Any = None,
) -> Any:
    """Perform exact schema-guided literal conversions (unit algebra, JSON list->tuple, isotropic tuple, enum, int<->float)."""
    if val is None or s_obj is None:
        return val
    slot_unit = get_attr(s_obj, "unit", None)
    if slot_unit and unit_algebra is not None:
        ok_u, conv_val, err_u = unit_algebra.coerce_value(val, slot_unit)
        if not ok_u:
            raise ValueError(err_u or f"Unit mismatch for slot expecting '{slot_unit}'")
        val = conv_val
    car = str(get_attr(s_obj, "carrier", None) or "").strip()
    base = car.split("[", 1)[0].strip().lower()
    if base == "tuple":
        fixed_info = _homogeneous_fixed_tuple_info(car)
        if fixed_info is not None:
            arity, elem_base = fixed_info
            scalar_cand = val
            has_single = False
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                has_single = True
            elif isinstance(val, (list, tuple)) and len(val) == 1:
                scalar_cand = val[0]
                has_single = True
            if has_single:
                if elem_base == "int" and isinstance(scalar_cand, float) and scalar_cand.is_integer():
                    scalar_cand = int(scalar_cand)
                elif elem_base == "float" and isinstance(scalar_cand, int) and not isinstance(scalar_cand, bool):
                    scalar_cand = float(scalar_cand)
                return tuple([scalar_cand] * arity)
        if isinstance(val, list):
            return tuple(val)
    enum_vals = get_attr(s_obj, "enum_values", None) or ()
    if enum_vals and derive_value_class(s_obj) == "enum":
        ok_e, canon_val = validate_enum_slot_value(val, enum_vals, carrier=car)
        if ok_e:
            val = canon_val
    if base in ("float", "number", "scalar") and isinstance(val, int) and not isinstance(val, bool):
        return float(val)
    if base in ("int", "integer"):
        if isinstance(val, float) and val.is_integer():
            return int(val)
        if isinstance(val, str):
            s_v = val.strip()
            if s_v.lstrip("+-").isdigit() and s_v not in ("+", "-"):
                return int(s_v)
    if base == "axis":
        if isinstance(val, float) and not isinstance(val, bool) and val.is_integer():
            return int(val)
        if isinstance(val, str):
            s_v = val.strip()
            if s_v.lstrip("+-").isdigit() and s_v not in ("+", "-"):
                return int(s_v)
    elif (
        isinstance(get_attr(s_obj, "default_value", None), int)
        and not isinstance(get_attr(s_obj, "default_value", None), bool)
        and isinstance(val, str)
    ):
        s_v = val.strip()
        if s_v.lstrip("+-").isdigit() and s_v not in ("+", "-"):
            return int(s_v)
    return val


def is_egress_asset_slot(slot: Any) -> bool:
    """Return True iff an external_asset slot designates a write/output destination path."""
    if derive_value_class(slot) != "external_asset":
        return False
    role = str(get_attr(slot, "slot_role", None) or "").strip().lower()
    if role in ("destination", "egress", "output_path", "output_file"):
        return True
    ts = str(get_attr(slot, "typestate", None) or "").strip().lower()
    bare_ts = ts.split("::", 1)[-1] if "::" in ts else ts
    return bare_ts == "destination_path"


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


def morphism_has_effect_kind(morphism: Any, kinds: Collection[str]) -> bool:
    """Return True iff any declared effect on `morphism` has `effect_kind` in `kinds`."""
    return any(get_effect_kind(e) in kinds for e in (get_attr(morphism, "effects", None) or ()))


def is_coercion_morphism(morphism: Any) -> bool:
    """Return True iff `morphism` carries an explicit coercion_spec declaration."""
    if morphism is None:
        return False
    return get_attr(morphism, "coercion_spec", None) is not None


class FormatSpec(BaseModel):
    """Declarative media/file format node in the Universe Format Ontology."""
    model_config = ConfigDict(extra="forbid")

    format_id: str
    modality: str
    parent_format: Optional[str] = None
    extensions: List[str] = Field(default_factory=list)
    mime_types: List[str] = Field(default_factory=list)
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
    null_literal: str = "None"
    bool_literals: List[str] = Field(default_factory=lambda: ["True", "False"])
    empty_collection_literals: List[str] = Field(default_factory=lambda: ["[]", "()"])
    method_receiver_names: List[str] = Field(default_factory=lambda: ["self", "cls"])
    debug_builtins: List[str] = Field(default_factory=list)
    union_type_constructors: List[str] = Field(default_factory=lambda: ["Union"])
    noop_statement: str = "pass"
    return_keyword: str = "return"
    loop_keyword: str = "for"
    loop_in_keyword: str = "in"
    block_suffix: str = ":"
    container_constructors: Dict[str, str] = Field(default_factory=dict)
    collection_append_templates: Dict[str, str] = Field(default_factory=dict)
    reserved_keywords: List[str] = Field(default_factory=list)
    import_keywords: List[str] = Field(default_factory=lambda: ["import"])
    from_import_keywords: List[str] = Field(default_factory=lambda: ["from"])
    alias_keyword: str = "as"
    literal_formatters: Dict[str, str] = Field(default_factory=dict)
    generic_variance_defaults: Dict[str, List[str]] = Field(default_factory=dict)
    functor_map_templates: Dict[str, str] = Field(default_factory=dict)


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


class LayoutContract(BaseModel):
    """Axis 2: Dimensional, structural, and element-dtype contract."""
    model_config = ConfigDict(extra="forbid")

    rank: Optional[Union[int, str]] = None
    shape: Optional[List[Union[int, str, None]]] = None
    dtype: Optional[str] = None
    rank_polymorphic: bool = False
    channel_count: Optional[int] = None
    channel_axis: Optional[int] = None
    length: Optional[Union[int, str]] = None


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

    preserves_layout: bool = False
    preserves_dtype: bool = False
    preserves_typestate: bool = False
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
    layout: Optional[LayoutContract] = None
    invariants: List[str] = Field(default_factory=list)
    value_class: Literal["data", "literal", "external_asset", "identifier", "enum"] = "data"
    resource_mode: Literal["value", "acquire", "borrow", "release"] = "value"
    required: bool = True
    default_value: Optional[Any] = None
    enum_values: Optional[List[Any]] = None
    description: Optional[str] = None
    slot_role: Optional[str] = None
    module: Optional[str] = None
    unit: Optional[str] = None
    qualifier_tags: List[str] = Field(default_factory=list)
    schema_meta: Optional[Dict[str, Any]] = None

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
            "layout": self.layout.model_dump() if self.layout is not None else None,
            "typestate": ts,
            "accepted_states": norm_acc,
            "invariants": list(self.invariants or ()),
            "resource_mode": self.resource_mode,
            "value_class": self.value_class,
            "module": mod,
            "unit": self.unit,
            "qualifier_tags": list(self.qualifier_tags or ()),
            "schema_meta": dict(self.schema_meta) if isinstance(self.schema_meta, dict) else None,
        }


class MorphismSpec(BaseModel):
    """Canonical module-agnostic morphism specification."""
    model_config = ConfigDict(extra="forbid")

    morphism_id: str
    module_name: str = ""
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
    mutation_type: str = "pure"
    coercion_spec: Optional[CoercionSpec] = None
    polymorphic_propagation: Optional[PolymorphicPropagationSchema] = None
    is_context_manager: bool = False
    inverse_of: Optional[str] = None
    is_natural_transformation: bool = False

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


class ModuleManifest(BaseModel):
    """Canonical single-file STRATA subcategory / module manifest schema."""
    model_config = ConfigDict(extra="forbid")

    module: str
    version: str = "0.1.0-alpha"
    description: str = ""
    is_core: bool = False
    aliases: List[str] = Field(default_factory=list)
    imports: List[str] = Field(default_factory=list)
    types: Dict[str, Any] = Field(default_factory=dict)
    top_types: List[str] = Field(default_factory=list)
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
