"""
src/coercion_graph.py — Formal 4-Component Object Unification & Coherent Coercion Subcategory.

Discovers k-hop representation conversions dynamically across whatever module manifests
are loaded, restricted strictly to declared coercion morphisms (`coercion_spec.is_coercion`)
with two-tier coercion coherence (Tier-1 lossless isomorphisms vs Tier-2 intent/lossy coercions).
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from .config import settings
    from .schema import (
        TOP_CARRIERS,
        TOP_STATES,
        VOID_CARRIERS,
        EffectGrade,
        derive_value_class,
        get_attr,
        morphism_effect_grade,
        normalize_typestate,
    )
    from .type_system import (
        REFINEMENT_SAT,
        AxisAlgebra,
        CarrierLattice,
        PropertyAlgebra,
        RefinementAlgebra,
        UnificationEnv,
        format_carrier,
        parse_carrier,
    )
except (ImportError, ValueError):
    from config import settings
    from schema import (
        TOP_CARRIERS,
        TOP_STATES,
        VOID_CARRIERS,
        EffectGrade,
        derive_value_class,
        get_attr,
        morphism_effect_grade,
        normalize_typestate,
    )
    from type_system import (
        REFINEMENT_SAT,
        AxisAlgebra,
        CarrierLattice,
        PropertyAlgebra,
        RefinementAlgebra,
        UnificationEnv,
        format_carrier,
        parse_carrier,
    )

_get = get_attr
_derive_value_class = derive_value_class


def _freeze_prop_val(val: Any) -> Any:
    if isinstance(val, dict):
        return tuple(sorted((str(k), _freeze_prop_val(v)) for k, v in val.items()))
    if isinstance(val, (list, tuple, set)):
        return tuple(_freeze_prop_val(x) for x in val)
    return val


def _freeze_properties(raw: Any) -> Tuple[Tuple[str, Any], ...]:
    if not raw:
        return ()
    if isinstance(raw, dict):
        return tuple(
            sorted(
                (str(k).strip().lower(), _freeze_prop_val(v))
                for k, v in raw.items()
                if str(k).strip() and v is not None
            )
        )
    if isinstance(raw, tuple):
        return tuple(
            sorted(
                (str(k).strip().lower(), _freeze_prop_val(v))
                for k, v in raw
                if str(k).strip() and v is not None
            )
        )
    return ()


@dataclass(frozen=True)
class ObjectSignature:
    """5-Axis Graded Object Type T = <carrier, properties, (typestate, resource_mode), invariants, effect_context>."""

    carrier: str
    typestate: str = "any"
    accepted_states: Tuple[str, ...] = ()
    module: str = ""
    properties: Tuple[Tuple[str, Any], ...] = ()
    property_polymorphic: bool = False
    invariants: Tuple[str, ...] = ()
    resource_mode: str = "value"
    qualifier_tags: Tuple[str, ...] = ()
    unit: Optional[str] = None
    extra_axes: Tuple[Tuple[str, Any], ...] = ()
    is_type_var: bool = False
    is_dynamic: bool = False

    def props_dict(self) -> Dict[str, Any]:
        return dict(self.properties)

    def axes_dict(self) -> Dict[str, Any]:
        return dict(self.extra_axes)

    @classmethod
    def from_slot(cls, slot: Any, morphism_module: str = "") -> "ObjectSignature":
        mod = str(get_attr(slot, "module", None) or morphism_module or "").strip().lower()
        carrier = str(get_attr(slot, "carrier", None) or "any").strip()

        raw_ts = get_attr(slot, "typestate", None)
        ts = normalize_typestate(str(raw_ts or "any"), mod)

        raw_acc = get_attr(slot, "accepted_states", ()) or ()
        acc_list = [normalize_typestate(str(s), mod) for s in raw_acc if str(s or "").strip()]
        accepted_states = tuple(dict.fromkeys(acc_list))

        properties = _freeze_properties(get_attr(slot, "properties", None))
        property_polymorphic = bool(get_attr(slot, "property_polymorphic", False))

        raw_inv = get_attr(slot, "invariants", ()) or ()
        invs = tuple(sorted({str(x).strip().lower() for x in raw_inv if str(x).strip()}))

        res_mode = str(get_attr(slot, "resource_mode", "value") or "value").strip().lower()
        if res_mode not in ("value", "acquire", "borrow", "borrow_mut", "release"):
            res_mode = "value"

        raw_quals = get_attr(slot, "qualifier_tags", ()) or ()
        quals = tuple(sorted({str(q).strip().lower() for q in raw_quals if str(q).strip()}))

        raw_unit = get_attr(slot, "unit", None)
        unit = str(raw_unit).strip() if raw_unit is not None and str(raw_unit).strip() else None

        extra_axes = _freeze_properties(get_attr(slot, "axes", None))

        return cls(
            carrier=carrier,
            typestate=ts,
            accepted_states=accepted_states,
            module=mod,
            properties=properties,
            property_polymorphic=property_polymorphic,
            invariants=invs,
            resource_mode=res_mode,
            qualifier_tags=quals,
            unit=unit,
            extra_axes=extra_axes,
        )


    def state_key(self) -> Tuple[Any, ...]:
        return (
            self.carrier.lower(),
            self.typestate.lower(),
            self.properties,
            self.invariants,
            self.qualifier_tags,
            self.unit or "",
            self.extra_axes,
            self.is_type_var,
            self.is_dynamic,
        )

    def endpoint_key(self) -> str:
        """Exact canonical key covering all fields read by `signatures_unify`."""
        return repr((self.state_key(), self.accepted_states, self.module, self.property_polymorphic))


def is_object_signature(obj: Any) -> bool:
    """Structural protocol check immune to dual-path imports (`coercion_graph` vs `src.coercion_graph`)."""
    if isinstance(obj, ObjectSignature):
        return True
    if obj is None or isinstance(obj, (str, bytes, int, float, bool, list, tuple, set, dict)):
        return False
    cls = type(obj)
    return (
        cls.__name__ == "ObjectSignature"
        and hasattr(obj, "carrier")
        and hasattr(obj, "typestate")
        and hasattr(obj, "properties")
        and hasattr(obj, "resource_mode")
    )


def coerce_object_signature(obj: Any) -> Optional[ObjectSignature]:
    """Re-materialize an `ObjectSignature` imported via another module alias into the canonical class."""
    if isinstance(obj, ObjectSignature):
        return obj
    if not is_object_signature(obj):
        return None
    try:
        return ObjectSignature(
            carrier=str(getattr(obj, "carrier", "any") or "any"),
            typestate=str(getattr(obj, "typestate", "any") or "any"),
            accepted_states=tuple(getattr(obj, "accepted_states", ()) or ()),
            module=str(getattr(obj, "module", "") or ""),
            properties=tuple(getattr(obj, "properties", ()) or ()),
            property_polymorphic=bool(getattr(obj, "property_polymorphic", False)),
            invariants=tuple(getattr(obj, "invariants", ()) or ()),
            resource_mode=str(getattr(obj, "resource_mode", "value") or "value"),
            qualifier_tags=tuple(getattr(obj, "qualifier_tags", ()) or ()),
            unit=getattr(obj, "unit", None),
            extra_axes=tuple(getattr(obj, "extra_axes", ()) or ()),
            is_type_var=bool(getattr(obj, "is_type_var", False)),
            is_dynamic=bool(getattr(obj, "is_dynamic", False)),
        )
    except Exception:
        return None


def _carrier_free_vars(ct: Any) -> Set[str]:
    if getattr(ct, "is_ellipsis", False):
        return set()
    if getattr(ct, "is_var", False):
        h = str(ct.head)
        return {h.upper() if len(h) == 1 else h}
    free: Set[str] = set()
    for a in (getattr(ct, "args", ()) or ()):
        free.update(_carrier_free_vars(a))
    return free


def instantiate_signature(
    sig: ObjectSignature,
    uenv: UnificationEnv,
    *,
    property_schema: Optional[Dict[str, Any]] = None,
) -> Tuple[ObjectSignature, Set[str]]:
    """Substitute carrier and Axis-2 structural property bindings from `uenv` into `sig`."""
    sub_ct, free_vars = uenv.substitute_carrier(parse_carrier(sig.carrier))
    new_carrier = format_carrier(sub_ct)

    new_props = sig.properties
    if sig.properties and uenv.prop_vars:
        sub_p = PropertyAlgebra.substitute_properties(sig.props_dict(), property_schema, uenv)
        new_props = _freeze_properties(sub_p)

    inst = ObjectSignature(
        carrier=new_carrier,
        typestate=sig.typestate,
        accepted_states=sig.accepted_states,
        module=sig.module,
        properties=new_props,
        property_polymorphic=sig.property_polymorphic,
        invariants=sig.invariants,
        resource_mode=sig.resource_mode,
        qualifier_tags=sig.qualifier_tags,
        unit=sig.unit,
        extra_axes=sig.extra_axes,
        is_type_var=sig.is_type_var,
        is_dynamic=sig.is_dynamic,
    )
    return inst, free_vars


def signatures_unify(
    prod: ObjectSignature,
    cons: ObjectSignature,
    lattice: Any,
    *,
    uenv: Optional[UnificationEnv] = None,
    strict_layout: bool = True,
) -> bool:
    """
    Formal 4-component unification check with universal Axis-2 property semantics and UnificationEnv:
      1. Parametric/multi-parent carrier subtyping under declarative variance
      2. Manifest-declared structural property unification (strict unless `property_polymorphic=True`)
      3. Multi-parent typestate DAG + disjunctive acceptance set + qualifier tags
      4. Tri-valued decidable refinement entailment & unit compatibility
    """
    work = uenv.copy() if uenv is not None else UnificationEnv()
    property_schema = getattr(lattice, "property_schema", None) or {}

    p_car_l = prod.carrier.strip().lower()
    c_car_l = cons.carrier.strip().lower()
    if p_car_l in VOID_CARRIERS:
        return c_car_l in VOID_CARRIERS

    skip_props_and_state = False
    check_props_only_if_prod = False
    check_state_only_if_prod = False
    if prod.is_type_var and cons.resource_mode != "release":
        prod_ct = parse_carrier(prod.carrier)
        if prod_ct.bound is not None and cons.carrier.lower() not in TOP_CARRIERS:
            if not lattice.is_subtype_with_env(prod.carrier, cons.carrier, work):
                return False
        elif cons.carrier.lower() not in TOP_CARRIERS:
            lattice.is_subtype_with_env(cons.carrier, cons.carrier, work)
        # An unconstrained HM type variable (e.g. unannotated function parameter) instantiates
        # carrier/state/properties to the consumer; only check state/props if explicitly constrained.
        check_props_only_if_prod = not bool(prod.properties)
        check_state_only_if_prod = prod.typestate in TOP_STATES
    elif prod.is_dynamic and cons.resource_mode != "release":
        cons_concrete_contract = (
            cons.typestate not in TOP_STATES
            or (bool(cons.properties) and not cons.property_polymorphic)
            or bool(cons.extra_axes)
        )
        if cons_concrete_contract:
            return False
        if cons.carrier.lower() not in TOP_CARRIERS:
            lattice.is_subtype_with_env(cons.carrier, cons.carrier, work)
        skip_props_and_state = True
    elif cons.carrier.lower() not in TOP_CARRIERS:
        if not lattice.is_subtype_with_env(prod.carrier, cons.carrier, work):
            return False

    prod_props = prod.props_dict()
    cons_props = cons.props_dict()
    if not skip_props_and_state:
        if not check_props_only_if_prod and not PropertyAlgebra.unify_properties(
            prod_props,
            cons_props,
            property_schema,
            work,
            cons_poly=cons.property_polymorphic,
            strict=strict_layout,
        ):
            return False

        if not check_state_only_if_prod and not lattice.is_state_compatible(
            prod.typestate,
            cons.typestate,
            cons_accepted=cons.accepted_states,
            prod_module=prod.module,
            cons_module=cons.module,
        ):
            return False

    if cons.qualifier_tags and not set(cons.qualifier_tags).issubset(set(prod.qualifier_tags)):
        return False

    if cons.unit:
        if prod.unit is None:
            if strict_layout:
                return False
        elif prod.unit != cons.unit:
            return False

    if cons.invariants:
        prod_ref = RefinementAlgebra.from_invariants(prod.invariants)
        cons_ref = RefinementAlgebra.from_invariants(cons.invariants)
        if not prod_ref.entails(cons_ref, prod_props=prod_props):
            return False

    if cons.extra_axes:
        axis_schema = getattr(lattice, "axis_schema", None) or {}
        if not AxisAlgebra.unify_axes(prod.axes_dict(), cons.axes_dict(), axis_schema):
            return False

    if uenv is not None:
        uenv.update_from(work)
    return True


def propagate_polymorphic_signature(
    src_sig: Optional[ObjectSignature],
    dst_sig: ObjectSignature,
    morphism: Any,
) -> ObjectSignature:
    """Preserve structural properties, typestate, qualifier_tags, unit, or nominal carrier axes per `polymorphic_propagation`."""
    if src_sig is None:
        return dst_sig
    pp = get_attr(morphism, "polymorphic_propagation", None)
    if pp is None:
        return dst_sig

    pres_props = bool(get_attr(pp, "preserves_properties", False))
    pres_keys = {str(k).strip().lower() for k in (get_attr(pp, "preserved_property_keys", None) or ()) if str(k).strip()}
    pres_axes = bool(get_attr(pp, "preserves_axes", False))
    pres_axis_keys = {str(k).strip().lower() for k in (get_attr(pp, "preserved_axis_keys", None) or ()) if str(k).strip()}
    pres_ts = bool(get_attr(pp, "preserves_typestate", False))
    pres_sem = bool(get_attr(pp, "preserves_semantics", False))
    pres_nom = bool(get_attr(pp, "preserves_nominal", False))

    out_carrier = (
        src_sig.carrier
        if (pres_nom and dst_sig.carrier.lower() in TOP_CARRIERS)
        else dst_sig.carrier
    )
    out_ts = (
        src_sig.typestate
        if ((pres_ts or pres_sem) and dst_sig.typestate == "any")
        else dst_sig.typestate
    )
    out_mod = src_sig.module if (out_ts == src_sig.typestate and not dst_sig.module) else dst_sig.module

    out_props_dict = dst_sig.props_dict()
    if pres_props or pres_keys or pres_sem or pres_nom:
        for pk, pv in src_sig.properties:
            if not (pres_props or pk in pres_keys):
                continue
            cur_v = out_props_dict.get(pk)
            if PropertyAlgebra.is_symbolic_value(cur_v):
                out_props_dict[pk] = pv

    out_axes_dict = dst_sig.axes_dict()
    if pres_axes or pres_axis_keys or pres_sem:
        for ak, av in src_sig.extra_axes:
            if (pres_axes or pres_sem or ak in pres_axis_keys) and ak not in out_axes_dict:
                out_axes_dict[ak] = av

    out_quals = (
        tuple(sorted(set(dst_sig.qualifier_tags) | set(src_sig.qualifier_tags)))
        if (pres_ts or pres_sem)
        else dst_sig.qualifier_tags
    )
    out_unit = src_sig.unit if (pres_props and not dst_sig.unit) else dst_sig.unit
    out_is_tv = bool(
        dst_sig.is_type_var
        or (pres_nom and dst_sig.carrier.lower() in TOP_CARRIERS and src_sig.is_type_var)
    )
    out_is_dyn = bool(
        dst_sig.is_dynamic
        or (pres_nom and dst_sig.carrier.lower() in TOP_CARRIERS and src_sig.is_dynamic)
    )

    return ObjectSignature(
        carrier=out_carrier,
        typestate=out_ts,
        accepted_states=dst_sig.accepted_states,
        module=out_mod,
        properties=_freeze_properties(out_props_dict),
        property_polymorphic=dst_sig.property_polymorphic,
        invariants=dst_sig.invariants,
        resource_mode=dst_sig.resource_mode,
        is_dynamic=out_is_dyn,
        is_type_var=out_is_tv,
        qualifier_tags=out_quals,
        unit=out_unit,
        extra_axes=_freeze_properties(out_axes_dict),
    )


def join_object_signatures(
    a: ObjectSignature,
    b: ObjectSignature,
    lattice: Any,
) -> ObjectSignature:
    """Compute lattice join `a \\sqcup b` across carrier, properties, typestate, qualifier_tags, unit, and refinements."""
    j_carrier = lattice.join_carriers(a.carrier, b.carrier)
    j_ts = lattice.join_states(a.typestate, b.typestate, a.module, b.module)
    property_schema = getattr(lattice, "property_schema", None) or {}
    j_props_dict = PropertyAlgebra.join_properties(a.props_dict(), b.props_dict(), property_schema)
    j_poly = a.property_polymorphic or b.property_polymorphic
    j_invs = RefinementAlgebra.from_invariants(a.invariants).join(
        RefinementAlgebra.from_invariants(b.invariants)
    ).to_invariants()
    j_acc = tuple(s for s in a.accepted_states if s in b.accepted_states)
    j_mod = a.module if a.module == b.module else ""
    j_rm = a.resource_mode if a.resource_mode == b.resource_mode else "value"
    j_quals = tuple(sorted(set(a.qualifier_tags) & set(b.qualifier_tags)))
    j_unit = a.unit if a.unit == b.unit else None
    axis_schema = getattr(lattice, "axis_schema", None) or {}
    j_axes = AxisAlgebra.join_axes(a.axes_dict(), b.axes_dict(), axis_schema)
    j_is_tv = bool(
        (a.is_type_var and b.is_type_var)
        or (a.is_type_var and a.carrier == j_carrier)
        or (b.is_type_var and b.carrier == j_carrier)
    )
    j_is_dyn = bool(
        a.is_dynamic
        or b.is_dynamic
        or (j_carrier.strip().lower() in TOP_CARRIERS and not j_is_tv)
    )

    return ObjectSignature(
        carrier=j_carrier,
        typestate=j_ts,
        accepted_states=j_acc,
        module=j_mod,
        properties=_freeze_properties(j_props_dict),
        property_polymorphic=j_poly,
        invariants=j_invs,
        resource_mode=j_rm,
        is_dynamic=j_is_dyn,
        is_type_var=j_is_tv,
        qualifier_tags=j_quals,
        unit=j_unit,
        extra_axes=_freeze_properties(j_axes),
    )


@dataclass(frozen=True)
class CoercionEdge:
    morphism: Any
    morphism_id: str
    module: str
    domain_slot: str
    codomain_slot: str
    src: ObjectSignature
    dst: ObjectSignature
    cost: float
    lossy: bool
    deltas: Tuple[str, ...]
    requires_intent: bool = False
    is_isomorphism: bool = False
    inverse_morphism_id: Optional[str] = None


@dataclass(frozen=True)
class CoercionPath:
    edges: Tuple[CoercionEdge, ...]
    total_cost: float
    lossy: bool
    deltas: Tuple[str, ...]

    @property
    def hop_count(self) -> int:
        return len(self.edges)

    @property
    def morphism_ids(self) -> Tuple[str, ...]:
        return tuple(e.morphism_id for e in self.edges)

    @property
    def tier2_count(self) -> int:
        return sum(1 for e in self.edges if e.lossy or e.requires_intent)

    @property
    def is_tier2(self) -> bool:
        return bool(self.lossy or self.tier2_count > 0)


def _is_order_lossy(
    src: ObjectSignature,
    dst: ObjectSignature,
    property_schema: Dict[str, Any],
) -> bool:
    """Detect Axis-2 order/arity reduction purely from manifest property_schema (poset_order or arity_property)."""
    if not src.properties or not dst.properties or not property_schema:
        return False
    sp = src.props_dict()
    dp = dst.props_dict()
    arity_keys = {
        str(getattr(spec, "arity_property", None) or (spec.get("arity_property") if isinstance(spec, dict) else "")).strip().lower()
        for spec in property_schema.values()
        if getattr(spec, "law", None) == "indexed_product" or (isinstance(spec, dict) and spec.get("law") == "indexed_product")
    }
    for k, sv in sp.items():
        if k not in dp:
            continue
        dv = dp[k]
        if not (isinstance(sv, int) and not isinstance(sv, bool) and isinstance(dv, int) and not isinstance(dv, bool)):
            continue
        spec = property_schema.get(k)
        is_ge_poset = (
            spec is not None
            and (getattr(spec, "law", None) == "poset_order" or (isinstance(spec, dict) and spec.get("law") == "poset_order"))
            and (getattr(spec, "order", None) == "ge" or (isinstance(spec, dict) and spec.get("order") == "ge"))
        )
        if (k in arity_keys or is_ge_poset) and dv < sv:
            return True
    return False


def _compute_deltas(src: ObjectSignature, dst: ObjectSignature) -> Tuple[str, ...]:
    deltas: List[str] = []
    if src.carrier.lower() != dst.carrier.lower():
        deltas.append("carrier")
    if src.properties != dst.properties:
        deltas.append("properties")
    if src.typestate.lower() != dst.typestate.lower():
        deltas.append("typestate")
    if src.invariants != dst.invariants:
        deltas.append("invariants")
    if src.extra_axes != dst.extra_axes:
        s_ax = src.axes_dict()
        d_ax = dst.axes_dict()
        for ak in sorted(set(s_ax.keys()) | set(d_ax.keys())):
            if s_ax.get(ak) != d_ax.get(ak):
                deltas.append(f"axis:{ak}")
    return tuple(deltas)


def _apply_edge(cur_sig: ObjectSignature, edge: CoercionEdge) -> ObjectSignature:
    return propagate_polymorphic_signature(cur_sig, edge.dst, edge.morphism)


def _allows_tier2_step(edge: CoercionEdge, dst: ObjectSignature, lattice: Any, *, allow_lossy: bool) -> bool:
    """Coercion coherence guard for Tier-2 (lossy or intent-bearing) conversions."""
    if not (edge.lossy or edge.requires_intent):
        return True
    if not allow_lossy:
        return False
    if "carrier" in edge.deltas and dst.carrier.lower() not in TOP_CARRIERS and not lattice.is_subtype(edge.src.carrier, dst.carrier):
        return True
    if "typestate" in edge.deltas and dst.typestate != "any":
        return True
    if "properties" in edge.deltas and any(not PropertyAlgebra.is_symbolic_value(v) for _, v in dst.properties):
        return True
    if "invariants" in edge.deltas and bool(dst.invariants):
        return True
    if any(d.startswith("axis:") for d in edge.deltas) and bool(dst.extra_axes):
        return True
    return False


class CoercionSubcategory:
    """
    Coherent runtime subcategory C_coerce of representation-coercion morphisms.

    Only admits pure/immutable unary coercions explicitly marked with
    `coercion_spec.is_coercion = True`, enforcing Tier-1 vs Tier-2 coercion coherence.
    """

    def __init__(
        self,
        edges: Tuple[CoercionEdge, ...],
        lattice: Any,
        *,
        precomputed_paths: Optional[Dict[Tuple[str, str, bool], List[Tuple[str, ...]]]] = None,
    ) -> None:
        self.edges: Tuple[CoercionEdge, ...] = edges
        self.lattice = lattice
        self._edge_by_id: Dict[str, CoercionEdge] = {e.morphism_id: e for e in edges}
        self._edges_by_src_head: Dict[str, List[CoercionEdge]] = {}
        self._wildcard_edges: List[CoercionEdge] = []
        for edge in edges:
            src_ct = parse_carrier(edge.src.carrier)
            src_h = src_ct.head.lower()
            if edge.src.is_dynamic or src_ct.is_var or src_h in TOP_CARRIERS or src_h in ("union", "optional"):
                self._wildcard_edges.append(edge)
            else:
                self._edges_by_src_head.setdefault(src_h, []).append(edge)
        self._precomputed_paths: Dict[Tuple[str, str, bool], List[Tuple[str, ...]]] = dict(precomputed_paths or {})
        self._find_cache: Dict[Tuple[Any, ...], List[CoercionPath]] = {}
        self._graph_diameter_cache: Optional[int] = None
        self._iso_inverse: Dict[str, str] = self._compute_groupoid_core()

    def graph_diameter(self, *, max_cap: int = 16) -> int:
        """
        Compute exact finite directed shortest-path diameter across coercion endpoint states.
        Returns 0 when there are no coercion edges.
        """
        if not self.edges:
            return 0
        if max_cap == 16 and self._graph_diameter_cache is not None:
            return self._graph_diameter_cache

        rep_by_key: Dict[Tuple[Any, ...], ObjectSignature] = {}
        adj: Dict[Tuple[Any, ...], Set[Tuple[Any, ...]]] = {}
        for edge in self.edges:
            sk = edge.src.state_key()
            dk = edge.dst.state_key()
            rep_by_key.setdefault(sk, edge.src)
            rep_by_key.setdefault(dk, edge.dst)
            adj.setdefault(sk, set())
            adj.setdefault(dk, set())
            if sk != dk:
                adj[sk].add(dk)

        edges_by_src_head: Dict[str, List[CoercionEdge]] = {}
        wildcard_edges: List[CoercionEdge] = []
        for e2 in self.edges:
            sh = parse_carrier(e2.src.carrier).head.lower()
            if not sh or sh in TOP_CARRIERS:
                wildcard_edges.append(e2)
            else:
                edges_by_src_head.setdefault(sh, []).append(e2)
        for e1 in self.edges:
            d1 = e1.dst.state_key()
            dh = parse_carrier(e1.dst.carrier).head.lower()
            cand_heads = set(self.lattice.type_ancestors(dh).keys()) if (self.lattice and hasattr(self.lattice, "type_ancestors")) else {dh}
            cand_e2s: List[CoercionEdge] = list(wildcard_edges)
            for ch in cand_heads:
                cand_e2s.extend(edges_by_src_head.get(ch, ()))
            if not dh or dh in TOP_CARRIERS:
                cand_e2s = list(self.edges)
            for e2 in cand_e2s:
                s2 = e2.src.state_key()
                d2 = e2.dst.state_key()
                if d1 == s2 or d1 == d2:
                    continue
                if signatures_unify(e1.dst, e2.src, self.lattice):
                    adj[d1].add(d2)

        diam = 1
        nodes = list(adj.keys())
        for start in nodes:
            dist: Dict[Tuple[Any, ...], int] = {start: 0}
            queue: List[Tuple[Any, ...]] = [start]
            qi = 0
            while qi < len(queue):
                cur = queue[qi]
                qi += 1
                cd = dist[cur]
                if cd > diam:
                    diam = cd
                if cd >= max_cap:
                    continue
                for nxt in adj.get(cur, ()):
                    if nxt not in dist:
                        dist[nxt] = cd + 1
                        queue.append(nxt)

        result = max(1, min(int(max_cap), diam))
        if max_cap == 16:
            self._graph_diameter_cache = result
        return result

    def _compute_groupoid_core(self) -> Dict[str, str]:
        """Identify verified lossless isomorphism pairs Iso(C) within C_coerce."""
        inv_map: Dict[str, str] = {}
        tier1 = [e for e in self.edges if not e.lossy and not e.requires_intent]
        n = len(tier1)
        for i in range(n):
            e1 = tier1[i]
            for j in range(i + 1, n):
                e2 = tier1[j]
                if e1.morphism_id == e2.morphism_id:
                    continue
                explicit_link = (
                    e1.inverse_morphism_id == e2.morphism_id
                    or e2.inverse_morphism_id == e1.morphism_id
                )
                mutual_iso = e1.is_isomorphism and e2.is_isomorphism
                if not (explicit_link or mutual_iso):
                    continue
                if explicit_link:
                    dual_ok = (
                        signatures_unify(e1.dst, e2.src, self.lattice)
                        and signatures_unify(e2.dst, e1.src, self.lattice)
                    )
                else:
                    dual_ok = (
                        signatures_unify(e1.dst, e2.src, self.lattice)
                        and signatures_unify(e2.dst, e1.src, self.lattice)
                        and signatures_unify(e1.src, e2.dst, self.lattice)
                        and signatures_unify(e2.src, e1.dst, self.lattice)
                    )
                if dual_ok:
                    inv_map[e1.morphism_id] = e2.morphism_id
                    inv_map[e2.morphism_id] = e1.morphism_id
        return inv_map

    def is_isomorphism(self, morphism_id: str) -> bool:
        """Return True iff `morphism_id` belongs to a verified Groupoid Core pair in Iso(C)."""
        return str(morphism_id or "") in self._iso_inverse

    def inverse_of(self, morphism_id: str) -> Optional[str]:
        """Return the Groupoid Core inverse morphism_id for `morphism_id`, or None."""
        return self._iso_inverse.get(str(morphism_id or ""))

    def groupoid_core_pairs(self) -> List[Tuple[str, str]]:
        """Return sorted unique canonical isomorphism pairs `(a, b)` with `a < b`."""
        pairs = {(a, b) if a < b else (b, a) for a, b in self._iso_inverse.items()}
        return sorted(pairs)

    def cancel_round_trip(self, morphism_ids: Sequence[str]) -> Tuple[str, ...]:
        """Algebraically reduce adjacent isomorphism inverse round-trips `f^-1 o f = id`."""
        stack: List[str] = []
        for raw_mid in morphism_ids:
            mid = str(raw_mid or "")
            if stack and self._iso_inverse.get(stack[-1]) == mid:
                stack.pop()
            else:
                stack.append(mid)
        return tuple(stack)

    def set_precomputed_paths(
        self,
        paths: Optional[Dict[Tuple[str, str, bool], List[Tuple[str, ...]]]],
    ) -> None:
        self._precomputed_paths = dict(paths or {})
        self._find_cache.clear()

    @classmethod
    def build(
        cls,
        morphisms: Iterable[Any],
        lattice: Any,
        *,
        include_lossy: bool = True,
        precomputed_paths: Optional[Dict[Tuple[str, str, bool], List[Tuple[str, ...]]]] = None,
    ) -> "CoercionSubcategory":
        raw_edges: List[Tuple[Any, str, str, str, str, ObjectSignature, ObjectSignature, Optional[float], bool, Tuple[str, ...], str]] = []
        deg_out: Dict[str, int] = {}
        effect_grade_map = getattr(lattice, "effect_grades", None) or {}
        property_schema = getattr(lattice, "property_schema", None) or {}
        for morphism in morphisms:
            cs = get_attr(morphism, "coercion_spec", None)
            is_nat = bool(get_attr(morphism, "is_natural_transformation", False))
            if not is_nat and (cs is None or not bool(get_attr(cs, "is_coercion", False))):
                continue

            if morphism_effect_grade(morphism, effect_grade_map) > EffectGrade.PURE:
                continue

            raw_domain = get_attr(morphism, "domain", {}) or {}
            if not isinstance(raw_domain, dict) or not raw_domain:
                continue

            has_required_asset = False
            req_data: List[Tuple[str, Any]] = []
            req_non_data_no_default: List[str] = []

            for sname, sval in raw_domain.items():
                is_req = bool(get_attr(sval, "required", True))
                if not is_req:
                    continue
                vc = derive_value_class(sval)
                if vc == "external_asset":
                    has_required_asset = True
                    break
                has_def = get_attr(sval, "default_value", None) is not None
                if vc == "data":
                    if not has_def:
                        req_data.append((str(sname), sval))
                elif not has_def:
                    req_non_data_no_default.append(str(sname))

            if has_required_asset or req_non_data_no_default or len(req_data) != 1:
                continue

            raw_codomain = get_attr(morphism, "codomain", {}) or {}
            if not isinstance(raw_codomain, dict) or not raw_codomain:
                continue

            prim_cod_name = get_attr(morphism, "primary_codomain_slot", None)
            if prim_cod_name and prim_cod_name in raw_codomain:
                cod_sname, cod_slot = str(prim_cod_name), raw_codomain[prim_cod_name]
            else:
                first_k = next(iter(raw_codomain))
                cod_sname, cod_slot = str(first_k), raw_codomain[first_k]

            dom_sname, dom_slot = req_data[0]
            mod = str(get_attr(morphism, "module_name", None) or "").strip().lower()
            mid = str(get_attr(morphism, "morphism_id", "") or "").strip()
            if not mid:
                continue

            src = ObjectSignature.from_slot(dom_slot, mod)
            dst = ObjectSignature.from_slot(cod_slot, mod)
            if src.resource_mode not in ("value", "borrow", "borrow_mut") or dst.resource_mode not in ("value", "borrow", "borrow_mut"):
                continue

            deltas = _compute_deltas(src, dst)
            if not deltas:
                continue

            cs_lossy = bool(get_attr(cs, "lossy", False)) if cs is not None else False
            req_intent = bool(get_attr(cs, "requires_intent", False)) if cs is not None else False
            order_lossy = _is_order_lossy(src, dst, property_schema)
            lossy = bool(cs_lossy or order_lossy)
            is_tier2 = bool(lossy or req_intent)

            if not include_lossy and is_tier2:
                continue

            cs_cost_raw = get_attr(cs, "cost_tier", None) if cs is not None else None
            cs_cost = float(cs_cost_raw) if (isinstance(cs_cost_raw, (int, float)) and float(cs_cost_raw) > 0.0) else None
            src_h = parse_carrier(src.carrier).head.lower() or src.carrier.lower()
            deg_out[src_h] = deg_out.get(src_h, 0) + 1
            raw_edges.append(
                (morphism, mid, mod, dom_sname, cod_sname, src, dst, cs_cost, lossy, deltas, src_h)
            )

        edges: List[CoercionEdge] = []
        for morphism, mid, mod, dom_sname, cod_sname, src, dst, cs_cost, lossy, deltas, src_h in raw_edges:
            if cs_cost is not None:
                cost = cs_cost
            else:
                cost = round(
                    math.log(deg_out.get(src_h, 1) + 1.0)
                    + (0.0 if "carrier" not in deltas else math.log(2.0)),
                    6,
                )

            cs = get_attr(morphism, "coercion_spec", None)
            cs_lossy = bool(get_attr(cs, "lossy", False)) if cs is not None else False
            req_intent = bool(get_attr(cs, "requires_intent", False)) if cs is not None else False
            order_lossy = _is_order_lossy(src, dst, property_schema)
            is_tier2 = bool(cs_lossy or order_lossy or req_intent)

            raw_inv = (
                (get_attr(cs, "inverse_morphism_id", None) if cs is not None else None)
                or get_attr(morphism, "inverse_of", None)
            )
            cs_inv = str(raw_inv).strip() if raw_inv is not None and str(raw_inv).strip() else None
            cs_iso = bool(get_attr(cs, "is_isomorphism", False)) if cs is not None else False
            if cs_inv is not None and not is_tier2:
                cs_iso = True

            edges.append(
                CoercionEdge(
                    morphism=morphism,
                    morphism_id=mid,
                    module=mod,
                    domain_slot=dom_sname,
                    codomain_slot=cod_sname,
                    src=src,
                    dst=dst,
                    cost=cost,
                    lossy=lossy,
                    deltas=deltas,
                    requires_intent=req_intent,
                    is_isomorphism=cs_iso and not is_tier2,
                    inverse_morphism_id=cs_inv if not is_tier2 else None,
                )
            )

        edges.sort(key=lambda e: (e.lossy or e.requires_intent, e.cost, e.morphism_id))
        return cls(tuple(edges), lattice, precomputed_paths=precomputed_paths)

    def _verify_precomputed_chain(
        self,
        mid_chain: Tuple[str, ...],
        src: ObjectSignature,
        dst: ObjectSignature,
        max_hops: int,
        allow_lossy: bool,
        allowed_modules: Optional[Set[str]],
    ) -> Optional[CoercionPath]:
        if not mid_chain or len(mid_chain) > max_hops:
            return None
        cur_sig = src
        used_edges: List[CoercionEdge] = []
        total_cost = 0.0
        lossy_flag = False
        deltas_list: List[str] = []
        seen_mids: Set[str] = set()
        for mid in mid_chain:
            if mid in seen_mids:
                return None
            edge = self._edge_by_id.get(mid)
            if edge is None:
                return None
            if allowed_modules is not None and edge.module and edge.module.lower() not in allowed_modules:
                return None
            if not _allows_tier2_step(edge, dst, self.lattice, allow_lossy=allow_lossy):
                return None
            if not signatures_unify(cur_sig, edge.src, self.lattice):
                return None
            seen_mids.add(mid)
            cur_sig = _apply_edge(cur_sig, edge)
            used_edges.append(edge)
            total_cost += edge.cost
            lossy_flag = lossy_flag or edge.lossy
            for d_tok in edge.deltas:
                if d_tok not in deltas_list:
                    deltas_list.append(d_tok)
        if not signatures_unify(cur_sig, dst, self.lattice):
            return None
        return CoercionPath(
            edges=tuple(used_edges),
            total_cost=round(total_cost, 6),
            lossy=lossy_flag,
            deltas=tuple(deltas_list),
        )

    def find_coercions(
        self,
        src: ObjectSignature,
        dst: ObjectSignature,
        max_hops: int = 3,
        max_results: int = 3,
        *,
        allow_lossy: bool = True,
        allowed_modules: Optional[Set[str]] = None,
    ) -> List[CoercionPath]:
        ref_satisfied = True
        if dst.invariants:
            ref_satisfied = (
                RefinementAlgebra.from_invariants(src.invariants).entails_status(
                    RefinementAlgebra.from_invariants(dst.invariants),
                    prod_props=src.props_dict(),
                )
                == REFINEMENT_SAT
            )
        if ref_satisfied and signatures_unify(src, dst, self.lattice):
            return [CoercionPath(edges=(), total_cost=0.0, lossy=False, deltas=())]

        if src.is_dynamic or src.carrier.strip().lower() in VOID_CARRIERS:
            return []

        if max_hops <= 0 or max_results <= 0 or not self.edges:
            return []

        mod_key = tuple(sorted(allowed_modules)) if allowed_modules is not None else None
        cache_key = (
            src.state_key(),
            src.accepted_states,
            src.module,
            bool(src.property_polymorphic),
            dst.state_key(),
            dst.accepted_states,
            dst.module,
            bool(dst.property_polymorphic),
            max_hops,
            max_results,
            bool(allow_lossy),
            mod_key,
        )
        cached = self._find_cache.get(cache_key)
        if cached is not None:
            return cached

        if self._precomputed_paths and max_hops >= 3 and allowed_modules is None:
            ep_key = (
                src.endpoint_key(),
                dst.endpoint_key(),
                bool(allow_lossy),
            )
            raw_chains = self._precomputed_paths.get(ep_key)
            if raw_chains:
                verified: List[CoercionPath] = []
                for ch in raw_chains:
                    cp = self._verify_precomputed_chain(
                        tuple(ch), src, dst, max_hops, bool(allow_lossy), None
                    )
                    if cp is not None:
                        verified.append(cp)
                if verified and len(verified) == len(raw_chains):
                    verified.sort(key=lambda r: (r.tier2_count, r.total_cost, r.hop_count, r.morphism_ids))
                    pre_out = verified[:max_results]
                    self._find_cache[cache_key] = pre_out
                    return pre_out

        results: List[CoercionPath] = []
        seen_chains: Set[Tuple[str, ...]] = set()
        best_seen: Dict[Tuple[Tuple[Any, ...], int], Tuple[float, int]] = {
            (src.state_key(), 0): (0.0, 0)
        }

        seq = 0
        pq: List[Tuple[int, float, int, Tuple[str, ...], int, ObjectSignature, Tuple[CoercionEdge, ...], bool, Tuple[str, ...]]] = [
            (0, 0.0, 0, (), seq, src, (), False, ())
        ]

        while pq and len(results) < max_results:
            cur_t2_cnt, cur_cost, cur_hops, cur_mids, _, cur_sig, cur_edges, cur_lossy, cur_deltas = heapq.heappop(pq)
            if cur_hops >= max_hops:
                continue

            cur_h = parse_carrier(cur_sig.carrier).head.lower()
            if cur_h in TOP_CARRIERS or cur_h in ("union", "optional") or not hasattr(self.lattice, "type_ancestors"):
                cand_edges: Iterable[CoercionEdge] = self.edges
            else:
                ancs = self.lattice.type_ancestors(cur_h)
                edge_cands: List[CoercionEdge] = []
                for ah in ancs:
                    el = self._edges_by_src_head.get(ah)
                    if el:
                        edge_cands.extend(el)
                if cur_h not in ancs:
                    el_self = self._edges_by_src_head.get(cur_h)
                    if el_self:
                        edge_cands.extend(el_self)
                if self._wildcard_edges:
                    edge_cands.extend(self._wildcard_edges)
                cand_edges = edge_cands

            for edge in cand_edges:
                if allowed_modules is not None and edge.module and edge.module.lower() not in allowed_modules:
                    continue
                if edge.morphism_id in cur_mids:
                    continue
                if cur_edges and self._iso_inverse.get(cur_edges[-1].morphism_id) == edge.morphism_id:
                    continue
                if not _allows_tier2_step(edge, dst, self.lattice, allow_lossy=allow_lossy):
                    continue
                if not signatures_unify(cur_sig, edge.src, self.lattice):
                    continue

                nxt_sig = _apply_edge(cur_sig, edge)
                nxt_cost = cur_cost + edge.cost
                nxt_hops = cur_hops + 1
                nxt_mids = cur_mids + (edge.morphism_id,)
                nxt_edges = cur_edges + (edge,)
                nxt_lossy = cur_lossy or edge.lossy
                nxt_t2_cnt = cur_t2_cnt + (1 if (edge.lossy or edge.requires_intent) else 0)
                nxt_deltas = tuple(dict.fromkeys(cur_deltas + edge.deltas))

                if signatures_unify(nxt_sig, dst, self.lattice):
                    if nxt_mids not in seen_chains:
                        seen_chains.add(nxt_mids)
                        results.append(
                            CoercionPath(
                                edges=nxt_edges,
                                total_cost=round(nxt_cost, 6),
                                lossy=nxt_lossy,
                                deltas=nxt_deltas,
                            )
                        )
                        if len(results) >= max_results:
                            break
                    continue

                if nxt_hops < max_hops:
                    prune_key = (nxt_sig.state_key(), nxt_t2_cnt)
                    prev = best_seen.get(prune_key)
                    if prev is not None and (prev[0] < nxt_cost - 1e-9 or (abs(prev[0] - nxt_cost) <= 1e-9 and prev[1] <= nxt_hops)):
                        continue
                    best_seen[prune_key] = (nxt_cost, nxt_hops)
                    seq += 1
                    heapq.heappush(
                        pq,
                        (nxt_t2_cnt, nxt_cost, nxt_hops, nxt_mids, seq, nxt_sig, nxt_edges, nxt_lossy, nxt_deltas),
                    )

        results.sort(key=lambda r: (r.tier2_count, r.total_cost, r.hop_count, r.morphism_ids))
        out = results[:max_results]
        self._find_cache[cache_key] = out
        return out


@dataclass(frozen=True)
class PrerequisiteEdge:
    morphism: Any
    morphism_id: str
    module: str
    domain_slot: str
    codomain_slot: str
    src: ObjectSignature
    dst: ObjectSignature
    cost: float
    deltas: Tuple[str, ...]
    required_params: Tuple[str, ...] = ()


@dataclass(frozen=True)
class UnitPrerequisiteEdge:
    """Terminal-object structural/resource allocator morphism (1 -> A x B)."""

    morphism: Any
    morphism_id: str
    module: str
    target_slot: str
    primary_slot: str
    dst: ObjectSignature
    all_codomain_sigs: Tuple[Tuple[str, ObjectSignature], ...]
    cost: float
    bound_prereq_params: Tuple[Tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class PrerequisitePath:
    edges: Tuple[PrerequisiteEdge, ...]
    total_cost: float
    deltas: Tuple[str, ...]

    @property
    def hop_count(self) -> int:
        return len(self.edges)

    @property
    def morphism_ids(self) -> Tuple[str, ...]:
        return tuple(e.morphism_id for e in self.edges)


class PrerequisiteGraph:
    """
    Opt-in bounded same-module stateful prerequisite graph over pure/immutable
    single-data-input morphisms (with optional defaults only on auxiliary slots).
    Cross-module bridges remain strictly confined to `CoercionSubcategory`.
    """

    def __init__(
        self,
        edges: Tuple[PrerequisiteEdge, ...],
        lattice: Any,
        unit_edges: Tuple[UnitPrerequisiteEdge, ...] = (),
    ) -> None:
        self.edges: Tuple[PrerequisiteEdge, ...] = edges
        self.lattice = lattice
        self.unit_edges: Tuple[UnitPrerequisiteEdge, ...] = unit_edges
        self._edges_by_mod: Dict[str, List[PrerequisiteEdge]] = {}
        self._wildcard_mod_edges: List[PrerequisiteEdge] = []
        # TYGAR coarse-to-fine carrier-head indices for admissible lower-bound pruning
        self._edges_by_mod_src_head: Dict[Tuple[str, str], List[PrerequisiteEdge]] = {}
        self._rev_head_adj: Dict[str, Dict[str, Set[str]]] = {}
        for pe in edges:
            pm = (pe.module or "").strip().lower()
            src_h = parse_carrier(pe.src.carrier).head.lower() or ""
            dst_h = parse_carrier(pe.dst.carrier).head.lower() or ""
            if pm:
                self._edges_by_mod.setdefault(pm, []).append(pe)
                self._edges_by_mod_src_head.setdefault((pm, src_h), []).append(pe)
                self._rev_head_adj.setdefault(pm, {}).setdefault(dst_h, set()).add(src_h)
            else:
                self._wildcard_mod_edges.append(pe)
                self._edges_by_mod_src_head.setdefault(("", src_h), []).append(pe)
                self._rev_head_adj.setdefault("", {}).setdefault(dst_h, set()).add(src_h)
        self._find_prereq_cache: Dict[Tuple[Any, ...], List[PrerequisitePath]] = {}
        self._abstract_dist_cache: Dict[Tuple[Any, ...], Dict[str, int]] = {}
        self._max_depth_cache: Optional[int] = None

    def max_acyclic_depth(self, *, max_cap: int = 12) -> int:
        """
        Compute exact maximum finite shortest-path prerequisite chain depth across loaded modules,
        including +1 when a unit prerequisite constructor feeds a chain start node.
        """
        if not self.edges and not self.unit_edges:
            return 0
        if not self.edges and self.unit_edges:
            return 1
        if max_cap == 12 and self._max_depth_cache is not None:
            return self._max_depth_cache

        mods: Set[str] = {(pe.module or "").strip().lower() for pe in self.edges}
        mods.discard("")
        if not mods:
            mods = {""}

        unit_by_mod: Dict[str, List[UnitPrerequisiteEdge]] = {}
        for ue in self.unit_edges:
            um = (ue.module or "").strip().lower()
            unit_by_mod.setdefault(um, []).append(ue)

        best_depth = 1
        for mod in mods:
            mod_edges = [
                pe for pe in self.edges
                if (pe.module or "").strip().lower() in (mod, "")
            ]
            if not mod_edges:
                continue
            rep_by_key: Dict[Tuple[Any, ...], ObjectSignature] = {}
            adj: Dict[Tuple[Any, ...], Set[Tuple[Any, ...]]] = {}
            for pe in mod_edges:
                sk = pe.src.state_key()
                dk = pe.dst.state_key()
                rep_by_key.setdefault(sk, pe.src)
                rep_by_key.setdefault(dk, pe.dst)
                adj.setdefault(sk, set())
                adj.setdefault(dk, set())
                if sk != dk:
                    adj[sk].add(dk)

            if len(mod_edges) <= 64:
                for p1 in mod_edges:
                    d1 = p1.dst.state_key()
                    for p2 in mod_edges:
                        s2 = p2.src.state_key()
                        d2 = p2.dst.state_key()
                        if d1 == s2 or d1 == d2:
                            continue
                        if signatures_unify(p1.dst, p2.src, self.lattice):
                            adj[d1].add(d2)

            mod_units = unit_by_mod.get(mod, []) + (unit_by_mod.get("", []) if mod else [])
            unit_fed: Set[Tuple[Any, ...]] = set()
            if mod_units:
                for nk, nsig in rep_by_key.items():
                    for ue in mod_units:
                        if signatures_unify(ue.dst, nsig, self.lattice):
                            unit_fed.add(nk)
                            break

            for start in adj.keys():
                base_bonus = 1 if start in unit_fed else 0
                dist: Dict[Tuple[Any, ...], int] = {start: 0}
                queue: List[Tuple[Any, ...]] = [start]
                qi = 0
                while qi < len(queue):
                    cur = queue[qi]
                    qi += 1
                    cd = dist[cur]
                    if cd + base_bonus > best_depth:
                        best_depth = cd + base_bonus
                    if cd >= max_cap:
                        continue
                    for nxt in adj.get(cur, ()):
                        if nxt not in dist:
                            dist[nxt] = cd + 1
                            queue.append(nxt)

        result = max(1, min(int(max_cap), best_depth))
        if max_cap == 12:
            self._max_depth_cache = result
        return result

    def _compute_abstract_distances(
        self,
        dst_head: str,
        target_mods: Set[str],
        allowed_modules: Optional[Set[str]],
        max_hops: int,
    ) -> Dict[str, int]:
        """
        TYGAR-style coarse backward BFS over abstract carrier heads, returning exact
        lower-bound hop distance from each reachable carrier head to `dst_head`
        (including carrier-lattice subtypes/supertypes). `TOP_CARRIERS` act as universal
        bridges and receive distance 0 conservatively so pruning stays admissible.
        """
        cache_k = (
            dst_head,
            tuple(sorted(target_mods)),
            tuple(sorted(allowed_modules)) if allowed_modules is not None else None,
            int(max_hops),
        )
        cached = self._abstract_dist_cache.get(cache_k)
        if cached is not None:
            return cached

        active_mods = set(target_mods) if target_mods else set(self._rev_head_adj.keys())
        if allowed_modules is not None:
            active_mods = {m for m in active_mods if not m or m in allowed_modules}
        active_mods.add("")

        # Seed reverse BFS with dst_head and any subtype/top heads observed in active modules
        all_dst_heads: Set[str] = {dst_head} if dst_head else set()
        for mod in active_mods:
            for h in self._rev_head_adj.get(mod, {}).keys():
                if not h or h in TOP_CARRIERS or not dst_head or dst_head in TOP_CARRIERS:
                    all_dst_heads.add(h)
                elif self.lattice is not None and hasattr(self.lattice, "is_subtype"):
                    try:
                        if self.lattice.is_subtype(h, dst_head):
                            all_dst_heads.add(h)
                    except (ValueError, TypeError, KeyError):
                        pass

        dists: Dict[str, int] = {h: 0 for h in all_dst_heads}
        queue: List[Tuple[str, int]] = [(h, 0) for h in all_dst_heads]
        q_idx = 0
        while q_idx < len(queue):
            cur_h, d = queue[q_idx]
            q_idx += 1
            if d >= max_hops:
                continue
            expand_heads: Set[str] = {cur_h}
            if self.lattice is not None and hasattr(self.lattice, "type_parents"):
                # Propagate upward along lattice subtyping: if sub <: cur_h, predecessors producing sub also reach cur_h.
                if hasattr(self.lattice, "_type_descendants"):
                    try:
                        expand_heads.update(self.lattice._type_descendants(cur_h).keys())
                    except (ValueError, TypeError, KeyError):
                        pass
            for eh in expand_heads:
                for mod in active_mods:
                    preds = self._rev_head_adj.get(mod, {}).get(eh, ())
                    for ph in preds:
                        if ph not in dists or d + 1 < dists[ph]:
                            dists[ph] = d + 1
                            queue.append((ph, d + 1))

        self._abstract_dist_cache[cache_k] = dists
        return dists

    @property
    def unit_carrier_heads(self) -> Tuple[str, ...]:
        heads: List[str] = []
        seen: Set[str] = set()
        for ue in self.unit_edges:
            h = parse_carrier(ue.dst.carrier).head.lower()
            if h and h not in seen:
                seen.add(h)
                heads.append(h)
        return tuple(heads)

    @classmethod
    def build(cls, morphisms: Iterable[Any], lattice: Any) -> "PrerequisiteGraph":
        raw_prereqs: List[Tuple[Any, str, str, str, str, ObjectSignature, ObjectSignature, Tuple[str, ...], Tuple[str, ...], int, str]] = []
        raw_units: List[Tuple[Any, str, str, str, str, ObjectSignature, Tuple[Tuple[str, ObjectSignature], ...]]] = []
        deg_out: Dict[str, int] = {}
        effect_grade_map = getattr(lattice, "effect_grades", None) or {}
        for morphism in morphisms:
            cs = get_attr(morphism, "coercion_spec", None)
            if cs is not None and bool(get_attr(cs, "is_coercion", False)):
                continue

            m_grade = morphism_effect_grade(morphism, effect_grade_map)
            if m_grade > EffectGrade.ALLOC:
                continue
            if get_attr(morphism, "ambient_effects", None):
                continue

            raw_domain = get_attr(morphism, "domain", {}) or {}
            raw_codomain = get_attr(morphism, "codomain", {}) or {}
            if not isinstance(raw_codomain, dict) or not raw_codomain:
                continue

            mod = str(get_attr(morphism, "module_name", None) or "").strip().lower()
            mid = str(get_attr(morphism, "morphism_id", "") or "").strip()
            if not mid:
                continue

            # Candidate terminal-object unit allocator (1 -> A x B):
            # zero required domain inputs without defaults, zero external_asset slots anywhere,
            # and structural/resource allocator semantics (stateful_allocation or acquire/borrow codomain).
            if isinstance(raw_domain, dict):
                any_asset_in_dom = any(
                    derive_value_class(sv) == "external_asset"
                    for sv in raw_domain.values()
                )
                req_no_def = [
                    sv for sv in raw_domain.values()
                    if bool(get_attr(sv, "required", True))
                    and get_attr(sv, "default_value", None) is None
                ]
                if not any_asset_in_dom and not req_no_def:
                    cod_sigs_list: List[Tuple[str, ObjectSignature]] = []
                    has_resource_cod = False
                    for ok, ov in raw_codomain.items():
                        osig = ObjectSignature.from_slot(ov, mod)
                        cod_sigs_list.append((str(ok), osig))
                        if osig.resource_mode in ("acquire", "borrow"):
                            has_resource_cod = True
                    if m_grade == EffectGrade.ALLOC or has_resource_cod:
                        prim_c = get_attr(morphism, "primary_codomain_slot", None)
                        prim_slot = (
                            str(prim_c)
                            if (prim_c and str(prim_c) in raw_codomain)
                            else str(next(iter(raw_codomain)))
                        )
                        all_cod_tup = tuple(cod_sigs_list)
                        for slot_k, dst_sig in all_cod_tup:
                            c_h = parse_carrier(dst_sig.carrier).head.lower()
                            if not c_h or c_h in TOP_CARRIERS:
                                continue
                            raw_units.append(
                                (morphism, mid, mod, slot_k, prim_slot, dst_sig, all_cod_tup)
                            )

            if m_grade > EffectGrade.PURE:
                continue
            if not isinstance(raw_domain, dict) or not raw_domain:
                continue

            has_required_asset = False
            req_data: List[Tuple[str, Any]] = []
            req_non_data_no_default: List[str] = []

            for sname, sval in raw_domain.items():
                is_req = bool(get_attr(sval, "required", True))
                if not is_req:
                    continue
                vc = derive_value_class(sval)
                if vc == "external_asset":
                    has_required_asset = True
                    break
                has_def = get_attr(sval, "default_value", None) is not None
                if vc == "data":
                    if not has_def:
                        req_data.append((str(sname), sval))
                elif not has_def:
                    req_non_data_no_default.append(str(sname))

            if has_required_asset or len(req_non_data_no_default) > 2 or len(req_data) != 1:
                continue

            prim_cod_name = get_attr(morphism, "primary_codomain_slot", None)
            if prim_cod_name and prim_cod_name in raw_codomain:
                cod_sname, cod_slot = str(prim_cod_name), raw_codomain[prim_cod_name]
            else:
                first_k = next(iter(raw_codomain))
                cod_sname, cod_slot = str(first_k), raw_codomain[first_k]

            dom_sname, dom_slot = req_data[0]
            src = ObjectSignature.from_slot(dom_slot, mod)
            dst = ObjectSignature.from_slot(cod_slot, mod)
            if src.resource_mode not in ("value", "borrow", "borrow_mut", "acquire") or dst.resource_mode not in ("value", "borrow", "borrow_mut", "acquire"):
                continue

            deltas = _compute_deltas(src, dst)
            if not deltas:
                continue

            is_explicit_safe = bool(get_attr(morphism, "prerequisite_safe", False))
            if bool(get_attr(morphism, "requires_explicit_intent", False)):
                continue
            is_resource_edge = (src.resource_mode in ("acquire", "borrow", "borrow_mut")) or (
                dst.resource_mode in ("acquire", "borrow", "borrow_mut")
            )
            is_typestate_protocol_edge = (
                src.typestate not in TOP_STATES
                and dst.typestate not in TOP_STATES
                and src.typestate != dst.typestate
            )
            if not (is_explicit_safe or is_resource_edge or is_typestate_protocol_edge):
                continue
            if "carrier" in deltas and not is_explicit_safe and dst.typestate in TOP_STATES:
                continue

            src_h = parse_carrier(src.carrier).head.lower() or src.carrier.lower()
            deg_out[src_h] = deg_out.get(src_h, 0) + 1
            raw_prereqs.append(
                (
                    morphism,
                    mid,
                    mod,
                    dom_sname,
                    cod_sname,
                    src,
                    dst,
                    deltas,
                    tuple(req_non_data_no_default),
                    len(raw_domain),
                    src_h,
                )
            )

        unit_cost = round(math.log(max(1, len(raw_units)) + 1.0) + math.log(2.0), 6)
        unit_edges: List[UnitPrerequisiteEdge] = [
            UnitPrerequisiteEdge(
                morphism=m,
                morphism_id=mid,
                module=mod,
                target_slot=slot_k,
                primary_slot=prim_slot,
                dst=dst_sig,
                all_codomain_sigs=all_cod_tup,
                cost=unit_cost,
            )
            for m, mid, mod, slot_k, prim_slot, dst_sig, all_cod_tup in raw_units
        ]
        edges: List[PrerequisiteEdge] = []
        for (
            morphism,
            mid,
            mod,
            dom_sname,
            cod_sname,
            src,
            dst,
            deltas,
            req_tuple,
            dom_arity,
            src_h,
        ) in raw_prereqs:
            cost = round(
                math.log(deg_out.get(src_h, 1) + 1.0)
                + (0.0 if "carrier" not in deltas else math.log(2.0))
                + (len(req_tuple) * math.log(max(2, dom_arity + 1))),
                6,
            )
            edges.append(
                PrerequisiteEdge(
                    morphism=morphism,
                    morphism_id=mid,
                    module=mod,
                    domain_slot=dom_sname,
                    codomain_slot=cod_sname,
                    src=src,
                    dst=dst,
                    cost=cost,
                    deltas=deltas,
                    required_params=req_tuple,
                )
            )

        edges.sort(key=lambda e: (e.cost, e.morphism_id))
        unit_edges.sort(key=lambda e: (e.cost, len(e.all_codomain_sigs), e.morphism_id, e.target_slot))
        return cls(tuple(edges), lattice, unit_edges=tuple(unit_edges))

    def find_unit_prerequisites(
        self,
        dst: ObjectSignature,
        *,
        max_results: int = 1,
        allowed_modules: Optional[Set[str]] = None,
    ) -> List[UnitPrerequisiteEdge]:
        if max_results <= 0 or not self.unit_edges:
            return []
        if dst.resource_mode == "release":
            return []
        dst_mod = (dst.module or "").strip().lower()
        matches: List[UnitPrerequisiteEdge] = []
        for ue in self.unit_edges:
            u_mod = ue.module.lower()
            if allowed_modules is not None and u_mod and u_mod not in allowed_modules:
                continue
            if dst_mod and u_mod and u_mod != dst_mod:
                continue
            if signatures_unify(ue.dst, dst, self.lattice):
                matches.append(ue)
        if not matches:
            return []
        # Require unique minimal-arity allocator at the lowest cost tier so ambiguous
        # multi-class constructors (e.g., 4 distinct sklearn Estimators) are never guessed.
        min_key = (matches[0].cost, len(matches[0].all_codomain_sigs))
        top_tier = [m for m in matches if (m.cost, len(m.all_codomain_sigs)) == min_key]
        if len(top_tier) > 1:
            return []
        return top_tier[:max_results]

    def find_unit_prerequisite_chain(
        self,
        dst: ObjectSignature,
        *,
        max_hops: int = 2,
        allowed_modules: Optional[Set[str]] = None,
    ) -> Optional[Tuple[UnitPrerequisiteEdge, Optional[PrerequisitePath]]]:
        """Find a unique minimal-cost bounded chain (u: 1 -> A) optionally followed by (f: A -> dst)."""
        direct = self.find_unit_prerequisites(dst, max_results=1, allowed_modules=allowed_modules)
        if direct:
            return (direct[0], None)
        if max_hops < 2 or dst.resource_mode == "release" or not self.unit_edges or not self.edges:
            return None

        dst_mod = (dst.module or "").strip().lower()
        candidates: List[Tuple[float, int, int, UnitPrerequisiteEdge, PrerequisitePath]] = []
        for ue in self.unit_edges:
            u_mod = ue.module.lower()
            if allowed_modules is not None and u_mod and u_mod not in allowed_modules:
                continue
            if dst_mod and u_mod and u_mod != dst_mod:
                continue
            if signatures_unify(ue.dst, dst, self.lattice):
                continue
            paths = self.find_prerequisites(
                ue.dst,
                dst,
                max_hops=max_hops - 1,
                max_results=1,
                allowed_modules=allowed_modules,
            )
            if not paths:
                continue
            pp = paths[0]
            candidates.append((round(ue.cost + pp.total_cost, 6), pp.hop_count, len(ue.all_codomain_sigs), ue, pp))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3].morphism_id, item[4].morphism_ids))
        best_tier = (candidates[0][0], candidates[0][1], candidates[0][2])
        top_tier = [c for c in candidates if (c[0], c[1], c[2]) == best_tier]
        if len(top_tier) > 1:
            return None
        return (candidates[0][3], candidates[0][4])

    def find_prerequisites(
        self,
        src: ObjectSignature,
        dst: ObjectSignature,
        max_hops: int = 2,
        max_results: int = 1,
        *,
        allowed_modules: Optional[Set[str]] = None,
    ) -> List[PrerequisitePath]:
        if max_hops <= 0 or max_results <= 0 or not self.edges:
            return []
        if signatures_unify(src, dst, self.lattice):
            return []

        src_mod = (src.module or "").strip().lower()
        dst_mod = (dst.module or "").strip().lower()
        target_mods: Set[str] = {m for m in (src_mod, dst_mod) if m}

        mod_key = tuple(sorted(allowed_modules)) if allowed_modules is not None else None
        cache_key = (
            src.state_key(),
            src.accepted_states,
            src.module,
            dst.state_key(),
            dst.accepted_states,
            dst.module,
            max_hops,
            max_results,
            mod_key,
        )
        cached = self._find_prereq_cache.get(cache_key)
        if cached is not None:
            return cached

        if target_mods:
            cand_edges: List[PrerequisiteEdge] = []
            for tm in sorted(target_mods):
                cand_edges.extend(self._edges_by_mod.get(tm, ()))
        else:
            cand_edges = self.edges
        if not cand_edges:
            self._find_prereq_cache[cache_key] = []
            return []

        use_tygar = bool(getattr(settings, "enable_tygar_abstraction", True))
        src_head = parse_carrier(src.carrier).head.lower() or ""
        dst_head = parse_carrier(dst.carrier).head.lower() or ""
        abstract_dists: Optional[Dict[str, int]] = None
        if use_tygar and src_head and dst_head and src_head not in TOP_CARRIERS and dst_head not in TOP_CARRIERS:
            abstract_dists = self._compute_abstract_distances(dst_head, target_mods, allowed_modules, max_hops)
            # Check src_head and its supertypes (subtype inherits prerequisite edges of its supertype).
            src_min = abstract_dists.get(src_head)
            if src_min is None and self.lattice is not None and hasattr(self.lattice, "type_ancestors"):
                for anc_h in self.lattice.type_ancestors(src_head).keys():
                    d_anc = abstract_dists.get(anc_h)
                    if d_anc is not None and (src_min is None or d_anc < src_min):
                        src_min = d_anc
            if src_min is None:
                has_top_bridge = any(
                    (parse_carrier(e.src.carrier).head.lower() in TOP_CARRIERS)
                    or (parse_carrier(e.dst.carrier).head.lower() in TOP_CARRIERS)
                    for e in cand_edges
                )
                if not has_top_bridge:
                    self._find_prereq_cache[cache_key] = []
                    return []
            elif src_min > max_hops:
                self._find_prereq_cache[cache_key] = []
                return []

        failed_concrete: Set[Tuple[Tuple[Any, ...], str]] = set()
        results: List[PrerequisitePath] = []
        seen_chains: Set[Tuple[str, ...]] = set()
        best_seen: Dict[Tuple[Any, ...], Tuple[float, int]] = {src.state_key(): (0.0, 0)}
        best_found_key: Optional[Tuple[float, int]] = None

        seq = 0
        pq: List[Tuple[float, int, Tuple[str, ...], int, ObjectSignature, Tuple[PrerequisiteEdge, ...], Tuple[str, ...]]] = [
            (0.0, 0, (), seq, src, (), ())
        ]

        while pq:
            cur_cost, cur_hops, cur_mids, _, cur_sig, cur_edges, cur_deltas = heapq.heappop(pq)
            if best_found_key is not None and cur_cost > best_found_key[0] + 1e-9:
                break
            if cur_hops >= max_hops:
                continue

            cur_path_mod = cur_edges[0].module.lower() if cur_edges else ""
            cur_sk = cur_sig.state_key()
            for edge in cand_edges:
                edge_mod = edge.module.lower()
                if allowed_modules is not None and edge_mod and edge_mod not in allowed_modules:
                    continue
                if target_mods and edge_mod not in target_mods:
                    continue
                if cur_path_mod and edge_mod != cur_path_mod:
                    continue
                if edge.morphism_id in cur_mids:
                    continue
                if (cur_sk, edge.morphism_id) in failed_concrete:
                    continue
                if not signatures_unify(cur_sig, edge.src, self.lattice):
                    failed_concrete.add((cur_sk, edge.morphism_id))
                    continue

                nxt_sig = propagate_polymorphic_signature(cur_sig, edge.dst, edge.morphism)
                nxt_cost = cur_cost + edge.cost
                nxt_hops = cur_hops + 1
                nxt_mids = cur_mids + (edge.morphism_id,)
                nxt_edges = cur_edges + (edge,)
                nxt_deltas = tuple(dict.fromkeys(cur_deltas + edge.deltas))

                if signatures_unify(nxt_sig, dst, self.lattice):
                    if nxt_mids not in seen_chains:
                        seen_chains.add(nxt_mids)
                        pp = PrerequisitePath(
                            edges=nxt_edges,
                            total_cost=round(nxt_cost, 6),
                            deltas=nxt_deltas,
                        )
                        results.append(pp)
                        cand_key = (pp.total_cost, pp.hop_count)
                        if best_found_key is None or cand_key < best_found_key:
                            best_found_key = cand_key
                    continue

                if nxt_hops < max_hops and (best_found_key is None or nxt_cost <= best_found_key[0] + 1e-9):
                    if abstract_dists is not None:
                        nxt_h = parse_carrier(nxt_sig.carrier).head.lower() or ""
                        if nxt_h and nxt_h not in TOP_CARRIERS:
                            rem = abstract_dists.get(nxt_h)
                            if rem is not None and rem > (max_hops - nxt_hops):
                                continue
                    prune_key = nxt_sig.state_key()
                    prev = best_seen.get(prune_key)
                    if prev is not None and (prev[0] < nxt_cost - 1e-9 or (abs(prev[0] - nxt_cost) <= 1e-9 and prev[1] <= nxt_hops)):
                        continue
                    best_seen[prune_key] = (nxt_cost, nxt_hops)
                    seq += 1
                    heapq.heappush(
                        pq,
                        (nxt_cost, nxt_hops, nxt_mids, seq, nxt_sig, nxt_edges, nxt_deltas),
                    )

        results.sort(key=lambda r: (r.total_cost, r.hop_count, r.morphism_ids))
        if results:
            best_key = (results[0].total_cost, results[0].hop_count)
            top_tier = [r for r in results if (r.total_cost, r.hop_count) == best_key]
            if len(top_tier) > 1:
                self._find_prereq_cache[cache_key] = []
                return []
        out = results[:max_results]
        self._find_prereq_cache[cache_key] = out
        return out


def build_carrier_entry_prototypes(
    morphisms: Sequence[Any],
    lattice: Any,
) -> Dict[str, ObjectSignature]:
    """
    Induce canonical entry ObjectSignatures for each non-top carrier head solely from
    loaded manifests, ranking pure constructor states by consumer reachability.
    """
    candidates_by_head: Dict[str, Dict[Tuple[Any, ...], Dict[str, Any]]] = {}
    consumer_sigs_by_head: Dict[str, List[ObjectSignature]] = {}

    for morph in morphisms:
        mod = str(_get(morph, "module_name", None) or "").strip().lower()
        raw_dom = _get(morph, "domain", None) or {}
        dom_heads: Set[str] = set()
        if isinstance(raw_dom, dict):
            for sval in raw_dom.values():
                if _derive_value_class(sval) != "data":
                    continue
                dsig = ObjectSignature.from_slot(sval, mod)
                dhead = parse_carrier(dsig.carrier).head
                if dhead:
                    consumer_sigs_by_head.setdefault(dhead, []).append(dsig)
                if bool(_get(sval, "required", True)) and dhead:
                    dom_heads.add(dhead)

        raw_cod = _get(morph, "codomain", None) or {}
        if not isinstance(raw_cod, dict):
            continue
        for sval in raw_cod.values():
            sig = ObjectSignature.from_slot(sval, mod)
            if sig.resource_mode not in ("value", "acquire", "borrow", "borrow_mut"):
                continue
            ct = parse_carrier(sig.carrier)
            c_head = ct.head
            if not c_head or c_head in TOP_CARRIERS or ct.is_var:
                continue
            is_zero_arg = len(dom_heads) == 0
            is_ctor = c_head not in dom_heads
            key = (sig.typestate, sig.module, sig.properties, sig.property_polymorphic)
            bucket = candidates_by_head.setdefault(c_head, {}).setdefault(
                key,
                {
                    "sig": ObjectSignature(
                        carrier=c_head,
                        typestate=sig.typestate,
                        module=sig.module,
                        properties=sig.properties,
                        property_polymorphic=sig.property_polymorphic,
                    ),
                    "zero_arg_count": 0,
                    "ctor_count": 0,
                    "total_count": 0,
                },
            )
            bucket["total_count"] += 1
            if is_ctor:
                bucket["ctor_count"] += 1
            if is_zero_arg:
                bucket["zero_arg_count"] += 1

    state_parents = getattr(lattice, "state_parents", {}) or {}
    prototypes: Dict[str, ObjectSignature] = {}
    for c_head, key_map in candidates_by_head.items():
        consumers = consumer_sigs_by_head.get(c_head, ())
        best_key: Optional[Tuple[int, int, int, int, int, int, str]] = None
        best_sig: Optional[ObjectSignature] = None
        for rec in key_map.values():
            cand_sig = rec["sig"]
            non_any_ts = 1 if cand_sig.typestate != "any" else 0
            compat_consumers = 0
            for csig in consumers:
                if lattice.is_state_compatible(
                    cand_sig.typestate,
                    csig.typestate,
                    cons_accepted=csig.accepted_states,
                    prod_module=cand_sig.module,
                    cons_module=csig.module,
                ):
                    compat_consumers += 1
            ancestor_depth = 0
            if cand_sig.typestate != "any" and cand_sig.typestate in state_parents:
                seen_ancestors: Set[str] = set()
                frontier = list(state_parents.get(cand_sig.typestate, ()))
                while frontier:
                    parent = frontier.pop()
                    if parent in seen_ancestors:
                        continue
                    seen_ancestors.add(parent)
                    frontier.extend(state_parents.get(parent, ()))
                ancestor_depth = len(seen_ancestors)
            score = (
                non_any_ts,
                1 if rec["zero_arg_count"] > 0 else 0,
                rec["ctor_count"],
                -ancestor_depth,
                compat_consumers,
                rec["total_count"],
                cand_sig.typestate,
            )
            if best_key is None or score > best_key:
                best_key = score
                best_sig = cand_sig
        if best_sig is not None:
            prototypes[c_head] = best_sig
    return prototypes


@dataclass(frozen=True)
class PropertyLensMacro:
    """
    Domain-agnostic polymorphic lens macro `(project -> transform -> inject)` derived
    purely from manifest `property_schema` carriers and loaded getter/setter morphisms.
    """

    carrier_head: str
    property_name: str
    getter_morphism_id: str
    setter_morphism_id: str
    value_carrier: str = "any"


def build_property_lens_macros(
    morphisms: Sequence[Any],
    lattice: Any,
) -> Tuple[PropertyLensMacro, ...]:
    """
    Discover polymorphic `(getter, setter)` lens pairs declared across `morphisms`
    for carriers carrying either a manifest `property_schema` key OR a required
    `identifier`-classed key slot (zero library/domain hardcoding):
      - getter: `(owner: C, key: K) -> E`  (1 required data input, 1 required key, codomain E != C)
      - setter: `(owner: C, key: K, val: E_in) -> C` (2 required data inputs, 1 required key,
                E <: E_in, codomain C)
    """
    prop_schema = getattr(lattice, "property_schema", None) or {}
    if not morphisms:
        return ()
    schema_keys = {str(k).strip().lower() for k in prop_schema.keys() if str(k).strip()}
    # Keyed by (mod, owner_head, p_key)
    getters: Dict[Tuple[str, str, str], List[Tuple[str, str]]] = {}
    setters: Dict[Tuple[str, str, str], List[Tuple[str, str]]] = {}

    for m in morphisms:
        mid = str(_get(m, "morphism_id", None) or "").strip()
        if not mid:
            continue
        m_mut = str(_get(m, "mutation_type", "pure") or "pure").strip().lower()
        if m_mut not in ("pure", "immutable", ""):
            continue
        if _get(m, "ambient_effects", None):
            continue
        raw_dom = _get(m, "domain", None) or {}
        raw_cod = _get(m, "codomain", None) or {}
        if not isinstance(raw_dom, dict) or not isinstance(raw_cod, dict):
            continue
        mod = str(_get(m, "module_name", None) or "").strip().lower()
        req_dom = [
            (str(k), v, _derive_value_class(v), ObjectSignature.from_slot(v, mod))
            for k, v in raw_dom.items()
            if bool(_get(v, "required", True)) and _get(v, "default_value", None) is None
        ]
        data_dom = [(k, sig) for k, _v, vc, sig in req_dom if vc == "data"]
        key_dom = [
            k.strip().lower()
            for k, _v, vc, _sig in req_dom
            if vc == "identifier" or k.strip().lower() in schema_keys
        ]
        other_req = [
            k for k, _v, vc, _sig in req_dom
            if vc != "data" and vc != "identifier" and k.strip().lower() not in schema_keys
        ]
        cod_list = [(str(k), ObjectSignature.from_slot(v, mod)) for k, v in raw_cod.items()]
        if not data_dom or not cod_list or len(key_dom) != 1 or other_req:
            continue
        p_key = key_dom[0]
        owner_head = parse_carrier(data_dom[0][1].carrier).head
        if not owner_head or owner_head in TOP_CARRIERS:
            continue
        cod_head = parse_carrier(cod_list[0][1].carrier).head
        if not cod_head:
            continue
        if len(data_dom) == 1 and cod_head != owner_head and cod_head not in TOP_CARRIERS:
            getters.setdefault((mod, owner_head, p_key), []).append((mid, cod_list[0][1].carrier))
        elif len(data_dom) == 2 and cod_head == owner_head:
            val_in_car = data_dom[1][1].carrier
            setters.setdefault((mod, owner_head, p_key), []).append((mid, val_in_car))

    macros: List[PropertyLensMacro] = []
    seen_keys: Set[Tuple[str, str, str]] = set()
    for key in sorted(set(getters.keys()) & set(setters.keys())):
        _mod, owner_head, p_key = key
        best_pair: Optional[Tuple[Tuple[int, int, str, str], PropertyLensMacro]] = None
        for g_mid, g_val_car in getters[key]:
            g_head = parse_carrier(g_val_car).head
            for s_mid, s_val_car in setters[key]:
                try:
                    ok_sub = (
                        lattice.is_subtype(g_val_car, s_val_car)
                        if lattice is not None
                        else g_val_car.lower() == s_val_car.lower()
                    )
                except Exception:
                    ok_sub = False
                if not ok_sub:
                    continue
                s_head = parse_carrier(s_val_car).head
                exact_pen = 0 if g_head == s_head else 1
                rank = (exact_pen, len(g_mid) + len(s_mid), g_mid, s_mid)
                cand_macro = PropertyLensMacro(
                    carrier_head=owner_head,
                    property_name=p_key,
                    getter_morphism_id=g_mid,
                    setter_morphism_id=s_mid,
                    value_carrier=g_val_car,
                )
                if best_pair is None or rank < best_pair[0]:
                    best_pair = (rank, cand_macro)
        if best_pair is not None:
            m_obj = best_pair[1]
            sig_k = (m_obj.carrier_head, m_obj.property_name, m_obj.value_carrier.lower())
            if sig_k not in seen_keys:
                seen_keys.add(sig_k)
                macros.append(m_obj)
    return tuple(macros)


__all__ = [
    "TOP_CARRIERS",
    "TOP_STATES",
    "CarrierLattice",
    "PropertyLensMacro",
    "build_property_lens_macros",
    "ObjectSignature",
    "is_object_signature",
    "coerce_object_signature",
    "instantiate_signature",
    "signatures_unify",
    "propagate_polymorphic_signature",
    "join_object_signatures",
    "build_carrier_entry_prototypes",
    "CoercionEdge",
    "CoercionPath",
    "CoercionSubcategory",
    "PrerequisiteEdge",
    "UnitPrerequisiteEdge",
    "PrerequisitePath",
    "PrerequisiteGraph",
]
