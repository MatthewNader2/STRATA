"""
src/coercion_graph.py — Formal 4-Component Object Unification & Coherent Coercion Subcategory.

Discovers k-hop representation conversions dynamically across whatever module manifests
are loaded, restricted strictly to declared coercion morphisms (`coercion_spec.is_coercion`)
with two-tier coercion coherence (Tier-1 lossless isomorphisms vs Tier-2 intent/lossy coercions).
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

try:
    from .schema import (
        DESTRUCTIVE_OR_CLEAN_EFFECT_KINDS,
        TOP_CARRIERS,
        TOP_STATES,
        VOID_CARRIERS,
        derive_value_class,
        get_attr,
        get_effect_kind,
        morphism_has_effect_kind,
        normalize_typestate,
    )
    from .type_system import (
        REFINEMENT_SAT,
        CarrierLattice,
        RefinementAlgebra,
        UnificationEnv,
        format_carrier,
        join_shapes,
        parse_carrier,
        unify_shapes,
    )
except (ImportError, ValueError):
    from schema import (
        DESTRUCTIVE_OR_CLEAN_EFFECT_KINDS,
        TOP_CARRIERS,
        TOP_STATES,
        VOID_CARRIERS,
        derive_value_class,
        get_attr,
        get_effect_kind,
        morphism_has_effect_kind,
        normalize_typestate,
    )
    from type_system import (
        REFINEMENT_SAT,
        CarrierLattice,
        RefinementAlgebra,
        UnificationEnv,
        format_carrier,
        join_shapes,
        parse_carrier,
        unify_shapes,
    )

_get = get_attr
_derive_value_class = derive_value_class


def _freeze_meta_val(val: Any) -> Any:
    if isinstance(val, dict):
        return tuple(sorted((str(k), _freeze_meta_val(v)) for k, v in val.items()))
    if isinstance(val, (list, tuple, set)):
        return tuple(_freeze_meta_val(x) for x in val)
    return val


def _freeze_schema_meta(raw: Any) -> Optional[Tuple[Tuple[str, Any], ...]]:
    if not raw:
        return None
    if isinstance(raw, dict):
        items = tuple(sorted((str(k).strip().lower(), _freeze_meta_val(v)) for k, v in raw.items() if str(k).strip()))
        return items or None
    if isinstance(raw, tuple):
        return raw or None
    return None


def _schema_meta_compatible(
    prod_meta: Optional[Tuple[Tuple[str, Any], ...]],
    cons_meta: Optional[Tuple[Tuple[str, Any], ...]],
) -> bool:
    """Check 6th-axis structural schema/shape compatibility conservatively when both sides declare schema_meta."""
    if not prod_meta or not cons_meta:
        return True
    p = dict(prod_meta)
    c = dict(cons_meta)
    if "required_columns" in c and "columns" in p:
        req_cols = {str(x) for x in (c["required_columns"] or ())}
        avail_cols = {str(x) for x in (p["columns"] or ())}
        if not req_cols.issubset(avail_cols):
            return False
    if "shape_arity" in c and "shape_arity" in p:
        if c["shape_arity"] != p["shape_arity"]:
            return False
    if "fields" in c and "fields" in p:
        if not set(c["fields"] or ()).issubset(set(p["fields"] or ())):
            return False
    return True


@dataclass(frozen=True)
class ObjectSignature:
    """6-Axis Graded Object Type T = <carrier, layout, (typestate, resource_mode), invariants, schema_meta>."""

    carrier: str
    typestate: str = "any"
    accepted_states: Tuple[str, ...] = ()
    module: str = ""
    rank: Optional[Union[int, str]] = None
    shape: Optional[Tuple[Union[int, str, None], ...]] = None
    dtype: Optional[str] = None
    channel_count: Optional[int] = None
    channel_axis: Optional[int] = None
    length: Optional[Union[int, str]] = None
    rank_polymorphic: bool = False
    invariants: Tuple[str, ...] = ()
    resource_mode: str = "value"
    qualifier_tags: Tuple[str, ...] = ()
    unit: Optional[str] = None
    schema_meta: Optional[Tuple[Tuple[str, Any], ...]] = None
    is_type_var: bool = False
    is_dynamic: bool = False

    @classmethod
    def from_slot(cls, slot: Any, morphism_module: str = "") -> "ObjectSignature":
        mod = str(get_attr(slot, "module", None) or morphism_module or "").strip().lower()
        carrier = str(get_attr(slot, "carrier", None) or "any").strip()

        raw_ts = get_attr(slot, "typestate", None)
        ts = normalize_typestate(str(raw_ts or "any"), mod)

        raw_acc = get_attr(slot, "accepted_states", ()) or ()
        acc_list = [normalize_typestate(str(s), mod) for s in raw_acc if str(s or "").strip()]
        accepted_states = tuple(dict.fromkeys(acc_list))

        layout = get_attr(slot, "layout", None)
        rank = get_attr(layout, "rank", None)
        if isinstance(rank, str) and rank.isdigit():
            rank = int(rank)

        raw_shape = get_attr(layout, "shape", None)
        shape: Optional[Tuple[Union[int, str, None], ...]] = (
            tuple(raw_shape) if isinstance(raw_shape, (list, tuple)) else None
        )

        dtype = get_attr(layout, "dtype", None)
        if dtype is not None:
            dtype = str(dtype).strip() or None

        channel_count = get_attr(layout, "channel_count", None)
        channel_axis = get_attr(layout, "channel_axis", None)
        length = get_attr(layout, "length", None)
        if isinstance(length, str) and length.isdigit():
            length = int(length)
        rank_polymorphic = bool(get_attr(layout, "rank_polymorphic", False))

        raw_inv = get_attr(slot, "invariants", ()) or ()
        invs = tuple(sorted({str(x).strip().lower() for x in raw_inv if str(x).strip()}))

        res_mode = str(get_attr(slot, "resource_mode", "value") or "value").strip().lower()
        if res_mode not in ("value", "acquire", "borrow", "release"):
            res_mode = "value"

        raw_quals = get_attr(slot, "qualifier_tags", ()) or ()
        quals = tuple(sorted({str(q).strip().lower() for q in raw_quals if str(q).strip()}))

        raw_unit = get_attr(slot, "unit", None)
        unit = str(raw_unit).strip() if raw_unit is not None and str(raw_unit).strip() else None
        schema_meta = _freeze_schema_meta(get_attr(slot, "schema_meta", None))

        return cls(
            carrier=carrier,
            typestate=ts,
            accepted_states=accepted_states,
            module=mod,
            rank=rank,
            shape=shape,
            dtype=dtype,
            channel_count=channel_count,
            channel_axis=channel_axis,
            length=length,
            rank_polymorphic=rank_polymorphic,
            invariants=invs,
            resource_mode=res_mode,
            qualifier_tags=quals,
            unit=unit,
            schema_meta=schema_meta,
        )

    def state_key(self) -> Tuple[Any, ...]:
        return (
            self.carrier.lower(),
            self.typestate.lower(),
            self.rank,
            self.shape,
            (self.dtype or "").lower(),
            self.channel_count,
            self.channel_axis,
            self.length,
            self.invariants,
            self.qualifier_tags,
            self.unit or "",
            self.schema_meta,
            self.is_type_var,
            self.is_dynamic,
        )

    def endpoint_key(self) -> str:
        """Exact canonical key covering all fields read by `signatures_unify`."""
        return repr((self.state_key(), self.accepted_states, self.module, self.rank_polymorphic))


def _is_symbolic_dtype(raw_dtype: Optional[str]) -> bool:
    """Return True if dtype is absent, wildcard ('any'/'*'), or an uppercase type variable (e.g. 'D')."""
    s = str(raw_dtype or "").strip()
    if not s or s.lower() in ("any", "*"):
        return True
    return len(s) == 1 and s.isupper()


def _is_single_upper_var(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    return s if (len(s) == 1 and s.isalpha() and s.isupper()) else None


def _is_symbolic_rank(raw_rank: Optional[Union[int, str]]) -> bool:
    """Return True if rank is absent or a symbolic rank variable (non-int, e.g. 'R')."""
    return raw_rank is None or isinstance(raw_rank, bool) or not isinstance(raw_rank, int)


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
) -> Tuple[ObjectSignature, Set[str]]:
    """Substitute carrier, rank, dtype, and shape bindings from `uenv` into `sig`."""
    sub_ct, free_vars = uenv.substitute_carrier(parse_carrier(sig.carrier))
    new_carrier = format_carrier(sub_ct)

    new_rank = sig.rank
    if isinstance(sig.rank, str) and sig.rank.strip() in uenv.rank_vars:
        new_rank = uenv.rank_vars[sig.rank.strip()]

    new_dtype = sig.dtype
    if isinstance(sig.dtype, str) and sig.dtype.strip() in uenv.dtype_vars:
        new_dtype = uenv.dtype_vars[sig.dtype.strip()]

    new_shape = sig.shape
    if sig.shape is not None and uenv.shape_vars:
        sh_out: List[Union[int, str, None]] = []
        for d in sig.shape:
            if isinstance(d, str) and d.strip() in uenv.shape_vars:
                bound_d = uenv.shape_vars[d.strip()]
                if isinstance(bound_d, str) and bound_d.startswith("sym:"):
                    sh_out.append(bound_d[4:])
                elif isinstance(bound_d, str) and bound_d.startswith("opaque_dim:"):
                    sh_out.append(d)
                else:
                    sh_out.append(bound_d)
            else:
                sh_out.append(d)
        new_shape = tuple(sh_out)

    inst = ObjectSignature(
        carrier=new_carrier,
        typestate=sig.typestate,
        accepted_states=sig.accepted_states,
        module=sig.module,
        rank=new_rank,
        shape=new_shape,
        dtype=new_dtype,
        channel_count=sig.channel_count,
        channel_axis=sig.channel_axis,
        length=sig.length,
        rank_polymorphic=sig.rank_polymorphic,
        invariants=sig.invariants,
        resource_mode=sig.resource_mode,
        qualifier_tags=sig.qualifier_tags,
        unit=sig.unit,
        schema_meta=sig.schema_meta,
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
    Formal 4-component unification check with strict layout semantics and transactional UnificationEnv:
      1. Parametric/multi-parent carrier subtyping under declarative variance
      2. Rank, dtype, channels, symbolic shape & length compatibility (strict unless `rank_polymorphic=True`)
      3. Multi-parent typestate DAG + disjunctive acceptance set + qualifier tags
      4. Tri-valued decidable refinement entailment & unit compatibility
    """
    work = uenv.copy() if uenv is not None else UnificationEnv()

    p_car_l = prod.carrier.strip().lower()
    c_car_l = cons.carrier.strip().lower()
    if p_car_l in VOID_CARRIERS:
        return c_car_l in VOID_CARRIERS

    if prod.is_type_var and cons.resource_mode != "release":
        prod_ct = parse_carrier(prod.carrier)
        if prod_ct.bound is not None and cons.carrier.lower() not in TOP_CARRIERS:
            if not lattice.is_subtype_with_env(prod.carrier, cons.carrier, work):
                return False
        elif cons.carrier.lower() not in TOP_CARRIERS:
            lattice.is_subtype_with_env(cons.carrier, cons.carrier, work)
        if uenv is not None:
            uenv.update_from(work)
        return True

    if prod.is_dynamic and cons.resource_mode != "release":
        cons_concrete_contract = (
            cons.typestate not in TOP_STATES
            or cons.rank is not None
            or cons.shape is not None
            or cons.dtype is not None
        )
        if cons_concrete_contract:
            return False
        if cons.carrier.lower() not in TOP_CARRIERS:
            lattice.is_subtype_with_env(cons.carrier, cons.carrier, work)
        if uenv is not None:
            uenv.update_from(work)
        return True

    if cons.carrier.lower() not in TOP_CARRIERS:
        if not lattice.is_subtype_with_env(prod.carrier, cons.carrier, work):
            return False

    if not cons.rank_polymorphic:
        if isinstance(cons.rank, int) and not isinstance(cons.rank, bool):
            if isinstance(prod.rank, int) and not isinstance(prod.rank, bool):
                if prod.rank != cons.rank:
                    return False
            elif strict_layout:
                return False
        else:
            rk_var = _is_single_upper_var(cons.rank)
            if rk_var is not None:
                if isinstance(prod.rank, int) and not isinstance(prod.rank, bool):
                    if rk_var in work.rank_vars and work.rank_vars[rk_var] != prod.rank:
                        return False
                    work.rank_vars[rk_var] = prod.rank
                elif prod.rank is None and strict_layout:
                    return False

        dt_var = _is_single_upper_var(cons.dtype)
        if not _is_symbolic_dtype(cons.dtype):
            if _is_symbolic_dtype(prod.dtype):
                if strict_layout:
                    return False
            elif (prod.dtype or "").strip().lower() != (cons.dtype or "").strip().lower():
                return False
        elif dt_var is not None and not _is_symbolic_dtype(prod.dtype):
            prod_dt_l = (prod.dtype or "").strip().lower()
            if dt_var in work.dtype_vars and work.dtype_vars[dt_var] != prod_dt_l:
                return False
            work.dtype_vars[dt_var] = prod_dt_l

        if cons.channel_count is not None:
            if prod.channel_count is None:
                if strict_layout:
                    return False
            elif prod.channel_count != cons.channel_count:
                return False

        if cons.channel_axis is not None:
            if prod.channel_axis is None:
                if strict_layout:
                    return False
            elif prod.channel_axis != cons.channel_axis:
                return False

    if not unify_shapes(
        prod.shape,
        cons.shape,
        prod_length=prod.length,
        cons_length=cons.length,
        cons_rank_poly=cons.rank_polymorphic,
        prod_rank=prod.rank,
        strict_layout=strict_layout,
        shared_cons_bindings=work.shape_vars,
    ):
        return False

    if not lattice.is_state_compatible(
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
        if not prod_ref.entails(cons_ref, prod_dtype=prod.dtype):
            return False

    if not _schema_meta_compatible(prod.schema_meta, cons.schema_meta):
        return False

    if uenv is not None:
        uenv.update_from(work)
    return True


def propagate_polymorphic_signature(
    src_sig: Optional[ObjectSignature],
    dst_sig: ObjectSignature,
    morphism: Any,
) -> ObjectSignature:
    """Preserve layout, dtype, typestate, qualifier_tags, unit, or nominal carrier axes per `polymorphic_propagation`."""
    if src_sig is None:
        return dst_sig
    pp = get_attr(morphism, "polymorphic_propagation", None)
    if pp is None:
        return dst_sig

    pres_layout = bool(get_attr(pp, "preserves_layout", False))
    pres_dtype = bool(get_attr(pp, "preserves_dtype", False))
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

    out_rank = src_sig.rank if (pres_layout and _is_symbolic_rank(dst_sig.rank)) else dst_sig.rank
    out_shape = src_sig.shape if (pres_layout and dst_sig.shape is None) else dst_sig.shape
    out_dtype = src_sig.dtype if ((pres_layout or pres_dtype) and _is_symbolic_dtype(dst_sig.dtype)) else dst_sig.dtype
    out_ch = src_sig.channel_count if (pres_layout and dst_sig.channel_count is None) else dst_sig.channel_count
    out_ax = src_sig.channel_axis if (pres_layout and dst_sig.channel_axis is None) else dst_sig.channel_axis
    out_len = src_sig.length if (pres_layout and dst_sig.length is None) else dst_sig.length
    out_quals = (
        tuple(sorted(set(dst_sig.qualifier_tags) | set(src_sig.qualifier_tags)))
        if (pres_ts or pres_sem)
        else dst_sig.qualifier_tags
    )
    out_unit = src_sig.unit if (pres_layout and not dst_sig.unit) else dst_sig.unit
    out_is_tv = bool(
        dst_sig.is_type_var
        or (pres_nom and dst_sig.carrier.lower() in TOP_CARRIERS and src_sig.is_type_var)
    )
    out_is_dyn = bool(
        dst_sig.is_dynamic
        or (pres_nom and dst_sig.carrier.lower() in TOP_CARRIERS and src_sig.is_dynamic)
    )
    out_meta = (
        dict(dst_sig.schema_meta)
        if dst_sig.schema_meta is not None
        else (dict(src_sig.schema_meta) if ((pres_sem or pres_nom) and src_sig.schema_meta is not None) else None)
    )

    return ObjectSignature(
        carrier=out_carrier,
        typestate=out_ts,
        accepted_states=dst_sig.accepted_states,
        module=out_mod,
        rank=out_rank,
        shape=out_shape,
        dtype=out_dtype,
        channel_count=out_ch,
        channel_axis=out_ax,
        length=out_len,
        rank_polymorphic=dst_sig.rank_polymorphic,
        invariants=dst_sig.invariants,
        resource_mode=dst_sig.resource_mode,
        is_dynamic=out_is_dyn,
        is_type_var=out_is_tv,
        qualifier_tags=out_quals,
        unit=out_unit,
        schema_meta=out_meta,
    )


def join_object_signatures(
    a: ObjectSignature,
    b: ObjectSignature,
    lattice: Any,
) -> ObjectSignature:
    """Compute lattice join `a \\sqcup b` across carrier, layout, typestate, qualifier_tags, unit, and refinements."""
    j_carrier = lattice.join_carriers(a.carrier, b.carrier)
    j_ts = lattice.join_states(a.typestate, b.typestate, a.module, b.module)
    j_rank = a.rank if a.rank == b.rank else None
    a_dt = (a.dtype or "").strip().lower()
    b_dt = (b.dtype or "").strip().lower()
    j_dtype = a.dtype if (a_dt and a_dt == b_dt) else None
    j_shape = join_shapes(a.shape, b.shape)
    j_len = a.length if a.length == b.length else None
    j_cc = a.channel_count if a.channel_count == b.channel_count else None
    j_ca = a.channel_axis if a.channel_axis == b.channel_axis else None
    j_poly = a.rank_polymorphic or b.rank_polymorphic
    j_invs = RefinementAlgebra.from_invariants(a.invariants).join(
        RefinementAlgebra.from_invariants(b.invariants)
    ).to_invariants()
    j_acc = tuple(s for s in a.accepted_states if s in b.accepted_states)
    j_mod = a.module if a.module == b.module else ""
    j_rm = a.resource_mode if a.resource_mode == b.resource_mode else "value"
    j_quals = tuple(sorted(set(a.qualifier_tags) & set(b.qualifier_tags)))
    j_unit = a.unit if a.unit == b.unit else None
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
    j_meta: Optional[Dict[str, Any]] = None
    if isinstance(a.schema_meta, dict) and isinstance(b.schema_meta, dict):
        shared_meta = {
            k: v for k, v in a.schema_meta.items() if k in b.schema_meta and b.schema_meta[k] == v
        }
        j_meta = shared_meta if shared_meta else None

    return ObjectSignature(
        carrier=j_carrier,
        typestate=j_ts,
        accepted_states=j_acc,
        module=j_mod,
        rank=j_rank,
        shape=j_shape,
        dtype=j_dtype,
        channel_count=j_cc,
        channel_axis=j_ca,
        length=j_len,
        rank_polymorphic=j_poly,
        invariants=j_invs,
        resource_mode=j_rm,
        is_dynamic=j_is_dyn,
        is_type_var=j_is_tv,
        qualifier_tags=j_quals,
        unit=j_unit,
        schema_meta=j_meta,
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


def _compute_deltas(src: ObjectSignature, dst: ObjectSignature) -> Tuple[str, ...]:
    deltas: List[str] = []
    if src.carrier.lower() != dst.carrier.lower():
        deltas.append("carrier")
    src_layout = (src.rank, src.shape, (src.dtype or "").lower(), src.channel_count, src.channel_axis, src.length)
    dst_layout = (dst.rank, dst.shape, (dst.dtype or "").lower(), dst.channel_count, dst.channel_axis, dst.length)
    if src_layout != dst_layout:
        deltas.append("layout")
    if src.typestate.lower() != dst.typestate.lower():
        deltas.append("typestate")
    if src.invariants != dst.invariants:
        deltas.append("invariants")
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
    if "layout" in edge.deltas and (
        not _is_symbolic_rank(dst.rank)
        or not _is_symbolic_dtype(dst.dtype)
        or dst.shape is not None
        or dst.length is not None
    ):
        return True
    if "invariants" in edge.deltas and bool(dst.invariants):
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
        self._iso_inverse: Dict[str, str] = self._compute_groupoid_core()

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
        edges: List[CoercionEdge] = []
        for morphism in morphisms:
            cs = get_attr(morphism, "coercion_spec", None)
            is_nat = bool(get_attr(morphism, "is_natural_transformation", False))
            if not is_nat and (cs is None or not bool(get_attr(cs, "is_coercion", False))):
                continue

            mut = str(get_attr(morphism, "mutation_type", "pure") or "pure").strip().lower()
            if mut not in ("pure", "immutable"):
                continue
            if morphism_has_effect_kind(morphism, DESTRUCTIVE_OR_CLEAN_EFFECT_KINDS):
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
            if src.resource_mode not in ("value", "borrow") or dst.resource_mode not in ("value", "borrow"):
                continue

            deltas = _compute_deltas(src, dst)
            if not deltas:
                continue

            cs_lossy = bool(get_attr(cs, "lossy", False)) if cs is not None else False
            req_intent = bool(get_attr(cs, "requires_intent", False)) if cs is not None else False
            rank_drop = isinstance(src.rank, int) and isinstance(dst.rank, int) and dst.rank < src.rank
            lossy = bool(cs_lossy or rank_drop)
            is_tier2 = bool(lossy or req_intent)

            if not include_lossy and is_tier2:
                continue

            cs_cost = get_attr(cs, "cost_tier", None) if cs is not None else None
            if isinstance(cs_cost, (int, float)) and float(cs_cost) > 0.0:
                cost = float(cs_cost)
            else:
                cost = 0.5 if "carrier" not in deltas else 1.0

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
                    prod_dtype=src.dtype,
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
            bool(src.rank_polymorphic),
            dst.state_key(),
            dst.accepted_states,
            dst.module,
            bool(dst.rank_polymorphic),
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


_PREREQ_FORBIDDEN_EFFECTS: Tuple[str, ...] = DESTRUCTIVE_OR_CLEAN_EFFECT_KINDS + ("io_write", "io_network")


def _has_forbidden_prereq_effect(morphism: Any) -> bool:
    for eff in (get_attr(morphism, "effects", ()) or ()):
        ek = get_effect_kind(eff)
        if ek in _PREREQ_FORBIDDEN_EFFECTS:
            return True
        if isinstance(eff, str) and eff.strip().lower() in _PREREQ_FORBIDDEN_EFFECTS:
            return True
    return False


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
        for pe in edges:
            pm = (pe.module or "").strip().lower()
            if pm:
                self._edges_by_mod.setdefault(pm, []).append(pe)
            else:
                self._wildcard_mod_edges.append(pe)
        self._find_prereq_cache: Dict[Tuple[Any, ...], List[PrerequisitePath]] = {}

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
        edges: List[PrerequisiteEdge] = []
        unit_edges: List[UnitPrerequisiteEdge] = []
        for morphism in morphisms:
            cs = get_attr(morphism, "coercion_spec", None)
            if cs is not None and bool(get_attr(cs, "is_coercion", False)):
                continue

            mut = str(get_attr(morphism, "mutation_type", "pure") or "pure").strip().lower()
            if mut not in ("pure", "immutable", "stateful_allocation"):
                continue
            if _has_forbidden_prereq_effect(morphism):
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
                    if mut == "stateful_allocation" or has_resource_cod:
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
                            unit_edges.append(
                                UnitPrerequisiteEdge(
                                    morphism=morphism,
                                    morphism_id=mid,
                                    module=mod,
                                    target_slot=slot_k,
                                    primary_slot=prim_slot,
                                    dst=dst_sig,
                                    all_codomain_sigs=all_cod_tup,
                                    cost=2.5,
                                )
                            )

            if mut not in ("pure", "immutable"):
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
            if src.resource_mode not in ("value", "borrow", "acquire") or dst.resource_mode not in ("value", "borrow", "acquire"):
                continue

            deltas = _compute_deltas(src, dst)
            if not deltas:
                continue

            base_cost = 0.5 if "carrier" not in deltas else 1.0
            cost = base_cost + (1.5 * len(req_non_data_no_default))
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
                    required_params=tuple(req_non_data_no_default),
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
        if src_mod and dst_mod and src_mod != dst_mod:
            return []
        target_mod = dst_mod or src_mod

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

        if target_mod:
            cand_edges = self._edges_by_mod.get(target_mod, [])
        else:
            cand_edges = self.edges
        if not cand_edges:
            self._find_prereq_cache[cache_key] = []
            return []

        results: List[PrerequisitePath] = []
        seen_chains: Set[Tuple[str, ...]] = set()
        best_seen: Dict[Tuple[Any, ...], Tuple[float, int]] = {src.state_key(): (0.0, 0)}

        seq = 0
        pq: List[Tuple[float, int, Tuple[str, ...], int, ObjectSignature, Tuple[PrerequisiteEdge, ...], Tuple[str, ...]]] = [
            (0.0, 0, (), seq, src, (), ())
        ]

        while pq and len(results) < max_results:
            cur_cost, cur_hops, cur_mids, _, cur_sig, cur_edges, cur_deltas = heapq.heappop(pq)
            if cur_hops >= max_hops:
                continue

            for edge in cand_edges:
                edge_mod = edge.module.lower()
                if allowed_modules is not None and edge_mod and edge_mod not in allowed_modules:
                    continue
                if target_mod and edge_mod != target_mod:
                    continue
                if edge.morphism_id in cur_mids:
                    continue
                if not signatures_unify(cur_sig, edge.src, self.lattice):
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
                        results.append(
                            PrerequisitePath(
                                edges=nxt_edges,
                                total_cost=round(nxt_cost, 6),
                                deltas=nxt_deltas,
                            )
                        )
                        if len(results) >= max_results:
                            break
                    continue

                if nxt_hops < max_hops:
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
            if sig.resource_mode not in ("value", "acquire", "borrow"):
                continue
            ct = parse_carrier(sig.carrier)
            c_head = ct.head
            if not c_head or c_head in TOP_CARRIERS or ct.is_var:
                continue
            is_zero_arg = len(dom_heads) == 0
            is_ctor = c_head not in dom_heads
            key = (sig.typestate, sig.module, sig.rank, sig.dtype, sig.rank_polymorphic)
            bucket = candidates_by_head.setdefault(c_head, {}).setdefault(
                key,
                {
                    "sig": ObjectSignature(
                        carrier=c_head,
                        typestate=sig.typestate,
                        module=sig.module,
                        rank=sig.rank,
                        dtype=sig.dtype,
                        rank_polymorphic=sig.rank_polymorphic,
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


__all__ = [
    "TOP_CARRIERS",
    "TOP_STATES",
    "CarrierLattice",
    "ObjectSignature",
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
