"""
src/categorical_planner.py — Categorical derivation planner over ProgramTerm subgoals.

Searches strictly via formal 5-axis signatures, hard algebraic feasibility, coherent k-hop
cross-module coercions, opt-in bounded stateful prerequisites, linear+ambient resource
lifecycle tracking, recursive structured `loop`/`branch` blocks, calibrated NLL + MDL + H_0
scoring, and optional neural choice scoring — zero ad-hoc penalties or English heuristics.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import heapq
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from .coercion_graph import (
        CoercionPath,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        PrerequisitePath,
        UnitPrerequisiteEdge,
        _apply_edge,
        _carrier_free_vars,
        instantiate_signature,
        join_object_signatures,
        propagate_polymorphic_signature,
        signatures_unify,
    )
    from .config import settings
    from .core_calculus import resolve_slot_core_expression, validate_core_expr
    from .intent_ir import IntentTerm, ProgramTerm, infer_loop_var
    from .language_backend import get_active_language_backend
    from .morphism_retriever import CandidateMatch
    from .schema import (
        TOP_CARRIERS,
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_egress_asset_slot,
        is_value_compatible_with_primitive_carrier,
        is_value_compatible_with_slot,
        validate_enum_slot_value,
    )
    from .type_system import (
        REFINEMENT_SAT,
        RefinementAlgebra,
        UnificationEnv,
        format_carrier,
        parse_carrier,
        unwrap_unary_functor_carrier,
    )
except (ImportError, ValueError):
    from coercion_graph import (
        CoercionPath,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        PrerequisitePath,
        UnitPrerequisiteEdge,
        _apply_edge,
        _carrier_free_vars,
        instantiate_signature,
        join_object_signatures,
        propagate_polymorphic_signature,
        signatures_unify,
    )
    from config import settings
    from core_calculus import resolve_slot_core_expression, validate_core_expr
    from intent_ir import IntentTerm, ProgramTerm, infer_loop_var
    from language_backend import get_active_language_backend
    from morphism_retriever import CandidateMatch
    from schema import (
        TOP_CARRIERS,
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_egress_asset_slot,
        is_value_compatible_with_primitive_carrier,
        is_value_compatible_with_slot,
        validate_enum_slot_value,
    )
    from type_system import (
        REFINEMENT_SAT,
        RefinementAlgebra,
        UnificationEnv,
        format_carrier,
        parse_carrier,
        unwrap_unary_functor_carrier,
    )


def _step_performs_body_work(st: DerivationStep) -> bool:
    """Return True iff step is non-vacuous (does more than bare ambient capability acquisition)."""
    if st.is_prerequisite or st.is_coercion:
        return False
    morph = st.morphism
    if morph is None:
        return True
    raw_amb = get_attr(morph, "ambient_effects", ()) or ()
    if not raw_amb:
        return True
    modes = {str(get_attr(ae, "mode", "") or "").strip().lower() for ae in raw_amb}
    if modes != {"acquire"}:
        return True
    raw_cod = get_attr(morph, "codomain", {}) or {}
    return any(
        str(get_attr(sl, "carrier", "") or "").strip().lower() not in ("", "none", "void", "unit")
        for sl in raw_cod.values()
    )


_CONFIG_FAILURE_PRIORITY: Tuple[str, ...] = (
    "REFINEMENT_VIOLATION",
    "UNIT_MISMATCH",
    "INVALID_ENUM_VALUE",
    "TYPE_MISMATCH",
    "UNBOUND_PORT",
    "UNDER_SPECIFIED",
)


def _python_value_carrier(val: Any) -> str:
    """Infer shallow parametric carrier for literal/config argument unification."""
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, dict):
        if not val:
            return "Dict[any, any]"
        k_cars = {_python_value_carrier(k) for k in val.keys()}
        v_cars = {_python_value_carrier(v) for v in val.values()}
        return f"Dict[{next(iter(k_cars)) if len(k_cars) == 1 else 'any'}, {next(iter(v_cars)) if len(v_cars) == 1 else 'any'}]"
    if isinstance(val, list):
        if not val:
            return "List[any]"
        e_cars = {_python_value_carrier(v) for v in val}
        return f"List[{next(iter(e_cars)) if len(e_cars) == 1 else 'any'}]"
    if isinstance(val, tuple):
        if not val:
            return "Tuple[]"
        return "Tuple[" + ", ".join(_python_value_carrier(v) for v in val) + "]"
    return "any"


def _python_value_matches_carrier(val: Any, sval: Any, lattice: Any) -> bool:
    """Return True iff inline Python literal `val` validly inhabits `sval`'s carrier (never binding str->ndarray)."""
    if is_value_compatible_with_slot(val, sval):
        return True
    slot_car = str(get_attr(sval, "carrier", None) or "").strip()
    if not slot_car:
        return True
    base = parse_carrier(slot_car).head.lower()
    if isinstance(val, str) and base not in ("str", "string", "any", "object"):
        return False
    val_car = _python_value_carrier(val)
    return bool(lattice.is_subtype(val_car, slot_car))


@dataclass(frozen=True)
class DerivationStep:
    intent_term_id: Optional[str]
    morphism: Any
    morphism_id: str
    is_coercion: bool
    domain_wiring: Dict[str, str]
    output_var: str
    codomain_sig: ObjectSignature
    step_cost: float
    kind: str = "call"
    condition: Optional[str] = None
    body_steps: Tuple["DerivationStep", ...] = ()
    else_steps: Tuple["DerivationStep", ...] = ()
    output_vars: Dict[str, str] = field(default_factory=dict)
    is_prerequisite: bool = False
    fmap_container: Optional[str] = None
    fmap_slot: Optional[str] = None
    prereq_params: Dict[str, Any] = field(default_factory=dict)
    is_core_expr: bool = False
    core_expr: Optional[str] = None


@dataclass(frozen=True)
class CandidateDerivation:
    steps: Tuple[DerivationStep, ...]
    total_cost: float
    posterior_prob: float = 0.0
    open_resources: Tuple[str, ...] = ()
    exit_released_resources: Tuple[str, ...] = ()
    exit_borrow_owners: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    exit_ambient_tokens: Tuple[str, ...] = ()
    tier2_count: int = 0
    prerequisite_count: int = 0
    dropped_param_count: int = 0
    semantic_nll: float = 0.0
    mdl_cost: float = 0.0
    h0_posterior_prob: float = 0.0

    @property
    def coercion_count(self) -> int:
        def _count(seq: Tuple[DerivationStep, ...]) -> int:
            return sum(
                (1 if s.is_coercion else 0) + _count(s.body_steps) + _count(s.else_steps)
                for s in seq
            )

        return _count(self.steps)


def _extract_ident_tokens(expr: Optional[str]) -> Set[str]:
    """Extract identifier tokens from a condition expression without regex."""
    s = str(expr or "")
    if not s:
        return set()
    tokens: Set[str] = set()
    cur: List[str] = []
    for ch in s:
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            if cur:
                tok = "".join(cur)
                if tok[0].isalpha() or tok[0] == "_":
                    tokens.add(tok)
                cur.clear()
    if cur:
        tok = "".join(cur)
        if tok[0].isalpha() or tok[0] == "_":
            tokens.add(tok)
    return tokens


def _check_var_live(
    vname: str,
    released_res: Set[str],
    borrow_owners: Dict[str, Tuple[str, ...]],
) -> Optional[str]:
    """Verify neither `vname` nor any owning linear handle it borrows has been released."""
    if vname in released_res:
        return f"{vname}:use_after_release"
    for owner in borrow_owners.get(vname, ()):
        if owner in released_res:
            return f"{vname}:dangling_borrow({owner})"
    return None


@dataclass(frozen=True)
class DerivationResult:
    ok: bool
    chosen_derivation: Optional[CandidateDerivation]
    candidates: Tuple[CandidateDerivation, ...] = ()
    refusal_kind: Optional[str] = None
    reason: Optional[str] = None
    missing_slots: Tuple[str, ...] = ()
    normalized_entropy: float = 0.0
    margin: float = 1.0


def _all_external_asset_slots(morphism: Any) -> List[Tuple[str, Any]]:
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict):
        return []
    return [
        (str(sname), sval)
        for sname, sval in raw_dom.items()
        if derive_value_class(sval) == "external_asset"
    ]


def _required_external_asset_slots(morphism: Any) -> List[Tuple[str, Any]]:
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict):
        return []
    out: List[Tuple[str, Any]] = []
    for sname, sval in raw_dom.items():
        if not bool(get_attr(sval, "required", True)):
            continue
        if get_attr(sval, "default_value", None) is not None:
            continue
        if derive_value_class(sval) == "external_asset":
            out.append((str(sname), sval))
    return out


def _eligible_str_path_slots(morphism: Any) -> List[Tuple[str, Any]]:
    """Return required literal string slots eligible for canonical FilePath <: str subtyping."""
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict):
        return []
    out: List[Tuple[str, Any]] = []
    for sname, sval in raw_dom.items():
        if not bool(get_attr(sval, "required", True)):
            continue
        if get_attr(sval, "default_value", None) is not None:
            continue
        if derive_value_class(sval) != "literal":
            continue
        car = str(get_attr(sval, "carrier", None) or "").strip().lower()
        if car in ("str", "string"):
            out.append((str(sname), sval))
    return out


def _collect_unused_prompt_external_assets(
    term: IntentTerm,
    grounded_assets: Dict[str, Any],
) -> List[str]:
    """Return prompt-grounded external asset path values attached to `term` in deterministic order."""
    vals: List[str] = []
    for pv in term.params.values():
        if pv.value_class == "external_asset" and pv.provenance == "prompt" and pv.value is not None:
            s = str(pv.value).strip()
            if s and s not in vals:
                vals.append(s)
    for inp in term.inputs:
        if inp in grounded_assets and grounded_assets[inp] is not None:
            s = str(grounded_assets[inp]).strip()
            if s and s not in vals:
                vals.append(s)
    return vals


def _required_data_slots(morphism: Any) -> List[Tuple[str, Any]]:
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict):
        return []
    out: List[Tuple[str, Any]] = []
    for sname, sval in raw_dom.items():
        if not bool(get_attr(sval, "required", True)):
            continue
        if get_attr(sval, "default_value", None) is not None:
            continue
        if derive_value_class(sval) == "data":
            out.append((str(sname), sval))
    return out


def _primary_codomain_slot(morphism: Any) -> Tuple[Optional[str], Any]:
    raw_cod = get_attr(morphism, "codomain", {}) or {}
    if not isinstance(raw_cod, dict) or not raw_cod:
        return None, None
    prim = get_attr(morphism, "primary_codomain_slot", None)
    if prim and prim in raw_cod:
        return str(prim), raw_cod[prim]
    first_k = next(iter(raw_cod))
    return str(first_k), raw_cod[first_k]


def _pick_compatible_global_key(
    unused_global_keys: List[str],
    grounded_assets: Dict[str, Any],
    carrier: str,
    lattice: Any,
) -> str:
    if lattice is not None and carrier and len(unused_global_keys) > 1:
        for idx, gk in enumerate(unused_global_keys):
            asset_s = str(grounded_assets[gk]).strip()
            if lattice.path_satisfies_file_carrier(asset_s, carrier) is not False:
                return unused_global_keys.pop(idx)
    return unused_global_keys.pop(0)


def _is_functor_liftable_morphism(morphism: Any) -> Optional[Tuple[str, Any, str, Any]]:
    """
    Return `(req_data_slot_name, req_data_slot_obj, prim_cod_name, prim_cod_obj)` iff
    `morphism` is a pure/immutable single-data-value function liftable across a covariant container functor.
    """
    mut = str(get_attr(morphism, "mutation_type", "pure") or "pure").strip().lower()
    if mut not in ("pure", "immutable"):
        return None
    if get_attr(morphism, "ambient_effects", ()) or ():
        return None
    if _required_external_asset_slots(morphism):
        return None
    req_data = _required_data_slots(morphism)
    if len(req_data) != 1:
        return None
    req_name, req_obj = req_data[0]
    req_mode = str(get_attr(req_obj, "resource_mode", "value") or "value").strip().lower()
    if req_mode != "value":
        return None
    prim_name, prim_obj = _primary_codomain_slot(morphism)
    if not prim_name or prim_obj is None:
        return None
    cod_mode = str(get_attr(prim_obj, "resource_mode", "value") or "value").strip().lower()
    if cod_mode != "value":
        return None
    return req_name, req_obj, prim_name, prim_obj


def _build_iso_origin_map(
    steps: Sequence[DerivationStep],
    coercion_graph: CoercionSubcategory,
) -> Dict[str, Tuple[str, str]]:
    """
    Track pure isomorphism origins `{y: (x, f_id)}` across a derivation prefix so a downstream
    inverse coercion `f^-1(y)` cancels algebraically back to the live, unmutated origin `x`.
    """
    origins: Dict[str, Tuple[str, str]] = {}
    mutated: Set[str] = set()
    for st in steps:
        if st.kind != "call" or st.morphism is None:
            continue
        mut = str(get_attr(st.morphism, "mutation_type", "pure") or "pure").strip().lower()
        raw_dom = get_attr(st.morphism, "domain", {}) or {}
        if mut in ("in_place", "destructive"):
            mutated.update(st.domain_wiring.values())
        elif isinstance(raw_dom, dict):
            for sname, wvar in st.domain_wiring.items():
                sobj = raw_dom.get(sname)
                if sobj is not None and str(get_attr(sobj, "resource_mode", "value") or "value").strip().lower() == "release":
                    mutated.add(wvar)
        if st.output_var and len(st.domain_wiring) == 1 and coercion_graph.is_isomorphism(st.morphism_id):
            src_v = next(iter(st.domain_wiring.values()))
            if src_v not in mutated and str(get_attr(raw_dom.get(next(iter(st.domain_wiring))), "resource_mode", "value") or "value").strip().lower() == "value":
                origins[st.output_var] = (src_v, st.morphism_id)
    return {out_v: (src_v, fid) for out_v, (src_v, fid) in origins.items() if src_v not in mutated}


def _find_unreferenced_grounded_asset_keys(
    terms: Sequence[IntentTerm],
    grounded_assets: Dict[str, Any],
) -> List[str]:
    """Return prompt-grounded asset keys in `grounded_assets` not referenced by any call term."""
    ref_keys: Set[str] = set()
    ref_vals: Set[str] = set()
    for term in terms:
        for inp in term.inputs:
            if inp in grounded_assets:
                ref_keys.add(str(inp))
        for pv in term.params.values():
            if pv.value_class == "external_asset" and pv.provenance == "prompt" and pv.value is not None:
                v_s = str(pv.value).strip()
                if v_s:
                    ref_vals.add(v_s)
    return [
        str(ak)
        for ak, aval in grounded_assets.items()
        if aval is not None
        and str(aval).strip()
        and str(ak) not in ref_keys
        and str(aval).strip() not in ref_vals
    ]


def _pick_compatible_orphan_key(
    unused_orphan_keys: List[str],
    grounded_assets: Dict[str, Any],
    carrier: str,
    lattice: Any,
) -> Optional[str]:
    for idx, ok in enumerate(unused_orphan_keys):
        asset_s = str(grounded_assets[ok]).strip()
        if lattice is None or not carrier or lattice.path_satisfies_file_carrier(asset_s, carrier) is not False:
            return unused_orphan_keys.pop(idx)
    return None


def _check_external_assets(
    term: IntentTerm,
    morphism: Any,
    grounded_assets: Dict[str, Any],
    lattice: Any = None,
    orphan_asset_keys: Sequence[str] = (),
) -> Tuple[bool, List[str], List[str], Tuple[str, ...]]:
    """
    Verify prompt-grounded external assets satisfy required slots and Universe Format Ontology
    subtyping `path_satisfies_file_carrier`, and return resolved egress destination paths.
    """
    mid = str(get_attr(morphism, "morphism_id", "") or "").strip()
    all_assets = _all_external_asset_slots(morphism)
    req_assets = _required_external_asset_slots(morphism)

    grounded_term_assets = {
        pk: pv
        for pk, pv in term.params.items()
        if pv.value_class == "external_asset" and pv.provenance == "prompt" and pv.value is not None
    }
    unused_term_keys = list(grounded_term_assets.keys())
    unused_global_keys = [
        inp for inp in term.inputs
        if inp in grounded_assets and grounded_assets[inp] is not None
    ]
    unused_orphan_keys = [
        ok for ok in orphan_asset_keys
        if ok in grounded_assets and grounded_assets[ok] is not None and str(grounded_assets[ok]).strip()
    ]

    missing: List[str] = []
    format_mismatches: List[str] = []
    bound_egress: List[str] = []

    req_names = {sname for sname, _ in req_assets}
    for sname, s_obj in req_assets:
        carrier = str(get_attr(s_obj, "carrier", None) or "").strip()
        asset_str: Optional[str] = None
        direct = term.params.get(sname)
        if direct is not None:
            if direct.value_class == "external_asset" and direct.provenance == "prompt" and direct.value is not None:
                asset_str = str(direct.value).strip()
                if sname in unused_term_keys:
                    unused_term_keys.remove(sname)
            else:
                missing.append(f"{mid}.{sname}")
                continue
        elif len(unused_term_keys) == 1 and len(req_assets) == 1:
            tkey = unused_term_keys.pop(0)
            asset_str = str(grounded_term_assets[tkey].value).strip()
        elif unused_global_keys:
            gk = _pick_compatible_global_key(unused_global_keys, grounded_assets, carrier, lattice)
            asset_str = str(grounded_assets[gk]).strip()
        elif unused_orphan_keys:
            ok_key = _pick_compatible_orphan_key(unused_orphan_keys, grounded_assets, carrier, lattice)
            if ok_key is None:
                missing.append(f"{mid}.{sname}")
                continue
            asset_str = str(grounded_assets[ok_key]).strip()
        else:
            missing.append(f"{mid}.{sname}")
            continue

        if asset_str:
            if lattice is not None and carrier and lattice.path_satisfies_file_carrier(asset_str, carrier) is False:
                format_mismatches.append(f"{mid}.{sname}:{asset_str}!<= {carrier}")
            if is_egress_asset_slot(s_obj):
                bound_egress.append(asset_str)

    # Also validate explicitly provided optional external_asset params against Format Ontology
    for sname, s_obj in all_assets:
        if sname in req_names:
            continue
        direct = term.params.get(sname)
        if (
            direct is not None
            and direct.value_class == "external_asset"
            and direct.provenance == "prompt"
            and direct.value is not None
        ):
            asset_str = str(direct.value).strip()
            carrier = str(get_attr(s_obj, "carrier", None) or "").strip()
            if asset_str:
                if lattice is not None and carrier and lattice.path_satisfies_file_carrier(asset_str, carrier) is False:
                    format_mismatches.append(f"{mid}.{sname}:{asset_str}!<= {carrier}")
                if is_egress_asset_slot(s_obj):
                    bound_egress.append(asset_str)

    ok = not missing and not format_mismatches
    return ok, missing, format_mismatches, tuple(dict.fromkeys(bound_egress))


def _check_formal_param_names(term: IntentTerm, morphism: Any) -> Tuple[bool, Optional[str]]:
    """Verify explicitly supplied formal parameter keys exist on candidate `morphism`."""
    if not term.params:
        return True, None
    mid = str(get_attr(morphism, "morphism_id", "") or "").strip()
    raw_dom = get_attr(morphism, "domain", {}) or {}
    req_assets = _required_external_asset_slots(morphism)
    for pk, pv in term.params.items():
        if isinstance(raw_dom, dict) and pk in raw_dom:
            continue
        if pv.value_class == "external_asset" and len(req_assets) == 1:
            continue
        return False, f"{term.id}:{mid}:unknown_param({pk})"
    return True, None


def _has_explicit_literal_param(term: IntentTerm, sname: str, *, allow_estimated: bool = False) -> bool:
    """Return True if caller supplied an explicit literal/enum value for `sname`."""
    allowed_prov = ("prompt", "default", "estimated") if allow_estimated else ("prompt", "default")
    p_entry = term.params.get(sname)
    return bool(
        p_entry is not None
        and p_entry.value is not None
        and p_entry.provenance in allowed_prov
        and p_entry.value_class in ("literal", "enum")
    )


def _optional_data_slots(morphism: Any) -> List[Tuple[str, Any]]:
    """Return optional data domain slots eligible for explicit variable wiring."""
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict):
        return []
    out: List[Tuple[str, Any]] = []
    for sname, sval in raw_dom.items():
        if bool(get_attr(sval, "required", True)):
            continue
        if derive_value_class(sval) == "data":
            out.append((str(sname), sval))
    return out


def _check_config_slots_feasible(
    term: IntentTerm,
    morphism: Any,
    source_mode: str,
    *,
    unit_algebra: Any = None,
    wired_slots: Optional[Set[str]] = None,
    grounded_assets: Optional[Dict[str, Any]] = None,
    orphan_asset_keys: Sequence[str] = (),
    allow_estimated_scalars: bool = False,
    live_vars: Optional[Set[str]] = None,
) -> Tuple[bool, Optional[str], Optional[str], int]:
    """
    Strictly verify all non-data, non-asset config slots for unit conversion,
    primitive carrier compatibility, enum membership, decidable refinements, and
    required parameter presence. Rejects ungrounded 'estimated' values unless
    `allow_estimated_scalars=True`.
    """
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if not isinstance(raw_dom, dict) or not raw_dom:
        return True, None, None, 0

    mid = str(get_attr(morphism, "morphism_id", "") or "").strip()
    wired = wired_slots or set()
    aligned = align_term_params_to_domain(term.params, raw_dom)
    prompt_bound_count = 0
    g_assets = grounded_assets or {}
    can_coerce_filepath_to_str = (
        not _all_external_asset_slots(morphism) and len(_eligible_str_path_slots(morphism)) == 1
    )
    term_asset_paths = _collect_unused_prompt_external_assets(term, g_assets) if can_coerce_filepath_to_str else []
    if (
        not term_asset_paths
        and can_coerce_filepath_to_str
        and len(orphan_asset_keys) == 1
        and orphan_asset_keys[0] in g_assets
        and g_assets[orphan_asset_keys[0]] is not None
    ):
        o_val = str(g_assets[orphan_asset_keys[0]]).strip()
        if o_val:
            term_asset_paths = [o_val]

    for sname, s_obj in raw_dom.items():
        s_str = str(sname)
        if s_str in wired:
            continue
        vc = derive_value_class(s_obj)
        if vc not in ("literal", "enum", "identifier"):
            continue

        ak = aligned.get(s_str)
        p_entry = term.params.get(ak) if ak is not None else term.params.get(s_str)
        allowed_prov = ("prompt", "default", "estimated") if allow_estimated_scalars else ("prompt", "default")
        has_valid_param = (
            p_entry is not None
            and p_entry.value is not None
            and p_entry.provenance in allowed_prov
        )
        coerced_asset_val: Optional[str] = None
        coerced_from_prompt = False
        if not has_valid_param:
            is_req = bool(get_attr(s_obj, "required", True))
            has_def = get_attr(s_obj, "default_value", None) is not None
            car_low = str(get_attr(s_obj, "carrier", None) or "").strip().lower()
            if (
                is_req
                and not has_def
                and can_coerce_filepath_to_str
                and vc == "literal"
                and car_low in ("str", "string")
                and len(term_asset_paths) == 1
            ):
                coerced_asset_val = term_asset_paths[0]
                has_valid_param = True
                coerced_from_prompt = True
            else:
                if is_req and not has_def:
                    rkind = "UNBOUND_PORT" if source_mode == "formal_syntax" else "UNDER_SPECIFIED"
                    return False, rkind, f"{term.id}:{mid}.{s_str}:missing_required_param", prompt_bound_count
                continue

        if coerced_from_prompt or (p_entry is not None and p_entry.provenance == "prompt"):
            prompt_bound_count += 1

        raw_val = coerced_asset_val if coerced_from_prompt else p_entry.value
        if not coerced_from_prompt and p_entry is not None:
            expr_res = resolve_slot_core_expression(
                raw_val,
                p_value_class=p_entry.value_class,
                slot_obj=s_obj,
                live_vars=live_vars or set(),
                backend=get_active_language_backend(),
            )
            if expr_res is not None:
                if not expr_res.ok:
                    return (
                        False,
                        "TYPE_MISMATCH",
                        f"{term.id}:{mid}.{s_str}:{expr_res.error or 'invalid_expr'}",
                        prompt_bound_count,
                    )
                continue
        try:
            coerced = coerce_literal_for_slot(raw_val, s_obj, unit_algebra=unit_algebra)
        except ValueError as unit_exc:
            return False, "UNIT_MISMATCH", f"{term.id}:{mid}.{s_str}:{unit_exc}", prompt_bound_count

        if coerced is not None and not is_value_compatible_with_primitive_carrier(coerced, s_obj):
            car = get_attr(s_obj, "carrier", "any")
            return False, "TYPE_MISMATCH", f"{term.id}:{mid}.{s_str}:{coerced!r}!={car}", prompt_bound_count

        enum_vals = get_attr(s_obj, "enum_values", None) or ()
        if vc == "enum" and enum_vals:
            ok_enum, canon_enum = validate_enum_slot_value(coerced, s_obj)
            if not ok_enum:
                return False, "INVALID_ENUM_VALUE", f"{term.id}:{mid}.{s_str}:{coerced!r}", prompt_bound_count
            coerced = canon_enum

        if coerced is not None:
            ref_invs = get_attr(s_obj, "invariants", ()) or ()
            if ref_invs:
                eval_status, ref_err = RefinementAlgebra.from_invariants(ref_invs).evaluate_literal(
                    coerced,
                    enum_values=enum_vals or None,
                )
                if eval_status != REFINEMENT_SAT:
                    return (
                        False,
                        "REFINEMENT_VIOLATION",
                        f"{term.id}:{mid}.{s_str}:{ref_err or eval_status}",
                        prompt_bound_count,
                    )

    return True, None, None, prompt_bound_count


def _apply_in_place_updates(
    morphism: Any,
    mod: str,
    raw_dom: Any,
    raw_cod: Any,
    prim_name: Optional[str],
    cod_sigs_by_slot: Dict[str, ObjectSignature],
    final_wiring: Dict[str, str],
    nxt_env: Dict[str, ObjectSignature],
    lattice: Any,
) -> None:
    """Propagate post-mutation typestate/layout back to aliased mutable input variables."""
    if str(get_attr(morphism, "mutation_type", "") or "").strip().lower() != "in_place":
        return
    if not isinstance(raw_cod, dict) or not raw_cod:
        return

    matched_positional = False
    for ip_name, wired_v in final_wiring.items():
        ip_obj = raw_dom.get(ip_name) if isinstance(raw_dom, dict) else None
        if ip_obj is None:
            continue
        ip_sig = ObjectSignature.from_slot(ip_obj, mod)
        if ip_sig.resource_mode == "release":
            continue
        cur_sig = nxt_env.get(wired_v)
        if cur_sig is None:
            continue

        m_cod_sig: Optional[ObjectSignature] = None
        for cand_name in (ip_name, f"out_{ip_name}", f"{ip_name}_out", f"modified_{ip_name}"):
            if cand_name in cod_sigs_by_slot:
                m_cod_sig = cod_sigs_by_slot[cand_name]
                break
        if m_cod_sig is None and not matched_positional and prim_name and prim_name in cod_sigs_by_slot:
            m_cod_sig = cod_sigs_by_slot[prim_name]
            matched_positional = True
        if m_cod_sig is None:
            continue

        out_c = (m_cod_sig.carrier or "any").strip()
        cur_c = (cur_sig.carrier or "any").strip()
        if (
            out_c.lower() not in TOP_CARRIERS
            and cur_c.lower() not in TOP_CARRIERS
            and not lattice.is_subtype(out_c, cur_c)
            and not lattice.is_subtype(cur_c, out_c)
        ):
            continue

        upd_sig = propagate_polymorphic_signature(cur_sig, m_cod_sig, morphism)
        eff_carrier = cur_sig.carrier if upd_sig.carrier.lower() in TOP_CARRIERS else upd_sig.carrier
        eff_ts = cur_sig.typestate if (upd_sig.typestate == "any" and cur_sig.typestate != "any") else upd_sig.typestate
        eff_mod = cur_sig.module if eff_ts == cur_sig.typestate else upd_sig.module
        nxt_env[wired_v] = replace(
            upd_sig,
            carrier=eff_carrier,
            typestate=eff_ts,
            module=eff_mod,
            resource_mode=cur_sig.resource_mode,
        )


class CategoricalPlanner:
    """Best-first categorical derivation planner with coherent coercions, linear/ambient safety, and H_0 rejection."""

    def __init__(
        self,
        coercion_graph: CoercionSubcategory,
        lattice: Any,
        choice_scorer_fn: Optional[Callable[[str, List[str]], List[float]]] = None,
        max_coercion_hops: Optional[int] = None,
        ambiguity_temperature: Optional[float] = None,
        entropy_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
        allow_lossy_coercions: bool = True,
        *,
        mdl_coercion_weight: Optional[float] = None,
        prerequisite_graph: Optional[PrerequisiteGraph] = None,
        enable_prerequisite_planning: Optional[bool] = None,
        max_prerequisite_hops: Optional[int] = None,
        unit_algebra: Optional[Any] = None,
        allow_model_estimated_scalars: Optional[bool] = None,
        carrier_prototypes: Optional[Dict[str, ObjectSignature]] = None,
        morphisms: Sequence[Any] = (),
    ) -> None:
        self.coercion_graph = coercion_graph
        self.lattice = lattice
        self.choice_scorer_fn = choice_scorer_fn
        self.max_coercion_hops = max(
            0, int(settings.max_coercion_hops if max_coercion_hops is None else max_coercion_hops)
        )
        self.ambiguity_temperature = float(
            settings.ambiguity_temperature if ambiguity_temperature is None else ambiguity_temperature
        )
        self.entropy_threshold = float(
            settings.ambiguity_entropy_threshold if entropy_threshold is None else entropy_threshold
        )
        self.margin_threshold = float(
            settings.ambiguity_margin_threshold if margin_threshold is None else margin_threshold
        )
        self.allow_lossy_coercions = bool(allow_lossy_coercions)
        self.mdl_coercion_weight = max(
            0.0, float(settings.mdl_coercion_weight if mdl_coercion_weight is None else mdl_coercion_weight)
        )
        self.prerequisite_graph = prerequisite_graph
        self.enable_prerequisite_planning = bool(
            settings.enable_prerequisite_planning
            if enable_prerequisite_planning is None
            else enable_prerequisite_planning
        )
        self.max_prerequisite_hops = max(
            0, int(settings.max_prerequisite_hops if max_prerequisite_hops is None else max_prerequisite_hops)
        )
        self.unit_algebra = unit_algebra
        self.allow_model_estimated_scalars = allow_model_estimated_scalars
        self.carrier_prototypes: Dict[str, ObjectSignature] = dict(carrier_prototypes or {})
        self._morphisms_list: Tuple[Any, ...] = tuple(morphisms or ())
        if self._morphisms_list:
            self._universe_has_asset_slots = any(
                derive_value_class(sv) == "external_asset"
                for m in self._morphisms_list
                for sv in ((get_attr(m, "domain", None) or {}).values() if isinstance(get_attr(m, "domain", None), dict) else ())
            )
        else:
            self._universe_has_asset_slots = True

        self._ambient_acquirers: Dict[str, Tuple[Any, str, str]] = {}
        self._ambient_releasers: Dict[str, Tuple[Any, str, str]] = {}
        acq_best: Dict[str, Tuple[int, str, Any, str]] = {}
        rel_best: Dict[str, Tuple[int, str, Any, str]] = {}
        for m in self._morphisms_list:
            raw_amb = get_attr(m, "ambient_effects", ()) or ()
            if len(raw_amb) != 1:
                continue
            mod_m = str(get_attr(m, "module_name", None) or "").strip().lower()
            mid_m = str(get_attr(m, "morphism_id", "") or "").strip()
            if not mid_m:
                continue
            raw_dom = get_attr(m, "domain", None) or {}
            if isinstance(raw_dom, dict) and raw_dom:
                has_req_data = bool(_required_data_slots(m))
                has_req_cfg = any(
                    bool(get_attr(sv, "required", True))
                    and get_attr(sv, "default_value", None) is None
                    and derive_value_class(sv) != "data"
                    for sv in raw_dom.values()
                )
                if has_req_data or has_req_cfg:
                    continue
            ae0 = raw_amb[0]
            cap0 = str(get_attr(ae0, "capability", "") or "").strip().lower()
            if not cap0:
                continue
            if "::" not in cap0 and mod_m:
                cap0 = f"{mod_m}::{cap0}"
            ae_mode0 = str(get_attr(ae0, "mode", "") or "").strip().lower()
            cod_len = len(get_attr(m, "codomain", None) or {})
            cand_rank = (cod_len, mid_m, m, mod_m)
            if ae_mode0 == "acquire":
                if cap0 not in acq_best or cand_rank[:2] < acq_best[cap0][:2]:
                    acq_best[cap0] = cand_rank
            elif ae_mode0 == "release":
                if cap0 not in rel_best or cand_rank[:2] < rel_best[cap0][:2]:
                    rel_best[cap0] = cand_rank
        for c_k, (_, mid_v, m_v, mod_v) in acq_best.items():
            self._ambient_acquirers[c_k] = (m_v, mod_v, mid_v)
        for c_k, (_, mid_v, m_v, mod_v) in rel_best.items():
            self._ambient_releasers[c_k] = (m_v, mod_v, mid_v)

        self._linear_releasers: Dict[str, Tuple[Any, str, str, str, ObjectSignature]] = {}
        lin_rel_best: Dict[str, Tuple[str, Any, str, str, str, ObjectSignature]] = {}
        for m in self._morphisms_list:
            if get_attr(m, "ambient_effects", ()) or ():
                continue
            mod_m = str(get_attr(m, "module_name", None) or "").strip().lower()
            mid_m = str(get_attr(m, "morphism_id", "") or "").strip()
            raw_dom = get_attr(m, "domain", None) or {}
            if not mid_m or not isinstance(raw_dom, dict) or not raw_dom:
                continue
            req_d = _required_data_slots(m)
            if len(req_d) != 1:
                continue
            has_req_cfg = any(
                bool(get_attr(sv, "required", True))
                and get_attr(sv, "default_value", None) is None
                and derive_value_class(sv) != "data"
                for sv in raw_dom.values()
            )
            if has_req_cfg:
                continue
            r_slot, r_obj = req_d[0]
            r_sig = ObjectSignature.from_slot(r_obj, mod_m)
            if r_sig.resource_mode != "release":
                continue
            r_head = parse_carrier(r_sig.carrier).head.lower()
            if not r_head:
                continue
            if r_head not in lin_rel_best or mid_m < lin_rel_best[r_head][0]:
                lin_rel_best[r_head] = (mid_m, m, mod_m, mid_m, str(r_slot), r_sig)
        for rk, (_, rm, rmod, rmid, rslot, rsig) in lin_rel_best.items():
            self._linear_releasers[rk] = (rm, rmod, rmid, rslot, rsig)

    def _effective_allow_estimated_scalars(self) -> bool:
        if self.allow_model_estimated_scalars is not None:
            return bool(self.allow_model_estimated_scalars)
        return bool(settings.allow_model_estimated_scalars)

    def _resolve_prereq_edge_params(
        self,
        p_edge: Any,
        term: IntentTerm,
        all_terms: Sequence[IntentTerm],
        *,
        allow_estimated: bool = False,
    ) -> Tuple[bool, Dict[str, Any], Optional[str]]:
        req_params = getattr(p_edge, "required_params", ()) or ()
        if not req_params:
            return True, {}, None
        raw_dom = get_attr(p_edge.morphism, "domain", {}) or {}
        allowed_prov = ("prompt", "default", "estimated") if allow_estimated else ("prompt", "default")
        resolved: Dict[str, Any] = {}
        search_terms: List[IntentTerm] = [term] + [t for t in all_terms if t.id != term.id]

        for rp in req_params:
            s_obj = raw_dom.get(rp) if isinstance(raw_dom, dict) else None
            chosen_arg = None
            for st in search_terms:
                cand_arg = st.params.get(rp)
                if (
                    cand_arg is not None
                    and cand_arg.value is not None
                    and cand_arg.provenance in allowed_prov
                    and cand_arg.value_class != "external_asset"
                ):
                    chosen_arg = cand_arg
                    break
            if chosen_arg is None and s_obj is not None:
                def_v = get_attr(s_obj, "default_value", None)
                if def_v is not None:
                    continue
                return False, {}, f"{term.id}:{p_edge.morphism_id}.{rp}:missing_required_param"
            if chosen_arg is not None and s_obj is not None:
                try:
                    coerced = coerce_literal_for_slot(chosen_arg.value, s_obj, unit_algebra=self.unit_algebra)
                except ValueError:
                    return False, {}, f"{term.id}:{p_edge.morphism_id}.{rp}:missing_required_param"
                if coerced is not None and not is_value_compatible_with_primitive_carrier(coerced, s_obj):
                    return False, {}, f"{term.id}:{p_edge.morphism_id}.{rp}:missing_required_param"
                ref_invs = get_attr(s_obj, "invariants", ()) or ()
                if coerced is not None and ref_invs:
                    ev_s, _ = RefinementAlgebra.from_invariants(ref_invs).evaluate_literal(
                        coerced, enum_values=get_attr(s_obj, "enum_values", None) or None
                    )
                    if ev_s != REFINEMENT_SAT:
                        return False, {}, f"{term.id}:{p_edge.morphism_id}.{rp}:missing_required_param"
                resolved[rp] = chosen_arg
        return True, resolved, None

    def _wire_domain_inputs(
        self,
        term: IntentTerm,
        morphism: Any,
        source_mode: str,
        env_map: Dict[str, ObjectSignature],
        released_res: Set[str],
        grounded_assets: Dict[str, Any],
        *,
        borrow_owners: Optional[Dict[str, Tuple[str, ...]]] = None,
        allowed_modules: Optional[Set[str]] = None,
        all_terms: Sequence[IntentTerm] = (),
    ) -> Tuple[
        bool,
        Dict[str, str],
        List[Tuple[str, CoercionPath]],
        List[Tuple[str, PrerequisitePath]],
        List[Tuple[str, UnitPrerequisiteEdge]],
        UnificationEnv,
        Optional[str],
    ]:
        mod = str(get_attr(morphism, "module_name", None) or "").strip().lower()
        mid = str(get_attr(morphism, "morphism_id", "") or "").strip()
        b_owners = borrow_owners or {}
        uenv = UnificationEnv()
        explicit_non_asset_refs = [inp for inp in term.inputs if inp not in grounded_assets]
        for ref in explicit_non_asset_refs:
            live_err = _check_var_live(ref, released_res, b_owners)
            if live_err is not None:
                return False, {}, [], [], [], uenv, f"{term.id}:{live_err}"

        if source_mode == "formal_syntax" and explicit_non_asset_refs:
            missing_refs = [ref for ref in explicit_non_asset_refs if ref not in env_map]
            if missing_refs:
                return False, {}, [], [], [], uenv, f"{term.id}:{mid}:undefined_input({','.join(missing_refs)})"

        avail_explicit = [
            ref
            for ref in explicit_non_asset_refs
            if ref in env_map and _check_var_live(ref, released_res, b_owners) is None
        ]
        # Promote live symbol references erroneously placed in term.params for data slots into avail_explicit
        for sname, sval in _required_data_slots(morphism) + _optional_data_slots(morphism):
            p_sym_entry = term.params.get(sname)
            if p_sym_entry is not None and isinstance(p_sym_entry.value, str):
                sym_cand = p_sym_entry.value.strip().lstrip("$")
                if (
                    sym_cand
                    and sym_cand in env_map
                    and _check_var_live(sym_cand, released_res, b_owners) is None
                    and sym_cand not in avail_explicit
                ):
                    avail_explicit.append(sym_cand)

        allow_est = self._effective_allow_estimated_scalars()

        def _data_slot_satisfied_by_literal(sname: str, sval: Any) -> bool:
            if not _has_explicit_literal_param(term, sname, allow_estimated=allow_est):
                return False
            p_entry = term.params.get(sname)
            if p_entry is None or p_entry.value is None:
                return False
            if isinstance(p_entry.value, str) and p_entry.value.strip().lstrip("$") in env_map:
                return False
            return _python_value_matches_carrier(p_entry.value, sval, self.lattice)

        req_data = [
            (sname, sval)
            for sname, sval in _required_data_slots(morphism)
            if not _data_slot_satisfied_by_literal(sname, sval)
        ]
        opt_data = [
            (sname, sval)
            for sname, sval in _optional_data_slots(morphism)
            if not _data_slot_satisfied_by_literal(sname, sval)
        ]

        wiring: Dict[str, str] = {}
        coercions: List[Tuple[str, CoercionPath]] = []
        prereqs: List[Tuple[str, PrerequisitePath]] = []
        unit_prereqs: List[Tuple[str, UnitPrerequisiteEdge]] = []
        used_vars: Set[str] = set()

        def _match_unit_prereq(dst_sig: ObjectSignature) -> Optional[UnitPrerequisiteEdge]:
            if (
                source_mode == "formal_syntax"
                or not self.enable_prerequisite_planning
                or self.prerequisite_graph is None
            ):
                return None
            found_u = self.prerequisite_graph.find_unit_prerequisites(
                dst_sig, max_results=1, allowed_modules=allowed_modules
            )
            return found_u[0] if found_u else None

        def _match_slot_var(
            candidate_vars: List[str],
            dst_sig: ObjectSignature,
        ) -> Tuple[Optional[str], Optional[CoercionPath], Optional[PrerequisitePath]]:
            for vname in candidate_vars:
                if signatures_unify(env_map[vname], dst_sig, self.lattice, uenv=uenv):
                    return vname, None, None

            best_var: Optional[str] = None
            best_coercion: Optional[CoercionPath] = None
            best_uenv: Optional[UnificationEnv] = None
            for vname in candidate_vars:
                found = self.coercion_graph.find_coercions(
                    env_map[vname],
                    dst_sig,
                    max_hops=self.max_coercion_hops,
                    max_results=1,
                    allow_lossy=self.allow_lossy_coercions,
                    allowed_modules=allowed_modules,
                )
                if not found:
                    continue
                cand_cp = found[0]
                c_sig = env_map[vname]
                for edge in cand_cp.edges:
                    c_sig = _apply_edge(c_sig, edge)
                trial_uenv = uenv.copy()
                if not signatures_unify(c_sig, dst_sig, self.lattice, uenv=trial_uenv):
                    continue
                if best_coercion is None or (cand_cp.tier2_count, cand_cp.total_cost, cand_cp.hop_count) < (
                    best_coercion.tier2_count, best_coercion.total_cost, best_coercion.hop_count
                ):
                    best_var = vname
                    best_coercion = cand_cp
                    best_uenv = trial_uenv
            if best_var is not None and best_coercion is not None and best_uenv is not None:
                uenv.update_from(best_uenv)
                return best_var, best_coercion, None

            if (
                source_mode != "formal_syntax"
                and self.enable_prerequisite_planning
                and self.prerequisite_graph is not None
                and self.max_prerequisite_hops > 0
            ):
                best_p_var: Optional[str] = None
                best_prereq: Optional[PrerequisitePath] = None
                best_p_uenv: Optional[UnificationEnv] = None
                best_p_rank: Optional[Tuple[int, float, int]] = None
                for vname in candidate_vars:
                    found_p = self.prerequisite_graph.find_prerequisites(
                        env_map[vname],
                        dst_sig,
                        max_hops=self.max_prerequisite_hops,
                        max_results=4,
                        allowed_modules=allowed_modules,
                    )
                    if not found_p:
                        continue
                    for cand_pp in found_p:
                        p_sig = env_map[vname]
                        missing_p = 0
                        for edge in cand_pp.edges:
                            p_sig = propagate_polymorphic_signature(p_sig, edge.dst, edge.morphism)
                            ok_ep, _, _ = self._resolve_prereq_edge_params(
                                edge, term, all_terms, allow_estimated=allow_est
                            )
                            if not ok_ep:
                                missing_p += 1
                        trial_uenv = uenv.copy()
                        if not signatures_unify(p_sig, dst_sig, self.lattice, uenv=trial_uenv):
                            continue
                        cand_rank = (missing_p, cand_pp.total_cost, cand_pp.hop_count)
                        if best_p_rank is None or cand_rank < best_p_rank:
                            best_p_rank = cand_rank
                            best_p_var = vname
                            best_prereq = cand_pp
                            best_p_uenv = trial_uenv
                if best_p_var is not None and best_prereq is not None and best_p_uenv is not None:
                    uenv.update_from(best_p_uenv)
                    return best_p_var, None, best_prereq

            return None, None, None

        raw_dom = get_attr(morphism, "domain", {}) or {}
        if not req_data and not opt_data:
            unused_explicit = [v for v in avail_explicit if v not in used_vars]
        elif req_data or avail_explicit:
            if source_mode == "formal_syntax" and explicit_non_asset_refs:
                cand_pool = avail_explicit
            else:
                cand_pool = list(avail_explicit)
                for vname in reversed(list(env_map.keys())):
                    if _check_var_live(vname, released_res, b_owners) is None and vname not in cand_pool:
                        cand_pool.append(vname)

            for sname, sval in req_data:
                dst_sig = ObjectSignature.from_slot(sval, mod)
                if cand_pool:
                    ordered_vars = [v for v in cand_pool if v not in used_vars] + [v for v in cand_pool if v in used_vars]
                    chosen_v, chosen_cp, chosen_pp = _match_slot_var(ordered_vars, dst_sig)
                    if chosen_v is not None:
                        used_vars.add(chosen_v)
                        wiring[sname] = chosen_v
                        if chosen_cp is not None:
                            coercions.append((sname, chosen_cp))
                        elif chosen_pp is not None:
                            prereqs.append((sname, chosen_pp))
                        continue
                u_edge = _match_unit_prereq(dst_sig)
                if u_edge is not None:
                    wiring[sname] = f"__unit__{sname}"
                    unit_prereqs.append((sname, u_edge))
                    continue
                if not cand_pool:
                    return False, {}, [], [], [], uenv, f"{term.id}:{mid}:no_upstream_carrier"
                return False, {}, [], [], [], uenv, f"{term.id}:{mid}.{sname}"

            unused_explicit = [v for v in avail_explicit if v not in used_vars]
            if unused_explicit and opt_data:
                for sname, sval in opt_data:
                    if sname in wiring or not unused_explicit:
                        continue
                    dst_sig = ObjectSignature.from_slot(sval, mod)
                    chosen_opt, chosen_opt_cp, chosen_opt_pp = _match_slot_var(unused_explicit, dst_sig)
                    if chosen_opt is not None:
                        wiring[sname] = chosen_opt
                        used_vars.add(chosen_opt)
                        unused_explicit.remove(chosen_opt)
                        if chosen_opt_cp is not None:
                            coercions.append((sname, chosen_opt_cp))
                        elif chosen_opt_pp is not None:
                            prereqs.append((sname, chosen_opt_pp))
        else:
            unused_explicit = []

        # Wire remaining explicit open-context / LambdaTerm inputs into unbound scalar/identifier/enum slots
        if unused_explicit and isinstance(raw_dom, dict):
            scalar_slots = [
                (str(sname), sval)
                for sname, sval in raw_dom.items()
                if str(sname) not in wiring
                and not _has_explicit_literal_param(
                    term, str(sname), allow_estimated=self._effective_allow_estimated_scalars()
                )
                and derive_value_class(sval) in ("literal", "identifier", "enum")
            ]
            scalar_slots.sort(key=lambda kv: (0 if bool(get_attr(kv[1], "required", True)) else 1))
            for sname, sval in scalar_slots:
                if not unused_explicit:
                    break
                dst_sig = ObjectSignature.from_slot(sval, mod)
                chosen_s, chosen_s_cp, chosen_s_pp = _match_slot_var(unused_explicit, dst_sig)
                if chosen_s is not None:
                    wiring[sname] = chosen_s
                    used_vars.add(chosen_s)
                    unused_explicit.remove(chosen_s)
                    if chosen_s_cp is not None:
                        coercions.append((sname, chosen_s_cp))
                    elif chosen_s_pp is not None:
                        prereqs.append((sname, chosen_s_pp))

        if source_mode == "formal_syntax" and unused_explicit:
            return False, {}, [], [], [], uenv, f"{term.id}:{mid}:unused_explicit_input({','.join(unused_explicit)})"

        if term.params and isinstance(raw_dom, dict):
            aligned_params = align_term_params_to_domain(term.params, raw_dom)
            for sname, pk in aligned_params.items():
                if sname in wiring:
                    continue
                s_obj = raw_dom.get(sname)
                if s_obj is None:
                    continue
                dst_sig = ObjectSignature.from_slot(s_obj, mod)
                if _carrier_free_vars(parse_carrier(dst_sig.carrier)):
                    lit_sig = ObjectSignature(
                        carrier=_python_value_carrier(term.params[pk].value),
                        module=mod,
                        rank_polymorphic=True,
                    )
                    if not signatures_unify(lit_sig, dst_sig, self.lattice, uenv=uenv, strict_layout=False):
                        return False, {}, [], [], [], uenv, f"{term.id}:{mid}.{sname}"

        return True, wiring, coercions, prereqs, unit_prereqs, uenv, None

    def _try_functor_lifting(
        self,
        morphism: Any,
        mod: str,
        env_map: Dict[str, ObjectSignature],
        released_set: Set[str],
        borrow_map: Dict[str, Tuple[str, ...]],
        avail_explicit: Sequence[str],
    ) -> Optional[Tuple[str, str, Dict[str, str], UnificationEnv, ObjectSignature]]:
        """
        Attempt unary covariant container endofunctor lifting `F[A] --fmap(g)--> F[B]`
        when a pure/value morphism `g: A -> B` receives an upstream container `F[A]`
        whose `LanguageSpec.functor_map_templates` entry exists.
        """
        lift_info = _is_functor_liftable_morphism(morphism)
        if lift_info is None:
            return None
        req_name, req_obj, _, _ = lift_info
        backend = get_active_language_backend()
        req_sig = ObjectSignature.from_slot(req_obj, mod)

        cand_vars: List[str] = list(avail_explicit)
        for ev in reversed(list(env_map.keys())):
            if ev not in cand_vars:
                cand_vars.append(ev)

        for cand_v in cand_vars:
            if cand_v not in env_map or _check_var_live(cand_v, released_set, borrow_map) is not None:
                continue
            cand_sig = env_map[cand_v]
            if cand_sig.resource_mode != "value":
                continue
            unwrapped = unwrap_unary_functor_carrier(cand_sig.carrier)
            if unwrapped is None:
                continue
            f_head, elem_carrier = unwrapped
            if backend.functor_map_template(f_head) is None:
                continue
            elem_sig = ObjectSignature(
                carrier=elem_carrier,
                typestate=cand_sig.typestate,
                module=cand_sig.module,
                dtype=cand_sig.dtype,
                rank_polymorphic=True,
            )
            work_uenv = UnificationEnv()
            if signatures_unify(elem_sig, req_sig, self.lattice, uenv=work_uenv):
                return f_head, req_name, {req_name: cand_v}, work_uenv, elem_sig
        return None

    def _plan_block(
        self,
        terms: List[IntentTerm],
        source_mode: str,
        candidates_by_term: Dict[str, List[CandidateMatch]],
        grounded_assets: Dict[str, Any],
        deliverable: Optional[str],
        initial_env: Dict[str, ObjectSignature],
        initial_open: Tuple[str, ...],
        initial_released: Tuple[str, ...],
        *,
        initial_borrow_owners: Optional[Dict[str, Tuple[str, ...]]] = None,
        initial_ambient: Tuple[str, ...] = (),
        initial_written_sinks: Tuple[Tuple[str, Tuple[Tuple[str, str], ...], Tuple[str, ...]], ...] = (),
        allow_deliverable_open: bool,
        require_all_closed: bool = True,
        allowed_modules: Optional[Set[str]] = None,
        raw_prompt: str = "",
        max_derivations: int = 8,
        max_expansions: int = 400,
        h0_thresholds: Optional[Dict[str, float]] = None,
        all_call_terms: Optional[List[IntentTerm]] = None,
        apply_h0_gate: bool = False,
        return_vars: Tuple[str, ...] = (),
        is_function_body: bool = False,
    ) -> DerivationResult:
        n_terms = len(terms)
        orphan_asset_keys = _find_unreferenced_grounded_asset_keys(
            all_call_terms if all_call_terms is not None else terms,
            grounded_assets,
        )
        missing_asset_slots: Set[str] = set()
        step_missing_assets: Dict[int, Set[str]] = {}
        step_format_mismatches: Dict[int, List[str]] = {}
        step_passed_format: Dict[int, bool] = {}
        step_config_failures: Dict[int, List[Tuple[str, str]]] = {}
        step_passed_config: Dict[int, bool] = {}
        step_advanced: Dict[int, bool] = {}
        unbalanced_loop_notes: List[str] = []
        unbalanced_branch_notes: List[str] = []
        unclosed_resource_notes: List[str] = []
        vacuous_ambient_notes: List[str] = []
        uncomposable_notes: List[str] = []
        raw_complete_derivations: List[CandidateDerivation] = []
        choice_cache: Dict[Tuple[str, Tuple[str, ...]], List[float]] = {}

        seq = 0
        # PQ items:
        # (tier2_cnt, dropped_cnt, prereq_cnt, total_cost, step_idx, seq, sem_nll, mdl_cost,
        #  env_map, open_res_tup, released_res_tup, borrow_map, ambient_tup, written_sinks_tup, steps_tup)
        pq: List[
            Tuple[
                int,
                int,
                int,
                float,
                int,
                int,
                float,
                float,
                Dict[str, ObjectSignature],
                Tuple[str, ...],
                Tuple[str, ...],
                Dict[str, Tuple[str, ...]],
                Tuple[str, ...],
                Tuple[Tuple[str, Tuple[Tuple[str, str], ...], Tuple[str, ...]], ...],
                Tuple[DerivationStep, ...],
            ]
        ] = [
            (
                0,
                0,
                0,
                0.0,
                0,
                seq,
                0.0,
                0.0,
                dict(initial_env),
                tuple(initial_open),
                tuple(initial_released),
                dict(initial_borrow_owners or {}),
                tuple(sorted(set(initial_ambient))),
                tuple(initial_written_sinks),
                (),
            )
        ]

        def _record_subblock_failure(sub_res: DerivationResult) -> None:
            if sub_res.missing_slots:
                missing_asset_slots.update(sub_res.missing_slots)
            if sub_res.refusal_kind == "UNBALANCED_LOOP_RESOURCES" and sub_res.reason:
                unbalanced_loop_notes.append(sub_res.reason)
            elif sub_res.refusal_kind == "UNBALANCED_BRANCH_RESOURCES" and sub_res.reason:
                unbalanced_branch_notes.append(sub_res.reason)
            elif sub_res.refusal_kind == "UNCLOSED_RESOURCE" and sub_res.reason:
                unclosed_resource_notes.append(sub_res.reason)
            elif sub_res.reason:
                uncomposable_notes.append(sub_res.reason)

        expansions = 0
        while pq and expansions < max_expansions and len(raw_complete_derivations) < max_derivations * 3:
            (
                cur_t2,
                cur_dropped,
                cur_prereq,
                cur_cost,
                step_idx,
                _,
                cur_sem_nll,
                cur_mdl,
                env_map,
                open_res_tup,
                released_res_tup,
                borrow_map,
                ambient_tup,
                written_sinks_tup,
                steps_tup,
            ) = heapq.heappop(pq)
            expansions += 1

            if step_idx >= n_terms:
                fin_ambient_tup = ambient_tup
                fin_open_tup = open_res_tup
                fin_released_tup = released_res_tup
                fin_steps_tup = steps_tup
                fin_prereq = cur_prereq
                fin_cost = cur_cost
                fin_mdl = cur_mdl

                transferred: Set[str] = set()
                if allow_deliverable_open:
                    if return_vars:
                        transferred.update(rv for rv in return_vars if rv)
                    else:
                        if deliverable:
                            transferred.add(deliverable)
                        if source_mode != "formal_syntax" and is_function_body:
                            for st in reversed(fin_steps_tup):
                                if st.output_var and not st.output_var.startswith(("_p_rel_", "_amb_rel_")):
                                    c_head = (st.codomain_sig.carrier or "").strip().lower() if st.codomain_sig else ""
                                    if c_head not in ("none", "void"):
                                        transferred.add(st.output_var)
                                        break
                    if source_mode != "formal_syntax":
                        q_tr = list(transferred)
                        while q_tr:
                            cur_t = q_tr.pop()
                            for owner_v in borrow_map.get(cur_t, ()):
                                if owner_v not in transferred:
                                    transferred.add(owner_v)
                                    q_tr.append(owner_v)

                if source_mode != "formal_syntax" and require_all_closed and fin_open_tup:
                    closing_lin: List[DerivationStep] = []
                    rem_open: List[str] = []
                    new_released: List[str] = list(fin_released_tup)
                    for rv in reversed(fin_open_tup):
                        if rv not in transferred:
                            rv_sig = env_map.get(rv)
                            rv_head = parse_carrier(rv_sig.carrier).head.lower() if rv_sig is not None else ""
                            rel_lin = self._linear_releasers.get(rv_head)
                            if (
                                rel_lin is not None
                                and rv_sig is not None
                                and (allowed_modules is None or not rel_lin[1] or rel_lin[1] in allowed_modules)
                                and signatures_unify(rv_sig, rel_lin[4], self.lattice)
                            ):
                                rel_m, rel_mod, rel_mid, rel_slot, _ = rel_lin
                                closing_lin.append(
                                    DerivationStep(
                                        intent_term_id=None,
                                        morphism=rel_m,
                                        morphism_id=rel_mid,
                                        is_coercion=False,
                                        domain_wiring={rel_slot: rv},
                                        output_var=f"_p_rel_{rv}",
                                        codomain_sig=ObjectSignature(carrier="void", module=rel_mod),
                                        step_cost=0.1,
                                        is_prerequisite=True,
                                    )
                                )
                                if rv not in new_released:
                                    new_released.append(rv)
                                fin_prereq += 1
                                rel_mdl = self.mdl_coercion_weight * 0.1
                                fin_mdl += rel_mdl
                                fin_cost += rel_mdl
                                continue
                        rem_open.append(rv)
                    if closing_lin:
                        rem_open.reverse()
                        fin_open_tup = tuple(rem_open)
                        fin_released_tup = tuple(new_released)
                        fin_steps_tup = fin_steps_tup + tuple(closing_lin)

                if source_mode != "formal_syntax" and require_all_closed and fin_ambient_tup:
                    has_body_work = any(_step_performs_body_work(st) for st in fin_steps_tup)
                    if not has_body_work:
                        vacuous_ambient_notes.append(
                            f"Vacuous specification: acquired ambient capability(ies) {list(fin_ambient_tup)} with zero operations using them."
                        )
                        continue
                    closing_amb: List[DerivationStep] = []
                    rem_amb: List[str] = []
                    for cap in reversed(fin_ambient_tup):
                        rel_entry = self._ambient_releasers.get(cap)
                        if rel_entry is not None and (
                            allowed_modules is None or not rel_entry[1] or rel_entry[1] in allowed_modules
                        ):
                            rel_m, rel_mod, rel_mid = rel_entry
                            rel_out = f"_amb_rel_{len(fin_steps_tup) + len(closing_amb)}_{cap.replace(':', '_')}"
                            closing_amb.append(
                                DerivationStep(
                                    intent_term_id=None,
                                    morphism=rel_m,
                                    morphism_id=rel_mid,
                                    is_coercion=False,
                                    domain_wiring={},
                                    output_var=rel_out,
                                    codomain_sig=ObjectSignature(carrier="None", module=rel_mod),
                                    step_cost=0.1,
                                    is_prerequisite=True,
                                )
                            )
                            fin_prereq += 1
                            rel_mdl = self.mdl_coercion_weight * 0.1
                            fin_mdl += rel_mdl
                            fin_cost += rel_mdl
                        else:
                            rem_amb.append(cap)
                    if closing_amb:
                        fin_ambient_tup = tuple(sorted(rem_amb))
                        fin_steps_tup = fin_steps_tup + tuple(closing_amb)

                if require_all_closed:
                    leaked = [rv for rv in fin_open_tup if rv not in transferred]
                    if leaked:
                        unclosed_resource_notes.append(f"Unclosed linear resource(s): {', '.join(leaked)}")
                    if fin_ambient_tup:
                        unclosed_resource_notes.append(f"Unclosed ambient capability(ies): {', '.join(fin_ambient_tup)}")
                    if leaked or fin_ambient_tup:
                        continue
                raw_complete_derivations.append(
                    CandidateDerivation(
                        steps=fin_steps_tup,
                        total_cost=round(fin_cost, 6),
                        open_resources=fin_open_tup,
                        exit_released_resources=fin_released_tup,
                        exit_borrow_owners=tuple(sorted(borrow_map.items())),
                        exit_ambient_tokens=fin_ambient_tup,
                        tier2_count=cur_t2,
                        prerequisite_count=fin_prereq,
                        dropped_param_count=cur_dropped,
                        semantic_nll=round(cur_sem_nll, 6),
                        mdl_cost=round(fin_mdl, 6),
                    )
                )
                continue

            term = terms[step_idx]
            released_set = set(released_res_tup)

            if term.kind in ("loop", "branch"):
                block_refs = list(term.inputs) + [
                    tok for tok in sorted(_extract_ident_tokens(term.condition)) if tok in env_map and tok not in term.inputs
                ]
                for ref in block_refs:
                    if ref not in grounded_assets:
                        live_err = _check_var_live(ref, released_set, borrow_map)
                        if live_err is not None:
                            uncomposable_notes.append(f"{term.id}:{live_err}")
                            break
                else:
                    src_iter_sig = env_map.get(term.inputs[0]) if term.inputs else None
                    body_env = dict(env_map)
                    if term.kind == "loop":
                        loop_var = infer_loop_var(term)
                        if loop_var:
                            elem_rank = (
                                src_iter_sig.rank - 1
                                if (src_iter_sig is not None and isinstance(src_iter_sig.rank, int) and src_iter_sig.rank > 0)
                                else None
                            )
                            elem_carrier = "any"
                            if src_iter_sig is not None:
                                if src_iter_sig.carrier:
                                    ct = parse_carrier(src_iter_sig.carrier)
                                    if ct.args and ct.head in ("list", "sequence", "iterable", "iterator", "set", "tuple"):
                                        elem_carrier = format_carrier(ct.args[0])
                                if elem_carrier == "any" and elem_rank == 0 and src_iter_sig.dtype:
                                    elem_carrier = src_iter_sig.dtype
                                elif elem_carrier == "any" and elem_rank is not None and elem_rank > 0 and src_iter_sig.carrier:
                                    elem_carrier = src_iter_sig.carrier
                            body_env[loop_var] = ObjectSignature(
                                carrier=elem_carrier,
                                typestate="any",
                                rank=elem_rank,
                                dtype=src_iter_sig.dtype if src_iter_sig is not None else None,
                                module=src_iter_sig.module if src_iter_sig is not None else "",
                            )

                    body_res = self._plan_block(
                        term.body,
                        source_mode,
                        candidates_by_term,
                        grounded_assets,
                        deliverable=None,
                        initial_env=body_env,
                        initial_open=open_res_tup,
                        initial_released=released_res_tup,
                        initial_borrow_owners=borrow_map,
                        initial_ambient=ambient_tup,
                        initial_written_sinks=written_sinks_tup,
                        allow_deliverable_open=False,
                        require_all_closed=False,
                        allowed_modules=allowed_modules,
                        raw_prompt=raw_prompt,
                        max_derivations=max_derivations,
                        max_expansions=max_expansions,
                    )
                    if not body_res.ok or body_res.chosen_derivation is None:
                        _record_subblock_failure(body_res)
                        continue

                    body_deriv = body_res.chosen_derivation
                    body_steps_tup = body_deriv.steps
                    body_open_set = set(body_open := body_deriv.open_resources)
                    body_rel_set = set(body_deriv.exit_released_resources)
                    body_tail_sig = (
                        body_steps_tup[-1].codomain_sig
                        if body_steps_tup
                        else ObjectSignature(carrier="any")
                    )

                    else_steps_tup: Tuple[DerivationStep, ...] = ()
                    else_sem_nll = 0.0
                    else_mdl = 0.0
                    else_t2 = 0
                    else_prereq = 0
                    out_var = term.outputs[0] if term.outputs else term.id
                    nxt_borrow_map = dict(body_deriv.exit_borrow_owners)
                    nxt_ambient_tup = body_deriv.exit_ambient_tokens

                    if term.kind == "loop":
                        outer_open_set = set(open_res_tup)
                        released_outer = (body_rel_set - released_set) & outer_open_set
                        if (
                            body_open_set != outer_open_set
                            or released_outer
                            or set(body_deriv.exit_ambient_tokens) != set(ambient_tup)
                        ):
                            unbalanced_loop_notes.append(
                                f"{term.id}:loop must preserve linear and ambient resources "
                                f"(in={sorted(outer_open_set)}, out={sorted(body_open_set)}, "
                                f"amb_in={list(ambient_tup)}, amb_out={list(body_deriv.exit_ambient_tokens)})"
                            )
                            continue
                        out_sig = body_tail_sig
                        nxt_open_tup = tuple(body_open)
                        nxt_released_tup = tuple(body_deriv.exit_released_resources)
                        nxt_ambient_tup = tuple(ambient_tup)
                    elif term.else_body:
                        else_res = self._plan_block(
                            term.else_body,
                            source_mode,
                            candidates_by_term,
                            grounded_assets,
                            deliverable=None,
                            initial_env=dict(env_map),
                            initial_open=open_res_tup,
                            initial_released=released_res_tup,
                            initial_borrow_owners=borrow_map,
                            initial_ambient=ambient_tup,
                            initial_written_sinks=written_sinks_tup,
                            allow_deliverable_open=False,
                            require_all_closed=False,
                            allowed_modules=allowed_modules,
                            raw_prompt=raw_prompt,
                            max_derivations=max_derivations,
                            max_expansions=max_expansions,
                        )
                        if not else_res.ok or else_res.chosen_derivation is None:
                            _record_subblock_failure(else_res)
                            continue
                        else_deriv = else_res.chosen_derivation
                        else_steps_tup = else_deriv.steps
                        else_sem_nll = else_deriv.semantic_nll
                        else_mdl = else_deriv.mdl_cost
                        else_t2 = else_deriv.tier2_count
                        else_prereq = else_deriv.prerequisite_count
                        else_open_set = set(else_deriv.open_resources)
                        if (
                            body_open_set != else_open_set
                            or set(body_deriv.exit_ambient_tokens) != set(else_deriv.exit_ambient_tokens)
                        ):
                            unbalanced_branch_notes.append(
                                f"{term.id}:unbalanced branch resources "
                                f"(then={sorted(body_open_set)}, else={sorted(else_open_set)}, "
                                f"amb_then={list(body_deriv.exit_ambient_tokens)}, amb_else={list(else_deriv.exit_ambient_tokens)})"
                            )
                            continue
                        else_tail_sig = (
                            else_steps_tup[-1].codomain_sig
                            if else_steps_tup
                            else ObjectSignature(carrier="any")
                        )
                        out_sig = join_object_signatures(body_tail_sig, else_tail_sig, self.lattice)
                        nxt_open_tup = tuple(body_open)
                        nxt_released_tup = tuple(
                            dict.fromkeys(
                                list(body_deriv.exit_released_resources)
                                + list(else_deriv.exit_released_resources)
                            )
                        )
                        for b_var, e_owns in else_deriv.exit_borrow_owners:
                            merged = sorted(set(nxt_borrow_map.get(b_var, ())) | set(e_owns))
                            if merged:
                                nxt_borrow_map[b_var] = tuple(merged)
                    else:
                        outer_open_set = set(open_res_tup)
                        released_outer = (body_rel_set - released_set) & outer_open_set
                        if (
                            body_open_set != outer_open_set
                            or released_outer
                            or set(body_deriv.exit_ambient_tokens) != set(ambient_tup)
                        ):
                            unbalanced_branch_notes.append(
                                f"{term.id}:single-arm branch must preserve linear and ambient resources "
                                f"(in={sorted(outer_open_set)}, out={sorted(body_open_set)}, "
                                f"amb_in={list(ambient_tup)}, amb_out={list(body_deriv.exit_ambient_tokens)})"
                            )
                            continue
                        existing_outer = env_map.get(out_var) or env_map.get(term.id)
                        if existing_outer is not None:
                            out_sig = join_object_signatures(body_tail_sig, existing_outer, self.lattice)
                        elif (
                            body_tail_sig.carrier
                            and body_tail_sig.carrier.lower() not in TOP_CARRIERS
                            and not body_tail_sig.carrier.startswith("Optional[")
                        ):
                            out_sig = replace(body_tail_sig, carrier=f"Optional[{body_tail_sig.carrier}]")
                        else:
                            out_sig = body_tail_sig
                        nxt_open_tup = tuple(body_open)
                        nxt_released_tup = tuple(body_deriv.exit_released_resources)
                        nxt_ambient_tup = tuple(ambient_tup)

                    nxt_env = dict(env_map)
                    nxt_env[term.id] = out_sig
                    if out_var:
                        nxt_env[out_var] = out_sig

                    tail_owners: Set[str] = set()
                    if body_steps_tup and body_steps_tup[-1].output_var:
                        tail_owners.update(nxt_borrow_map.get(body_steps_tup[-1].output_var, ()))
                    if else_steps_tup and else_steps_tup[-1].output_var:
                        tail_owners.update(nxt_borrow_map.get(else_steps_tup[-1].output_var, ()))
                    if tail_owners:
                        if out_var:
                            nxt_borrow_map[out_var] = tuple(sorted(set(nxt_borrow_map.get(out_var, ())) | tail_owners))
                        if term.id and term.id != out_var:
                            nxt_borrow_map[term.id] = tuple(sorted(set(nxt_borrow_map.get(term.id, ())) | tail_owners))

                    block_sem = body_deriv.semantic_nll + else_sem_nll
                    block_mdl = body_deriv.mdl_cost + else_mdl
                    block_cost = block_sem + block_mdl
                    block_t2 = body_deriv.tier2_count + else_t2
                    block_pr = body_deriv.prerequisite_count + else_prereq
                    block_step = DerivationStep(
                        intent_term_id=term.id,
                        morphism=None,
                        morphism_id=f"__{term.kind}__:{term.id}",
                        is_coercion=False,
                        domain_wiring={},
                        output_var=out_var,
                        codomain_sig=out_sig,
                        step_cost=round(block_cost, 6),
                        kind=term.kind,
                        condition=term.condition,
                        body_steps=body_steps_tup,
                        else_steps=else_steps_tup,
                    )
                    step_advanced[step_idx] = True
                    step_passed_format[step_idx] = True
                    step_passed_config[step_idx] = True
                    seq += 1
                    heapq.heappush(
                        pq,
                        (
                            cur_t2 + block_t2,
                            cur_dropped,
                            cur_prereq + block_pr,
                            cur_cost + block_cost,
                            step_idx + 1,
                            seq,
                            cur_sem_nll + block_sem,
                            cur_mdl + block_mdl,
                            nxt_env,
                            nxt_open_tup,
                            nxt_released_tup,
                            nxt_borrow_map,
                            nxt_ambient_tup,
                            written_sinks_tup,
                            steps_tup + (block_step,),
                        ),
                    )
                continue

            if term.kind == "expr":
                raw_e = str(getattr(term, "expr", None) or "").strip()
                cres = validate_core_expr(
                    raw_e,
                    set(env_map.keys()),
                    backend=get_active_language_backend(),
                )
                if not cres.ok:
                    uncomposable_notes.append(f"{term.id}:CORE_EXPR:{cres.error or 'invalid_expr'}")
                    continue
                live_err_expr: Optional[str] = None
                expr_owners: Set[str] = set()
                for fv in cres.free_vars:
                    if fv not in grounded_assets:
                        l_err = _check_var_live(fv, released_set, borrow_map)
                        if l_err is not None:
                            live_err_expr = l_err
                            break
                        if fv in open_res_tup:
                            expr_owners.add(fv)
                        expr_owners.update(borrow_map.get(fv, ()))
                if live_err_expr is not None:
                    uncomposable_notes.append(f"{term.id}:{live_err_expr}")
                    continue
                out_var = term.outputs[0] if term.outputs else term.id
                out_sig = ObjectSignature(
                    carrier=cres.inferred_carrier,
                    rank_polymorphic=True,
                    is_type_var=(cres.inferred_carrier == "any"),
                )
                nxt_env = dict(env_map)
                nxt_env[term.id] = out_sig
                if out_var:
                    nxt_env[out_var] = out_sig
                nxt_borrow_map = dict(borrow_map)
                if expr_owners and out_var:
                    nxt_borrow_map[out_var] = tuple(sorted(expr_owners))
                expr_step = DerivationStep(
                    intent_term_id=term.id,
                    morphism=None,
                    morphism_id="CORE_EXPR",
                    is_coercion=False,
                    domain_wiring={fv: fv for fv in cres.free_vars},
                    output_var=out_var,
                    codomain_sig=out_sig,
                    step_cost=0.0,
                    kind="expr",
                    is_core_expr=True,
                    core_expr=cres.expr,
                )
                step_advanced[step_idx] = True
                step_passed_format[step_idx] = True
                step_passed_config[step_idx] = True
                seq += 1
                heapq.heappush(
                    pq,
                    (
                        cur_t2,
                        cur_dropped,
                        cur_prereq,
                        cur_cost,
                        step_idx + 1,
                        seq,
                        cur_sem_nll,
                        cur_mdl,
                        nxt_env,
                        open_res_tup,
                        released_res_tup,
                        nxt_borrow_map,
                        ambient_tup,
                        written_sinks_tup,
                        steps_tup + (expr_step,),
                    ),
                )
                continue

            cands = candidates_by_term.get(term.id, []) or []
            if not cands:
                uncomposable_notes.append(f"{term.id}:no_retrieved_candidates")
                continue

            choice_probs: List[float] = [0.0] * len(cands)
            if len(cands) > 1 and self.choice_scorer_fn is not None:
                cand_ids = tuple(cm.morphism_id for cm in cands)
                ckey = (term.id, cand_ids)
                if ckey in choice_cache:
                    choice_probs = choice_cache[ckey]
                else:
                    try:
                        raw_cp = list(self.choice_scorer_fn(term.intent, list(cand_ids)))
                        if len(raw_cp) == len(cands):
                            choice_probs = [float(x) for x in raw_cp]
                    except Exception:
                        pass
                    choice_cache[ckey] = choice_probs

            avail_explicit = [
                inp
                for inp in term.inputs
                if inp not in grounded_assets
                and inp in env_map
                and _check_var_live(inp, released_set, borrow_map) is None
            ]
            prompt_cfg_params = {
                pk: pv
                for pk, pv in term.params.items()
                if pv.value is not None and pv.provenance == "prompt" and pv.value_class != "external_asset"
            }

            feasible_transitions: List[Dict[str, Any]] = []
            for cand_idx, cm in enumerate(cands):
                morphism = cm.morphism
                assets_ok, missing_here, fmt_mismatches_here, bound_egress_vals = _check_external_assets(
                    term,
                    morphism,
                    grounded_assets,
                    lattice=self.lattice,
                    orphan_asset_keys=orphan_asset_keys,
                )
                if not assets_ok:
                    if missing_here:
                        step_missing_assets.setdefault(step_idx, set()).update(missing_here)
                    if fmt_mismatches_here:
                        step_format_mismatches.setdefault(step_idx, []).extend(fmt_mismatches_here)
                    continue
                step_passed_format[step_idx] = True

                term_asset_paths = _collect_unused_prompt_external_assets(term, grounded_assets)
                if term_asset_paths and not _all_external_asset_slots(morphism):
                    # Canonical FilePath <: str subtyping when morphism exposes 1 required str literal slot for the 1 grounded asset
                    str_path_slots = _eligible_str_path_slots(morphism)
                    if not (len(str_path_slots) == 1 and len(term_asset_paths) == 1):
                        uncomposable_notes.append(f"{term.id}:{cm.morphism_id}:unused_external_asset")
                        continue

                if source_mode == "formal_syntax":
                    params_ok, param_fail = _check_formal_param_names(term, morphism)
                    if not params_ok:
                        if param_fail:
                            uncomposable_notes.append(param_fail)
                        continue

                wired_ok, base_wiring, needed_coercions, needed_prereqs, needed_unit_prereqs, uenv, fail_note = self._wire_domain_inputs(
                    term,
                    morphism,
                    source_mode,
                    env_map,
                    released_set,
                    grounded_assets,
                    borrow_owners=borrow_map,
                    allowed_modules=allowed_modules,
                    all_terms=all_call_terms if all_call_terms is not None else terms,
                )
                fmap_container: Optional[str] = None
                fmap_slot: Optional[str] = None
                fmap_elem_sig: Optional[ObjectSignature] = None
                mod_l_cand = str(get_attr(morphism, "module_name", None) or "").strip().lower()
                if not wired_ok:
                    fmap_info = self._try_functor_lifting(
                        morphism,
                        mod_l_cand,
                        env_map,
                        released_set,
                        borrow_map,
                        avail_explicit,
                    )
                    if fmap_info is not None:
                        fmap_container, fmap_slot, base_wiring, uenv, fmap_elem_sig = fmap_info
                        needed_coercions, needed_prereqs, needed_unit_prereqs = [], [], []
                        wired_ok = True
                if not wired_ok:
                    if fail_note:
                        uncomposable_notes.append(fail_note)
                    continue

                cfg_ok, cfg_kind, cfg_note, prompt_bound_count = _check_config_slots_feasible(
                    term,
                    morphism,
                    source_mode,
                    unit_algebra=self.unit_algebra,
                    wired_slots=set(base_wiring.keys()),
                    grounded_assets=grounded_assets,
                    orphan_asset_keys=orphan_asset_keys,
                    allow_estimated_scalars=self._effective_allow_estimated_scalars(),
                    live_vars=set(env_map.keys()),
                )
                if not cfg_ok:
                    if cfg_kind and cfg_note:
                        step_config_failures.setdefault(step_idx, []).append((cfg_kind, cfg_note))
                    continue

                nxt_env = dict(env_map)
                nxt_steps: List[DerivationStep] = list(steps_tup)
                final_wiring = dict(base_wiring)
                nxt_borrow_map = dict(borrow_map)
                coercion_cost_sum = 0.0
                prereq_cost_sum = 0.0
                step_tier2 = 0
                step_prereqs = 0
                iso_origins = _build_iso_origin_map(nxt_steps, self.coercion_graph) if needed_coercions else {}
                raw_dom_map = get_attr(morphism, "domain", {}) or {}
                morph_mod_l = str(get_attr(morphism, "module_name", None) or "").strip().lower()

                for sname, c_path in needed_coercions:
                    cur_var = base_wiring[sname]
                    if len(c_path.edges) == 1 and cur_var in iso_origins:
                        orig_var, prev_iso_mid = iso_origins[cur_var]
                        inv_mid = self.coercion_graph.inverse_of(prev_iso_mid)
                        if (
                            inv_mid == c_path.edges[0].morphism_id
                            and orig_var in nxt_env
                            and _check_var_live(orig_var, set(released_res_tup), nxt_borrow_map) is None
                        ):
                            target_slot = raw_dom_map.get(sname) if isinstance(raw_dom_map, dict) else None
                            if target_slot is None or signatures_unify(
                                nxt_env[orig_var],
                                instantiate_signature(ObjectSignature.from_slot(target_slot, morph_mod_l), uenv)[0],
                                self.lattice,
                            ):
                                final_wiring[sname] = orig_var
                                continue
                    cur_sig = nxt_env[cur_var]
                    for edge in c_path.edges:
                        c_var = f"_c_{len(nxt_steps) + 1}"
                        nxt_sig = _apply_edge(cur_sig, edge)
                        nxt_steps.append(
                            DerivationStep(
                                intent_term_id=term.id,
                                morphism=edge.morphism,
                                morphism_id=edge.morphism_id,
                                is_coercion=True,
                                domain_wiring={edge.domain_slot: cur_var},
                                output_var=c_var,
                                codomain_sig=nxt_sig,
                                step_cost=round(self.mdl_coercion_weight * edge.cost, 6),
                            )
                        )
                        nxt_env[c_var] = nxt_sig
                        cur_var = c_var
                        cur_sig = nxt_sig
                    final_wiring[sname] = cur_var
                    coercion_cost_sum += c_path.total_cost
                    step_tier2 += c_path.tier2_count

                prereq_acquired: List[str] = []
                prereq_cfg_err: Optional[str] = None
                search_terms_seq = all_call_terms if all_call_terms is not None else terms
                allow_est_here = self._effective_allow_estimated_scalars()
                emitted_unit_steps: Dict[str, Dict[str, str]] = {}
                for sname, u_edge in needed_unit_prereqs:
                    slot_vars = emitted_unit_steps.get(u_edge.morphism_id)
                    if slot_vars is None:
                        u_base = f"_u_{len(nxt_steps) + 1}"
                        slot_vars = {}
                        acq_here: List[str] = []
                        for c_slot, c_sig in u_edge.all_codomain_sigs:
                            v_out = u_base if c_slot == u_edge.primary_slot else f"{u_base}_{c_slot}"
                            slot_vars[c_slot] = v_out
                            nxt_env[v_out] = c_sig
                            if c_sig.resource_mode == "acquire":
                                prereq_acquired.append(v_out)
                                acq_here.append(v_out)
                        for c_slot, c_sig in u_edge.all_codomain_sigs:
                            if c_sig.resource_mode == "borrow" and acq_here:
                                nxt_borrow_map[slot_vars[c_slot]] = tuple(sorted(acq_here))
                        prim_sig = next(
                            (cs for ck, cs in u_edge.all_codomain_sigs if ck == u_edge.primary_slot),
                            u_edge.dst,
                        )
                        nxt_steps.append(
                            DerivationStep(
                                intent_term_id=term.id,
                                morphism=u_edge.morphism,
                                morphism_id=u_edge.morphism_id,
                                is_coercion=False,
                                is_prerequisite=True,
                                domain_wiring={},
                                output_var=slot_vars.get(u_edge.primary_slot, u_base),
                                codomain_sig=prim_sig,
                                step_cost=round(self.mdl_coercion_weight * u_edge.cost, 6),
                                output_vars=dict(slot_vars),
                            )
                        )
                        emitted_unit_steps[u_edge.morphism_id] = slot_vars
                        prereq_cost_sum += u_edge.cost
                        step_prereqs += 1
                    final_wiring[sname] = slot_vars[u_edge.target_slot]

                for sname, p_path in needed_prereqs:
                    cur_var = final_wiring.get(sname, base_wiring[sname])
                    cur_sig = nxt_env[cur_var]
                    for p_edge in p_path.edges:
                        ok_ep, ep_params, ep_err = self._resolve_prereq_edge_params(
                            p_edge,
                            term,
                            search_terms_seq,
                            allow_estimated=allow_est_here,
                        )
                        if not ok_ep:
                            prereq_cfg_err = ep_err
                            break
                        if ep_params:
                            prompt_bound_count += len(ep_params)
                        p_var = f"_p_{len(nxt_steps) + 1}"
                        nxt_sig = propagate_polymorphic_signature(cur_sig, p_edge.dst, p_edge.morphism)
                        if p_edge.dst.resource_mode == "borrow":
                            p_owners = set(nxt_borrow_map.get(cur_var, ()))
                            if cur_var in open_res_tup or cur_var in prereq_acquired:
                                p_owners.add(cur_var)
                            if p_owners:
                                nxt_borrow_map[p_var] = tuple(sorted(p_owners))
                        elif p_edge.dst.resource_mode == "acquire":
                            prereq_acquired.append(p_var)
                            p_owners = set(nxt_borrow_map.get(cur_var, ()))
                            if cur_var in open_res_tup or cur_var in prereq_acquired:
                                p_owners.add(cur_var)
                            if p_owners:
                                nxt_borrow_map[p_var] = tuple(sorted(p_owners))
                        nxt_steps.append(
                            DerivationStep(
                                intent_term_id=term.id,
                                morphism=p_edge.morphism,
                                morphism_id=p_edge.morphism_id,
                                is_coercion=False,
                                is_prerequisite=True,
                                domain_wiring={p_edge.domain_slot: cur_var},
                                output_var=p_var,
                                codomain_sig=nxt_sig,
                                step_cost=round(self.mdl_coercion_weight * p_edge.cost, 6),
                                prereq_params=ep_params,
                            )
                        )
                        nxt_env[p_var] = nxt_sig
                        cur_var = p_var
                        cur_sig = nxt_sig
                    if prereq_cfg_err is not None:
                        break
                    final_wiring[sname] = cur_var
                    prereq_cost_sum += p_path.total_cost
                    step_prereqs += p_path.hop_count
                if prereq_cfg_err is not None:
                    step_config_failures.setdefault(step_idx, []).append(("UNDER_SPECIFIED", prereq_cfg_err))
                    continue
                step_passed_config[step_idx] = True

                raw_dom_for_hm = get_attr(morphism, "domain", {}) or {}
                morph_mod_hm = str(get_attr(morphism, "module_name", None) or "").strip().lower()
                for hm_slot, hm_var in final_wiring.items():
                    cur_hm_sig = nxt_env.get(hm_var)
                    if cur_hm_sig is not None and getattr(cur_hm_sig, "is_type_var", False):
                        hm_s_obj = raw_dom_for_hm.get(hm_slot) if isinstance(raw_dom_for_hm, dict) else None
                        if hm_s_obj is not None:
                            hm_dst, _ = instantiate_signature(
                                ObjectSignature.from_slot(hm_s_obj, morph_mod_hm), uenv
                            )
                            nxt_env[hm_var] = replace(hm_dst, resource_mode="value", is_type_var=False)

                # Duplicate Egress Sink Guard
                mut_kind = str(get_attr(morphism, "mutation_type", "") or "").strip().lower()
                nxt_written_sinks = list(written_sinks_tup)
                if mut_kind == "sink" or bound_egress_vals:
                    sink_sig = (
                        cm.morphism_id,
                        tuple(sorted(final_wiring.items())),
                        tuple(sorted(bound_egress_vals)),
                    )
                    if sink_sig in written_sinks_tup:
                        uncomposable_notes.append(f"{term.id}:{cm.morphism_id}:duplicate_sink_egress")
                        continue
                    nxt_written_sinks.append(sink_sig)

                mod = str(get_attr(morphism, "module_name", None) or "").strip().lower()
                raw_cod = get_attr(morphism, "codomain", {}) or {}
                prim_name, _ = _primary_codomain_slot(morphism)

                pp = get_attr(morphism, "polymorphic_propagation", None)
                pp_src_slot = get_attr(pp, "source_slot", None) if pp is not None else None
                poly_src_sig: Optional[ObjectSignature] = None
                if fmap_elem_sig is not None:
                    poly_src_sig = fmap_elem_sig
                elif pp_src_slot and str(pp_src_slot) in final_wiring:
                    poly_src_sig = nxt_env.get(final_wiring[str(pp_src_slot)])
                elif final_wiring:
                    poly_src_sig = nxt_env.get(next(iter(final_wiring.values())))

                cod_sigs_by_slot: Dict[str, ObjectSignature] = {}
                unbound_cod_var: Optional[str] = None
                if isinstance(raw_cod, dict):
                    for ok, ov in raw_cod.items():
                        ok_str = str(ok)
                        raw_slot_sig = ObjectSignature.from_slot(ov, mod)
                        inst_sig, _ = instantiate_signature(raw_slot_sig, uenv)
                        prop_sig = propagate_polymorphic_signature(poly_src_sig, inst_sig, morphism)
                        rem_free = _carrier_free_vars(parse_carrier(prop_sig.carrier))
                        if rem_free:
                            unbound_cod_var = ",".join(sorted(rem_free))
                            break
                        if fmap_container and ok_str == prim_name:
                            prop_sig = replace(prop_sig, carrier=f"{fmap_container}[{prop_sig.carrier}]")
                        cod_sigs_by_slot[ok_str] = prop_sig
                if unbound_cod_var is not None:
                    uncomposable_notes.append(
                        f"{term.id}:{cm.morphism_id}:uninstantiated_codomain_var({unbound_cod_var})"
                    )
                    continue

                step_output_vars: Dict[str, str] = {}
                if isinstance(raw_cod, dict) and raw_cod:
                    if len(term.outputs) > len(raw_cod) and source_mode == "formal_syntax":
                        uncomposable_notes.append(f"{term.id}:{cm.morphism_id}:output_arity_mismatch")
                        continue
                    if len(term.outputs) > 1:
                        assigned_vars: Set[str] = set()
                        for ov_name in term.outputs:
                            if ov_name in cod_sigs_by_slot and ov_name not in step_output_vars:
                                step_output_vars[ov_name] = ov_name
                                assigned_vars.add(ov_name)
                        ordered_slots = [str(k) for k in raw_cod.keys()]
                        rem_slots = [sk for sk in ordered_slots if sk not in step_output_vars]
                        rem_vars = [ov for ov in term.outputs if ov not in assigned_vars]
                        for sk, ov_name in zip(rem_slots, rem_vars):
                            step_output_vars[sk] = ov_name
                        base_out = term.outputs[0]
                        for sk in cod_sigs_by_slot:
                            if sk not in step_output_vars:
                                step_output_vars[sk] = f"{base_out}_{sk}"
                    else:
                        base_out = term.outputs[0] if term.outputs else term.id
                        if prim_name:
                            step_output_vars[prim_name] = base_out
                        for sk in cod_sigs_by_slot:
                            if sk not in step_output_vars:
                                step_output_vars[sk] = f"{base_out}_{sk}"

                    out_var = step_output_vars.get(prim_name, term.outputs[0] if term.outputs else term.id)
                    out_sig = (
                        cod_sigs_by_slot.get(prim_name)
                        if prim_name and prim_name in cod_sigs_by_slot
                        else ObjectSignature(carrier="void", module=mod)
                    )
                else:
                    out_var = term.outputs[0] if term.outputs else term.id
                    out_sig = ObjectSignature(carrier="void", module=mod)

                nxt_open = list(open_res_tup)
                for pa_var in prereq_acquired:
                    if pa_var not in nxt_open:
                        nxt_open.append(pa_var)
                nxt_released = list(released_res_tup)
                step_borrow_owners: Set[str] = set()
                released_in_step: Set[str] = set()
                linear_err: Optional[str] = None
                pre_lin_rel_steps: List[DerivationStep] = []
                raw_dom = get_attr(morphism, "domain", {}) or {}
                if isinstance(raw_dom, dict):
                    for ip_name, wired_v in final_wiring.items():
                        ip_obj = raw_dom.get(ip_name)
                        if ip_obj is None:
                            continue
                        ip_sig = ObjectSignature.from_slot(ip_obj, mod)
                        if ip_sig.resource_mode == "release":
                            if wired_v not in nxt_open:
                                linear_err = f"{term.id}:{cm.morphism_id}:release_of_unacquired({wired_v})"
                                break
                            nxt_open.remove(wired_v)
                            if wired_v not in nxt_released:
                                nxt_released.append(wired_v)
                            released_in_step.add(wired_v)
                    if linear_err is None and source_mode != "formal_syntax" and released_in_step:
                        for rv in list(nxt_open):
                            if not (rv.startswith("_p_") or rv.startswith("_u_")) or rv in released_in_step or rv in final_wiring.values():
                                continue
                            owners_rv = set(nxt_borrow_map.get(rv, ()))
                            if not (owners_rv & released_in_step):
                                continue
                            rv_sig = nxt_env.get(rv)
                            rv_head = parse_carrier(rv_sig.carrier).head.lower() if rv_sig is not None else ""
                            rel_lin = self._linear_releasers.get(rv_head)
                            if (
                                rel_lin is not None
                                and rv_sig is not None
                                and (allowed_modules is None or not rel_lin[1] or rel_lin[1] in allowed_modules)
                                and signatures_unify(rv_sig, rel_lin[4], self.lattice)
                            ):
                                rel_m, rel_mod, rel_mid, rel_slot, _ = rel_lin
                                pre_lin_rel_steps.append(
                                    DerivationStep(
                                        intent_term_id=None,
                                        morphism=rel_m,
                                        morphism_id=rel_mid,
                                        is_coercion=False,
                                        domain_wiring={rel_slot: rv},
                                        output_var=f"_p_rel_{rv}",
                                        codomain_sig=ObjectSignature(carrier="void", module=rel_mod),
                                        step_cost=0.1,
                                        is_prerequisite=True,
                                    )
                                )
                                nxt_open.remove(rv)
                                if rv not in nxt_released:
                                    nxt_released.append(rv)
                                nxt_borrow_map.pop(rv, None)
                                step_prereqs += 1
                                prereq_cost_sum += self.mdl_coercion_weight * 0.1
                    if linear_err is None:
                        for ip_name, wired_v in final_wiring.items():
                            ip_obj = raw_dom.get(ip_name)
                            if ip_obj is None:
                                continue
                            ip_sig = ObjectSignature.from_slot(ip_obj, mod)
                            if ip_sig.resource_mode == "borrow":
                                owners_here = set(nxt_borrow_map.get(wired_v, ()))
                                if wired_v in open_res_tup or wired_v in prereq_acquired:
                                    owners_here.add(wired_v)
                                if wired_v in released_in_step or (owners_here & released_in_step):
                                    linear_err = f"{term.id}:{cm.morphism_id}:aliasing_release_and_borrow({wired_v})"
                                    break
                                step_borrow_owners.update(owners_here)
                            elif ip_sig.resource_mode == "value" and released_in_step:
                                owners_here = set(nxt_borrow_map.get(wired_v, ()))
                                if wired_v in released_in_step or (owners_here & released_in_step):
                                    linear_err = f"{term.id}:{cm.morphism_id}:aliasing_release_and_use({wired_v})"
                                    break
                if linear_err is not None:
                    uncomposable_notes.append(linear_err)
                    continue

                raw_ambient = get_attr(morphism, "ambient_effects", ()) or ()
                nxt_ambient = set(ambient_tup)
                amb_err: Optional[str] = None
                amb_acq_steps: List[DerivationStep] = []
                skip_main_void_acquire = False
                all_acq_only = bool(raw_ambient)
                any_acq_already = False
                for ae in raw_ambient:
                    cap = str(get_attr(ae, "capability", "") or "").strip().lower()
                    if not cap:
                        continue
                    if "::" not in cap and mod:
                        cap = f"{mod}::{cap}"
                    ae_mode = str(get_attr(ae, "mode", "") or "").strip().lower()
                    if ae_mode == "acquire":
                        if cap in nxt_ambient:
                            if source_mode == "formal_syntax":
                                amb_err = f"{term.id}:{cm.morphism_id}:ambient_already_acquired({cap})"
                                break
                            any_acq_already = True
                        else:
                            nxt_ambient.add(cap)
                    elif ae_mode == "borrow":
                        all_acq_only = False
                        if cap not in nxt_ambient:
                            acq_entry = (
                                self._ambient_acquirers.get(cap)
                                if source_mode != "formal_syntax"
                                else None
                            )
                            if acq_entry is not None and (
                                allowed_modules is None or not acq_entry[1] or acq_entry[1] in allowed_modules
                            ):
                                acq_m, acq_mod, acq_mid = acq_entry
                                acq_out = f"_amb_acq_{len(nxt_steps) + len(amb_acq_steps)}_{cap.replace(':', '_')}"
                                amb_acq_steps.append(
                                    DerivationStep(
                                        intent_term_id=term.id,
                                        morphism=acq_m,
                                        morphism_id=acq_mid,
                                        is_coercion=False,
                                        domain_wiring={},
                                        output_var=acq_out,
                                        codomain_sig=ObjectSignature(carrier="None", module=acq_mod),
                                        step_cost=0.1,
                                        is_prerequisite=True,
                                    )
                                )
                                nxt_ambient.add(cap)
                                step_prereqs += 1
                                prereq_cost_sum += self.mdl_coercion_weight * 0.1
                            else:
                                amb_err = f"{term.id}:{cm.morphism_id}:ambient_not_acquired({cap})"
                                break
                    elif ae_mode == "release":
                        all_acq_only = False
                        if cap not in nxt_ambient:
                            amb_err = f"{term.id}:{cm.morphism_id}:ambient_not_acquired({cap})"
                            break
                        nxt_ambient.remove(cap)
                    else:
                        all_acq_only = False
                if amb_err is not None:
                    uncomposable_notes.append(amb_err)
                    continue
                if all_acq_only and any_acq_already and not step_output_vars and not raw_cod and len(raw_ambient) == 1:
                    skip_main_void_acquire = True
                nxt_ambient_tup = tuple(sorted(nxt_ambient))

                step_acquired: List[str] = [
                    ov_name
                    for ok_str, ov_name in step_output_vars.items()
                    if cod_sigs_by_slot[ok_str].resource_mode == "acquire"
                ]
                for ok_str, ov_name in step_output_vars.items():
                    ov_sig = cod_sigs_by_slot[ok_str]
                    nxt_env[ov_name] = ov_sig
                    if ov_sig.resource_mode == "acquire":
                        if ov_name not in nxt_open:
                            nxt_open.append(ov_name)
                        if step_borrow_owners:
                            nxt_borrow_map[ov_name] = tuple(sorted(step_borrow_owners))
                        else:
                            nxt_borrow_map.pop(ov_name, None)
                    elif ov_sig.resource_mode == "borrow":
                        owners = sorted(step_borrow_owners | set(step_acquired))
                        if owners:
                            nxt_borrow_map[ov_name] = tuple(owners)
                    else:
                        nxt_borrow_map.pop(ov_name, None)
                if not cod_sigs_by_slot:
                    nxt_env[out_var] = out_sig

                _apply_in_place_updates(
                    morphism,
                    mod,
                    raw_dom,
                    raw_cod,
                    prim_name,
                    cod_sigs_by_slot,
                    final_wiring,
                    nxt_env,
                    self.lattice,
                )
                # Row-polymorphic schema_meta propagation on column/field identifier mutations
                if isinstance(raw_dom, dict) and isinstance(raw_cod, dict) and term.params and prim_name and out_var in nxt_env:
                    out_meta = dict(nxt_env[out_var].schema_meta or ())
                    in_var_meta: Optional[Tuple[Tuple[str, Any], ...]] = None
                    for iw_slot, iw_var in final_wiring.items():
                        iw_obj = raw_dom.get(iw_slot)
                        if iw_obj is not None and derive_value_class(iw_obj) == "data":
                            iv_s = nxt_env.get(iw_var)
                            if iv_s is not None and iv_s.schema_meta:
                                in_var_meta = iv_s.schema_meta
                                break
                    merged_meta = dict(in_var_meta or ())
                    merged_meta.update(out_meta)
                    aligned_sm = align_term_params_to_domain(term.params, raw_dom)
                    col_additions: List[str] = []
                    for ds_k, ds_obj in raw_dom.items():
                        ds_str = str(ds_k)
                        if derive_value_class(ds_obj) == "identifier":
                            role_l = str(get_attr(ds_obj, "slot_role", None) or "").strip().lower()
                            if role_l in ("target_identifier", "column_sink", "key_sink"):
                                pk = aligned_sm.get(ds_str)
                                pe = term.params.get(pk) if pk else term.params.get(ds_str)
                                if pe is not None and pe.provenance == "prompt" and isinstance(pe.value, str) and pe.value.strip():
                                    col_additions.append(pe.value.strip())
                    if col_additions:
                        cur_cols = [str(c) for c in (merged_meta.get("columns") or ())]
                        for nc in col_additions:
                            if nc not in cur_cols:
                                cur_cols.append(nc)
                        merged_meta["columns"] = tuple(cur_cols)
                    if merged_meta:
                        nxt_env[out_var] = replace(
                            nxt_env[out_var],
                            schema_meta=tuple(sorted(merged_meta.items())),
                        )

                # Calibrated semantic negative log-likelihood + MDL coercion depth prior
                p_ret = max(1e-6, min(1.0, float(cm.score)))
                nll_ret = -math.log(p_ret)
                p_ch = float(choice_probs[cand_idx]) if choice_probs else 0.0
                if p_ch > 0.0:
                    nll_ch = -math.log(max(1e-6, min(1.0, p_ch)))
                    step_sem_nll = 0.5 * (nll_ret + nll_ch)
                else:
                    step_sem_nll = nll_ret

                step_mdl = self.mdl_coercion_weight * (coercion_cost_sum + prereq_cost_sum)
                fmap_cost = 0.15 if fmap_container else 0.0
                total_step_cost = step_sem_nll + step_mdl + fmap_cost

                if pre_lin_rel_steps:
                    nxt_steps.extend(pre_lin_rel_steps)
                if amb_acq_steps:
                    nxt_steps.extend(amb_acq_steps)
                if not skip_main_void_acquire:
                    nxt_steps.append(
                        DerivationStep(
                            intent_term_id=term.id,
                            morphism=morphism,
                            morphism_id=cm.morphism_id,
                            is_coercion=False,
                            domain_wiring=final_wiring,
                            output_var=out_var,
                            codomain_sig=out_sig,
                            step_cost=round(total_step_cost, 6),
                            output_vars=dict(step_output_vars),
                            fmap_container=fmap_container,
                            fmap_slot=fmap_slot,
                        )
                    )

                connects_explicit = (not avail_explicit) or any(
                    v in final_wiring.values() for v in avail_explicit
                ) or bool(raw_ambient)
                drops_params_here = (
                    source_mode == "slm_compiled"
                    and bool(prompt_cfg_params)
                    and prompt_bound_count == 0
                    and len(nxt_open) >= len(open_res_tup)
                    and len(nxt_ambient_tup) >= len(ambient_tup)
                )
                step_dropped = 1 if drops_params_here else 0
                feasible_transitions.append(
                    {
                        "morphism_id": cm.morphism_id,
                        "prompt_bound_count": prompt_bound_count,
                        "step_dropped": step_dropped,
                        "connects_explicit": connects_explicit,
                        "step_tier2": step_tier2,
                        "step_prereqs": step_prereqs,
                        "step_sem_nll": step_sem_nll,
                        "step_mdl": step_mdl,
                        "total_step_cost": total_step_cost,
                        "nxt_env": nxt_env,
                        "nxt_open": tuple(nxt_open),
                        "nxt_released": tuple(nxt_released),
                        "nxt_borrow_map": nxt_borrow_map,
                        "nxt_ambient_tup": nxt_ambient_tup,
                        "nxt_written_sinks": tuple(nxt_written_sinks),
                        "nxt_steps": tuple(nxt_steps),
                    }
                )

            if not feasible_transitions:
                continue

            # Dataflow connectivity pruning & lexicographic prompt-parameter conservation
            filtered = feasible_transitions
            if source_mode == "slm_compiled" and avail_explicit:
                connected = [tr for tr in filtered if tr["connects_explicit"]]
                if connected:
                    for tr in filtered:
                        if not tr["connects_explicit"]:
                            uncomposable_notes.append(f"{term.id}:{tr['morphism_id']}:disconnected_dataflow")
                    filtered = connected

            for tr in filtered:
                step_advanced[step_idx] = True
                seq += 1
                heapq.heappush(
                    pq,
                    (
                        cur_t2 + tr["step_tier2"],
                        cur_dropped + tr["step_dropped"],
                        cur_prereq + tr["step_prereqs"],
                        cur_cost + tr["total_step_cost"],
                        step_idx + 1,
                        seq,
                        cur_sem_nll + tr["step_sem_nll"],
                        cur_mdl + tr["step_mdl"],
                        tr["nxt_env"],
                        tr["nxt_open"],
                        tr["nxt_released"],
                        tr["nxt_borrow_map"],
                        tr["nxt_ambient_tup"],
                        tr["nxt_written_sinks"],
                        tr["nxt_steps"],
                    ),
                )

        if not raw_complete_derivations:
            blocking_missing: Set[str] = set(missing_asset_slots)
            for s_idx, slots in step_missing_assets.items():
                if not step_advanced.get(s_idx, False):
                    blocking_missing.update(slots)
            if blocking_missing:
                sorted_missing = tuple(sorted(blocking_missing))
                return DerivationResult(
                    ok=False,
                    chosen_derivation=None,
                    refusal_kind="MISSING_EXTERNAL_ASSET",
                    reason=f"Missing required prompt-grounded external asset(s): {', '.join(sorted_missing)}",
                    missing_slots=sorted_missing,
                )
            if unbalanced_loop_notes:
                return DerivationResult(
                    ok=False,
                    chosen_derivation=None,
                    refusal_kind="UNBALANCED_LOOP_RESOURCES",
                    reason="; ".join(dict.fromkeys(unbalanced_loop_notes)),
                )
            if unbalanced_branch_notes:
                return DerivationResult(
                    ok=False,
                    chosen_derivation=None,
                    refusal_kind="UNBALANCED_BRANCH_RESOURCES",
                    reason="; ".join(dict.fromkeys(unbalanced_branch_notes)),
                )
            if unclosed_resource_notes:
                return DerivationResult(
                    ok=False,
                    chosen_derivation=None,
                    refusal_kind="UNCLOSED_RESOURCE",
                    reason="; ".join(dict.fromkeys(unclosed_resource_notes)),
                )
            if vacuous_ambient_notes:
                return DerivationResult(
                    ok=False,
                    chosen_derivation=None,
                    refusal_kind="UNDER_SPECIFIED",
                    reason="; ".join(dict.fromkeys(vacuous_ambient_notes)),
                )

            blocking_fmt_notes: List[str] = []
            for s_idx, f_notes in step_format_mismatches.items():
                if not step_advanced.get(s_idx, False) and not step_passed_format.get(s_idx, False):
                    blocking_fmt_notes.extend(f_notes)
            if blocking_fmt_notes:
                return DerivationResult(
                    ok=False,
                    chosen_derivation=None,
                    refusal_kind="FORMAT_MISMATCH",
                    reason="; ".join(dict.fromkeys(blocking_fmt_notes)),
                )

            blocking_cfg_fails: List[Tuple[str, str]] = []
            for s_idx, c_fails in step_config_failures.items():
                if not step_advanced.get(s_idx, False) and not step_passed_config.get(s_idx, False):
                    blocking_cfg_fails.extend(c_fails)
            if blocking_cfg_fails:
                chosen_kind = next(
                    (k for k in _CONFIG_FAILURE_PRIORITY if any(fk == k for fk, _ in blocking_cfg_fails)),
                    blocking_cfg_fails[0][0],
                )
                chosen_reasons = [fn for fk, fn in blocking_cfg_fails if fk == chosen_kind]
                return DerivationResult(
                    ok=False,
                    chosen_derivation=None,
                    refusal_kind=chosen_kind,
                    reason="; ".join(dict.fromkeys(chosen_reasons)),
                )

            return DerivationResult(
                ok=False,
                chosen_derivation=None,
                refusal_kind="UNCOMPOSABLE_TYPES",
                reason="; ".join(dict.fromkeys(uncomposable_notes)) or "No type-valid compositional derivation found.",
            )

        best_by_ops: Dict[Tuple[str, ...], CandidateDerivation] = {}
        for deriv in raw_complete_derivations:
            op_key = tuple(s.morphism_id for s in deriv.steps if not s.is_coercion and not s.is_prerequisite)
            prev = best_by_ops.get(op_key)
            if prev is None or (
                deriv.tier2_count,
                deriv.dropped_param_count,
                deriv.prerequisite_count,
                deriv.total_cost,
                len(deriv.steps),
            ) < (
                prev.tier2_count,
                prev.dropped_param_count,
                prev.prerequisite_count,
                prev.total_cost,
                len(prev.steps),
            ):
                best_by_ops[op_key] = deriv

        non_equiv = sorted(
            best_by_ops.values(),
            key=lambda p: (
                p.tier2_count,
                p.dropped_param_count,
                p.prerequisite_count,
                p.total_cost,
                len(p.steps),
                tuple(s.morphism_id for s in p.steps),
            ),
        )[:max_derivations]

        top_tier_key = (non_equiv[0].tier2_count, non_equiv[0].dropped_param_count, non_equiv[0].prerequisite_count)
        winning_tier = [
            p
            for p in non_equiv
            if (p.tier2_count, p.dropped_param_count, p.prerequisite_count) == top_tier_key
        ]

        temp = max(self.ambiguity_temperature, 1e-6)
        costs = [p.total_cost for p in winning_tier]

        h0_active = False
        e_h0 = 0.0
        if apply_h0_gate and source_mode != "formal_syntax" and h0_thresholds:
            call_seq = all_call_terms if all_call_terms is not None else [t for t in terms if t.kind == "call"]
            pos_h0 = [
                -math.log(max(1e-6, min(1.0, float(h0_thresholds[t.id]))))
                for t in call_seq
                if float(h0_thresholds.get(t.id, 0.0) or 0.0) > 0.0
            ]
            if pos_h0:
                h0_active = True
                e_h0 = sum(pos_h0) + winning_tier[0].mdl_cost

        c_min = min(costs + ([e_h0] if h0_active else []))
        weights = [math.exp(-max(0.0, c - c_min) / temp) for c in costs]
        h0_weight = math.exp(-max(0.0, e_h0 - c_min) / temp) if h0_active else 0.0
        z_part = (sum(weights) + h0_weight) or 1.0
        probs = [w / z_part for w in weights]
        p_h0 = (h0_weight / z_part) if h0_active else 0.0

        # Renormalize within winning tier for ambiguity entropy
        z_cand = sum(weights) or 1.0
        cand_probs = [w / z_cand for w in weights]
        k_derivs = len(winning_tier)
        entropy = -sum(pr * math.log(max(pr, 1e-15)) for pr in cand_probs)
        h_norm = (entropy / math.log(k_derivs)) if k_derivs >= 2 else 0.0
        margin = (cand_probs[0] - cand_probs[1]) if k_derivs >= 2 else 1.0

        # Preserve full ordered non_equiv list (winning_tier probabilities computed; lower tiers get residual)
        probs_by_idx: List[float] = []
        for idx, p in enumerate(non_equiv):
            if idx < len(probs):
                probs_by_idx.append(probs[idx])
            else:
                probs_by_idx.append(0.0)

        calibrated: Tuple[CandidateDerivation, ...] = tuple(
            CandidateDerivation(
                steps=p.steps,
                total_cost=p.total_cost,
                posterior_prob=round(probs_by_idx[idx], 6),
                open_resources=p.open_resources,
                exit_released_resources=p.exit_released_resources,
                exit_borrow_owners=p.exit_borrow_owners,
                exit_ambient_tokens=p.exit_ambient_tokens,
                tier2_count=p.tier2_count,
                prerequisite_count=p.prerequisite_count,
                semantic_nll=p.semantic_nll,
                mdl_cost=p.mdl_cost,
                h0_posterior_prob=round(p_h0, 6),
            )
            for idx, p in enumerate(non_equiv)
        )

        if h0_active and winning_tier[0].total_cost > e_h0:
            return DerivationResult(
                ok=False,
                chosen_derivation=None,
                candidates=calibrated,
                refusal_kind="OUT_OF_UNIVERSE",
                reason=(
                    f"OUT_OF_UNIVERSE: H_0 reject option dominates best derivation "
                    f"(cost={winning_tier[0].total_cost:.3f} > E_H0={e_h0:.3f}, P_H0={p_h0:.3f})"
                ),
                normalized_entropy=round(h_norm, 6),
                margin=round(margin, 6),
            )

        is_ambiguous = bool(
            k_derivs >= 2
            and h_norm >= self.entropy_threshold
            and margin <= self.margin_threshold
        )
        if is_ambiguous:
            return DerivationResult(
                ok=False,
                chosen_derivation=None,
                candidates=calibrated,
                refusal_kind="AMBIGUITY",
                reason=(
                    f"AMBIGUITY: indecisive posterior across {k_derivs} winning-tier derivations "
                    f"(H_norm={h_norm:.3f}, margin={margin:.3f})"
                ),
                normalized_entropy=round(h_norm, 6),
                margin=round(margin, 6),
            )

        return DerivationResult(
            ok=True,
            chosen_derivation=calibrated[0],
            candidates=calibrated,
            normalized_entropy=round(h_norm, 6),
            margin=round(margin, 6),
        )

    def derive(
        self,
        program: ProgramTerm,
        candidates_by_term: Dict[str, List[CandidateMatch]],
        max_derivations: int = 8,
        max_expansions: int = 400,
        *,
        allowed_modules: Optional[Set[str]] = None,
        h0_thresholds: Optional[Dict[str, float]] = None,
        initial_env: Optional[Dict[str, ObjectSignature]] = None,
    ) -> DerivationResult:
        dag_errs = program.validate_dag()
        if dag_errs:
            return DerivationResult(
                ok=False,
                chosen_derivation=None,
                refusal_kind="INVALID_IR",
                reason="; ".join(dag_errs),
            )
        seeded_env: Dict[str, ObjectSignature] = {}
        for k, carrier_str in (program.initial_context or {}).items():
            k_s = str(k).strip()
            c_s = str(carrier_str or "any").strip() or "any"
            if k_s:
                c_head = parse_carrier(c_s).head
                proto = self.carrier_prototypes.get(c_head)
                if proto is not None:
                    seeded_env[k_s] = ObjectSignature(
                        carrier=c_s,
                        typestate=proto.typestate,
                        module=proto.module,
                        rank=proto.rank,
                        dtype=proto.dtype,
                        rank_polymorphic=proto.rank_polymorphic,
                    )
                else:
                    seeded_env[k_s] = ObjectSignature(
                        carrier=c_s,
                        rank_polymorphic=True,
                        is_type_var=(c_s.lower() == "any"),
                    )
        for fp in (program.function_params or ()):
            fp_s = str(fp).strip()
            if fp_s and fp_s not in seeded_env:
                if fp_s in (program.function_defaults or {}) and program.function_defaults[fp_s] is not None:
                    def_car = _python_value_carrier(program.function_defaults[fp_s])
                else:
                    def_car = "any"
                proto = self.carrier_prototypes.get(parse_carrier(def_car).head)
                if proto is not None:
                    seeded_env[fp_s] = ObjectSignature(
                        carrier=def_car,
                        typestate=proto.typestate,
                        module=proto.module,
                        rank=proto.rank,
                        dtype=proto.dtype,
                        rank_polymorphic=proto.rank_polymorphic,
                    )
                else:
                    seeded_env[fp_s] = ObjectSignature(
                        carrier=def_car,
                        rank_polymorphic=True,
                        is_type_var=(def_car == "any"),
                    )
        if initial_env:
            seeded_env.update(initial_env)
        all_call_terms = [t for t in program.flatten_terms() if t.kind == "call"]
        ret_vars_tup = tuple(
            str(rv).strip()
            for rv in (getattr(program, "return_vars", None) or ())
            if str(rv).strip()
        )
        return self._plan_block(
            program.terms,
            program.source_mode,
            candidates_by_term,
            program.grounded_assets(),
            deliverable=program.deliverable,
            initial_env=seeded_env,
            initial_open=(),
            initial_released=(),
            initial_borrow_owners={},
            initial_ambient=(),
            initial_written_sinks=(),
            allow_deliverable_open=True,
            allowed_modules=allowed_modules,
            raw_prompt=program.raw_prompt,
            max_derivations=max_derivations,
            max_expansions=max_expansions,
            h0_thresholds=h0_thresholds,
            all_call_terms=all_call_terms,
            apply_h0_gate=True,
            return_vars=ret_vars_tup,
            is_function_body=bool(program.function_name),
        )


__all__ = [
    "DerivationStep",
    "CandidateDerivation",
    "DerivationResult",
    "CategoricalPlanner",
]
