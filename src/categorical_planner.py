"""
src/categorical_planner.py — Categorical derivation planner over ProgramTerm subgoals.

Searches strictly via formal 5-axis signatures, hard algebraic feasibility, coherent k-hop
cross-module coercions, opt-in bounded stateful prerequisites, linear+ambient resource
lifecycle tracking, recursive structured `loop`/`branch` blocks, calibrated NLL + MDL + H_0
scoring, and optional neural choice scoring — zero ad-hoc penalties or English heuristics.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
import heapq
import inspect
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from .coercion_graph import (
        CoercionPath,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        PrerequisitePath,
        PropertyLensMacro,
        UnitPrerequisiteEdge,
        _apply_edge,
        _carrier_free_vars,
        build_property_lens_macros,
        instantiate_signature,
        join_object_signatures,
        propagate_polymorphic_signature,
        signatures_unify,
    )
    from .config import effective_allow_estimated_scalars, settings
    from .conformal_calibrator import analytical_conformal_band, is_posterior_information_ambiguous
    from .core_calculus import _resolve_driver, resolve_slot_core_expression, validate_core_expr
    from .dynamic_budget import compute_beam_budget
    from .hole_synthesizer import synthesize_typed_hole
    from .intent_ir import (
        GROUNDED_OR_ESTIMATED_PROVENANCES,
        GROUNDED_PROVENANCES,
        PROMPT_PROVENANCES,
        IntentTerm,
        ProgramTerm,
        TermArg,
        infer_loop_var,
    )
    from .language_backend import get_active_language_backend
    from .morphism_retriever import CandidateMatch
    from .planner import (
        compute_choice_prior_penalty,
        compute_dropped_param_mdl_penalty,
        introduce_combinator_scope,
        synthesize_combinator_condition_var,
    )
    from .planner.constraint_solver import ConstraintSolver, RowType
    from .pipeline.spec_completion import compute_distinguishing_questions
    from .schema import (
        TOP_CARRIERS,
        VOID_CARRIERS,
        EffectGrade,
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_egress_asset_slot,
        is_value_compatible_with_primitive_carrier,
        is_value_compatible_with_slot,
        morphism_effect_grade,
        validate_enum_slot_value,
    )
    from .type_system import (
        REFINEMENT_SAT,
        EffectRowAlgebra,
        ExponentialType,
        FractionalPermissionTable,
        PropertyAlgebra,
        RefinementAlgebra,
        UnificationEnv,
        exponential_order,
        format_carrier,
        format_exponential_carrier,
        instantiate_exponential,
        parse_carrier,
        parse_exponential_carrier,
        unwrap_unary_functor_carrier,
    )
except (ImportError, ValueError):
    from coercion_graph import (
        CoercionPath,
        CoercionSubcategory,
        ObjectSignature,
        PrerequisiteGraph,
        PrerequisitePath,
        PropertyLensMacro,
        UnitPrerequisiteEdge,
        _apply_edge,
        _carrier_free_vars,
        build_property_lens_macros,
        instantiate_signature,
        join_object_signatures,
        propagate_polymorphic_signature,
        signatures_unify,
    )
    from config import effective_allow_estimated_scalars, settings
    from conformal_calibrator import analytical_conformal_band, is_posterior_information_ambiguous
    from core_calculus import _resolve_driver, resolve_slot_core_expression, validate_core_expr
    from dynamic_budget import compute_beam_budget
    from hole_synthesizer import synthesize_typed_hole
    from intent_ir import (
        GROUNDED_OR_ESTIMATED_PROVENANCES,
        GROUNDED_PROVENANCES,
        PROMPT_PROVENANCES,
        IntentTerm,
        ProgramTerm,
        TermArg,
        infer_loop_var,
    )
    from language_backend import get_active_language_backend
    from morphism_retriever import CandidateMatch
    from planner import (
        compute_choice_prior_penalty,
        compute_dropped_param_mdl_penalty,
        introduce_combinator_scope,
        synthesize_combinator_condition_var,
    )
    from planner.constraint_solver import ConstraintSolver, RowType
    from pipeline.spec_completion import compute_distinguishing_questions
    from schema import (
        TOP_CARRIERS,
        VOID_CARRIERS,
        EffectGrade,
        align_term_params_to_domain,
        coerce_literal_for_slot,
        derive_value_class,
        get_attr,
        is_egress_asset_slot,
        is_value_compatible_with_primitive_carrier,
        is_value_compatible_with_slot,
        morphism_effect_grade,
        validate_enum_slot_value,
    )
    from type_system import (
        REFINEMENT_SAT,
        EffectRowAlgebra,
        ExponentialType,
        FractionalPermissionTable,
        PropertyAlgebra,
        RefinementAlgebra,
        UnificationEnv,
        exponential_order,
        format_carrier,
        format_exponential_carrier,
        instantiate_exponential,
        parse_carrier,
        parse_exponential_carrier,
        unwrap_unary_functor_carrier,
    )


def _hungarian_min_assignment_lex(cost_matrix: List[List[Tuple[int, ...]]]) -> List[int]:
    """
    Exact O(R * C^2) Hungarian (Kuhn-Munkres) minimum-cost injective column assignment
    over exact integer lexicographic tuples in (Z^k, +, -, <_lex).
    Requires R <= C and coordinate 0 to be `is_inf in {0, 1}`. Zero radix scaling or float drift.
    """
    n = len(cost_matrix)
    if n == 0:
        return []
    m = len(cost_matrix[0])
    if m < n:
        return []
    dims = len(cost_matrix[0][0])
    zero: Tuple[int, ...] = (0,) * dims
    inf_t: Tuple[int, ...] = (n + 2,) + (0,) * (dims - 1)

    def _t_add(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(x + y for x, y in zip(a, b))

    def _t_sub(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(x - y for x, y in zip(a, b))

    u: List[Tuple[int, ...]] = [zero] * (n + 1)
    v: List[Tuple[int, ...]] = [zero] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv: List[Tuple[int, ...]] = [inf_t] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf_t
            j1 = 0
            row_i0 = cost_matrix[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = _t_sub(_t_sub(row_i0[j - 1], u[i0]), v[j])
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] = _t_add(u[p[j]], delta)
                    v[j] = _t_sub(v[j], delta)
                else:
                    minv[j] = _t_sub(minv[j], delta)
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            assign[p[j] - 1] = j - 1
    return assign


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
    "LINEAR_CLOSURE_CAPTURE_VIOLATION",
    "UNCLOSED_LAMBDA_RESOURCE",
    "REFINEMENT_VIOLATION",
    "UNIT_MISMATCH",
    "INVALID_ENUM_VALUE",
    "TYPE_MISMATCH",
    "UNBOUND_PORT",
    "UNDER_SPECIFIED",
)


def _literal_value_carrier(val: Any) -> str:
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
        k_cars = {_literal_value_carrier(k) for k in val.keys()}
        v_cars = {_literal_value_carrier(v) for v in val.values()}
        return f"Dict[{next(iter(k_cars)) if len(k_cars) == 1 else 'any'}, {next(iter(v_cars)) if len(v_cars) == 1 else 'any'}]"
    if isinstance(val, list):
        if not val:
            return "List[any]"
        e_cars = {_literal_value_carrier(v) for v in val}
        return f"List[{next(iter(e_cars)) if len(e_cars) == 1 else 'any'}]"
    if isinstance(val, tuple):
        if not val:
            return "Tuple[]"
        return "Tuple[" + ", ".join(_literal_value_carrier(v) for v in val) + "]"
    return "any"


def _literal_value_matches_carrier(val: Any, sval: Any, lattice: Any) -> bool:
    """Return True iff inline literal `val` validly inhabits `sval`'s carrier in `lattice`."""
    if is_value_compatible_with_slot(val, sval):
        return True
    slot_car = str(get_attr(sval, "carrier", None) or "").strip()
    if not slot_car:
        return True
    if isinstance(val, str):
        if lattice is None:
            return False
        if not (lattice.is_subtype("str", slot_car) or lattice.is_subtype(slot_car, "str")):
            return False
        return True
    val_car = _literal_value_carrier(val)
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
    synthesized_holes: Dict[str, str] = field(default_factory=dict)
    lambda_params: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class CandidateDerivation:
    steps: Tuple[DerivationStep, ...]
    total_cost: float
    posterior_prob: float = 0.0
    open_resources: Tuple[str, ...] = ()
    exit_released_resources: Tuple[str, ...] = ()
    exit_borrow_owners: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    exit_ambient_tokens: Tuple[str, ...] = ()
    exit_permissions: Tuple[Tuple[str, int, int], ...] = ()
    exit_permission_children: Tuple[Tuple[str, str, int, int], ...] = ()
    transferred_resources: Tuple[str, ...] = ()
    tier2_count: int = 0
    prerequisite_count: int = 0
    dropped_param_count: int = 0
    semantic_nll: float = 0.0
    mdl_cost: float = 0.0
    h0_posterior_prob: float = 0.0
    unused_context_count: int = 0
    effect_rows: Tuple[str, ...] = ()
    composed_effect_row: Optional[Any] = None
    active_axes: Tuple[str, ...] = ()
    max_order: int = 0

    @property
    def coercion_count(self) -> int:
        def _count(seq: Tuple[DerivationStep, ...]) -> int:
            return sum(
                (1 if s.is_coercion else 0) + _count(s.body_steps) + _count(s.else_steps)
                for s in seq
            )

        return _count(self.steps)


def _extract_ident_tokens(expr: Optional[str]) -> Set[str]:
    """Extract identifier tokens from a condition expression."""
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
class ProtocolBridgeGap:
    """Counterexample descriptor for an omitted typestate/prerequisite protocol bridge."""

    term_index: int
    term_id: str
    consumer_morphism_id: str
    target_slot: str
    source_var: str
    path: PrerequisitePath
    step_cost: float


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
    protocol_bridge_gaps: Tuple[ProtocolBridgeGap, ...] = ()
    clarification_questions: Tuple[Dict[str, Any], ...] = ()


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


def _is_exponential_slot(sval: Any) -> bool:
    return parse_exponential_carrier(get_attr(sval, "carrier", None) or "") is not None


def _is_redundant_duplicate_step(
    prior_steps: Sequence[DerivationStep],
    morphism_id: str,
    final_wiring: Dict[str, str],
    aligned_params: Dict[str, Any],
    morphism: Any,
    terms_by_id: Dict[str, IntentTerm],
) -> bool:
    """
    Return True when adding `(morphism_id, final_wiring, aligned_params)` duplicates an earlier
    pure/read-only non-coercion, non-prerequisite call with identical inputs and prompt params.
    Never treats linear resource releases, ambient transitions, sinks, or asset I/O as duplicates.
    """
    if not prior_steps or not morphism_id or morphism is None:
        return False
    raw_dom = get_attr(morphism, "domain", {}) or {}
    if isinstance(raw_dom, dict):
        for sv in raw_dom.values():
            if str(get_attr(sv, "resource_mode", None) or "").strip().lower() == "release":
                return False
            if derive_value_class(sv) == "external_asset":
                return False
    if get_attr(morphism, "ambient_effects", None):
        return False
    if morphism_effect_grade(morphism) > EffectGrade.PURE:
        return False

    def _param_sig(pmap: Dict[str, Any]) -> Tuple[Tuple[str, str], ...]:
        items: List[Tuple[str, str]] = []
        for pk, pv in (pmap or {}).items():
            val = getattr(pv, "value", pv)
            prov = getattr(pv, "provenance", "prompt")
            if val is not None and prov == "prompt":
                items.append((str(pk), repr(val)))
        return tuple(sorted(items))

    cand_wiring = tuple(sorted((str(k), str(v)) for k, v in (final_wiring or {}).items()))
    cand_psig = _param_sig(aligned_params)
    for prev in prior_steps:
        if prev.kind != "call" or prev.is_coercion or prev.is_prerequisite:
            continue
        if prev.morphism_id != morphism_id:
            continue
        prev_wiring = tuple(sorted((str(k), str(v)) for k, v in (prev.domain_wiring or {}).items()))
        if prev_wiring != cand_wiring:
            continue
        prev_term = terms_by_id.get(prev.intent_term_id) if prev.intent_term_id else None
        prev_raw_dom = get_attr(prev.morphism, "domain", {}) or {}
        if prev_term is not None and prev_term.params and isinstance(prev_raw_dom, dict):
            prev_aligned = align_term_params_to_domain(prev_term.params, prev_raw_dom)
        else:
            prev_aligned = {}
        if _param_sig(prev_aligned) == cand_psig:
            return True
    return False


def _count_unconsumed_grounded_assets(
    steps: Sequence[DerivationStep],
    grounded_assets: Dict[str, Any],
    terms_by_id: Dict[str, IntentTerm],
) -> int:
    """Count distinct non-empty prompt-grounded external asset paths never bound by any step."""
    if not grounded_assets:
        return 0
    grounded_paths = {
        str(v).strip() for v in grounded_assets.values() if v is not None and str(v).strip()
    }
    if not grounded_paths:
        return 0
    used_paths: Set[str] = set()
    used_asset_keys: Set[str] = set()

    def _walk(step_seq: Sequence[DerivationStep]) -> None:
        for st in step_seq:
            if st.body_steps:
                _walk(st.body_steps)
            if st.else_steps:
                _walk(st.else_steps)
            if st.kind != "call" or st.morphism is None:
                continue
            for wv in (st.domain_wiring or {}).values():
                if str(wv) in grounded_assets and grounded_assets[str(wv)] is not None:
                    used_asset_keys.add(str(wv))
                    used_paths.add(str(grounded_assets[str(wv)]).strip())
            st_term = terms_by_id.get(st.intent_term_id) if st.intent_term_id else None
            if st_term is not None:
                for inp in (st_term.inputs or ()):
                    if str(inp) in grounded_assets and grounded_assets[str(inp)] is not None:
                        used_asset_keys.add(str(inp))
                        used_paths.add(str(grounded_assets[str(inp)]).strip())
                for pv in (st_term.params or {}).values():
                    if (
                        pv is not None
                        and pv.value_class == "external_asset"
                        and pv.provenance in PROMPT_PROVENANCES
                        and pv.value is not None
                    ):
                        used_paths.add(str(pv.value).strip())
            for pv in (getattr(st, "prereq_params", None) or {}).values():
                if (
                    pv is not None
                    and getattr(pv, "value_class", None) == "external_asset"
                    and getattr(pv, "value", None) is not None
                ):
                    used_paths.add(str(pv.value).strip())

    _walk(steps)
    return sum(1 for p in grounded_paths if p not in used_paths)


def _count_dead_duplicate_steps(
    steps: Sequence[DerivationStep],
    terms_by_id: Dict[str, IntentTerm],
    protected_vars: Set[str],
) -> int:
    """Count exact duplicate pure calls whose outputs are never referenced downstream."""
    if not steps:
        return 0
    referenced: Set[str] = set(protected_vars)
    for st in steps:
        for wv in (st.domain_wiring or {}).values():
            referenced.add(str(wv))
    dead_dups = 0
    seen_so_far: List[DerivationStep] = []
    for st in steps:
        if st.kind == "call" and not st.is_coercion and not st.is_prerequisite and st.morphism is not None:
            st_term = terms_by_id.get(st.intent_term_id) if st.intent_term_id else None
            raw_dom = get_attr(st.morphism, "domain", {}) or {}
            st_aligned = (
                align_term_params_to_domain(st_term.params, raw_dom)
                if (st_term is not None and st_term.params and isinstance(raw_dom, dict))
                else {}
            )
            if (
                st.output_var not in referenced
                and _is_redundant_duplicate_step(
                    seen_so_far, st.morphism_id, st.domain_wiring, st_aligned, st.morphism, terms_by_id
                )
            ):
                dead_dups += 1
        seen_so_far.append(st)
    return dead_dups


def _is_external_asset_path_compatible(a_val: Any, slot_obj: Any, lattice: Any) -> bool:
    """
    Declarative format-ontology compatibility check for `external_asset` path strings
    against carrier types (`File[...]`, `path`, `*_path`, etc.) with zero hardcoded
    file extensions or domain/library names.
    """
    if not isinstance(a_val, str) or not a_val.strip():
        return False
    if is_value_compatible_with_slot(a_val, slot_obj, lattice=lattice):
        return True
    slot_car = str(get_attr(slot_obj, "carrier", "") or "").strip()
    slot_car_l = slot_car.lower()
    if slot_car_l in ("path", "file_path", "filepath", "any", "object"):
        return True
    if slot_car_l.startswith("file[") and slot_car_l.endswith("any]"):
        return True
    slot_ts = str(get_attr(slot_obj, "typestate", "") or "").strip().lower()
    # Collect descriptive tokens from the slot's own carrier and typestate declarations
    slot_toks: Set[str] = set()
    cur_t: List[str] = []
    for ch in f"{slot_car_l} {slot_ts}":
        if ch.isalnum():
            cur_t.append(ch)
        else:
            if cur_t:
                tok_s = "".join(cur_t)
                if len(tok_s) >= 2 and tok_s not in ("file", "path", "format", "any"):
                    slot_toks.add(tok_s)
                cur_t = []
    if cur_t:
        tok_s = "".join(cur_t)
        if len(tok_s) >= 2 and tok_s not in ("file", "path", "format", "any"):
            slot_toks.add(tok_s)
    if lattice is not None and callable(getattr(lattice, "resolve_path_formats", None)):
        try:
            fmts = list(lattice.resolve_path_formats(a_val.strip()) or ())
        except Exception:
            fmts = []
        if fmts:
            fmt_toks: Set[str] = set()
            for fmt in fmts:
                for raw_f in (
                    getattr(fmt, "format_id", ""),
                    getattr(fmt, "modality", ""),
                    getattr(fmt, "parent_format", ""),
                ):
                    for part in str(raw_f or "").lower().replace("-", "_").split("_"):
                        if len(part) >= 2 and part != "format":
                            fmt_toks.add(part)
                for ext in (getattr(fmt, "extensions", None) or ()):
                    ext_s = str(ext or "").strip().lstrip(".").lower()
                    if ext_s:
                        fmt_toks.add(ext_s)
            if slot_toks & fmt_toks:
                return True
            if any(
                (st in ft or ft in st)
                for st in slot_toks if len(st) >= 3
                for ft in fmt_toks if len(ft) >= 3
            ):
                return True
            return False
    # Unknown extension (not in format_ontology): only allow generic path/wildcard slots
    return False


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
        if _is_exponential_slot(sval):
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
    grounded_vals_l = {
        str(av).strip().lower(): str(av).strip()
        for av in grounded_assets.values()
        if av is not None and str(av).strip()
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
        direct_valid = (
            direct is not None
            and direct.provenance in PROMPT_PROVENANCES
            and direct.value is not None
            and (
                direct.value_class == "external_asset"
                or str(direct.value).strip().lower() in grounded_vals_l
            )
        )
        if direct_valid:
            assert direct is not None
            asset_str = str(direct.value).strip()
            if sname in unused_term_keys:
                unused_term_keys.remove(sname)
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
        elif len(grounded_vals_l) == 1 and len(req_assets) == 1:
            sole_asset = next(iter(grounded_vals_l.values()))
            if lattice is not None and carrier and lattice.path_satisfies_file_carrier(sole_asset, carrier) is False:
                format_mismatches.append(f"{mid}.{sname}:{sole_asset}!<= {carrier}")
                continue
            asset_str = sole_asset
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
            and direct.provenance in PROMPT_PROVENANCES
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
    allowed_prov = GROUNDED_OR_ESTIMATED_PROVENANCES if allow_estimated else GROUNDED_PROVENANCES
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
    allow_estimated_scalars: bool = False,
    live_vars: Optional[Set[str]] = None,
    aligned_params: Optional[Dict[str, str]] = None,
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
    aligned = aligned_params if aligned_params is not None else align_term_params_to_domain(term.params, raw_dom)
    prompt_bound_count = 0
    g_assets = grounded_assets or {}
    can_coerce_filepath_to_str = (
        not _all_external_asset_slots(morphism) and len(_eligible_str_path_slots(morphism)) == 1
    )
    term_asset_paths = _collect_unused_prompt_external_assets(term, g_assets) if can_coerce_filepath_to_str else []

    bound_literal_vals: Dict[str, Any] = {}
    slot_inv_map: Dict[str, Sequence[str]] = {}
    for sname, s_obj in raw_dom.items():
        s_str = str(sname)
        if s_str in wired:
            continue
        if get_attr(s_obj, "hole_spec", None) is not None:
            continue
        vc = derive_value_class(s_obj)
        if vc not in ("literal", "enum", "identifier"):
            continue

        ak = aligned.get(s_str)
        p_entry = term.params.get(ak) if ak is not None else term.params.get(s_str)
        allowed_prov = GROUNDED_OR_ESTIMATED_PROVENANCES if allow_estimated_scalars else GROUNDED_PROVENANCES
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

        if coerced_from_prompt or (p_entry is not None and p_entry.provenance in PROMPT_PROVENANCES):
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
            bound_literal_vals[s_str] = coerced
            ref_invs = get_attr(s_obj, "invariants", ()) or ()
            if ref_invs:
                slot_inv_map[s_str] = ref_invs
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

    if slot_inv_map and bound_literal_vals:
        rel_status, rel_err = RefinementAlgebra.evaluate_relational_invariants(slot_inv_map, bound_literal_vals)
        if rel_status != REFINEMENT_SAT:
            return (
                False,
                "REFINEMENT_VIOLATION",
                f"{term.id}:{mid}:{rel_err or rel_status}",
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
        choice_scorer_weight: Optional[float] = None,
        max_coercion_hops: Optional[int] = None,
        ambiguity_temperature: Optional[float] = None,
        entropy_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
        conformal_alpha: Optional[float] = None,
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
        path_completer_fn: Optional[Callable[[str, str, str], List[str]]] = None,
        hole_generate_fn: Optional[Callable[..., str]] = None,
        core_modules: Optional[Sequence[str]] = None,
        extra_pure_methods: Optional[Sequence[str]] = None,
        lambda_t2: Optional[float] = None,
        lambda_ctx: Optional[float] = None,
        lambda_param: Optional[float] = None,
        lambda_prereq: Optional[float] = None,
    ) -> None:
        self.hole_generate_fn = hole_generate_fn
        self.extra_pure_methods: Set[str] = {
            str(m).strip().lower() for m in (extra_pure_methods or ()) if str(m).strip()
        }
        self.core_module_names: Set[str] = {
            str(m).strip().lower() for m in (core_modules or ()) if str(m).strip()
        }
        self.coercion_graph = coercion_graph
        self.lattice = lattice
        self.property_lens_macros: Tuple[PropertyLensMacro, ...] = build_property_lens_macros(
            morphisms, lattice
        )
        self._property_lens_map: Dict[Tuple[str, str], PropertyLensMacro] = {
            (lm.carrier_head.strip().lower(), lm.property_name.strip().lower()): lm
            for lm in self.property_lens_macros
        }
        self.choice_scorer_fn = choice_scorer_fn
        self.path_completer_fn = path_completer_fn or (
            getattr(choice_scorer_fn, "complete_path", None)
            if choice_scorer_fn is not None and callable(getattr(choice_scorer_fn, "complete_path", None))
            else None
        )
        self.choice_scorer_weight = max(
            0.0,
            min(1.0, float(1.0 if choice_scorer_weight is None else choice_scorer_weight)),
        )
        self._choice_scorer_accepts_prev = False
        if self.choice_scorer_fn is not None:
            try:
                sig = inspect.signature(self.choice_scorer_fn)
                self._choice_scorer_accepts_prev = "prev_morphism_id" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except Exception:
                self._choice_scorer_accepts_prev = False
        budget_mode = str(getattr(settings, "dynamic_budget_mode", "auto") or "auto").strip().lower()
        if max_coercion_hops is not None:
            self.max_coercion_hops = max(0, int(max_coercion_hops))
        elif (
            budget_mode == "auto"
            and coercion_graph is not None
            and hasattr(coercion_graph, "graph_diameter")
        ):
            self.max_coercion_hops = max(0, int(coercion_graph.graph_diameter()))
        else:
            self.max_coercion_hops = max(0, int(settings.max_coercion_hops))
        self._conformal_alpha = float(
            getattr(settings, "conformal_alpha", 0.05) if conformal_alpha is None else conformal_alpha
        )
        cfg_temp = getattr(settings, "ambiguity_temperature", None)
        if ambiguity_temperature is not None:
            self.ambiguity_temperature = float(ambiguity_temperature)
        elif cfg_temp is not None:
            self.ambiguity_temperature = float(cfg_temp)
        else:
            self.ambiguity_temperature = analytical_conformal_band(0.5, self._conformal_alpha).temperature
        self._explicit_entropy_threshold: Optional[float] = (
            float(entropy_threshold)
            if entropy_threshold is not None
            else (
                float(settings.ambiguity_entropy_threshold)
                if getattr(settings, "ambiguity_entropy_threshold", None) is not None
                else None
            )
        )
        self._explicit_margin_threshold: Optional[float] = (
            float(margin_threshold)
            if margin_threshold is not None
            else (
                float(settings.ambiguity_margin_threshold)
                if getattr(settings, "ambiguity_margin_threshold", None) is not None
                else None
            )
        )
        self._last_milp_result: Optional[Any] = None
        self.entropy_threshold: Optional[float] = self._explicit_entropy_threshold
        self.margin_threshold: Optional[float] = self._explicit_margin_threshold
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
        if max_prerequisite_hops is not None:
            self.max_prerequisite_hops = max(0, int(max_prerequisite_hops))
        elif (
            budget_mode == "auto"
            and prerequisite_graph is not None
            and hasattr(prerequisite_graph, "max_acyclic_depth")
        ):
            self.max_prerequisite_hops = max(0, int(prerequisite_graph.max_acyclic_depth()))
        else:
            self.max_prerequisite_hops = max(0, int(settings.max_prerequisite_hops))
        self.unit_algebra = unit_algebra
        self.allow_model_estimated_scalars = allow_model_estimated_scalars
        self.carrier_prototypes: Dict[str, ObjectSignature] = dict(carrier_prototypes or {})
        self._lambda_ctx_override = lambda_ctx
        self._lambda_prereq_override = lambda_prereq
        self._morphisms_list: Tuple[Any, ...] = tuple(morphisms or ())
        self.morphisms: Tuple[Any, ...] = self._morphisms_list
        self._morphisms_by_id: Dict[str, Any] = {
            str(get_attr(m, "morphism_id", "") or ""): m
            for m in self._morphisms_list
            if str(get_attr(m, "morphism_id", "") or "")
        }
        self._universe_size: int = max(2, len(self._morphisms_list))
        self._active_ctx_size: int = 1
        self.lambda_t2 = (
            math.log(float(self._universe_size) + 1.0)
            if lambda_t2 is None
            else max(0.0, float(lambda_t2))
        )
        self.lambda_ctx = (
            math.log(2.0 * (float(self._active_ctx_size) + 1.0))
            if lambda_ctx is None
            else max(0.0, float(lambda_ctx))
        )
        self.lambda_param = (
            math.log(float(self._universe_size) + 1.0)
            if lambda_param is None
            else max(0.0, float(lambda_param))
        )
        self.lambda_prereq = 0.0 if lambda_prereq is None else max(0.0, float(lambda_prereq))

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

        prereq_edges_n = (
            len(getattr(self.prerequisite_graph, "edges", ()) or ())
            + len(getattr(self.prerequisite_graph, "unit_edges", ()) or ())
            if self.prerequisite_graph is not None
            else 0
        )
        self._prereq_pool_size: int = len(self._ambient_acquirers) + prereq_edges_n
        if self._lambda_prereq_override is None:
            self.lambda_prereq = self.mdl_coercion_weight * math.log(
                float(max(2, self._prereq_pool_size)) + 1.0
            )

        self._pure_binary_morphisms: List[Tuple[int, Any, str, str, str, Any, str, Any, str]] = []
        for idx_m, m in enumerate(self._morphisms_list):
            if bool(get_attr(m, "is_coercion", False)):
                continue
            mut = str(get_attr(m, "mutation_type", "") or "").strip().lower()
            if mut not in ("pure", "immutable"):
                continue
            mid_m = str(get_attr(m, "morphism_id", "") or "").strip()
            mod_m = str(get_attr(m, "module_name", None) or "").strip().lower()
            raw_dom = get_attr(m, "domain", None) or {}
            raw_cod = get_attr(m, "codomain", None) or {}
            if not mid_m or not isinstance(raw_dom, dict) or not raw_cod:
                continue
            has_hole = any(
                get_attr(sv, "hole_spec", None) is not None
                for sv in raw_dom.values()
            )
            if has_hole:
                continue
            req_no_def = [
                (str(sn), sv)
                for sn, sv in raw_dom.items()
                if bool(get_attr(sv, "required", True)) and get_attr(sv, "default_value", None) is None
            ]
            if len(req_no_def) != 2:
                continue
            (s1_n, s1_o), (s2_n, s2_o) = req_no_def
            if derive_value_class(s1_o) != "data" and derive_value_class(s2_o) == "data":
                s1_n, s1_o, s2_n, s2_o = s2_n, s2_o, s1_n, s1_o
            if derive_value_class(s1_o) != "data":
                continue
            s2_vc = derive_value_class(s2_o)
            if s2_vc not in ("data", "literal", "identifier", "enum"):
                continue
            self._pure_binary_morphisms.append((idx_m, m, mid_m, mod_m, s1_n, s1_o, s2_n, s2_o, s2_vc))

    def _derivation_energy(self, d: CandidateDerivation) -> float:
        """Unified convex derivation energy E(d) across semantic fit, MDL cost, and structural penalties."""
        return round(
            float(d.semantic_nll)
            + float(d.mdl_cost)
            + self.lambda_t2 * float(d.tier2_count)
            + self.lambda_ctx * float(d.unused_context_count)
            + self.lambda_param * float(d.dropped_param_count)
            + self.lambda_prereq * float(d.prerequisite_count),
            6,
        )

    def _effective_allow_estimated_scalars(self) -> bool:
        return effective_allow_estimated_scalars(self.allow_model_estimated_scalars)

    def suggest_bridge_morphisms(
        self,
        start_morphism_id: str,
        end_morphism_id: str,
        prompt_text: str,
    ) -> List[str]:
        """Query optional graph-native path completer for intermediate bridge hops."""
        if self.path_completer_fn is None or not start_morphism_id or not end_morphism_id:
            return []
        try:
            return list(self.path_completer_fn(start_morphism_id, end_morphism_id, prompt_text) or ())
        except Exception:
            return []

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
        allowed_prov = GROUNDED_OR_ESTIMATED_PROVENANCES if allow_estimated else GROUNDED_PROVENANCES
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

    def _probe_protocol_bridge_gaps(
        self,
        *,
        step_idx: int,
        term: IntentTerm,
        morphism: Any,
        cm: CandidateMatch,
        env_map: Dict[str, ObjectSignature],
        released_set: Set[str],
        borrow_map: Dict[str, Tuple[str, ...]],
        avail_explicit: Sequence[str],
        relevant_context_vars: Sequence[str],
        allowed_modules: Optional[Set[str]],
        cur_cost: float,
    ) -> List[ProtocolBridgeGap]:
        """Discover unique minimal-cost PrerequisitePaths when a single required data slot lacks a live upstream bridge."""
        if self.prerequisite_graph is None or self.max_prerequisite_hops <= 0:
            return []
        req_slots = _required_data_slots(morphism)
        if not req_slots:
            return []

        mod_l = str(get_attr(morphism, "module_name", None) or "").strip().lower()
        cand_pool: List[str] = []
        for v in avail_explicit:
            if v in env_map and _check_var_live(v, released_set, borrow_map) is None and v not in cand_pool:
                cand_pool.append(v)
        for v in reversed(list(env_map.keys())):
            if _check_var_live(v, released_set, borrow_map) is None and v not in cand_pool:
                cand_pool.append(v)
        for v in relevant_context_vars:
            if v in env_map and _check_var_live(v, released_set, borrow_map) is None and v not in cand_pool:
                cand_pool.append(v)
        if not cand_pool:
            return []

        missing_slots: List[Tuple[str, ObjectSignature]] = []
        for sname, sval in req_slots:
            dst_sig = ObjectSignature.from_slot(sval, mod_l)
            satisfied = any(
                signatures_unify(env_map[v], dst_sig, self.lattice)
                for v in cand_pool
            )
            if not satisfied and self.coercion_graph is not None and self.max_coercion_hops > 0:
                for v in cand_pool:
                    c_paths = self.coercion_graph.find_coercions(
                        env_map[v],
                        dst_sig,
                        max_hops=self.max_coercion_hops,
                        max_results=1,
                        allow_lossy=self.allow_lossy_coercions,
                        allowed_modules=allowed_modules,
                    )
                    if c_paths:
                        c_sig = env_map[v]
                        for c_edge in c_paths[0].edges:
                            c_sig = _apply_edge(c_sig, c_edge)
                        if signatures_unify(c_sig, dst_sig, self.lattice):
                            satisfied = True
                            break
            if not satisfied:
                missing_slots.append((sname, dst_sig))

        if len(missing_slots) != 1:
            return []

        target_slot, dst_sig = missing_slots[0]
        p_ret_gap = max(1e-6, min(1.0, float(cm.score)))
        gaps: List[ProtocolBridgeGap] = []
        probe_hops = self.max_prerequisite_hops + 1
        for vname in cand_pool:
            src_sig = env_map[vname]
            found_p = self.prerequisite_graph.find_prerequisites(
                src_sig,
                dst_sig,
                max_hops=probe_hops,
                max_results=2,
                allowed_modules=allowed_modules,
            )
            for cand_pp in found_p or ():
                p_sig = src_sig
                for p_edge in cand_pp.edges:
                    p_sig = propagate_polymorphic_signature(p_sig, p_edge.dst, p_edge.morphism)
                if not signatures_unify(p_sig, dst_sig, self.lattice):
                    continue
                gaps.append(
                    ProtocolBridgeGap(
                        term_index=step_idx,
                        term_id=term.id,
                        consumer_morphism_id=cm.morphism_id,
                        target_slot=target_slot,
                        source_var=vname,
                        path=cand_pp,
                        step_cost=round(
                            cur_cost - math.log(p_ret_gap) + self.mdl_coercion_weight * cand_pp.total_cost,
                            6,
                        ),
                    )
                )
        return gaps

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
        initial_env_keys: Sequence[str] = (),
        executed_explicit_mids: Optional[Set[str]] = None,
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
        # Promote live symbol references erroneously placed in term.params into avail_explicit
        raw_dom_all = get_attr(morphism, "domain", {}) or {}
        if isinstance(raw_dom_all, dict):
            for sname, sval in raw_dom_all.items():
                if derive_value_class(sval) == "external_asset":
                    continue
                p_sym_entry = term.params.get(str(sname))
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
            if sname in initial_env_keys and sname in env_map and _check_var_live(sname, released_res, b_owners) is None:
                s_car = str(get_attr(sval, "carrier", None) or "any").strip()
                if s_car.lower() in TOP_CARRIERS or self.lattice.is_subtype(env_map[sname].carrier, s_car):
                    return False
            if not _has_explicit_literal_param(term, sname, allow_estimated=allow_est):
                return False
            p_entry = term.params.get(sname)
            if p_entry is None or p_entry.value is None:
                return False
            if isinstance(p_entry.value, str) and p_entry.value.strip().lstrip("$") in env_map:
                return False
            return _literal_value_matches_carrier(p_entry.value, sval, self.lattice)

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

        def _match_unit_prereq(
            dst_sig: ObjectSignature,
        ) -> Optional[Tuple[UnitPrerequisiteEdge, Optional[PrerequisitePath]]]:
            if (
                source_mode == "formal_syntax"
                or not self.enable_prerequisite_planning
                or self.prerequisite_graph is None
            ):
                return None
            return self.prerequisite_graph.find_unit_prerequisite_chain(
                dst_sig,
                max_hops=max(1, self.max_prerequisite_hops),
                allowed_modules=allowed_modules,
            )

        def _match_asset_prereq(
            dst_sig: ObjectSignature,
        ) -> Optional[UnitPrerequisiteEdge]:
            """
            Generic asset-backed prerequisite bridge: when a required slot (e.g. a
            connection or handle) has no live variable, locate a single-hop producer
            morphism whose sole required input is an `external_asset` slot matching a
            prompt-grounded asset path (e.g. `db_path -> connection <: db_connection`).
            Zero domain or library hardcodes.
            """
            if (
                source_mode == "formal_syntax"
                or not self.enable_prerequisite_planning
                or not (term.params or grounded_assets)
            ):
                return None
            asset_vals = _collect_unused_prompt_external_assets(term, grounded_assets)
            if not asset_vals:
                return None
            morph_pool = getattr(self, "_morphisms_list", None) or getattr(self, "morphisms", None) or ()
            best_edge: Optional[UnitPrerequisiteEdge] = None
            best_rank: Optional[Tuple[int, int, str]] = None
            for cand_m in morph_pool:
                m_mod = str(get_attr(cand_m, "module_name", None) or "").strip().lower()
                if allowed_modules is not None and m_mod not in allowed_modules:
                    continue
                m_id = str(get_attr(cand_m, "morphism_id", "") or "").strip()
                if not m_id or m_id == mid:
                    continue
                m_dom = get_attr(cand_m, "domain", {}) or {}
                m_cod = get_attr(cand_m, "codomain", {}) or {}
                if not isinstance(m_dom, dict) or not isinstance(m_cod, dict) or not m_cod:
                    continue
                req_slots = [
                    (str(dk), dv)
                    for dk, dv in m_dom.items()
                    if bool(get_attr(dv, "required", True)) and get_attr(dv, "default_value", None) is None
                ]
                if len(req_slots) != 1:
                    continue
                a_slot_name, a_slot_obj = req_slots[0]
                if derive_value_class(a_slot_obj) != "external_asset":
                    continue
                prim_c = get_attr(cand_m, "primary_codomain_slot", None)
                if not prim_c or str(prim_c) not in m_cod:
                    prim_c = next(iter(m_cod.keys()))
                prim_c_s = str(prim_c)
                c_sig = ObjectSignature.from_slot(m_cod[prim_c_s], m_mod)
                trial_u = uenv.copy()
                if not signatures_unify(c_sig, dst_sig, self.lattice, uenv=trial_u):
                    continue
                for a_val in asset_vals:
                    if not _is_external_asset_path_compatible(a_val, a_slot_obj, self.lattice):
                        continue
                    slot_arg = TermArg(value=a_val, value_class="external_asset", provenance="prompt")
                    all_cod = tuple((str(ck), ObjectSignature.from_slot(cv, m_mod)) for ck, cv in m_cod.items())
                    # Prefer exact carrier match over supertype, then shorter name
                    exact_pen = 0 if c_sig.carrier.lower() == dst_sig.carrier.lower() else 1
                    rank_k = (exact_pen, len(m_id), m_id)
                    if best_rank is None or rank_k < best_rank:
                        best_rank = rank_k
                        best_edge = UnitPrerequisiteEdge(
                            morphism=cand_m,
                            morphism_id=m_id,
                            module=m_mod,
                            target_slot=prim_c_s,
                            primary_slot=prim_c_s,
                            dst=c_sig,
                            all_codomain_sigs=all_cod,
                            cost=0.5,
                            bound_prereq_params=((a_slot_name, slot_arg),),
                        )
            return best_edge

        def _match_slot_var(
            candidate_vars: List[str],
            dst_sig: ObjectSignature,
        ) -> Tuple[Optional[str], Optional[CoercionPath], Optional[PrerequisitePath]]:
            dst_ts_l = str(dst_sig.typestate or "").strip().lower()
            dst_ts_bare = dst_ts_l.split("::", 1)[1] if "::" in dst_ts_l else dst_ts_l
            dst_car_l = str(dst_sig.carrier or "").strip().lower()
            concrete_ts = bool(dst_ts_l and dst_ts_l not in TOP_CARRIERS and dst_ts_bare not in TOP_CARRIERS)
            if not concrete_ts:
                for vname in candidate_vars:
                    if signatures_unify(env_map[vname], dst_sig, self.lattice, uenv=uenv):
                        return vname, None, None
            else:
                best_rank: Optional[Tuple[int, int, int]] = None
                best_direct_v: Optional[str] = None
                best_direct_uenv: Optional[UnificationEnv] = None
                for idx_v, vname in enumerate(candidate_vars):
                    trial_u = uenv.copy()
                    if not signatures_unify(env_map[vname], dst_sig, self.lattice, uenv=trial_u):
                        continue
                    v_ts_l = str(env_map[vname].typestate or "").strip().lower()
                    v_ts_bare = v_ts_l.split("::", 1)[1] if "::" in v_ts_l else v_ts_l
                    v_car_l = str(env_map[vname].carrier or "").strip().lower()
                    ts_exact = 0 if (v_ts_l == dst_ts_l or v_ts_bare == dst_ts_bare) else 1
                    car_exact = 0 if v_car_l == dst_car_l else 1
                    rank_k = (ts_exact, car_exact, idx_v)
                    if best_rank is None or rank_k < best_rank:
                        best_rank = rank_k
                        best_direct_v = vname
                        best_direct_uenv = trial_u
                if best_direct_v is not None and best_direct_uenv is not None:
                    uenv.update_from(best_direct_uenv)
                    return best_direct_v, None, None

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
                        if executed_explicit_mids and any(
                            str(edge.morphism_id or "") in executed_explicit_mids for edge in cand_pp.edges
                        ):
                            continue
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

        def _solve_bipartite_req_wiring(
            pool_vars: List[str],
        ) -> Optional[
            Tuple[
                Dict[str, str],
                List[Tuple[str, CoercionPath]],
                List[Tuple[str, PrerequisitePath]],
                UnificationEnv,
            ]
        ]:
            """
            Exact O(S^3) lexicographic tuple Hungarian minimum-cost injective bipartite assignment
            over required data slots and candidate variables, minimizing exact tuple priorities:
            (is_inf, t2_pen, cost_micro_nats, lat_dist, name_mismatch, pos_pen, ord_pen).
            """
            n_slots = len(req_data)
            if n_slots < 2 or len(pool_vars) < n_slots:
                return None

            lat_span = len(getattr(self.lattice, "type_parents", {}) or {}) + 2

            def _lattice_distance(src_car: str, dst_car: str) -> int:
                s_head = parse_carrier(src_car).head.lower()
                d_head = parse_carrier(dst_car).head.lower()
                if d_head in TOP_CARRIERS:
                    return lat_span
                if s_head == d_head:
                    return 0
                if self.lattice is not None and hasattr(self.lattice, "type_ancestors"):
                    ancs = self.lattice.type_ancestors(s_head)
                    if d_head in ancs:
                        return max(1, int(ancs[d_head]))
                    if self.lattice.is_subtype(src_car, dst_car):
                        return lat_span - 1
                return lat_span - 1

            explicit_idx = {vn: idx for idx, vn in enumerate(avail_explicit)}
            n_vars = len(pool_vars)
            inf_edge: Tuple[int, int, int, int, int, int, int] = (1, 0, 0, 0, 0, 0, 0)
            cost_matrix: List[List[Tuple[int, int, int, int, int, int, int]]] = [
                [inf_edge] * n_vars for _ in range(n_slots)
            ]
            edge_lookup: Dict[Tuple[int, int], Tuple[Tuple[int, float, int, int, int, int], str, Any, ObjectSignature]] = {}
            edges_by_slot: List[
                List[Tuple[Tuple[int, float, int, int, int, int], int, str, Any, ObjectSignature]]
            ] = []

            for s_idx, (sname, sval) in enumerate(req_data):
                dst_sig = ObjectSignature.from_slot(sval, mod)
                s_exact_l = sname.strip().lower()
                slot_edges: List[Tuple[Tuple[int, float, int, int, int, int], int, str, Any, ObjectSignature]] = []

                for v_idx, vname in enumerate(pool_vars):
                    src_sig = env_map[vname]
                    name_mismatch = 0 if vname.strip().lower() == s_exact_l else 1
                    pos_pen = 0 if explicit_idx.get(vname) == s_idx else 1
                    # Prefer non-callable data values over callable objects when filling polymorphic non-callable slots.
                    _src_car_l = str(src_sig.carrier or "").strip().lower()
                    _dst_car_l = str(dst_sig.carrier or "").strip().lower()
                    _src_is_call = _src_car_l.startswith("callable") or _src_car_l in ("function", "func")
                    _dst_is_call = _dst_car_l.startswith("callable") or _dst_car_l in ("function", "func")
                    call_mismatch = 1 if (_src_is_call and not _dst_is_call) else 0
                    ord_pen = v_idx + (1000 if call_mismatch else 0)

                    trial_direct = uenv.copy()
                    if signatures_unify(src_sig, dst_sig, self.lattice, uenv=trial_direct):
                        lat_dist = _lattice_distance(src_sig.carrier, dst_sig.carrier)
                        score = (0, 0.0, lat_dist, name_mismatch, pos_pen, ord_pen)
                        cost_matrix[s_idx][v_idx] = (0, 0, 0, lat_dist, name_mismatch, pos_pen, ord_pen)
                        edge_lookup[(s_idx, v_idx)] = (score, "direct", None, src_sig)
                        slot_edges.append((score, v_idx, "direct", None, src_sig))
                        continue

                    best_cp_entry = None
                    found_c = self.coercion_graph.find_coercions(
                        src_sig,
                        dst_sig,
                        max_hops=self.max_coercion_hops,
                        max_results=1,
                        allow_lossy=self.allow_lossy_coercions,
                        allowed_modules=allowed_modules,
                    )
                    if found_c:
                        cand_cp = found_c[0]
                        c_sig = src_sig
                        for edge in cand_cp.edges:
                            c_sig = _apply_edge(c_sig, edge)
                        trial_cp = uenv.copy()
                        if signatures_unify(c_sig, dst_sig, self.lattice, uenv=trial_cp):
                            best_cp_entry = (cand_cp, c_sig)
                    if best_cp_entry is not None:
                        cand_cp, c_sig = best_cp_entry
                        t2_pen = 1 if cand_cp.tier2_count else 0
                        c_cost = round(float(cand_cp.total_cost), 6)
                        lat_dist = _lattice_distance(c_sig.carrier, dst_sig.carrier)
                        score = (t2_pen, c_cost, lat_dist, name_mismatch, pos_pen, ord_pen)
                        cost_matrix[s_idx][v_idx] = (
                            0,
                            t2_pen,
                            int(round(c_cost * 1_000_000)),
                            lat_dist,
                            name_mismatch,
                            pos_pen,
                            ord_pen,
                        )
                        edge_lookup[(s_idx, v_idx)] = (score, "coercion", cand_cp, c_sig)
                        slot_edges.append((score, v_idx, "coercion", cand_cp, c_sig))
                        continue

                    if (
                        source_mode != "formal_syntax"
                        and self.enable_prerequisite_planning
                        and self.prerequisite_graph is not None
                        and self.max_prerequisite_hops > 0
                    ):
                        found_p = self.prerequisite_graph.find_prerequisites(
                            src_sig,
                            dst_sig,
                            max_hops=self.max_prerequisite_hops,
                            max_results=3,
                            allowed_modules=allowed_modules,
                        )
                        best_p_item = None
                        for cand_pp in found_p or ():
                            if executed_explicit_mids and any(
                                str(edge.morphism_id or "") in executed_explicit_mids for edge in cand_pp.edges
                            ):
                                continue
                            p_sig = src_sig
                            missing_p = 0
                            for edge in cand_pp.edges:
                                p_sig = propagate_polymorphic_signature(p_sig, edge.dst, edge.morphism)
                                ok_ep, _, _ = self._resolve_prereq_edge_params(
                                    edge, term, all_terms, allow_estimated=allow_est
                                )
                                if not ok_ep:
                                    missing_p += 1
                            trial_pp = uenv.copy()
                            if signatures_unify(p_sig, dst_sig, self.lattice, uenv=trial_pp):
                                pp_key = (missing_p, cand_pp.total_cost, cand_pp.hop_count)
                                if best_p_item is None or pp_key < best_p_item[0]:
                                    best_p_item = (pp_key, cand_pp, p_sig)
                        if best_p_item is not None:
                            _, cand_pp, p_sig = best_p_item
                            p_cost = round(float(cand_pp.total_cost) + math.log(2.0), 6)
                            lat_dist = _lattice_distance(p_sig.carrier, dst_sig.carrier)
                            score = (0, p_cost, lat_dist, name_mismatch, pos_pen, ord_pen)
                            cost_matrix[s_idx][v_idx] = (
                                0,
                                0,
                                int(round(p_cost * 1_000_000)),
                                lat_dist,
                                name_mismatch,
                                pos_pen,
                                ord_pen,
                            )
                            edge_lookup[(s_idx, v_idx)] = (score, "prereq", cand_pp, p_sig)
                            slot_edges.append((score, v_idx, "prereq", cand_pp, p_sig))

                if not slot_edges:
                    return None
                slot_edges.sort(key=lambda it: it[0])
                edges_by_slot.append(slot_edges)

            # Fast O(S^3) exact lexicographic Hungarian assignment checked against transactional UnificationEnv
            hung_cols = _hungarian_min_assignment_lex(cost_matrix)
            if len(hung_cols) == n_slots and all(
                0 <= hung_cols[s_idx] < n_vars and cost_matrix[s_idx][hung_cols[s_idx]][0] == 0
                for s_idx in range(n_slots)
            ):
                hung_uenv = uenv.copy()
                hung_ok = True
                for s_idx in range(n_slots):
                    v_idx = hung_cols[s_idx]
                    _, _, _, eff_sig = edge_lookup[(s_idx, v_idx)]
                    dst_sig_s = ObjectSignature.from_slot(req_data[s_idx][1], mod)
                    if not signatures_unify(eff_sig, dst_sig_s, self.lattice, uenv=hung_uenv):
                        hung_ok = False
                        break
                if hung_ok:
                    out_w: Dict[str, str] = {}
                    out_c: List[Tuple[str, CoercionPath]] = []
                    out_p: List[Tuple[str, PrerequisitePath]] = []
                    for s_idx in range(n_slots):
                        v_idx = hung_cols[s_idx]
                        _, kind, payload, _ = edge_lookup[(s_idx, v_idx)]
                        sname = req_data[s_idx][0]
                        out_w[sname] = pool_vars[v_idx]
                        if kind == "coercion" and payload is not None:
                            out_c.append((sname, payload))
                        elif kind == "prereq" and payload is not None:
                            out_p.append((sname, payload))
                    return out_w, out_c, out_p, hung_uenv

            # Bounded DFS fallback only if shared type-variable constraints conflict across slots
            best_score: Optional[Tuple[int, float, int, int, int, int]] = None
            best_assign: Optional[List[Tuple[int, int, str, Any]]] = None
            best_final_uenv: Optional[UnificationEnv] = None
            used_v: Set[int] = set()
            cur_choices: List[Tuple[int, int, str, Any]] = []
            dfs_nodes = 0

            def _search(
                s_idx: int,
                acc_t2: int,
                acc_cost: float,
                acc_dist: int,
                acc_name: int,
                acc_pos: int,
                acc_ord: int,
                cur_uenv: UnificationEnv,
            ) -> None:
                nonlocal best_score, best_assign, best_final_uenv, dfs_nodes
                if dfs_nodes >= 256:
                    return
                dfs_nodes += 1
                if s_idx == n_slots:
                    tot = (acc_t2, round(acc_cost, 6), acc_dist, acc_name, acc_pos, acc_ord)
                    if best_score is None or tot < best_score:
                        best_score = tot
                        best_assign = list(cur_choices)
                        best_final_uenv = cur_uenv
                    return
                if best_score is not None and acc_t2 > best_score[0]:
                    return
                dst_sig_s = ObjectSignature.from_slot(req_data[s_idx][1], mod)
                for edge_sc, v_idx, kind, payload, eff_sig in edges_by_slot[s_idx]:
                    if v_idx in used_v:
                        continue
                    nxt_t2 = acc_t2 + edge_sc[0]
                    nxt_cost = acc_cost + edge_sc[1]
                    if best_score is not None and (nxt_t2, round(nxt_cost, 6)) > (best_score[0], best_score[1]):
                        continue
                    nxt_uenv = cur_uenv.copy()
                    if not signatures_unify(eff_sig, dst_sig_s, self.lattice, uenv=nxt_uenv):
                        continue
                    used_v.add(v_idx)
                    cur_choices.append((s_idx, v_idx, kind, payload))
                    _search(
                        s_idx + 1,
                        nxt_t2,
                        nxt_cost,
                        acc_dist + edge_sc[2],
                        acc_name + edge_sc[3],
                        acc_pos + edge_sc[4],
                        acc_ord + edge_sc[5],
                        nxt_uenv,
                    )
                    cur_choices.pop()
                    used_v.remove(v_idx)

            _search(0, 0, 0.0, 0, 0, 0, 0, uenv.copy())
            if best_assign is None or best_final_uenv is None:
                return None

            out_wiring: Dict[str, str] = {}
            out_coercions: List[Tuple[str, CoercionPath]] = []
            out_prereqs: List[Tuple[str, PrerequisitePath]] = []
            for s_idx, v_idx, kind, payload in best_assign:
                sname = req_data[s_idx][0]
                vname = pool_vars[v_idx]
                out_wiring[sname] = vname
                if kind == "coercion" and payload is not None:
                    out_coercions.append((sname, payload))
                elif kind == "prereq" and payload is not None:
                    out_prereqs.append((sname, payload))
            return out_wiring, out_coercions, out_prereqs, best_final_uenv

        raw_dom = get_attr(morphism, "domain", {}) or {}
        if not req_data and not opt_data:
            unused_explicit = [v for v in avail_explicit if v not in used_vars]
        elif req_data or avail_explicit:
            if source_mode == "formal_syntax" and explicit_non_asset_refs:
                cand_pool = avail_explicit
            else:
                init_key_set = set(initial_env_keys)
                cand_pool = list(avail_explicit)
                # Newly produced SSA variables in recency order (reversed)
                for vname in reversed(list(env_map.keys())):
                    if (
                        vname not in init_key_set
                        and _check_var_live(vname, released_res, b_owners) is None
                        and vname not in cand_pool
                    ):
                        cand_pool.append(vname)
                # Pre-bound initial context Gamma_0 variables in canonical declaration order
                for vname in initial_env_keys:
                    if (
                        vname in env_map
                        and _check_var_live(vname, released_res, b_owners) is None
                        and vname not in cand_pool
                    ):
                        cand_pool.append(vname)
                for vname in env_map.keys():
                    if _check_var_live(vname, released_res, b_owners) is None and vname not in cand_pool:
                        cand_pool.append(vname)

            bipartite_sol = _solve_bipartite_req_wiring(cand_pool) if (req_data and cand_pool) else None
            if bipartite_sol is not None:
                b_wiring, b_coercions, b_prereqs, b_uenv = bipartite_sol
                wiring.update(b_wiring)
                used_vars.update(b_wiring.values())
                coercions.extend(b_coercions)
                prereqs.extend(b_prereqs)
                uenv.update_from(b_uenv)
            else:
                for sname, sval in req_data:
                    dst_sig = ObjectSignature.from_slot(sval, mod)
                    if cand_pool:
                        _dst_cl = str(dst_sig.carrier or "").strip().lower()
                        _dst_wants_call = _dst_cl.startswith("callable") or _dst_cl in ("function", "func")
                        def _is_non_call_var(vn: str) -> int:
                            if _dst_wants_call:
                                return 0
                            sc_l = str(env_map[vn].carrier or "").strip().lower()
                            return 1 if (sc_l.startswith("callable") or sc_l in ("function", "func")) else 0
                        ordered_vars = sorted(
                            cand_pool,
                            key=lambda vn: (_is_non_call_var(vn), 1 if vn in used_vars else 0),
                        )
                        chosen_v, chosen_cp, chosen_pp = _match_slot_var(ordered_vars, dst_sig)
                        if chosen_v is not None:
                            used_vars.add(chosen_v)
                            wiring[sname] = chosen_v
                            if chosen_cp is not None:
                                coercions.append((sname, chosen_cp))
                            elif chosen_pp is not None:
                                prereqs.append((sname, chosen_pp))
                            continue
                    u_chain = _match_unit_prereq(dst_sig)
                    if u_chain is not None:
                        u_edge, u_tail_pp = u_chain
                        wiring[sname] = f"__unit__{sname}"
                        unit_prereqs.append((sname, u_edge))
                        if u_tail_pp is not None:
                            prereqs.append((sname, u_tail_pp))
                        continue
                    a_edge = _match_asset_prereq(dst_sig)
                    if a_edge is not None:
                        wiring[sname] = f"__unit__{sname}"
                        unit_prereqs.append((sname, a_edge))
                        continue
                    if source_mode == "slm_compiled":
                        comb_cond = synthesize_combinator_condition_var(morphism, sname, sval, env_map, term)
                        if comb_cond is not None:
                            c_vname, c_sig = comb_cond
                            # Never mutate caller env_map in-place or emit undefined _comb_cond_* variables.
                            wiring[sname] = c_vname
                            continue
                    if not cand_pool:
                        return False, {}, [], [], [], uenv, f"{term.id}:{mid}:no_upstream_carrier"
                    return False, {}, [], [], [], uenv, f"{term.id}:{mid}.{sname}"

            # Non-degenerate binary data-port wiring guard: reject silently aliasing the exact
            # same unprompted intermediate variable into >= 2 distinct required data ports of a
            # multi-input morphism (e.g. `metric(v1, v1)`) unless explicitly allowed or wired.
            if (
                source_mode == "slm_compiled"
                and len(req_data) >= 2
                and not bool(get_attr(morphism, "allow_self_alias", False))
            ):
                _init_set = set(initial_env_keys)
                _explicit_inps = [str(iv).strip() for iv in (getattr(term, "inputs", ()) or ()) if str(iv).strip()]
                _req_port_names = {sn for sn, _sv in req_data}
                _bound_req_counts: Dict[str, int] = {}
                for _sn, _vn in wiring.items():
                    if _sn not in _req_port_names or not _vn or str(_vn).startswith("__unit__"):
                        continue
                    _bound_req_counts[_vn] = _bound_req_counts.get(_vn, 0) + 1
                for _dup_v, _dup_cnt in _bound_req_counts.items():
                    if (
                        _dup_cnt >= 2
                        and _dup_v not in _init_set
                        and _explicit_inps.count(_dup_v) < _dup_cnt
                    ):
                        return False, {}, [], [], [], uenv, f"{term.id}:{mid}:degenerate_self_alias({_dup_v})"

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
                and get_attr(sval, "hole_spec", None) is None
                and not _has_explicit_literal_param(
                    term, str(sname), allow_estimated=self._effective_allow_estimated_scalars()
                )
                and derive_value_class(sval) in ("literal", "identifier", "enum")
            ]
            scalar_slots.sort(key=lambda kv: (0 if bool(get_attr(kv[1], "required", True)) else 1))

            def _is_scalar_or_top_var(v_sig: ObjectSignature) -> bool:
                if getattr(v_sig, "is_type_var", False):
                    return True
                c_l = (v_sig.carrier or "any").strip().lower()
                if c_l in TOP_CARRIERS:
                    return not any(isinstance(val, (list, tuple)) and len(val) > 0 for _, val in v_sig.properties)
                return bool(self.lattice.is_subtype(c_l, "scalar"))

            for sname, sval in scalar_slots:
                if not unused_explicit:
                    break
                dst_sig = ObjectSignature.from_slot(sval, mod)
                if (dst_sig.carrier or "any").strip().lower() in TOP_CARRIERS:
                    elig_cands = [v for v in unused_explicit if _is_scalar_or_top_var(env_map[v])]
                else:
                    elig_cands = list(unused_explicit)
                if not elig_cands:
                    continue
                chosen_s, chosen_s_cp, chosen_s_pp = _match_slot_var(elig_cands, dst_sig)
                if chosen_s is not None:
                    wiring[sname] = chosen_s
                    used_vars.add(chosen_s)
                    unused_explicit.remove(chosen_s)
                    if chosen_s_cp is not None:
                        coercions.append((sname, chosen_s_cp))
                    elif chosen_s_pp is not None:
                        prereqs.append((sname, chosen_s_pp))

        # Bind live initial_env variables directly into unbound required scalar/literal slots without defaults
        if initial_env_keys and isinstance(raw_dom, dict):
            ctx_scalar_cands = [
                v for v in initial_env_keys
                if v in env_map
                and v not in used_vars
                and _check_var_live(v, released_res, b_owners) is None
                and env_map[v].carrier.strip().lower() not in TOP_CARRIERS
                and not getattr(env_map[v], "is_type_var", False)
            ]
            if ctx_scalar_cands:
                for sname, sval in raw_dom.items():
                    s_str = str(sname)
                    if s_str in wiring:
                        continue
                    if get_attr(sval, "hole_spec", None) is not None:
                        continue
                    if not bool(get_attr(sval, "required", True)) or get_attr(sval, "default_value", None) is not None:
                        continue
                    if derive_value_class(sval) not in ("literal", "identifier"):
                        continue
                    if _has_explicit_literal_param(
                        term, s_str, allow_estimated=self._effective_allow_estimated_scalars()
                    ):
                        continue
                    dst_sig = ObjectSignature.from_slot(sval, mod)
                    for v_cand in ctx_scalar_cands:
                        if v_cand in used_vars:
                            continue
                        if signatures_unify(env_map[v_cand], dst_sig, self.lattice, uenv=uenv):
                            wiring[s_str] = v_cand
                            used_vars.add(v_cand)
                            break

        if isinstance(raw_dom, dict) and unused_explicit:
            exp_slots = [
                (str(sn), sv)
                for sn, sv in raw_dom.items()
                if str(sn) not in wiring and _is_exponential_slot(sv)
            ]
            for sname, sval in exp_slots:
                if not unused_explicit:
                    break
                dst_sig_e = ObjectSignature.from_slot(sval, mod)
                elig_e = [
                    v for v in unused_explicit
                    if parse_exponential_carrier(env_map[v].carrier) is not None
                ]
                if not elig_e:
                    continue
                chosen_e, chosen_e_cp, chosen_e_pp = _match_slot_var(elig_e, dst_sig_e)
                if chosen_e is not None:
                    wiring[sname] = chosen_e
                    used_vars.add(chosen_e)
                    unused_explicit.remove(chosen_e)
                    if chosen_e_cp is not None:
                        coercions.append((sname, chosen_e_cp))
                    elif chosen_e_pp is not None:
                        prereqs.append((sname, chosen_e_pp))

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
                        carrier=_literal_value_carrier(term.params[pk].value),
                        module=mod,
                        property_polymorphic=True,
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
                properties=cand_sig.properties,
                property_polymorphic=True,
            )
            work_uenv = UnificationEnv()
            if signatures_unify(elem_sig, req_sig, self.lattice, uenv=work_uenv):
                return f_head, req_name, {req_name: cand_v}, work_uenv, elem_sig
        return None

    def _try_property_lens_lifting(
        self,
        term: IntentTerm,
        morphism: Any,
        mod: str,
        env_map: Dict[str, ObjectSignature],
        released_set: Set[str],
        borrow_map: Dict[str, Tuple[str, ...]],
        avail_explicit: Sequence[str],
        allowed_modules: Optional[Set[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Attempt polymorphic property-lens composition `getter -> op [-> setter]` using
        manifest-declared `PropertyLensMacro` entries and a prompt-grounded property argument
        (zero hardcoded domain/column names).
        """
        if not self.property_lens_macros or not term.params:
            return None
        raw_dom = get_attr(morphism, "domain", None) or {}
        if not isinstance(raw_dom, dict):
            return None
        req_data = [
            (str(k), v)
            for k, v in raw_dom.items()
            if derive_value_class(v) == "data" and bool(get_attr(v, "required", True))
        ]
        if len(req_data) != 1:
            return None
        target_slot, target_obj = req_data[0]
        target_sig = ObjectSignature.from_slot(target_obj, mod)
        target_car = target_sig.carrier
        if not target_car or parse_carrier(target_car).head.lower() in TOP_CARRIERS:
            return None

        cand_vars: List[str] = list(avail_explicit)
        for ev in reversed(list(env_map.keys())):
            if ev not in cand_vars:
                cand_vars.append(ev)

        for owner_var in cand_vars:
            if owner_var not in env_map or _check_var_live(owner_var, released_set, borrow_map) is not None:
                continue
            owner_sig = env_map[owner_var]
            if owner_sig.resource_mode != "value":
                continue
            owner_head = parse_carrier(owner_sig.carrier).head.lower()
            if not owner_head or owner_head in TOP_CARRIERS:
                continue
            for lens in self.property_lens_macros:
                if lens.carrier_head.strip().lower() != owner_head:
                    continue
                if not self.lattice.is_subtype(lens.value_carrier, target_car):
                    continue
                getter_m = self._morphisms_by_id.get(lens.getter_morphism_id)
                setter_m = self._morphisms_by_id.get(lens.setter_morphism_id)
                if getter_m is None or setter_m is None:
                    continue
                g_mod = str(get_attr(getter_m, "module_name", None) or "").strip().lower()
                s_mod = str(get_attr(setter_m, "module_name", None) or "").strip().lower()
                if allowed_modules is not None:
                    if g_mod and g_mod not in allowed_modules:
                        continue
                    if s_mod and s_mod not in allowed_modules:
                        continue
                g_dom = get_attr(getter_m, "domain", None) or {}
                s_dom = get_attr(setter_m, "domain", None) or {}
                if not isinstance(g_dom, dict) or not isinstance(s_dom, dict):
                    continue
                p_key_l = lens.property_name.strip().lower()
                g_prop_slot = next((str(k) for k in g_dom.keys() if str(k).strip().lower() == p_key_l), None)
                s_prop_slot = next((str(k) for k in s_dom.keys() if str(k).strip().lower() == p_key_l), None)
                if not g_prop_slot or not s_prop_slot:
                    continue
                aligned_g = align_term_params_to_domain(term.params, g_dom)
                param_name = aligned_g.get(g_prop_slot)
                prop_arg = term.params.get(param_name) if param_name else term.params.get(g_prop_slot)
                if (
                    prop_arg is None
                    or prop_arg.value is None
                    or prop_arg.provenance not in PROMPT_PROVENANCES
                    or prop_arg.value_class == "external_asset"
                ):
                    continue
                g_data = [
                    (str(k), v)
                    for k, v in g_dom.items()
                    if derive_value_class(v) == "data" and bool(get_attr(v, "required", True))
                ]
                s_data = [
                    (str(k), v)
                    for k, v in s_dom.items()
                    if derive_value_class(v) == "data" and bool(get_attr(v, "required", True))
                ]
                if len(g_data) != 1 or len(s_data) < 2:
                    continue
                g_data_slot, g_data_obj = g_data[0]
                uenv_lens = UnificationEnv()
                if not signatures_unify(owner_sig, ObjectSignature.from_slot(g_data_obj, g_mod), self.lattice, uenv=uenv_lens):
                    continue
                s_owner_slot: Optional[str] = None
                s_val_slot: Optional[str] = None
                val_sig_lens = ObjectSignature(carrier=lens.value_carrier, module=g_mod)
                for sk, sv in s_data:
                    ssig = ObjectSignature.from_slot(sv, s_mod)
                    if s_owner_slot is None and signatures_unify(owner_sig, ssig, self.lattice):
                        s_owner_slot = sk
                    elif s_val_slot is None and signatures_unify(val_sig_lens, ssig, self.lattice):
                        s_val_slot = sk
                if not s_owner_slot or not s_val_slot:
                    continue
                g_cod = get_attr(getter_m, "codomain", None) or {}
                g_cod_sig = (
                    ObjectSignature.from_slot(next(iter(g_cod.values())), g_mod)
                    if isinstance(g_cod, dict) and g_cod
                    else ObjectSignature(carrier=lens.value_carrier, module=g_mod)
                )
                return {
                    "lens": lens,
                    "owner_var": owner_var,
                    "owner_sig": owner_sig,
                    "target_slot": target_slot,
                    "getter_m": getter_m,
                    "getter_mod": g_mod,
                    "getter_data_slot": g_data_slot,
                    "getter_prop_slot": g_prop_slot,
                    "getter_cod_sig": g_cod_sig,
                    "setter_m": setter_m,
                    "setter_owner_slot": s_owner_slot,
                    "setter_val_slot": s_val_slot,
                    "setter_prop_slot": s_prop_slot,
                    "prop_arg": prop_arg,
                    "uenv": uenv_lens,
                }
        return None

    def _canonicalize_lifecycle_order(
        self,
        terms: List[IntentTerm],
        candidates_by_term: Dict[str, List[CandidateMatch]],
    ) -> List[IntentTerm]:
        """
        Pure topological bracket normalization for SLM-compiled flat call sequences:
        1. Deduplicate identical singleton ambient acquire/release calls (rewiring downstream aliases).
        2. Kahn-toposort over data dependencies with lifecycle stratum priority
           (-1 acquire < 0 body/borrow < +1 release) to lift late acquires and sink early releases.
        """
        if len(terms) < 2 or not all(getattr(t, "kind", "call") == "call" for t in terms):
            return terms

        def _eff_outs(t: IntentTerm) -> List[str]:
            return [str(o) for o in t.outputs if str(o).strip()] if t.outputs else [t.id]

        def _classify_term(t: IntentTerm) -> Tuple[int, Optional[str], Tuple[str, ...], bool, str]:
            cands = candidates_by_term.get(t.id) or []
            if not cands:
                return 0, None, (), False, "pure"
            m = cands[0].morphism
            mid = str(get_attr(m, "morphism_id", None) or "").strip() or None
            mut_type = str(get_attr(m, "mutation_type", "pure") or "pure").strip().lower()
            ambs = tuple(
                str(get_attr(ae, "mode", "") or "").strip().lower()
                for ae in (get_attr(m, "ambient_effects", None) or ())
                if str(get_attr(ae, "mode", "") or "").strip()
            )
            has_amb_acq = "acquire" in ambs and "release" not in ambs and "borrow" not in ambs
            has_amb_rel = "release" in ambs and "acquire" not in ambs and "borrow" not in ambs
            raw_dom = get_attr(m, "domain", {}) or {}
            raw_cod = get_attr(m, "codomain", {}) or {}
            has_req_data_inputs = any(
                bool(get_attr(v, "required", True))
                and derive_value_class(v) == "data"
                and get_attr(v, "default_value", None) is None
                for v in (raw_dom.values() if isinstance(raw_dom, dict) else ())
            )
            dom_modes = {
                str(get_attr(v, "resource_mode", "value") or "value").strip().lower()
                for v in (raw_dom.values() if isinstance(raw_dom, dict) else ())
            }
            cod_modes = {
                str(get_attr(v, "resource_mode", "value") or "value").strip().lower()
                for v in (raw_cod.values() if isinstance(raw_cod, dict) else ())
            }
            has_lin_rel = "release" in dom_modes
            has_lin_acq = "acquire" in cod_modes and "release" not in dom_modes
            caps = tuple(
                sorted(
                    {
                        f"{str(get_attr(ae, 'capability', '') or '').strip().lower()}:{str(get_attr(ae, 'mode', '') or '').strip().lower()}"
                        for ae in (get_attr(m, "ambient_effects", None) or ())
                        if str(get_attr(ae, "capability", "") or "").strip()
                    }
                )
            )
            if (has_amb_rel or has_lin_rel) and not (has_amb_acq or has_lin_acq):
                return 1, mid, caps, has_req_data_inputs, mut_type
            if (has_amb_acq or has_lin_acq) and not has_req_data_inputs and not (has_amb_rel or has_lin_rel):
                return -1, mid, caps, has_req_data_inputs, mut_type
            return 0, mid, caps, has_req_data_inputs, mut_type

        def _coerced_pmap(t_obj: IntentTerm) -> Dict[str, Any]:
            c_list = candidates_by_term.get(t_obj.id) or []
            raw_dom = get_attr(c_list[0].morphism, "domain", {}) if c_list else {}
            out_pm: Dict[str, Any] = {}
            if isinstance(raw_dom, dict) and raw_dom and t_obj.params:
                aligned = align_term_params_to_domain(t_obj.params, raw_dom)
                for sk, pk in aligned.items():
                    pv = t_obj.params.get(pk)
                    raw_v = getattr(pv, "value", pv)
                    if raw_v is None:
                        continue
                    try:
                        coerced_v = coerce_literal_for_slot(
                            raw_v,
                            raw_dom[sk],
                            unit_algebra=self.unit_algebra,
                            lattice=self.lattice,
                        )
                    except Exception:
                        coerced_v = raw_v
                    out_pm[str(sk)] = coerced_v
            for k, v in (t_obj.params or {}).items():
                val_raw = getattr(v, "value", v)
                if val_raw is not None and str(k) not in out_pm:
                    out_pm[str(k)] = val_raw
            return out_pm

        # Pass 1: Idempotent singleton acquire/release & identical pure-call deduplication
        deduped: List[IntentTerm] = []
        seen_idx_by_mid: Dict[Tuple[str, int], List[int]] = {}
        alias_remap: Dict[str, str] = {}
        for orig_t in terms:
            t_cur = orig_t
            if alias_remap and t_cur.inputs:
                t_cur = t_cur.model_copy(
                    update={"inputs": [alias_remap.get(inp, inp) for inp in t_cur.inputs]}
                )
            stratum, mid, caps, has_req_data_inputs, mut_type = _classify_term(t_cur)
            cur_pmap = _coerced_pmap(t_cur)
            allow_dedup = bool(mid) and (
                stratum in (-1, 1)
                or (stratum == 0 and mut_type in ("pure", "immutable") and bool(cur_pmap))
            )
            if allow_dedup and mid:
                cur_inps = list(t_cur.inputs or ())
                cur_outs = _eff_outs(t_cur)
                matched_dedup_idx: Optional[int] = None
                for p_idx in seen_idx_by_mid.get((mid, stratum), ()):
                    prev_t = deduped[p_idx]
                    prev_pmap = _coerced_pmap(prev_t)
                    prev_inps = [alias_remap.get(x, x) for x in (prev_t.inputs or ())]
                    prev_outs = set(_eff_outs(prev_t))
                    if stratum == 0:
                        if prev_pmap != cur_pmap or prev_inps != cur_inps:
                            continue
                        inps_compatible = True
                    else:
                        shared_keys = set(prev_pmap.keys()) & set(cur_pmap.keys())
                        if not all(prev_pmap[k] == cur_pmap[k] for k in shared_keys):
                            continue
                        inps_compatible = (
                            prev_inps == cur_inps
                            or (stratum == -1 and not has_req_data_inputs)
                            or (stratum == 1 and not cur_inps)
                            or (stratum == -1 and set(cur_inps).issubset(set(prev_inps) | prev_outs))
                        )
                    if inps_compatible and len(cur_outs) == len(_eff_outs(prev_t)):
                        matched_dedup_idx = p_idx
                        break
                if matched_dedup_idx is not None:
                    prev_t = deduped[matched_dedup_idx]
                    extra_params = {
                        k: v
                        for k, v in (t_cur.params or {}).items()
                        if k not in (prev_t.params or {})
                    }
                    if extra_params:
                        merged_p = dict(prev_t.params or {})
                        merged_p.update(extra_params)
                        deduped[matched_dedup_idx] = prev_t.model_copy(update={"params": merged_p})
                    alias_remap[t_cur.id] = prev_t.id
                    for o_new, o_old in zip(cur_outs, _eff_outs(prev_t)):
                        if o_new != o_old:
                            alias_remap[o_new] = o_old
                    continue
                seen_idx_by_mid.setdefault((mid, stratum), []).append(len(deduped))
            deduped.append(t_cur)

        if alias_remap:
            def _resolve_alias(sym: str) -> str:
                cur = sym
                seen_a: Set[str] = set()
                while cur in alias_remap and cur not in seen_a:
                    seen_a.add(cur)
                    cur = alias_remap[cur]
                return cur

            deduped = [
                dt.model_copy(update={"inputs": [_resolve_alias(inp) for inp in dt.inputs]})
                if dt.inputs
                else dt
                for dt in deduped
            ]
            # Second lightweight release dedup pass in case an earlier release referenced an alias resolved above.
            deduped2: List[IntentTerm] = []
            seen_rel: Dict[Tuple[str, Tuple[str, ...]], int] = {}
            for dt in deduped:
                st_dt, mid_dt, _, _, _ = _classify_term(dt)
                if st_dt == 1 and mid_dt:
                    r_key = (mid_dt, tuple(dt.inputs or ()))
                    if r_key in seen_rel:
                        continue
                    seen_rel[r_key] = len(deduped2)
                deduped2.append(dt)
            deduped = deduped2

        # Pass 2: Kahn topological ordering prioritized by (stratum, orig_idx)
        n = len(deduped)
        if n < 2:
            return deduped
        out_to_idx: Dict[str, int] = {}
        strata: List[int] = []
        for idx, t in enumerate(deduped):
            stratum, _, _, _, _ = _classify_term(t)
            strata.append(stratum)
            out_to_idx[t.id] = idx
            for out_nm in (t.outputs or ()):
                if str(out_nm).strip():
                    out_to_idx[str(out_nm).strip()] = idx

        adj: Dict[int, List[int]] = {i: [] for i in range(n)}
        indeg: List[int] = [0] * n
        last_body_idx: Optional[int] = None
        for idx, t in enumerate(deduped):
            seen_preds: Set[int] = set()
            for inp_nm in (t.inputs or ()):
                pred_idx = out_to_idx.get(inp_nm)
                if pred_idx is not None and pred_idx < idx and pred_idx not in seen_preds:
                    seen_preds.add(pred_idx)
                    adj[pred_idx].append(idx)
                    indeg[idx] += 1
            if strata[idx] == 0:
                if not seen_preds and last_body_idx is not None:
                    adj[last_body_idx].append(idx)
                    indeg[idx] += 1
                last_body_idx = idx

        pq_topo: List[Tuple[int, int]] = [
            (strata[i], i) for i in range(n) if indeg[i] == 0
        ]
        heapq.heapify(pq_topo)
        ordered: List[IntentTerm] = []
        while pq_topo:
            _, u = heapq.heappop(pq_topo)
            ordered.append(deduped[u])
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(pq_topo, (strata[v], v))
        if len(ordered) != n:
            return deduped
        return ordered

    @staticmethod
    def _collect_used_ctx_vars(
        steps_seq: Tuple[DerivationStep, ...],
        terms_by_id: Optional[Dict[str, IntentTerm]] = None,
    ) -> Set[str]:
        used: Set[str] = set()

        def _collect_param_tokens(val: Any) -> None:
            if isinstance(val, str):
                used.update(_extract_ident_tokens(val))
            elif isinstance(val, (list, tuple)):
                for item in val:
                    _collect_param_tokens(item)

        for st in steps_seq:
            used.update(str(v) for v in (st.domain_wiring or {}).values() if v)
            if st.condition:
                used.update(_extract_ident_tokens(st.condition))
            if getattr(st, "core_expr", None):
                used.update(_extract_ident_tokens(st.core_expr))
            for h_expr in (getattr(st, "synthesized_holes", None) or {}).values():
                used.update(_extract_ident_tokens(h_expr))
            if terms_by_id and st.intent_term_id and st.intent_term_id in terms_by_id:
                it = terms_by_id[st.intent_term_id]
                for pv in (it.params or {}).values():
                    pval = getattr(pv, "value", pv)
                    _collect_param_tokens(pval)
            if st.body_steps:
                used.update(CategoricalPlanner._collect_used_ctx_vars(st.body_steps, terms_by_id))
            if st.else_steps:
                used.update(CategoricalPlanner._collect_used_ctx_vars(st.else_steps, terms_by_id))
        return used

    def _expand_binary_composition_transitions(
        self,
        base_tr: Dict[str, Any],
        term: IntentTerm,
        relevant_context_vars: Tuple[str, ...],
        terms_by_id: Dict[str, IntentTerm],
        allowed_modules: Optional[Set[str]],
    ) -> List[Dict[str, Any]]:
        """
        Bounded 1-hop pure compositional transition `f ; g` executed natively inside A* search
        whenever `f` leaves concrete variables in Gamma_0 or grounded prompt parameters unconsumed.
        """
        if not self._pure_binary_morphisms:
            return []
        nxt_steps = base_tr["nxt_steps"]
        if not nxt_steps:
            return []
        tail_step = next(
            (st for st in reversed(nxt_steps) if st.kind == "call" and st.output_var and st.codomain_sig is not None),
            None,
        )
        if tail_step is None or tail_step.codomain_sig is None:
            return []
        y_var = tail_step.output_var
        y_sig = tail_step.codomain_sig
        if (y_sig.carrier or "").strip().lower() in VOID_CARRIERS:
            return []

        nxt_env_base = base_tr["nxt_env"]
        used_vars = self._collect_used_ctx_vars(nxt_steps, terms_by_id)
        unused_u_vars = [
            v
            for v in relevant_context_vars
            if v not in used_vars
            and v in nxt_env_base
            and (nxt_env_base[v].carrier or "").strip().lower() not in TOP_CARRIERS
        ]

        dropped_params: List[Tuple[str, Any]] = []
        if base_tr["step_dropped"] > 0 and tail_step.morphism is not None and term.params:
            st_dom = get_attr(tail_step.morphism, "domain", {}) or {}
            dom_slot_map = get_attr(tail_step.morphism, "domain_slot_map", None)
            aligned = (
                align_term_params_to_domain(term.params, st_dom, dom_slot_map)
                if isinstance(st_dom, dict)
                else {}
            )
            consumed_pks = set(aligned.values()) | set((tail_step.domain_wiring or {}).keys())
            for pk, pv in term.params.items():
                if (
                    pk not in consumed_pks
                    and pv is not None
                    and pv.value is not None
                    and str(pv.provenance or "").strip().lower() in PROMPT_PROVENANCES
                    and str(pv.value_class or "").strip().lower() != "external_asset"
                ):
                    dropped_params.append((pk, pv))

        if not unused_u_vars and not dropped_params:
            return []

        core_or_scheme_mods = {"", "algebraic_schemes"} | set(self.core_module_names)
        scored_exts: List[Tuple[Tuple[int, int, int, int], Dict[str, Any]]] = []
        seen_mids: Set[Tuple[str, str]] = set()
        g_step_mdl = round(
            self.mdl_coercion_weight * math.log(1.0 + 1.0 / max(1, len(self._pure_binary_morphisms))),
            6,
        )

        for idx_m, g, g_mid, g_mod, s1_n, s1_obj, s2_n, s2_obj, s2_vc in self._pure_binary_morphisms:
            if allowed_modules is not None and g_mod not in core_or_scheme_mods and g_mod not in allowed_modules:
                continue
            raw_cod = get_attr(g, "codomain", {}) or {}
            if not isinstance(raw_cod, dict) or not raw_cod:
                continue
            sig_1 = ObjectSignature.from_slot(s1_obj, g_mod)
            sig_2 = ObjectSignature.from_slot(s2_obj, g_mod)
            s2_car_low = (sig_2.carrier or "any").strip().lower()

            if (s2_vc in ("data", "identifier") or (s2_vc == "literal" and s2_car_low not in TOP_CARRIERS)) and unused_u_vars:
                for u_var in unused_u_vars:
                    dedup = (g_mid, u_var)
                    if dedup in seen_mids:
                        continue
                    u_sig = nxt_env_base[u_var]
                    trial_uenv = UnificationEnv()
                    if not signatures_unify(y_sig, sig_1, self.lattice, uenv=trial_uenv):
                        continue
                    if not signatures_unify(u_sig, sig_2, self.lattice, uenv=trial_uenv):
                        continue
                    prim_cod_name, _ = _primary_codomain_slot(g)
                    cod_obj = raw_cod.get(prim_cod_name) if prim_cod_name in raw_cod else next(iter(raw_cod.values()), None)
                    if cod_obj is None:
                        continue
                    raw_cod_sig = ObjectSignature.from_slot(cod_obj, g_mod)
                    inst_cod, _ = instantiate_signature(raw_cod_sig, trial_uenv)
                    prop_cod = propagate_polymorphic_signature(y_sig, inst_cod, g)
                    if _carrier_free_vars(parse_carrier(prop_cod.carrier)):
                        continue
                    if (
                        parse_carrier(prop_cod.carrier).head.lower() == "tuple"
                        and len(term.outputs) < 2
                        and parse_carrier(y_sig.carrier).head.lower() != "tuple"
                    ):
                        continue
                    seen_mids.add(dedup)
                    u_car_low = (u_sig.carrier or "any").strip().lower()
                    car_tier = (
                        0
                        if (s2_car_low not in TOP_CARRIERS and s2_car_low == u_car_low)
                        else (1 if s2_car_low not in TOP_CARRIERS else 2)
                    )
                    name_tier = 0 if u_var.strip().lower() == s2_n.strip().lower() else 1
                    new_env = dict(nxt_env_base)
                    new_env[y_var] = prop_cod
                    new_step = DerivationStep(
                        intent_term_id=f"{term.id}__compose",
                        morphism=g,
                        morphism_id=g_mid,
                        is_coercion=False,
                        domain_wiring={s1_n: y_var, s2_n: u_var},
                        output_var=y_var,
                        codomain_sig=prop_cod,
                        step_cost=g_step_mdl,
                    )
                    scored_exts.append(
                        (
                            (0, car_tier, name_tier, idx_m),
                            {
                                "morphism_id": f"{base_tr['morphism_id']};{g_mid}",
                                "prompt_bound_count": base_tr["prompt_bound_count"],
                                "step_dropped": base_tr["step_dropped"],
                                "connects_explicit": base_tr["connects_explicit"],
                                "step_tier2": base_tr["step_tier2"],
                                "step_prereqs": base_tr["step_prereqs"],
                                "step_sem_nll": base_tr["step_sem_nll"],
                                "step_mdl": round(base_tr["step_mdl"] + g_step_mdl, 6),
                                "total_step_cost": round(base_tr["total_step_cost"] + g_step_mdl, 6),
                                "nxt_env": new_env,
                                "nxt_open": base_tr["nxt_open"],
                                "nxt_released": base_tr["nxt_released"],
                                "nxt_borrow_map": dict(base_tr["nxt_borrow_map"]),
                                "nxt_perm_tbl": base_tr["nxt_perm_tbl"].copy(),
                                "nxt_ambient_tup": base_tr["nxt_ambient_tup"],
                                "nxt_written_sinks": base_tr["nxt_written_sinks"],
                                "nxt_steps": tuple(nxt_steps) + (new_step,),
                            },
                        )
                    )
            if (
                s2_vc in ("literal", "enum")
                and dropped_params
                and (sig_1.carrier or "").strip().lower() not in TOP_CARRIERS
            ):
                for dp_name, dp_arg in dropped_params:
                    dedup = (g_mid, dp_name)
                    if dedup in seen_mids:
                        continue
                    exact_slot = s2_n.strip().lower() == dp_name.strip().lower()
                    if not exact_slot and s2_car_low in TOP_CARRIERS:
                        continue
                    if s2_car_low in ("str", "string") and s2_vc != "enum" and not exact_slot:
                        continue
                    if not _literal_value_matches_carrier(dp_arg.value, s2_obj, self.lattice):
                        continue
                    try:
                        coerced_v = coerce_literal_for_slot(dp_arg.value, s2_obj, unit_algebra=self.unit_algebra)
                    except ValueError:
                        continue
                    if coerced_v is not None and not is_value_compatible_with_primitive_carrier(coerced_v, s2_obj):
                        continue
                    trial_uenv = UnificationEnv()
                    if not signatures_unify(y_sig, sig_1, self.lattice, uenv=trial_uenv):
                        continue
                    prim_cod_name, _ = _primary_codomain_slot(g)
                    cod_obj = raw_cod.get(prim_cod_name) if prim_cod_name in raw_cod else next(iter(raw_cod.values()), None)
                    if cod_obj is None:
                        continue
                    raw_cod_sig = ObjectSignature.from_slot(cod_obj, g_mod)
                    inst_cod, _ = instantiate_signature(raw_cod_sig, trial_uenv)
                    prop_cod = propagate_polymorphic_signature(y_sig, inst_cod, g)
                    if _carrier_free_vars(parse_carrier(prop_cod.carrier)):
                        continue
                    if (
                        parse_carrier(prop_cod.carrier).head.lower() == "tuple"
                        and len(term.outputs) < 2
                        and parse_carrier(y_sig.carrier).head.lower() != "tuple"
                    ):
                        continue
                    seen_mids.add(dedup)
                    new_env = dict(nxt_env_base)
                    new_env[y_var] = prop_cod
                    new_step = DerivationStep(
                        intent_term_id=f"{term.id}__compose",
                        morphism=g,
                        morphism_id=g_mid,
                        is_coercion=False,
                        domain_wiring={s1_n: y_var},
                        output_var=y_var,
                        codomain_sig=prop_cod,
                        step_cost=g_step_mdl,
                        prereq_params={s2_n: dp_arg},
                    )
                    scored_exts.append(
                        (
                            (1, 0 if exact_slot else 1, 0, idx_m),
                            {
                                "morphism_id": f"{base_tr['morphism_id']};{g_mid}",
                                "prompt_bound_count": base_tr["prompt_bound_count"] + 1,
                                "step_dropped": max(0, base_tr["step_dropped"] - 1),
                                "connects_explicit": base_tr["connects_explicit"],
                                "step_tier2": base_tr["step_tier2"],
                                "step_prereqs": base_tr["step_prereqs"],
                                "step_sem_nll": base_tr["step_sem_nll"],
                                "step_mdl": round(base_tr["step_mdl"] + g_step_mdl, 6),
                                "total_step_cost": round(base_tr["total_step_cost"] + g_step_mdl, 6),
                                "nxt_env": new_env,
                                "nxt_open": base_tr["nxt_open"],
                                "nxt_released": base_tr["nxt_released"],
                                "nxt_borrow_map": dict(base_tr["nxt_borrow_map"]),
                                "nxt_perm_tbl": base_tr["nxt_perm_tbl"].copy(),
                                "nxt_ambient_tup": base_tr["nxt_ambient_tup"],
                                "nxt_written_sinks": base_tr["nxt_written_sinks"],
                                "nxt_steps": tuple(nxt_steps) + (new_step,),
                            },
                        )
                    )

        scored_exts.sort(key=lambda it: it[0])
        return [tr for _, tr in scored_exts[:4]]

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
        initial_perm_table: Optional[FractionalPermissionTable] = None,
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
        relevant_context_vars: Tuple[str, ...] = (),
        _budget_remaining: Optional[List[int]] = None,
        _hole_cache: Optional[Dict[Tuple[Any, ...], Any]] = None,
        _hole_llm_budget: Optional[List[int]] = None,
    ) -> DerivationResult:
        shared_budget = _budget_remaining if _budget_remaining is not None else [max(1, int(max_expansions))]
        hole_cache = _hole_cache if _hole_cache is not None else {}
        hole_llm_budget = _hole_llm_budget if _hole_llm_budget is not None else [4]

        def _synth_hole_cached(
            cache_key: Tuple[Any, ...],
            hole_spec_dict: Dict[str, Any],
            env_carriers_dict: Dict[str, str],
            prompt_str: str,
            eff_backend_obj: Any,
        ) -> Any:
            if cache_key in hole_cache:
                return hole_cache[cache_key]
            gen_fn = (
                self.hole_generate_fn
                if (self.hole_generate_fn is not None and hole_llm_budget[0] > 0)
                else None
            )
            if gen_fn is not None:
                hole_llm_budget[0] -= 1
            res = synthesize_typed_hole(
                hole_spec_dict,
                env_carriers_dict,
                prompt_str,
                lattice=self.lattice,
                generate_fn=gen_fn,
                choice_scorer_fn=self.choice_scorer_fn,
                backend=eff_backend_obj,
            )
            hole_cache[cache_key] = res
            return res

        if source_mode == "slm_compiled":
            terms = self._canonicalize_lifecycle_order(terms, candidates_by_term)
        n_terms = len(terms)
        orphan_asset_keys = _find_unreferenced_grounded_asset_keys(
            all_call_terms if all_call_terms is not None else terms,
            grounded_assets,
        )
        missing_asset_slots: Set[str] = set()
        step_missing_assets: Dict[int, Set[str]] = {}
        step_passed_assets: Dict[int, bool] = {}
        step_format_mismatches: Dict[int, List[str]] = {}
        step_passed_format: Dict[int, bool] = {}
        step_config_failures: Dict[int, List[Tuple[str, str]]] = {}
        step_passed_config: Dict[int, bool] = {}
        step_bridge_gaps: Dict[int, List[ProtocolBridgeGap]] = {}
        step_advanced: Dict[int, bool] = {}
        t_by_id_block: Dict[str, IntentTerm] = {
            t.id: t for t in (all_call_terms if all_call_terms is not None else terms)
        }
        unbalanced_loop_notes: List[str] = []
        unbalanced_branch_notes: List[str] = []
        unclosed_resource_notes: List[str] = []
        vacuous_ambient_notes: List[str] = []
        uncomposable_notes: List[str] = []
        raw_complete_derivations: List[CandidateDerivation] = []
        choice_cache: Dict[Tuple[str, Tuple[str, ...], Optional[str]], List[float]] = {}

        if initial_perm_table is not None:
            init_perm = initial_perm_table.copy()
        else:
            init_perm = FractionalPermissionTable()
            for ov_i in initial_open:
                init_perm = init_perm.acquire(ov_i)

        seq = 0
        # PQ items:
        # (tier2_cnt, dropped_cnt, prereq_cnt, total_cost, step_idx, seq, sem_nll, mdl_cost,
        #  env_map, open_res_tup, released_res_tup, borrow_map, perm_tbl, ambient_tup, written_sinks_tup, steps_tup)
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
                FractionalPermissionTable,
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
                init_perm,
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
        state_visits: Dict[Tuple[Any, ...], int] = {}
        while pq and expansions < max_expansions and shared_budget[0] > 0 and len(raw_complete_derivations) < max_derivations * 3:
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
                perm_tbl,
                ambient_tup,
                written_sinks_tup,
                steps_tup,
            ) = heapq.heappop(pq)
            dom_key = (
                cur_t2,
                cur_dropped,
                cur_prereq,
                step_idx,
                tuple(
                    sorted(
                        (
                            k,
                            v.carrier,
                            v.typestate,
                            tuple(sorted((v.properties.items() if isinstance(v.properties, dict) else (v.properties or ())), key=lambda x: str(x[0]))),
                            tuple(sorted(str(x) for x in (v.invariants or ()))),
                            str(v.unit or ""),
                            tuple(sorted(str(x) for x in (v.qualifier_tags or ()))),
                            tuple(sorted((k2, str(v2)) for k2, v2 in ((getattr(v, "extra_axes", None) or {}).items() if isinstance(getattr(v, "extra_axes", None), dict) else (getattr(v, "extra_axes", None) or ())))),
                        )
                        for k, v in env_map.items()
                    )
                ),
                open_res_tup,
                released_res_tup,
                tuple(sorted((str(k), str(v)) for k, v in (borrow_map or {}).items())),
                perm_tbl.to_tuple(),
                ambient_tup,
                written_sinks_tup,
            )
            seen_cnt = state_visits.get(dom_key, 0) + 1
            if seen_cnt > max_derivations:
                continue
            state_visits[dom_key] = seen_cnt
            expansions += 1
            shared_budget[0] -= 1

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
                                        step_cost=round(math.log(max(2, len(self._linear_releasers) + 1)), 6),
                                        is_prerequisite=True,
                                    )
                                )
                                if rv not in new_released:
                                    new_released.append(rv)
                                fin_prereq += 1
                                rel_mdl = round(self.mdl_coercion_weight * math.log(max(2, len(self._linear_releasers) + 1)), 6)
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
                                    step_cost=round(math.log(1.0 + 1.0 / max(1, len(self._ambient_releasers) + 1)), 6),
                                    is_prerequisite=True,
                                )
                            )
                            fin_prereq += 1
                            rel_mdl = round(self.mdl_coercion_weight * math.log(1.0 + 1.0 / max(1, len(self._ambient_releasers) + 1)), 6)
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
                unused_ctx = 0
                t_by_id_fin = {
                    t.id: t for t in (all_call_terms if all_call_terms is not None else terms)
                }
                if relevant_context_vars:
                    used_ctx_vars = self._collect_used_ctx_vars(fin_steps_tup, t_by_id_fin)
                    unused_ctx = sum(1 for rk in relevant_context_vars if rk not in used_ctx_vars)
                extra_dropped = 0
                if source_mode == "slm_compiled":
                    if grounded_assets:
                        extra_dropped += _count_unconsumed_grounded_assets(fin_steps_tup, grounded_assets, t_by_id_fin)
                    protected_vars: Set[str] = set()
                    if deliverable:
                        protected_vars.add(str(deliverable))
                    extra_dropped += _count_dead_duplicate_steps(fin_steps_tup, t_by_id_fin, protected_vars)
                raw_complete_derivations.append(
                    CandidateDerivation(
                        steps=fin_steps_tup,
                        total_cost=round(fin_cost, 6),
                        unused_context_count=unused_ctx,
                        open_resources=fin_open_tup,
                        exit_released_resources=fin_released_tup,
                        exit_borrow_owners=tuple(sorted(borrow_map.items())),
                        exit_ambient_tokens=fin_ambient_tup,
                        exit_permissions=perm_tbl.to_tuple(),
                        exit_permission_children=tuple(
                            sorted(
                                (ch, ow, sh.numerator, sh.denominator)
                                for ch, (ow, sh) in perm_tbl._children.items()
                            )
                        ),
                        transferred_resources=tuple(sorted(transferred & set(fin_open_tup))),
                        tier2_count=cur_t2,
                        prerequisite_count=fin_prereq,
                        dropped_param_count=cur_dropped + extra_dropped,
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
                            elem_carrier = "any"
                            if src_iter_sig is not None:
                                if src_iter_sig.carrier:
                                    ct = parse_carrier(src_iter_sig.carrier)
                                    active_be = get_active_language_backend()
                                    is_unary_container = (
                                        len(ct.args) == 1
                                        and ct.head != "optional"
                                        and (
                                            ct.head in active_be.iterable_carriers
                                            or ct.head in active_be.functor_map_templates
                                            or (
                                                self.lattice is not None
                                                and (
                                                    self.lattice.is_subtype(ct.head, "collection")
                                                    or self.lattice.is_subtype(ct.head, "iterable")
                                                    or len(self.lattice.type_variances.get(ct.head, ())) == 1
                                                )
                                            )
                                        )
                                    )
                                    if is_unary_container:
                                        elem_carrier = format_carrier(ct.args[0])
                                if elem_carrier == "any" and src_iter_sig.carrier:
                                    elem_carrier = src_iter_sig.carrier
                            elem_props = PropertyAlgebra.element_properties(
                                src_iter_sig.props_dict() if src_iter_sig is not None else {},
                                getattr(self.lattice, "property_schema", None) or {},
                            )
                            body_env[loop_var] = ObjectSignature(
                                carrier=elem_carrier,
                                typestate="any",
                                properties=tuple(sorted(elem_props.items())),
                                property_polymorphic=True,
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
                        initial_perm_table=perm_tbl,
                        initial_ambient=ambient_tup,
                        initial_written_sinks=written_sinks_tup,
                        allow_deliverable_open=False,
                        require_all_closed=False,
                        allowed_modules=allowed_modules,
                        raw_prompt=raw_prompt,
                        max_derivations=max_derivations,
                        max_expansions=max_expansions,
                        _budget_remaining=shared_budget,
                        _hole_cache=hole_cache,
                        _hole_llm_budget=hole_llm_budget,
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
                    nxt_perm_tbl = FractionalPermissionTable(
                        perms={k: Fraction(n, d) for k, n, d in body_deriv.exit_permissions},
                        children={ch: (ow, Fraction(n, d)) for ch, ow, n, d in body_deriv.exit_permission_children},
                    ) if body_deriv.exit_permissions else perm_tbl.copy()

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
                            initial_perm_table=perm_tbl,
                            initial_ambient=ambient_tup,
                            initial_written_sinks=written_sinks_tup,
                            allow_deliverable_open=False,
                            require_all_closed=False,
                            allowed_modules=allowed_modules,
                            raw_prompt=raw_prompt,
                            max_derivations=max_derivations,
                            max_expansions=max_expansions,
                            _budget_remaining=shared_budget,
                            _hole_cache=hole_cache,
                            _hole_llm_budget=hole_llm_budget,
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
                            and parse_carrier(body_tail_sig.carrier).head.lower() != "optional"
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
                            nxt_perm_tbl,
                            nxt_ambient_tup,
                            written_sinks_tup,
                            steps_tup + (block_step,),
                        ),
                    )
                continue

            if term.kind == "lambda":
                for ref in term.inputs:
                    if ref not in grounded_assets:
                        live_err_lam = _check_var_live(ref, released_set, borrow_map)
                        if live_err_lam is not None:
                            uncomposable_notes.append(f"{term.id}:{live_err_lam}")
                            break
                else:
                    lam_params_list: List[Tuple[str, str]] = [
                        (str(pk).strip(), str(pv or "any").strip() or "any")
                        for pk, pv in (getattr(term, "lambda_params", None) or {}).items()
                        if str(pk).strip()
                    ]
                    lam_env = dict(env_map)
                    for pk, pv in lam_params_list:
                        lam_env[pk] = ObjectSignature(
                            carrier=pv,
                            property_polymorphic=True,
                            is_type_var=(pv.lower() in TOP_CARRIERS),
                        )
                    lam_sub = self._plan_block(
                        term.body,
                        source_mode,
                        candidates_by_term,
                        grounded_assets,
                        deliverable=None,
                        initial_env=lam_env,
                        initial_open=(),
                        initial_released=released_res_tup,
                        initial_borrow_owners=dict(borrow_map),
                        initial_ambient=ambient_tup,
                        initial_written_sinks=written_sinks_tup,
                        allow_deliverable_open=False,
                        allowed_modules=allowed_modules,
                        raw_prompt=raw_prompt,
                        max_derivations=max(1, min(4, max_derivations)),
                        max_expansions=max(40, max_expansions // 2),
                        h0_thresholds=h0_thresholds,
                        all_call_terms=all_call_terms,
                        apply_h0_gate=apply_h0_gate,
                        relevant_context_vars=(),
                        _budget_remaining=shared_budget,
                        _hole_cache=hole_cache,
                        _hole_llm_budget=hole_llm_budget,
                    )
                    if not lam_sub.ok or not lam_sub.candidates:
                        rk = lam_sub.refusal_kind or "UNCOMPOSABLE_TYPES"
                        reason_s = str(lam_sub.reason or "")
                        if rk == "UNCLOSED_RESOURCE":
                            rk = "UNCLOSED_LAMBDA_RESOURCE"
                        elif "release_of_unacquired(" in reason_s:
                            for oh_var in open_res_tup:
                                if f"release_of_unacquired({oh_var})" in reason_s:
                                    rk = "LINEAR_CLOSURE_CAPTURE_VIOLATION"
                                    break
                        step_config_failures.setdefault(step_idx, []).append(
                            (rk, f"{term.id}: {reason_s or 'closure body failed'}")
                        )
                        uncomposable_notes.append(f"{term.id}:{rk}:{reason_s}")
                        continue
                    outer_rel_set = set(released_res_tup)
                    outer_open_set = set(open_res_tup)
                    for body_deriv in lam_sub.candidates:
                        if body_deriv.open_resources:
                            step_config_failures.setdefault(step_idx, []).append(
                                ("UNCLOSED_LAMBDA_RESOURCE", f"{term.id}: closure body leaks resource(s) {list(body_deriv.open_resources)}")
                            )
                            continue
                        newly_released = set(body_deriv.exit_released_resources) - outer_rel_set
                        captured_consumed = sorted(newly_released & outer_open_set)
                        if captured_consumed:
                            step_config_failures.setdefault(step_idx, []).append(
                                ("LINEAR_CLOSURE_CAPTURE_VIOLATION", f"{term.id}: closure consumes outer linear handle(s) {captured_consumed}")
                            )
                            continue
                        body_out_sig = ObjectSignature(carrier="void", property_polymorphic=True)
                        for b_st in reversed(body_deriv.steps):
                            if b_st.codomain_sig is not None and b_st.codomain_sig.carrier.lower() not in VOID_CARRIERS:
                                body_out_sig = b_st.codomain_sig
                                break
                        req_ret = str(getattr(term, "return_carrier", None) or "").strip()
                        if req_ret:
                            if not self.lattice.is_subtype(body_out_sig.carrier, req_ret):
                                step_config_failures.setdefault(step_idx, []).append(
                                    ("TYPE_MISMATCH", f"{term.id}: closure returns '{body_out_sig.carrier}', expected '{req_ret}'")
                                )
                                continue
                            ret_car = req_ret
                        else:
                            ret_car = body_out_sig.carrier
                        lam_exp = ExponentialType(
                            param_carriers=tuple(pv for _, pv in lam_params_list),
                            return_carrier=ret_car,
                        )
                        lam_sig = ObjectSignature(
                            carrier=format_exponential_carrier(lam_exp),
                            property_polymorphic=True,
                        )
                        out_var = term.outputs[0] if term.outputs else term.id
                        lam_step = DerivationStep(
                            intent_term_id=term.id,
                            morphism=None,
                            morphism_id=f"__lambda__:{term.id}",
                            is_coercion=False,
                            domain_wiring={},
                            output_var=out_var,
                            codomain_sig=lam_sig,
                            step_cost=round(body_deriv.total_cost, 6),
                            kind="lambda",
                            body_steps=body_deriv.steps,
                            lambda_params=tuple(lam_params_list),
                        )
                        nxt_env = dict(env_map)
                        nxt_env[out_var] = lam_sig
                        if term.id and term.id != out_var:
                            nxt_env[term.id] = lam_sig
                        step_advanced[step_idx] = True
                        step_passed_format[step_idx] = True
                        step_passed_config[step_idx] = True
                        seq += 1
                        heapq.heappush(
                            pq,
                            (
                                cur_t2 + body_deriv.tier2_count,
                                cur_dropped + body_deriv.dropped_param_count,
                                cur_prereq + body_deriv.prerequisite_count,
                                cur_cost + body_deriv.total_cost,
                                step_idx + 1,
                                seq,
                                cur_sem_nll + body_deriv.semantic_nll,
                                cur_mdl + body_deriv.mdl_cost,
                                nxt_env,
                                open_res_tup,
                                released_res_tup,
                                dict(borrow_map),
                                perm_tbl,
                                ambient_tup,
                                written_sinks_tup,
                                steps_tup + (lam_step,),
                            ),
                        )
                continue

            if term.kind == "expr":
                raw_e = str(getattr(term, "expr", None) or "").strip()
                cres = validate_core_expr(
                    raw_e,
                    set(env_map.keys()),
                    backend=get_active_language_backend(),
                    extra_pure_methods=self.extra_pure_methods or None,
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
                    property_polymorphic=True,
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
                        perm_tbl.copy(),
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
                prev_mid: Optional[str] = None
                if self._choice_scorer_accepts_prev and steps_tup:
                    for st_prev in reversed(steps_tup):
                        if not st_prev.is_coercion and not st_prev.is_prerequisite and st_prev.morphism_id:
                            prev_mid = st_prev.morphism_id
                            break
                ckey = (term.id, cand_ids, prev_mid) if self._choice_scorer_accepts_prev else (term.id, cand_ids)
                if ckey in choice_cache:
                    choice_probs = choice_cache[ckey]
                else:
                    try:
                        if self._choice_scorer_accepts_prev:
                            raw_cp = list(
                                self.choice_scorer_fn(
                                    term.intent,
                                    list(cand_ids),
                                    prev_morphism_id=prev_mid,
                                    goal_hint=raw_prompt or None,
                                )
                            )
                        else:
                            raw_cp = list(self.choice_scorer_fn(term.intent, list(cand_ids)))
                        if len(raw_cp) == len(cands):
                            choice_probs = [float(x) for x in raw_cp]
                    except (ValueError, TypeError, RuntimeError):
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
                if pv.value is not None and pv.provenance in PROMPT_PROVENANCES and pv.value_class != "external_asset"
            }

            feasible_transitions: List[Dict[str, Any]] = []
            hint_mod_l = str(term.module_hint or "").strip().lower()
            executed_explicit_mids: Set[str] = {
                str(st_ex.morphism_id)
                for st_ex in steps_tup
                if st_ex.kind == "call"
                and not st_ex.is_coercion
                and not st_ex.is_prerequisite
                and st_ex.morphism_id
            }
            hint_under_spec_score: Optional[float] = None
            max_other_mod_score: float = -1e9
            if hint_mod_l and source_mode == "slm_compiled":
                other_scores = [
                    float(getattr(c_it, "score", 0.0) or 0.0)
                    for c_it in cands
                    if str(getattr(c_it, "module", "") or "").strip().lower() != hint_mod_l
                ]
                if other_scores:
                    max_other_mod_score = max(other_scores)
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
                step_passed_assets[step_idx] = True
                step_passed_format[step_idx] = True

                term_asset_paths = _collect_unused_prompt_external_assets(term, grounded_assets)
                defer_unused_asset_check = bool(
                    term_asset_paths
                    and not _all_external_asset_slots(morphism)
                    and self.enable_prerequisite_planning
                    and _required_data_slots(morphism)
                )
                if term_asset_paths and not _all_external_asset_slots(morphism) and not defer_unused_asset_check:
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
                    initial_env_keys=relevant_context_vars,
                    executed_explicit_mids=executed_explicit_mids,
                )
                fmap_container: Optional[str] = None
                fmap_slot: Optional[str] = None
                fmap_elem_sig: Optional[ObjectSignature] = None
                lens_info: Optional[Dict[str, Any]] = None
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
                    lens_info = self._try_property_lens_lifting(
                        term,
                        morphism,
                        mod_l_cand,
                        env_map,
                        released_set,
                        borrow_map,
                        avail_explicit,
                        allowed_modules=allowed_modules,
                    )
                    if lens_info is not None:
                        base_wiring = {lens_info["target_slot"]: lens_info["owner_var"]}
                        uenv = lens_info["uenv"]
                        needed_coercions, needed_prereqs, needed_unit_prereqs = [], [], []
                        wired_ok = True
                if not wired_ok:
                    if (
                        source_mode == "slm_compiled"
                        and self.enable_prerequisite_planning
                        and self.prerequisite_graph is not None
                        and self.max_prerequisite_hops > 0
                    ):
                        gap_cands = self._probe_protocol_bridge_gaps(
                            step_idx=step_idx,
                            term=term,
                            morphism=morphism,
                            cm=cm,
                            env_map=env_map,
                            released_set=released_set,
                            borrow_map=borrow_map,
                            avail_explicit=avail_explicit,
                            relevant_context_vars=relevant_context_vars,
                            allowed_modules=allowed_modules,
                            cur_cost=cur_cost,
                        )
                        if gap_cands:
                            step_bridge_gaps.setdefault(step_idx, []).extend(gap_cands)
                    if fail_note:
                        uncomposable_notes.append(fail_note)
                    continue

                if defer_unused_asset_check:
                    consumed_prereq_assets: Set[str] = set()
                    for _us_name, _u_edge in (needed_unit_prereqs or ()):
                        for _pk, _pv in (getattr(_u_edge, "bound_prereq_params", ()) or ()):
                            if (
                                getattr(_pv, "value_class", None) == "external_asset"
                                and getattr(_pv, "value", None) is not None
                            ):
                                consumed_prereq_assets.add(str(_pv.value).strip())
                    unconsumed_assets = [a for a in term_asset_paths if a not in consumed_prereq_assets]
                    if unconsumed_assets:
                        str_path_slots = _eligible_str_path_slots(morphism)
                        if not (len(str_path_slots) == 1 and len(unconsumed_assets) == 1):
                            uncomposable_notes.append(f"{term.id}:{cm.morphism_id}:unused_external_asset")
                            continue

                raw_dom_for_align = get_attr(morphism, "domain", {}) or {}
                cand_aligned_params = (
                    align_term_params_to_domain(term.params, raw_dom_for_align)
                    if (term.params and isinstance(raw_dom_for_align, dict) and raw_dom_for_align)
                    else {}
                )
                cfg_ok, cfg_kind, cfg_note, prompt_bound_count = _check_config_slots_feasible(
                    term,
                    morphism,
                    source_mode,
                    unit_algebra=self.unit_algebra,
                    wired_slots=set(base_wiring.keys()),
                    grounded_assets=grounded_assets,
                    allow_estimated_scalars=self._effective_allow_estimated_scalars(),
                    live_vars=set(env_map.keys()),
                    aligned_params=cand_aligned_params,
                )
                if not cfg_ok:
                    if cfg_kind and cfg_note:
                        step_config_failures.setdefault(step_idx, []).append((cfg_kind, cfg_note))
                        if (
                            hint_mod_l
                            and source_mode == "slm_compiled"
                            and cfg_kind == "UNDER_SPECIFIED"
                            and ":missing_required_param" in cfg_note
                            and str(getattr(cm, "module", "") or "").strip().lower() == hint_mod_l
                        ):
                            cm_sc = float(getattr(cm, "score", 0.0) or 0.0)
                            if hint_under_spec_score is None or cm_sc > hint_under_spec_score:
                                hint_under_spec_score = cm_sc
                    continue

                synthesized_holes: Dict[str, str] = {}
                hole_failed = False
                raw_dom_map_h = get_attr(morphism, "domain", {}) or {}
                eff_backend_h = get_active_language_backend()
                u_subst_h: Dict[str, str] = {
                    vk: vsig.carrier
                    for vk, vsig in (getattr(uenv, "type_vars", None) or {}).items()
                    if getattr(vsig, "carrier", None)
                }
                if isinstance(raw_dom_map_h, dict):
                    env_carriers_h = {k: sig.carrier for k, sig in env_map.items()}
                    for hs_name, hs_obj in raw_dom_map_h.items():
                        hs_str = str(hs_name)
                        if hs_str in base_wiring:
                            continue
                        hs_spec = get_attr(hs_obj, "hole_spec", None)
                        if not isinstance(hs_spec, dict):
                            exp_raw = parse_exponential_carrier(get_attr(hs_obj, "carrier", None) or "")
                            is_req_no_def_h = (
                                bool(get_attr(hs_obj, "required", True))
                                and get_attr(hs_obj, "default_value", None) is None
                            )
                            hs_param_e = term.params.get(hs_str)
                            has_prompt_e = (
                                hs_param_e is not None
                                and hs_param_e.value is not None
                                and hs_param_e.provenance in PROMPT_PROVENANCES
                            )
                            if exp_raw is not None and (is_req_no_def_h or has_prompt_e):
                                exp_inst = instantiate_exponential(exp_raw, u_subst_h)
                                b_vars = (
                                    ["s"]
                                    if len(exp_inst.param_carriers) == 1
                                    else [f"x{i}" for i in range(len(exp_inst.param_carriers))]
                                )
                                if not b_vars and exp_inst.is_variadic:
                                    b_vars = ["x"]
                                env_carriers_exp = dict(env_carriers_h)
                                for bv_i, bv_name in enumerate(b_vars):
                                    env_carriers_exp[bv_name] = (
                                        exp_inst.param_carriers[bv_i]
                                        if bv_i < len(exp_inst.param_carriers)
                                        else "any"
                                    )
                                if has_prompt_e:
                                    raw_e_str = str(hs_param_e.value).strip()
                                    live_he = set(env_map.keys()) | set(b_vars)
                                    if _resolve_driver(eff_backend_h).is_lambda_expression(raw_e_str):
                                        drv_h = _resolve_driver(eff_backend_h)
                                        sec_ok, _sec_err = drv_h.validate_security(raw_e_str)
                                        if sec_ok:
                                            h_res_e = validate_core_expr(
                                                raw_e_str,
                                                live_he,
                                                backend=eff_backend_h,
                                                extra_pure_methods=self.extra_pure_methods or None,
                                            )
                                            if h_res_e.ok:
                                                synthesized_holes[hs_str] = h_res_e.expr
                                                continue
                                    else:
                                        h_res_e = validate_core_expr(
                                            raw_e_str,
                                            live_he,
                                            backend=eff_backend_h,
                                            extra_pure_methods=self.extra_pure_methods or None,
                                        )
                                        if h_res_e.ok:
                                            synthesized_holes[hs_str] = eff_backend_h.render_lambda(b_vars, h_res_e.expr)
                                            continue
                                syn_exp = _synth_hole_cached(
                                    (
                                        term.id,
                                        cm.morphism_id,
                                        hs_str,
                                        tuple(b_vars),
                                        str(exp_inst.return_carrier),
                                        tuple(sorted(env_carriers_exp.items())),
                                    ),
                                    {
                                        "bound_vars": b_vars,
                                        "expected_carrier": exp_inst.return_carrier,
                                        "description": str(get_attr(hs_obj, "description", "") or "").strip(),
                                    },
                                    env_carriers_exp,
                                    raw_prompt or term.intent,
                                    eff_backend_h,
                                )
                                if syn_exp is None or not syn_exp.ok:
                                    hole_failed = True
                                    uncomposable_notes.append(f"{term.id}:{cm.morphism_id}.{hs_str}:closure_synthesis_failed")
                                    break
                                synthesized_holes[hs_str] = eff_backend_h.render_lambda(b_vars, syn_exp.expr)
                            continue
                        hs_param = term.params.get(hs_str)
                        if (
                            hs_param is not None
                            and hs_param.value is not None
                            and hs_param.provenance in PROMPT_PROVENANCES
                        ):
                            live_h = set(env_map.keys()) | {
                                str(bv).strip()
                                for bv in (hs_spec.get("bound_vars") or ())
                                if str(bv).strip()
                            }
                            h_res = validate_core_expr(
                                str(hs_param.value),
                                live_h,
                                backend=eff_backend_h,
                                extra_pure_methods=self.extra_pure_methods or None,
                            )
                            if h_res.ok:
                                synthesized_holes[hs_str] = h_res.expr
                                continue
                        syn_res = _synth_hole_cached(
                            (
                                term.id,
                                cm.morphism_id,
                                hs_str,
                                tuple(str(bv).strip() for bv in (hs_spec.get("bound_vars") or ()) if str(bv).strip()),
                                str(hs_spec.get("expected_carrier") or ""),
                                tuple(sorted(env_carriers_h.items())),
                            ),
                            hs_spec,
                            env_carriers_h,
                            raw_prompt or term.intent,
                            eff_backend_h,
                        )
                        if syn_res is None or not syn_res.ok:
                            hole_failed = True
                            uncomposable_notes.append(f"{term.id}:{cm.morphism_id}.{hs_str}:hole_synthesis_failed")
                            break
                        synthesized_holes[hs_str] = syn_res.expr
                if hole_failed:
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
                                prereq_params=dict(getattr(u_edge, "bound_prereq_params", ()) or ()),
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
                            src_v_orig = base_wiring.get(sname, "")
                            if src_v_orig and source_mode == "slm_compiled":
                                p_ret_gap = max(1e-6, min(1.0, float(cm.score)))
                                step_bridge_gaps.setdefault(step_idx, []).append(
                                    ProtocolBridgeGap(
                                        term_index=step_idx,
                                        term_id=term.id,
                                        consumer_morphism_id=cm.morphism_id,
                                        target_slot=sname,
                                        source_var=src_v_orig,
                                        path=p_path,
                                        step_cost=round(
                                            cur_cost - math.log(p_ret_gap) + self.mdl_coercion_weight * p_path.total_cost,
                                            6,
                                        ),
                                    )
                                )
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
                is_combinator_morph = mut_kind == "combinator"
                if isinstance(raw_cod, dict):
                    for ok, ov in raw_cod.items():
                        ok_str = str(ok)
                        raw_slot_sig = ObjectSignature.from_slot(ov, mod)
                        inst_sig, _ = instantiate_signature(raw_slot_sig, uenv)
                        prop_sig = propagate_polymorphic_signature(poly_src_sig, inst_sig, morphism)
                        rem_free = _carrier_free_vars(parse_carrier(prop_sig.carrier))
                        if rem_free:
                            if is_combinator_morph:
                                prop_sig = replace(
                                    prop_sig,
                                    carrier="any",
                                    property_polymorphic=True,
                                    is_type_var=True,
                                )
                            else:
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
                nxt_perm = perm_tbl.copy()
                for pa_var in prereq_acquired:
                    if pa_var not in nxt_open:
                        nxt_open.append(pa_var)
                    if pa_var not in nxt_perm._perms:
                        nxt_perm = nxt_perm.acquire(pa_var)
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
                                        step_cost=round(math.log(max(2, len(self._linear_releasers) + 1)), 6),
                                        is_prerequisite=True,
                                    )
                                )
                                nxt_open.remove(rv)
                                if rv not in nxt_released:
                                    nxt_released.append(rv)
                                nxt_borrow_map.pop(rv, None)
                                if rv in nxt_perm._children:
                                    nxt_perm = nxt_perm.join_shared(rv)
                                elif rv in nxt_perm._perms:
                                    rel_c = nxt_perm.release(rv)
                                    if rel_c is not None:
                                        nxt_perm = rel_c
                                step_prereqs += 1
                                prereq_cost_sum += round(math.log(max(2, len(self._linear_releasers) + 1)), 6)
                    if linear_err is None and released_in_step:
                        for rel_v in sorted(released_in_step):
                            if rel_v in nxt_perm._children:
                                nxt_perm = nxt_perm.join_shared(rel_v)
                            elif rel_v in nxt_perm._perms:
                                if not nxt_perm.can_release(rel_v):
                                    linear_err = f"{term.id}:{cm.morphism_id}:release_blocked_by_active_borrow({rel_v})"
                                    break
                                rel_p = nxt_perm.release(rel_v)
                                if rel_p is None:
                                    linear_err = f"{term.id}:{cm.morphism_id}:release_blocked_by_active_borrow({rel_v})"
                                    break
                                nxt_perm = rel_p
                    if linear_err is None:
                        # Boyland fractional permissions (q in (0, 1]) check for exclusive mutable & shared borrows
                        mut_borrowed_owners: Set[str] = set()
                        shared_or_rel_owners: Set[str] = set()
                        for ip_name, wired_v in final_wiring.items():
                            ip_obj = raw_dom.get(ip_name)
                            if ip_obj is None:
                                continue
                            ip_sig = ObjectSignature.from_slot(ip_obj, mod)
                            owners_here = set(nxt_borrow_map.get(wired_v, ()))
                            if wired_v in open_res_tup or wired_v in prereq_acquired:
                                owners_here.add(wired_v)
                            if ip_sig.resource_mode == "borrow_mut":
                                for own_v in owners_here:
                                    if own_v in mut_borrowed_owners or own_v in shared_or_rel_owners or own_v in released_in_step:
                                        linear_err = f"{term.id}:{cm.morphism_id}:aliasing_exclusive_borrow_conflict({own_v})"
                                        break
                                    if own_v in nxt_perm._perms and not nxt_perm.can_mut_borrow(own_v):
                                        linear_err = f"{term.id}:{cm.morphism_id}:exclusive_borrow_blocked_by_shared_ref({own_v})"
                                        break
                                    mut_borrowed_owners.add(own_v)
                                step_borrow_owners.update(owners_here)
                            elif ip_sig.resource_mode == "borrow":
                                if owners_here & mut_borrowed_owners:
                                    conflict_v = next(iter(owners_here & mut_borrowed_owners))
                                    linear_err = f"{term.id}:{cm.morphism_id}:aliasing_exclusive_borrow_conflict({conflict_v})"
                                    break
                                if wired_v in released_in_step or (owners_here & released_in_step):
                                    linear_err = f"{term.id}:{cm.morphism_id}:aliasing_release_and_borrow({wired_v})"
                                    break
                                for own_v in owners_here:
                                    if own_v in nxt_perm._perms and not nxt_perm.can_read_borrow(own_v):
                                        linear_err = f"{term.id}:{cm.morphism_id}:borrow_without_permission({own_v})"
                                        break
                                if linear_err is not None:
                                    break
                                shared_or_rel_owners.update(owners_here)
                                step_borrow_owners.update(owners_here)
                            elif ip_sig.resource_mode == "value" and released_in_step:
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
                            ae_idempotent = bool(get_attr(ae, "idempotent", False))
                            if source_mode == "formal_syntax" or not ae_idempotent:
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
                                        step_cost=round(math.log(1.0 + 1.0 / max(1, len(self._ambient_acquirers) + 1)), 6),
                                        is_prerequisite=True,
                                    )
                                )
                                nxt_ambient.add(cap)
                                step_prereqs += 1
                                prereq_cost_sum += round(math.log(1.0 + 1.0 / max(1, len(self._ambient_acquirers) + 1)), 6)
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
                            primary_owner = next(
                                (o for o in sorted(step_borrow_owners) if o in nxt_perm._perms),
                                None,
                            )
                            if primary_owner is not None:
                                split_p = nxt_perm.split_shared(primary_owner, ov_name)
                                nxt_perm = split_p if split_p is not None else nxt_perm.acquire(ov_name)
                            else:
                                nxt_perm = nxt_perm.acquire(ov_name)
                        else:
                            nxt_borrow_map.pop(ov_name, None)
                            nxt_perm = nxt_perm.acquire(ov_name)
                    elif ov_sig.resource_mode == "borrow":
                        owners = sorted(step_borrow_owners | set(step_acquired))
                        if owners:
                            nxt_borrow_map[ov_name] = tuple(owners)
                    else:
                        nxt_borrow_map.pop(ov_name, None)
                if not cod_sigs_by_slot:
                    nxt_env[out_var] = out_sig

                introduce_combinator_scope(
                    morphism,
                    term,
                    nxt_env,
                    raw_dom=raw_dom,
                    aligned_params=cand_aligned_params if raw_dom is raw_dom_for_align else None,
                )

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
                # Row-polymorphic structural property propagation on identifier mutations
                if isinstance(raw_dom, dict) and isinstance(raw_cod, dict) and term.params and prim_name and out_var in nxt_env:
                    out_props = nxt_env[out_var].props_dict()
                    in_var_props: Dict[str, Any] = {}
                    for iw_slot, iw_var in final_wiring.items():
                        iw_obj = raw_dom.get(iw_slot)
                        if iw_obj is not None and derive_value_class(iw_obj) == "data":
                            iv_s = nxt_env.get(iw_var)
                            if iv_s is not None and iv_s.properties:
                                in_var_props = iv_s.props_dict()
                                break
                    prop_schema = getattr(self.lattice, "property_schema", None) or {}
                    superset_keys = {
                        pk for pk, pspec in prop_schema.items()
                        if getattr(pspec, "law", None) == "superset_of"
                    }
                    merged_props: Dict[str, Any] = {}
                    for pk, pv in in_var_props.items():
                        if pk in superset_keys or pk in out_props:
                            merged_props[pk] = pv
                    merged_props.update(out_props)
                    aligned_sm = cand_aligned_params if raw_dom is raw_dom_for_align else align_term_params_to_domain(term.params, raw_dom)
                    for ds_k, ds_obj in raw_dom.items():
                        ds_str = str(ds_k)
                        if derive_value_class(ds_obj) == "identifier":
                            target_prop = str(get_attr(ds_obj, "mutates_property", None) or "").strip().lower()
                            if target_prop:
                                pk_name = aligned_sm.get(ds_str)
                                pe = term.params.get(pk_name) if pk_name else term.params.get(ds_str)
                                if pe is not None and pe.provenance in PROMPT_PROVENANCES and isinstance(pe.value, str) and pe.value.strip():
                                    new_tok = pe.value.strip()
                                    cur_vals = [str(c) for c in (merged_props.get(target_prop) or ())]
                                    if new_tok not in cur_vals:
                                        cur_vals.append(new_tok)
                                    merged_props[target_prop] = tuple(cur_vals)
                    if merged_props:
                        nxt_env[out_var] = replace(
                            nxt_env[out_var],
                            properties=tuple(sorted(merged_props.items())),
                        )

                lens_get_step: Optional[DerivationStep] = None
                lens_set_step: Optional[DerivationStep] = None
                lens_main_out_var = out_var
                lens_owner_var: Optional[str] = None
                if lens_info is not None:
                    l_obj = lens_info["lens"]
                    lens_owner_var = lens_info["owner_var"]
                    l_owner_sig = lens_info["owner_sig"]
                    l_get_var = f"_lens_get_{len(nxt_steps) + 1}"
                    l_prop_arg = lens_info["prop_arg"]
                    lens_get_step = DerivationStep(
                        intent_term_id=term.id,
                        morphism=lens_info["getter_m"],
                        morphism_id=l_obj.getter_morphism_id,
                        is_coercion=False,
                        is_prerequisite=True,
                        domain_wiring={lens_info["getter_data_slot"]: lens_owner_var},
                        output_var=l_get_var,
                        codomain_sig=lens_info["getter_cod_sig"],
                        step_cost=round(self.mdl_coercion_weight * math.log(2.0), 6),
                        prereq_params={lens_info["getter_prop_slot"]: l_prop_arg},
                    )
                    nxt_env[l_get_var] = lens_info["getter_cod_sig"]
                    final_wiring[lens_info["target_slot"]] = l_get_var
                    out_car_l = str(getattr(out_sig, "carrier", "") or "").strip().lower()
                    if (
                        out_car_l not in VOID_CARRIERS
                        and self.lattice.is_subtype(out_sig.carrier, l_obj.value_carrier)
                    ):
                        lens_main_out_var = f"_lens_val_{len(nxt_steps) + 2}"
                        nxt_env[lens_main_out_var] = out_sig
                        lens_set_step = DerivationStep(
                            intent_term_id=term.id,
                            morphism=lens_info["setter_m"],
                            morphism_id=l_obj.setter_morphism_id,
                            is_coercion=False,
                            is_prerequisite=True,
                            domain_wiring={
                                lens_info["setter_owner_slot"]: lens_owner_var,
                                lens_info["setter_val_slot"]: lens_main_out_var,
                            },
                            output_var=out_var,
                            codomain_sig=l_owner_sig,
                            step_cost=round(self.mdl_coercion_weight * math.log(2.0), 6),
                            prereq_params={lens_info["setter_prop_slot"]: l_prop_arg},
                        )
                        nxt_env[out_var] = l_owner_sig
                        step_prereqs += 2
                        prereq_cost_sum += math.log(3.0)
                    else:
                        step_prereqs += 1
                        prereq_cost_sum += math.log(2.0)

                # Calibrated semantic negative log-likelihood + MDL coercion depth prior
                p_ret = max(1e-6, min(1.0, float(cm.score)))
                nll_ret = -math.log(p_ret)
                p_ch = float(choice_probs[cand_idx]) if choice_probs else 0.0
                step_sem_nll = nll_ret

                step_mdl = (
                    self.mdl_coercion_weight * (coercion_cost_sum + prereq_cost_sum)
                    + (self.mdl_coercion_weight * math.log(2.0) if fmap_container else 0.0)
                )
                total_step_cost = step_sem_nll + step_mdl

                if pre_lin_rel_steps:
                    nxt_steps.extend(pre_lin_rel_steps)
                if amb_acq_steps:
                    nxt_steps.extend(amb_acq_steps)
                if lens_get_step is not None:
                    nxt_steps.append(lens_get_step)
                if not skip_main_void_acquire:
                    nxt_steps.append(
                        DerivationStep(
                            intent_term_id=term.id,
                            morphism=morphism,
                            morphism_id=cm.morphism_id,
                            is_coercion=False,
                            domain_wiring=final_wiring,
                            output_var=lens_main_out_var,
                            codomain_sig=out_sig,
                            step_cost=round(total_step_cost, 6),
                            output_vars=dict(step_output_vars),
                            fmap_container=fmap_container,
                            fmap_slot=fmap_slot,
                            synthesized_holes=dict(synthesized_holes),
                        )
                    )
                if lens_set_step is not None:
                    nxt_steps.append(lens_set_step)

                wired_sources = set(final_wiring.values()) | set(base_wiring.values())
                if lens_owner_var:
                    wired_sources.add(lens_owner_var)
                is_independent_source = (
                    not any(
                        str(k) in final_wiring
                        for k, sv in (get_attr(morphism, "domain", {}) or {}).items()
                        if derive_value_class(sv) == "data" and bool(get_attr(sv, "required", True))
                    )
                    and (
                        bool(bound_egress_vals)
                        or any(
                            derive_value_class(sv) == "external_asset"
                            for sv in (get_attr(morphism, "domain", {}) or {}).values()
                        )
                        or any(
                            str(get_attr(sv, "resource_mode", "") or "").strip().lower() == "acquire"
                            for sv in (get_attr(morphism, "codomain", {}) or {}).values()
                        )
                    )
                )
                closes_open_resource = (
                    len(nxt_open) < len(open_res_tup)
                    or len(nxt_ambient_tup) < len(ambient_tup)
                )
                connects_explicit = (
                    (not avail_explicit)
                    or any(v in wired_sources for v in avail_explicit)
                    or bool(raw_ambient)
                    or is_independent_source
                    or closes_open_resource
                )
                drops_params_here = (
                    source_mode == "slm_compiled"
                    and bool(prompt_cfg_params)
                    and prompt_bound_count == 0
                    and len(nxt_open) >= len(open_res_tup)
                    and len(nxt_ambient_tup) >= len(ambient_tup)
                )
                if (
                    source_mode == "slm_compiled"
                    and drops_params_here
                    and cm.morphism_id in executed_explicit_mids
                ):
                    uncomposable_notes.append(f"{term.id}:{cm.morphism_id}:duplicate_morphism_with_dropped_params")
                    continue
                step_dropped = len(prompt_cfg_params) if drops_params_here else 0
                if step_dropped > 0 and not (avail_explicit and set(avail_explicit).issubset(wired_sources)):
                    drop_pen = compute_dropped_param_mdl_penalty(step_dropped, self._universe_size)
                    step_mdl = round(step_mdl + drop_pen, 6)
                    total_step_cost = round(total_step_cost + drop_pen, 6)
                is_exact_dup = (
                    source_mode == "slm_compiled"
                    and _is_redundant_duplicate_step(
                        steps_tup,
                        cm.morphism_id,
                        final_wiring,
                        cand_aligned_params,
                        morphism,
                        t_by_id_block,
                    )
                )
                feasible_transitions.append(
                    {
                        "morphism_id": cm.morphism_id,
                        "module": mod,
                        "p_ch": p_ch,
                        "prompt_bound_count": prompt_bound_count,
                        "step_dropped": step_dropped,
                        "is_exact_duplicate": is_exact_dup,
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
                        "nxt_perm_tbl": nxt_perm,
                        "nxt_ambient_tup": nxt_ambient_tup,
                        "nxt_written_sinks": tuple(nxt_written_sinks),
                        "nxt_steps": tuple(nxt_steps),
                    }
                )

            if not feasible_transitions:
                continue

            # Preserve UNDER_SPECIFIED when the strictly top-ranked candidate matching
            # `term.module_hint` wired all inputs cleanly and only lacked required params;
            # never silently fall back to a lower-scoring cross-module substitute.
            if (
                hint_mod_l
                and source_mode == "slm_compiled"
                and hint_under_spec_score is not None
                and hint_under_spec_score > max_other_mod_score
            ):
                same_mod_trs = [
                    tr for tr in feasible_transitions
                    if str(tr.get("module", "") or "").strip().lower() == hint_mod_l
                ]
                if not same_mod_trs:
                    # Pruned cross-module fallback must not suppress the hinted candidate's UNDER_SPECIFIED.
                    step_passed_config[step_idx] = False
                    continue
                feasible_transitions = same_mod_trs

            # Dataflow connectivity pruning & lexicographic prompt-parameter conservation
            filtered = feasible_transitions
            if source_mode == "slm_compiled" and avail_explicit:
                connected = [tr for tr in filtered if tr["connects_explicit"]]
                if connected:
                    for tr in filtered:
                        if not tr["connects_explicit"]:
                            uncomposable_notes.append(f"{term.id}:{tr['morphism_id']}:disconnected_dataflow")
                    filtered = connected
            if source_mode == "slm_compiled" and any(not tr.get("is_exact_duplicate", False) for tr in filtered):
                filtered = [tr for tr in filtered if not tr.get("is_exact_duplicate", False)]

            feas_p_ch_max = max((float(tr.get("p_ch", 0.0)) for tr in filtered), default=0.0)
            if len(filtered) > 1 and feas_p_ch_max > 0.0 and self.choice_scorer_weight > 0.0:
                n_feas_here = len(filtered)
                for tr in filtered:
                    p_ch_v = float(tr.get("p_ch", 0.0))
                    ch_pen = compute_choice_prior_penalty(
                        p_ch_v, feas_p_ch_max, n_feas_here, self.choice_scorer_weight
                    )
                    if ch_pen > 0.0:
                        # Within-universe disambiguation prior: entropy-bounded by log(max(2, n_feasible)).
                        tr["step_mdl"] = round(tr["step_mdl"] + ch_pen, 6)
                        tr["total_step_cost"] = round(tr["total_step_cost"] + ch_pen, 6)

            for tr in filtered:
                step_advanced[step_idx] = True
                expanded_trs = [tr]
                if source_mode != "formal_syntax" and (step_idx == n_terms - 1 or tr["step_dropped"] > 0):
                    expanded_trs.extend(
                        self._expand_binary_composition_transitions(
                            tr,
                            term,
                            relevant_context_vars,
                            t_by_id_block,
                            allowed_modules,
                        )
                    )
                for eff_tr in expanded_trs:
                    seq += 1
                    heapq.heappush(
                        pq,
                        (
                            cur_t2 + eff_tr["step_tier2"],
                            cur_dropped + eff_tr["step_dropped"],
                            cur_prereq + eff_tr["step_prereqs"],
                            cur_cost + eff_tr["total_step_cost"],
                            step_idx + 1,
                            seq,
                            cur_sem_nll + eff_tr["step_sem_nll"],
                            cur_mdl + eff_tr["step_mdl"],
                            eff_tr["nxt_env"],
                            eff_tr["nxt_open"],
                            eff_tr["nxt_released"],
                            eff_tr["nxt_borrow_map"],
                            eff_tr["nxt_perm_tbl"],
                            eff_tr["nxt_ambient_tup"],
                            eff_tr["nxt_written_sinks"],
                            eff_tr["nxt_steps"],
                        ),
                    )

        if not raw_complete_derivations:
            blocking_missing: Set[str] = set(missing_asset_slots)
            for s_idx, slots in step_missing_assets.items():
                if not step_advanced.get(s_idx, False) and not step_passed_assets.get(s_idx, False):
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

            blocking_gaps: List[ProtocolBridgeGap] = []
            for g_list in step_bridge_gaps.values():
                blocking_gaps.extend(g_list)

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
                    protocol_bridge_gaps=tuple(blocking_gaps) if chosen_kind == "UNDER_SPECIFIED" else (),
                )

            return DerivationResult(
                ok=False,
                chosen_derivation=None,
                refusal_kind="UNCOMPOSABLE_TYPES",
                reason="; ".join(dict.fromkeys(uncomposable_notes)) or "No type-valid compositional derivation found.",
                protocol_bridge_gaps=tuple(blocking_gaps),
            )

        best_by_ops: Dict[Tuple[str, ...], CandidateDerivation] = {}
        for deriv in raw_complete_derivations:
            op_key = tuple(s.morphism_id for s in deriv.steps if not s.is_coercion and not s.is_prerequisite)
            prev = best_by_ops.get(op_key)
            if prev is None or (
                self._derivation_energy(deriv),
                deriv.tier2_count,
                deriv.unused_context_count,
                deriv.dropped_param_count,
                deriv.prerequisite_count,
                deriv.total_cost,
                len(deriv.steps),
            ) < (
                self._derivation_energy(prev),
                prev.tier2_count,
                prev.unused_context_count,
                prev.dropped_param_count,
                prev.prerequisite_count,
                prev.total_cost,
                len(prev.steps),
            ):
                best_by_ops[op_key] = deriv

        all_sorted = sorted(
            best_by_ops.values(),
            key=lambda p: (
                self._derivation_energy(p),
                p.tier2_count,
                p.unused_context_count,
                p.dropped_param_count,
                p.prerequisite_count,
                len(p.steps),
                tuple(s.morphism_id for s in p.steps),
            ),
        )
        top_all_key = (
            all_sorted[0].tier2_count,
            all_sorted[0].unused_context_count,
            all_sorted[0].dropped_param_count,
            all_sorted[0].prerequisite_count,
        )
        pareto_lower_drop = sorted(
            [
                p
                for p in all_sorted
                if p.tier2_count == top_all_key[0] and p.dropped_param_count < top_all_key[2]
            ],
            key=lambda p: (
                p.dropped_param_count,
                self._derivation_energy(p),
                p.unused_context_count,
                p.prerequisite_count,
                len(p.steps),
                tuple(s.morphism_id for s in p.steps),
            ),
        )
        if pareto_lower_drop:
            chosen_beam: List[CandidateDerivation] = []
            seen_beam_ids: Set[int] = set()
            win_cap = max(2, max_derivations // 2)
            for p in all_sorted:
                if (p.tier2_count, p.unused_context_count, p.dropped_param_count, p.prerequisite_count) == top_all_key:
                    chosen_beam.append(p)
                    seen_beam_ids.add(id(p))
                    if len(chosen_beam) >= win_cap:
                        break
            for p in pareto_lower_drop:
                if len(chosen_beam) >= max_derivations:
                    break
                if id(p) not in seen_beam_ids:
                    chosen_beam.append(p)
                    seen_beam_ids.add(id(p))
            for p in all_sorted:
                if len(chosen_beam) >= max_derivations:
                    break
                if id(p) not in seen_beam_ids:
                    chosen_beam.append(p)
                    seen_beam_ids.add(id(p))
            non_equiv = chosen_beam
            non_equiv.sort(
                key=lambda p: (
                    self._derivation_energy(p),
                    p.tier2_count,
                    p.unused_context_count,
                    p.dropped_param_count,
                    p.prerequisite_count,
                    len(p.steps),
                    tuple(s.morphism_id for s in p.steps),
                )
            )
        else:
            non_equiv = all_sorted[:max_derivations]

        # Whole-DAG HM + Row-Polymorphic constraint filter: prune winning-tier derivations
        # violating declarative `row_delta` constraints when at least one derivation satisfies them.
        if len(non_equiv) >= 2:
            row_valid = [
                p for p in non_equiv if self._verify_derivation_row_constraints(p)[0]
            ]
            if row_valid and len(row_valid) < len(non_equiv):
                non_equiv = row_valid

        temp = max(self.ambiguity_temperature, 1e-6)
        energies = [self._derivation_energy(p) for p in non_equiv]
        sem_energies = [float(p.semantic_nll) for p in non_equiv]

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
                e_h0 = sum(pos_h0)

        c_min_sem = min(sem_energies + ([e_h0] if h0_active else []))
        sem_weights = [math.exp(-max(0.0, e - c_min_sem) / temp) for e in sem_energies]
        h0_weight = math.exp(-max(0.0, e_h0 - c_min_sem) / temp) if h0_active else 0.0
        z_part = (sum(sem_weights) + h0_weight) or 1.0
        p_h0 = (h0_weight / z_part) if h0_active else 0.0

        # Renormalize within winning candidates for ambiguity entropy
        c_min = min(energies)
        weights = [math.exp(-max(0.0, e - c_min) / temp) for e in energies]
        z_cand = sum(weights) or 1.0
        cand_probs = [w / z_cand for w in weights]
        probs = [cp * (1.0 - p_h0) for cp in cand_probs]
        k_derivs = len(non_equiv)
        entropy = -sum(pr * math.log(max(pr, 1e-15)) for pr in cand_probs)
        h_norm = (entropy / math.log(k_derivs)) if k_derivs >= 2 else 0.0
        margin = (cand_probs[0] - cand_probs[1]) if k_derivs >= 2 else 1.0

        calibrated: Tuple[CandidateDerivation, ...] = tuple(
            replace(
                p,
                posterior_prob=round(probs[idx], 6),
                h0_posterior_prob=round(p_h0, 6),
            )
            for idx, p in enumerate(non_equiv)
        )

        if h0_active and non_equiv[0].semantic_nll > e_h0:
            return DerivationResult(
                ok=False,
                chosen_derivation=None,
                candidates=calibrated,
                refusal_kind="OUT_OF_UNIVERSE",
                reason=(
                    f"OUT_OF_UNIVERSE: H_0 reject option dominates best derivation "
                    f"(sem_nll={non_equiv[0].semantic_nll:.3f} > E_H0={e_h0:.3f}, P_H0={p_h0:.3f})"
                ),
                normalized_entropy=round(h_norm, 6),
                margin=round(margin, 6),
            )

        info_bits: Optional[float] = None
        if (
            self._explicit_entropy_threshold is not None
            and self._explicit_margin_threshold is not None
        ):
            is_ambiguous = bool(
                k_derivs >= 2
                and h_norm >= self._explicit_entropy_threshold
                and margin <= self._explicit_margin_threshold
            )
        elif k_derivs >= 2:
            amb_flag, _glob_def, info_bits = is_posterior_information_ambiguous(
                cand_probs, alpha=self._conformal_alpha
            )
            is_ambiguous = bool(amb_flag)
        else:
            is_ambiguous = False
        if is_ambiguous:
            # Semantic equivalence quotienting: if winning-tier candidates all belong to a
            # single equivalence class (same deliverable carrier/typestate, module intent, step
            # count, egress paths, and effect row), select the canonical min-MDL representative
            # rather than refusing with AMBIGUITY.
            def _template_callable_head(morph: Any, fallback_mid: str) -> str:
                tmpl = str(get_attr(morph, "code_template", "") or "").strip() if morph is not None else ""
                if "(" not in tmpl:
                    return fallback_mid
                head = tmpl.split("(", 1)[0].strip()
                if "=" in head:
                    lhs_rhs = head.rsplit("=", 1)
                    if "==" not in head:
                        head = lhs_rhs[-1].strip()
                # Replace `{ident}` placeholders with canonical `$recv` without regexes.
                out_parts: List[str] = []
                i_h = 0
                n_h = len(head)
                while i_h < n_h:
                    if head[i_h] == "{":
                        j_h = head.find("}", i_h + 1)
                        if j_h != -1 and head[i_h + 1 : j_h].isidentifier():
                            out_parts.append("$recv")
                            i_h = j_h + 1
                            continue
                    out_parts.append(head[i_h])
                    i_h += 1
                head = "".join(out_parts)
                return head or fallback_mid

            def _equiv_class_key(cand_d: CandidateDerivation) -> Tuple[Any, ...]:
                non_c = [st for st in cand_d.steps if not st.is_coercion and not st.is_prerequisite]
                deliv = cand_d.steps[-1] if cand_d.steps else None
                deliv_car = str(getattr(deliv.codomain_sig, "carrier", "") or "").lower() if deliv else ""
                deliv_ts = str(getattr(deliv.codomain_sig, "typestate", "") or "").lower() if deliv else ""
                mods_sig = tuple(
                    sorted(
                        {
                            str(get_attr(st.morphism, "module_name", "") or "").strip().lower()
                            for st in non_c
                            if st.morphism is not None
                        }
                    )
                )
                call_heads = tuple(_template_callable_head(st.morphism, st.morphism_id) for st in non_c)
                wiring_sig = tuple(
                    tuple(sorted((str(wk), str(wv)) for wk, wv in (st.domain_wiring or {}).items()))
                    for st in non_c
                )
                eff_sig = tuple(sorted(cand_d.effect_rows))
                return (
                    deliv_car,
                    deliv_ts,
                    mods_sig,
                    call_heads,
                    wiring_sig,
                    len(non_c),
                    cand_d.dropped_param_count,
                    cand_d.unused_context_count,
                    eff_sig,
                )

            top_eq_keys = {_equiv_class_key(c) for c in calibrated if c.posterior_prob >= 1e-3}
            if len(top_eq_keys) <= 1 and len(calibrated) >= 2:
                return DerivationResult(
                    ok=True,
                    chosen_derivation=calibrated[0],
                    candidates=calibrated,
                    normalized_entropy=round(h_norm, 6),
                    margin=round(margin, 6),
                )
            # Information-theoretic prompt-parameter coverage tie-breaker across winning-tier derivations
            competing = [c for c in calibrated if c.posterior_prob >= 1e-3]
            if len(competing) >= 2:
                _term_lookup = {t.id: t for t in (terms or ())}

                def _bound_prompt_count(cd: CandidateDerivation) -> int:
                    total = 0
                    for st_c in (cd.steps or ()):
                        t_c = _term_lookup.get(st_c.intent_term_id)
                        m_c = st_c.morphism
                        if t_c is None or m_c is None:
                            continue
                        dom_c = get_attr(m_c, "domain", None) or {}
                        if not isinstance(dom_c, dict):
                            continue
                        for pk_c, pv_c in (getattr(t_c, "params", None) or {}).items():
                            if pv_c is None or pv_c.value is None or pv_c.provenance not in PROMPT_PROVENANCES:
                                continue
                            if pk_c in dom_c:
                                total += 1
                    return total

                cov_scored = sorted(
                    (
                        (int(c.dropped_param_count), -_bound_prompt_count(c), c)
                        for c in competing
                    ),
                    key=lambda row: (row[0], row[1]),
                )
                if (cov_scored[0][0], cov_scored[0][1]) < (cov_scored[1][0], cov_scored[1][1]):
                    return DerivationResult(
                        ok=True,
                        chosen_derivation=cov_scored[0][2],
                        candidates=calibrated,
                        normalized_entropy=round(h_norm, 6),
                        margin=round(margin, 6),
                    )
                # Occam / MDL parsimony tie-breaker: only across same-domain, same-deliverable,
                # same-step-count variants (never resolves genuine cross-library ambiguity).
                top_cov = [
                    cd_t
                    for d_t, nb_t, cd_t in cov_scored
                    if (d_t, nb_t) == (cov_scored[0][0], cov_scored[0][1])
                ]
                if len(top_cov) >= 2:
                    # Evaluate structural homogeneity across the winning-mass subset so a
                    # low-probability tail outlier cannot disable same-domain Occam parsimony.
                    _p0 = float(top_cov[0].posterior_prob)
                    win_mass = [cd_w for cd_w in top_cov if float(cd_w.posterior_prob) >= 0.5 * _p0]
                    if len(win_mass) < 2:
                        win_mass = top_cov

                    def _same_struct_sig(cd_s: CandidateDerivation) -> Tuple[Any, ...]:
                        non_cs = [st_s for st_s in cd_s.steps if not st_s.is_coercion and not st_s.is_prerequisite]
                        deliv_s = cd_s.steps[-1] if cd_s.steps else None
                        deliv_c = str(getattr(deliv_s.codomain_sig, "carrier", "") or "").lower() if deliv_s else ""
                        mods_s = tuple(
                            sorted(
                                {
                                    str(get_attr(st_s.morphism, "module_name", "") or "").strip().lower()
                                    for st_s in non_cs
                                    if st_s.morphism is not None
                                }
                            )
                        )
                        return (len(non_cs), deliv_c, mods_s)

                    if len({_same_struct_sig(cd_x) for cd_x in win_mass}) == 1:
                        def _unused_and_total_slots(cd_u: CandidateDerivation) -> Tuple[int, int]:
                            unused = 0
                            total_ar = 0
                            for st_u in (cd_u.steps or ()):
                                if st_u.is_coercion or st_u.is_prerequisite or st_u.morphism is None:
                                    continue
                                dom_u = get_attr(st_u.morphism, "domain", None) or {}
                                if not isinstance(dom_u, dict):
                                    continue
                                total_ar += len(dom_u)
                                wired_u = set((st_u.domain_wiring or {}).keys())
                                t_u = _term_lookup.get(st_u.intent_term_id)
                                p_u = (getattr(t_u, "params", None) or {}) if t_u is not None else {}
                                bound_u = {
                                    pk_u
                                    for pk_u, pv_u in p_u.items()
                                    if pv_u is not None and pv_u.value is not None and pv_u.provenance in PROMPT_PROVENANCES
                                }
                                for sk_u in dom_u:
                                    if sk_u not in wired_u and sk_u not in bound_u:
                                        unused += 1
                            return (unused, total_ar)

                        pars = sorted(
                            (_unused_and_total_slots(cd_p) + (cd_p,) for cd_p in win_mass),
                            key=lambda row: (row[0], row[1]),
                        )
                        if (pars[0][0], pars[0][1]) < (pars[1][0], pars[1][1]):
                            return DerivationResult(
                                ok=True,
                                chosen_derivation=pars[0][2],
                                candidates=calibrated,
                                normalized_entropy=round(h_norm, 6),
                                margin=round(margin, 6),
                            )
            info_txt = f", I_top2={info_bits:.4f} bits" if info_bits is not None else ""
            clar_qs = tuple(
                q.to_dict() if hasattr(q, "to_dict") else dict(q)
                for q in compute_distinguishing_questions(calibrated[:2])
            )
            return DerivationResult(
                ok=False,
                chosen_derivation=None,
                candidates=calibrated,
                refusal_kind="AMBIGUITY",
                reason=(
                    f"AMBIGUITY: indecisive posterior across {k_derivs} winning-tier derivations "
                    f"(H_norm={h_norm:.3f}, margin={margin:.3f}{info_txt})"
                ),
                normalized_entropy=round(h_norm, 6),
                margin=round(margin, 6),
                clarification_questions=clar_qs,
            )

        return DerivationResult(
            ok=True,
            chosen_derivation=calibrated[0],
            candidates=calibrated,
            normalized_entropy=round(h_norm, 6),
            margin=round(margin, 6),
        )

    def _verify_derivation_row_constraints(
        self,
        cand_d: CandidateDerivation,
    ) -> Tuple[bool, List[str]]:
        """Validate declarative `row_delta` / property-schema / required-field constraints across a full derivation DAG."""
        solver = ConstraintSolver(max_iterations=8)
        has_row_rule = False
        for st in (getattr(cand_d, "steps", None) or ()):
            morph = getattr(st, "morphism", None)
            if morph is None:
                continue
            out_var = str(getattr(st, "output_var", "") or "").strip()
            wiring = getattr(st, "domain_wiring", None) or {}
            src_var = str(next(iter(wiring.values()), "") or "").strip()
            cod_sig = getattr(st, "codomain_sig", None)
            cod_props = dict(getattr(cod_sig, "properties", None) or ()) if cod_sig is not None else {}
            row_closed = bool(cod_props.get("row_closed") is True)
            if out_var:
                for schema_key in ("columns", "fields", "keys"):
                    raw_fields = cod_props.get(schema_key)
                    if isinstance(raw_fields, dict) and raw_fields:
                        cols_map = {str(k): str(v or "any") for k, v in raw_fields.items() if str(k).strip()}
                        solver.seed_row(out_var, RowType(fields=cols_map, row_var=None if row_closed else f"rho_{out_var}"))
                        has_row_rule = True
                        break
                    if isinstance(raw_fields, (list, tuple)) and raw_fields:
                        cols_map = {str(c): "any" for c in raw_fields if str(c).strip()}
                        solver.seed_row(out_var, RowType(fields=cols_map, row_var=None if row_closed else f"rho_{out_var}"))
                        has_row_rule = True
                        break
            for rule in (get_attr(morph, "propagation_rules", ()) or ()):
                rd = get_attr(rule, "row_delta", None)
                if isinstance(rd, dict) and src_var and out_var:
                    add_m = rd.get("add") if isinstance(rd.get("add"), dict) else None
                    drop_s = rd.get("drop") if isinstance(rd.get("drop"), (list, tuple)) else None
                    ren_m = rd.get("rename") if isinstance(rd.get("rename"), dict) else None
                    union_slot = str(rd.get("union_slot") or "").strip()
                    union_var = str(wiring.get(union_slot, "") or "").strip() if union_slot else None
                    solver.add_row_delta(
                        src_var,
                        out_var,
                        add=add_m,
                        drop=drop_s,
                        rename=ren_m,
                        union_var=union_var or None,
                    )
                    has_row_rule = True
                req_f = get_attr(rule, "required_fields", None)
                if isinstance(req_f, (list, tuple)) and req_f and src_var:
                    exp_t = get_attr(rule, "required_field_types", None)
                    solver.add_row_requirement(
                        src_var,
                        [str(x) for x in req_f if str(x).strip()],
                        expected_types=exp_t if isinstance(exp_t, dict) else None,
                    )
                    has_row_rule = True
        if not has_row_rule:
            return True, []
        ok_r, _uenv, _rows, errs_r = solver.solve(self.lattice)
        return bool(ok_r), list(errs_r)

    def find_property_lens(self, carrier_head: str, property_name: str) -> Optional[PropertyLensMacro]:
        """Return a manifest-declared polymorphic `(getter, setter)` lens macro if available."""
        key = (str(carrier_head or "").strip().lower(), str(property_name or "").strip().lower())
        return self._property_lens_map.get(key)

    def derive(
        self,
        program: ProgramTerm,
        candidates_by_term: Dict[str, List[CandidateMatch]],
        max_derivations: Optional[int] = None,
        max_expansions: Optional[int] = None,
        *,
        allowed_modules: Optional[Set[str]] = None,
        h0_thresholds: Optional[Dict[str, float]] = None,
        initial_env: Optional[Dict[str, ObjectSignature]] = None,
        allowed_effect_rows: Optional[Iterable[str]] = None,
    ) -> DerivationResult:
        if max_derivations is None or max_expansions is None:
            budget_mode = str(getattr(settings, "dynamic_budget_mode", "auto") or "auto").strip().lower()
            if budget_mode == "auto":
                dyn_beam, dyn_exp = compute_beam_budget(
                    candidates_by_term,
                    universe_size=self._universe_size,
                )
            else:
                dyn_beam, dyn_exp = 8, 400
            if max_derivations is None:
                max_derivations = dyn_beam
            if max_expansions is None:
                max_expansions = dyn_exp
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
                        properties=proto.properties,
                        property_polymorphic=proto.property_polymorphic,
                    )
                else:
                    seeded_env[k_s] = ObjectSignature(
                        carrier=c_s,
                        property_polymorphic=True,
                        is_type_var=(c_s.lower() == "any"),
                    )
        for fp in (program.function_params or ()):
            fp_s = str(fp).strip()
            if fp_s and fp_s not in seeded_env:
                if fp_s in (program.function_defaults or {}) and program.function_defaults[fp_s] is not None:
                    def_car = _literal_value_carrier(program.function_defaults[fp_s])
                else:
                    def_car = "any"
                proto = self.carrier_prototypes.get(parse_carrier(def_car).head)
                if proto is not None:
                    seeded_env[fp_s] = ObjectSignature(
                        carrier=def_car,
                        typestate=proto.typestate,
                        module=proto.module,
                        properties=proto.properties,
                        property_polymorphic=proto.property_polymorphic,
                    )
                else:
                    seeded_env[fp_s] = ObjectSignature(
                        carrier=def_car,
                        property_polymorphic=True,
                        is_type_var=(def_car == "any"),
                    )
        if initial_env:
            seeded_env.update(initial_env)
        self._active_ctx_size = max(1, len(seeded_env))
        if self._lambda_ctx_override is None:
            self.lambda_ctx = math.log(2.0 * (float(self._active_ctx_size) + 1.0))
        all_call_terms = [t for t in program.flatten_terms() if t.kind == "call"]
        self._last_milp_result = None
        active_cands_by_term: Dict[str, List[CandidateMatch]] = candidates_by_term
        if len(all_call_terms) >= 2:
            grounded_assets = tuple(
                str(v)
                for v in (program.grounded_assets() or {}).values()
                if v is not None and str(v).strip()
            )
            has_linear_res = False
            for _t_m in all_call_terms:
                for _cm_m in (candidates_by_term.get(_t_m.id) or ()):
                    _m_m = getattr(_cm_m, "morphism", None)
                    for _slots_m in (get_attr(_m_m, "domain", None) or {}, get_attr(_m_m, "codomain", None) or {}):
                        if isinstance(_slots_m, dict):
                            for _sv_m in _slots_m.values():
                                _rm_m = str(get_attr(_sv_m, "resource_mode", "value") or "value").strip().lower()
                                if _rm_m in ("acquire", "release"):
                                    has_linear_res = True
                                    break
                        if has_linear_res:
                            break
                    if has_linear_res:
                        break
                if has_linear_res:
                    break
            if grounded_assets or has_linear_res:
                try:
                    milp_res = self.solve_global_candidate_order_milp(
                        all_call_terms,
                        candidates_by_term,
                        required_assets=grounded_assets,
                        time_limit_s=0.15,
                    )
                    self._last_milp_result = milp_res
                    if getattr(milp_res, "ok", False) and getattr(milp_res, "selected_indices", None):
                        reordered: Dict[str, List[CandidateMatch]] = {
                            k: list(v) for k, v in candidates_by_term.items()
                        }
                        for _t_idx, _t_obj in enumerate(all_call_terms):
                            if _t_idx >= len(milp_res.selected_indices):
                                break
                            _c_sel = milp_res.selected_indices[_t_idx]
                            _lst = reordered.get(_t_obj.id)
                            if _c_sel is not None and _lst and 0 < int(_c_sel) < len(_lst):
                                _top_sc = float(getattr(_lst[0], "score", 0.0) or 0.0)
                                _sel_sc = float(getattr(_lst[int(_c_sel)], "score", 0.0) or 0.0)
                                # Only promote a much lower-scored candidate when grounded assets require covering
                                # or the rank-0 candidate lacks an acquire/release edge fix.
                                if grounded_assets or _sel_sc >= 0.5 * _top_sc:
                                    _picked = _lst.pop(int(_c_sel))
                                    _lst.insert(0, _picked)
                        active_cands_by_term = reordered
                except Exception:
                    self._last_milp_result = None
        ret_vars_tup = tuple(
            str(rv).strip()
            for rv in (getattr(program, "return_vars", None) or ())
            if str(rv).strip()
        )
        d_res = self._plan_block(
            program.terms,
            program.source_mode,
            active_cands_by_term,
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
            relevant_context_vars=tuple(seeded_env.keys()),
        )
        if not d_res.ok or not d_res.candidates:
            return d_res

        def _collect_steps_effect_rows(steps: Sequence[DerivationStep]) -> Tuple[str, ...]:
            acc: List[str] = []
            for st in steps:
                m_obj = st.morphism
                body_rows = _collect_steps_effect_rows(st.body_steps) if st.body_steps else ()
                else_rows = _collect_steps_effect_rows(st.else_steps) if st.else_steps else ()
                sub_rows = EffectRowAlgebra.compose(body_rows, else_rows)
                if m_obj is not None:
                    own_rows: List[str] = []
                    er_raw = get_attr(m_obj, "effect_rows", None)
                    if er_raw:
                        own_rows.extend(EffectRowAlgebra.normalize(er_raw))
                    mut_t = str(get_attr(m_obj, "mutation_type", "pure") or "pure").strip().lower()
                    eff_g_map = getattr(self.lattice, "effect_grades", None) or {}
                    eff_g = eff_g_map.get(mut_t)
                    if eff_g is not None and eff_g > EffectGrade.PURE:
                        own_rows.extend(EffectRowAlgebra.from_legacy_grade(eff_g))
                    handled_raw = get_attr(m_obj, "handled_effects", None)
                    if handled_raw:
                        acc.extend(EffectRowAlgebra.handle(sub_rows, handled_raw, own_rows))
                    else:
                        acc.extend(own_rows)
                        acc.extend(sub_rows)
                else:
                    acc.extend(sub_rows)
            return EffectRowAlgebra.compose(acc)

        def _collect_step_morphisms(steps: Sequence[DerivationStep]) -> List[Any]:
            out_m: List[Any] = []
            for st in steps:
                if st.morphism is not None:
                    out_m.append(st.morphism)
                if st.body_steps:
                    out_m.extend(_collect_step_morphisms(st.body_steps))
                if st.else_steps:
                    out_m.extend(_collect_step_morphisms(st.else_steps))
            return out_m

        def _compute_max_order(steps: Sequence[DerivationStep]) -> int:
            best = 0
            for st in steps:
                if st.codomain_sig is not None and getattr(st.codomain_sig, "carrier", None):
                    best = max(best, exponential_order(st.codomain_sig.carrier))
                if st.morphism is not None:
                    for side in ("domain", "codomain"):
                        s_map = get_attr(st.morphism, side, None) or {}
                        if isinstance(s_map, dict):
                            for sl in s_map.values():
                                c_str = str(get_attr(sl, "carrier", "") or "")
                                if c_str:
                                    best = max(best, exponential_order(c_str))
                if st.kind == "lambda":
                    best = max(best, 1)
                if st.body_steps:
                    best = max(best, _compute_max_order(st.body_steps))
                if st.else_steps:
                    best = max(best, _compute_max_order(st.else_steps))
            return best

        enriched: List[CandidateDerivation] = []
        eff_rejected_reasons: List[str] = []
        eff_allowed_norm = (
            EffectRowAlgebra.normalize(allowed_effect_rows) if allowed_effect_rows is not None else None
        )
        eff_policy: Optional[Any] = None
        if eff_allowed_norm is not None:
            try:
                from .effect_calculus import CANONICAL_EFFECT_KINDS, EffectAtom, EffectPolicy, EffectRow
            except (ImportError, ValueError):
                from effect_calculus import CANONICAL_EFFECT_KINDS, EffectAtom, EffectPolicy, EffectRow
            canon_low = {k.lower() for k in CANONICAL_EFFECT_KINDS}
            parsed_atoms = tuple(EffectAtom.parse(r) for r in eff_allowed_norm)
            if parsed_atoms and all(a.kind.lower() in canon_low for a in parsed_atoms):
                eff_policy = EffectPolicy(
                    allowed=EffectRow(atoms=parsed_atoms),
                    require_balanced_regions=False,
                )
        for cand in d_res.candidates:
            c_rows = _collect_steps_effect_rows(cand.steps)
            c_morphs = _collect_step_morphisms(cand.steps)
            c_morphs_by_id = {
                str(get_attr(m, "morphism_id", "") or ""): m
                for m in c_morphs
                if str(get_attr(m, "morphism_id", "") or "")
            }
            eff_ok, composed_row, eff_reasons = check_derivation_effects(
                cand.steps,
                c_morphs_by_id,
                effect_policy=eff_policy,
            )
            c_axes = (
                self.lattice.active_axis_names(c_morphs)
                if self.lattice is not None and hasattr(self.lattice, "active_axis_names")
                else ()
            )
            c_max_ord = _compute_max_order(cand.steps)
            if eff_allowed_norm is not None and (
                not eff_ok or not EffectRowAlgebra.entails_allowed(c_rows, eff_allowed_norm)
            ):
                if not eff_ok and eff_reasons:
                    eff_rejected_reasons.append(
                        f"effect_policy {list(eff_reasons)} exceed allowed {list(eff_allowed_norm)}"
                    )
                else:
                    disallowed = sorted(set(c_rows) - set(eff_allowed_norm))
                    eff_rejected_reasons.append(
                        f"effect_rows {disallowed} exceed allowed {list(eff_allowed_norm)}"
                    )
                continue
            enriched.append(
                replace(
                    cand,
                    effect_rows=c_rows,
                    composed_effect_row=composed_row,
                    active_axes=c_axes,
                    max_order=c_max_ord,
                )
            )

        if not enriched:
            return DerivationResult(
                ok=False,
                chosen_derivation=None,
                candidates=(),
                refusal_kind="EFFECT_ROW_VIOLATION",
                reason=eff_rejected_reasons[0] if eff_rejected_reasons else "Effect row policy violated",
            )
        return replace(
            d_res,
            chosen_derivation=enriched[0],
            candidates=tuple(enriched),
        )

    def solve_global_candidate_order_milp(
        self,
        terms: Sequence[IntentTerm],
        candidates_by_term: Dict[str, Sequence[Any]],
        *,
        required_assets: Sequence[str] = (),
        time_limit_s: float = 0.25,
    ) -> Any:
        """
        Solve a global 0-1 Integer Linear Program (`optimization.milp_planner`) over
        candidate selections per term enforcing carrier/coercion flow compatibility,
        prompt external-asset conservation, and acquire-release resource balance.
        """
        try:
            from .optimization.milp_planner import MILPCandidateOption, solve_milp_derivation
        except (ImportError, ValueError):
            from optimization.milp_planner import MILPCandidateOption, solve_milp_derivation

        call_terms = [t for t in terms if getattr(t, "kind", "call") == "call"]
        if not call_terms:
            return solve_milp_derivation([])

        opts_by_t: List[List[MILPCandidateOption]] = []
        raw_by_t: List[List[Any]] = []
        for t_idx, term in enumerate(call_terms):
            cands = list(candidates_by_term.get(term.id) or ())
            t_opts: List[MILPCandidateOption] = []
            for c_idx, cm in enumerate(cands):
                m_obj = getattr(cm, "morphism", None)
                mid_s = str(getattr(cm, "morphism_id", "") or get_attr(m_obj, "morphism_id", "") or "")
                mod_s = str(getattr(cm, "module", "") or get_attr(m_obj, "module_name", "") or "").strip().lower()
                sc_v = max(1e-6, min(1.0, float(getattr(cm, "score", 0.5) or 0.5)))
                cost_v = -math.log(sc_v)
                dom = get_attr(m_obj, "domain", None) or {}
                cod = get_attr(m_obj, "codomain", None) or {}
                acq_r: List[str] = []
                rel_r: List[str] = []
                cons_assets: List[str] = []
                if isinstance(dom, dict):
                    for sk, sv in dom.items():
                        vc = derive_value_class(sv)
                        rm = str(get_attr(sv, "resource_mode", "value") or "value").strip().lower()
                        ch = parse_carrier(str(get_attr(sv, "carrier", "any") or "any")).head.lower()
                        if rm == "release" and ch:
                            rel_r.append(ch)
                        if vc == "external_asset":
                            for a_val in required_assets:
                                if _is_external_asset_path_compatible(a_val, sv, self.lattice):
                                    cons_assets.append(str(a_val))
                if isinstance(cod, dict):
                    for _sk, sv in cod.items():
                        rm = str(get_attr(sv, "resource_mode", "value") or "value").strip().lower()
                        ch = parse_carrier(str(get_attr(sv, "carrier", "any") or "any")).head.lower()
                        if rm == "acquire" and ch:
                            acq_r.append(ch)
                t_opts.append(
                    MILPCandidateOption(
                        term_idx=t_idx,
                        cand_idx=c_idx,
                        morphism_id=mid_s,
                        cost=cost_v,
                        module_name=mod_s,
                        consumed_assets=tuple(dict.fromkeys(cons_assets)),
                        acquires_resources=tuple(acq_r),
                        releases_resources=tuple(rel_r),
                    )
                )
            opts_by_t.append(t_opts)
            raw_by_t.append(cands)

        compat_edges: Dict[Tuple[int, int, int, int], float] = {}
        req_edges: List[Tuple[int, int]] = []
        has_acq_term = any(bool(opt.acquires_resources) for t_opts in opts_by_t for opt in t_opts)
        has_rel_term = any(bool(opt.releases_resources) for t_opts in opts_by_t for opt in t_opts)
        for t1 in range(len(call_terms) - 1):
            t2 = t1 + 1
            term_inps = set(str(x).strip() for x in (getattr(call_terms[t2], "inputs", None) or ()) if str(x).strip())
            term_prev_outs = set(str(x).strip() for x in (getattr(call_terms[t1], "outputs", None) or ()) if str(x).strip()) | {call_terms[t1].id}
            # Linear destructors (`resource_mode="release"`) close an earlier acquired handle
            # rather than requiring flow directly from adjacent step t1.
            t2_top_is_releaser = bool(opts_by_t[t2] and opts_by_t[t2][0].releases_resources)
            if t2_top_is_releaser:
                continue
            if term_inps and (term_inps & term_prev_outs):
                req_edges.append((t1, t2))
                for c1, cm1 in enumerate(raw_by_t[t1]):
                    m1 = getattr(cm1, "morphism", None)
                    cod1 = get_attr(m1, "codomain", None) or {}
                    mod1 = str(get_attr(m1, "module_name", "") or "").strip().lower()
                    if not isinstance(cod1, dict) or not cod1:
                        continue
                    p1 = get_attr(m1, "primary_codomain_slot", None)
                    s1_obj = cod1.get(p1) if (p1 and p1 in cod1) else next(iter(cod1.values()))
                    sig1 = ObjectSignature.from_slot(s1_obj, mod1)
                    for c2, cm2 in enumerate(raw_by_t[t2]):
                        m2 = getattr(cm2, "morphism", None)
                        mod2 = str(get_attr(m2, "module_name", "") or "").strip().lower()
                        req_d2 = _required_data_slots(m2)
                        if not req_d2:
                            continue
                        for _sn2, s2_obj in req_d2:
                            sig2 = ObjectSignature.from_slot(s2_obj, mod2)
                            if signatures_unify(sig1, sig2, self.lattice):
                                compat_edges[(t1, c1, t2, c2)] = 0.0
                                break
                            cp = self.coercion_graph.find_coercion_path(sig1, sig2, max_hops=max(1, self.max_coercion_hops))
                            if cp is not None:
                                compat_edges[(t1, c1, t2, c2)] = float(self.mdl_coercion_weight * cp.total_cost)
                                break

        return solve_milp_derivation(
            opts_by_t,
            compatible_edges=compat_edges,
            required_edges=req_edges,
            required_assets=required_assets,
            enforce_resource_balance=(has_acq_term and has_rel_term),
            time_limit_s=time_limit_s,
        )


def check_derivation_effects(
    steps: Sequence[Any],
    morphisms_by_id: Dict[str, Any],
    *,
    effect_policy: Optional[Any] = None,
) -> Tuple[bool, Any, Tuple[str, ...]]:
    """
    Project every derivation step into a row-polymorphic `EffectRow` (binding domain
    slot regions through `domain_wiring`), compose via row union, and validate against
    `effect_policy` when supplied.
    """
    try:
        from .effect_calculus import compose_effect_rows, project_morphism_effect_row
    except (ImportError, ValueError):
        from effect_calculus import compose_effect_rows, project_morphism_effect_row

    rows: List[Any] = []
    for st in steps or ():
        mid = str(getattr(st, "morphism_id", "") or "")
        morph = morphisms_by_id.get(mid)
        if morph is not None:
            wiring = getattr(st, "domain_wiring", None) or {}
            rows.append(project_morphism_effect_row(morph, bound_regions=dict(wiring)))
        for sub_attr in ("body_steps", "else_steps"):
            sub_steps = getattr(st, sub_attr, None) or ()
            if sub_steps:
                _ok_sub, sub_row, _sub_r = check_derivation_effects(
                    sub_steps, morphisms_by_id, effect_policy=None
                )
                rows.append(sub_row)
    composed = compose_effect_rows(rows)
    if effect_policy is None:
        return True, composed, ()
    ok, reasons = effect_policy.check(composed)
    return bool(ok), composed, tuple(reasons)


__all__ = [
    "DerivationStep",
    "CandidateDerivation",
    "ProtocolBridgeGap",
    "DerivationResult",
    "CategoricalPlanner",
    "check_derivation_effects",
]
