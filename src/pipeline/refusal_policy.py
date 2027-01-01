"""
src/pipeline/refusal_policy.py — Statistically derived refusal-precedence & escalation policy.

Replaces hardcoded small-universe cutoffs (e.g. `<= 32`) with exact finite-sample
split-conformal calibration support checks derived from `conformal_alpha`.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Set, Tuple

PRESERVABLE_J1_REFUSALS: Set[str] = {
    "UNAVAILABLE_DOMAIN",
    "MISSING_EXTERNAL_ASSET",
    "FORMAT_MISMATCH",
    "REFINEMENT_VIOLATION",
    "UNIT_MISMATCH",
    "UNCLOSED_RESOURCE",
    "UNBALANCED_LOOP_RESOURCES",
    "UNBALANCED_BRANCH_RESOURCES",
    "UNCLOSED_LAMBDA_RESOURCE",
    "LINEAR_CLOSURE_CAPTURE_VIOLATION",
    "EFFECT_ROW_VIOLATION",
}

CLOSED_J2_NON_ESCALATABLE_REFUSALS: Set[str] = PRESERVABLE_J1_REFUSALS | {
    "UNDER_SPECIFIED",
    "AMBIGUITY",
    "OUT_OF_UNIVERSE",
    "NO_MATCHING_OPERATION",
    "SECURITY_VIOLATION",
}


def retriever_has_conformal_support(retriever: Any, alpha: Optional[float] = None) -> bool:
    """Return True iff the retriever holds finite-sample split-conformal support."""
    if retriever is None:
        return False
    fn = getattr(retriever, "has_finite_sample_conformal_support", None)
    if callable(fn):
        try:
            return bool(fn(alpha=alpha))
        except TypeError:
            return bool(fn())
    return False


def should_override_under_specified_with_ood(
    *,
    max_rr_pre: float,
    tau_pre: float,
    tau_ent_upper_pre: float,
    prompt: str,
    top_steps_pre: Sequence[Any],
    pre_term_map: dict,
    can_entail_check: bool,
    verify_entailment_fn: Callable[..., Tuple[bool, str]],
    tau_low_pre: Optional[float] = None,
    has_conformal_support: bool = True,
    required_slot_coverage: Optional[float] = None,
    explicit_module_mentioned: bool = False,
    mean_step_retrieval_score: Optional[float] = None,
) -> bool:
    """
    Decide whether reranker/entailment evidence should override slot-level
    `UNDER_SPECIFIED` with `OUT_OF_UNIVERSE`.

    Regions:
      - Small-universe / non-conformal zero-coverage rule: when conformal support
        is absent and zero required non-data slots of the top candidate are grounded
        in the prompt (`required_slot_coverage == 0.0`), override to `OUT_OF_UNIVERSE`
        below `tau_pre`, and require operation-level entailment inside `[tau_pre, tau_up)`.
      - Below `tau_pre`:
        * Inside the lower conformal gray band `[tau_low_pre, tau_pre)`, defer to
          operation-level semantic entailment so vague in-domain queries keep
          `UNDER_SPECIFIED` while true OOD queries become `OUT_OF_UNIVERSE`.
        * Below `tau_low_pre` (or when no gray band is provided), override to
          `OUT_OF_UNIVERSE`.
      - At or above `tau_pre`:
        * Inside the upper ambiguity band `[tau_pre, tau_ent_upper_pre)` or when
          the retriever lacks finite-sample conformal support, run operation-level
          entailment; override to `OUT_OF_UNIVERSE` iff unentailed.
        * Otherwise preserve `UNDER_SPECIFIED`.
    """
    score = float(max_rr_pre)
    t_pre = float(tau_pre)
    t_up = float(tau_ent_upper_pre)
    zero_req_cov = required_slot_coverage is not None and float(required_slot_coverage) <= 0.0

    if not has_conformal_support and zero_req_cov:
        if score < t_pre:
            return True
        if score < t_up and can_entail_check and top_steps_pre:
            b_ok, _b_reason = verify_entailment_fn(
                prompt,
                top_steps_pre,
                term_by_id=pre_term_map,
                operation_only=True,
            )
            return not b_ok

    if score < t_pre:
        in_lower_gray = (
            bool(has_conformal_support)
            and tau_low_pre is not None
            and float(tau_low_pre) <= score < t_pre
        )
        if in_lower_gray and explicit_module_mentioned:
            return False
        if (
            in_lower_gray
            and len(top_steps_pre) >= 2
            and mean_step_retrieval_score is not None
            and float(mean_step_retrieval_score) >= t_pre
        ):
            return False
        if in_lower_gray and can_entail_check and top_steps_pre:
            b_ok, _b_reason = verify_entailment_fn(
                prompt,
                top_steps_pre,
                term_by_id=pre_term_map,
                operation_only=True,
            )
            if b_ok:
                return False
        return True

    if (score < t_up or not has_conformal_support) and can_entail_check and top_steps_pre:
        b_ok, _b_reason = verify_entailment_fn(
            prompt,
            top_steps_pre,
            term_by_id=pre_term_map,
            operation_only=True,
        )
        return not b_ok
    return False


def is_same_domain_compound_ambiguity(
    program: Any,
    deriv_res: Any,
    core_modules: Optional[Sequence[str]] = None,
) -> bool:
    """
    Detect combinatorial same-domain compound-clause ambiguity where a fully
    specified multi-step program inside a single non-core module explodes into
    many tied derivations with dropped compound-clause parameters.
    """
    if deriv_res is None or getattr(deriv_res, "refusal_kind", None) != "AMBIGUITY":
        return False
    if program is None or not hasattr(program, "flatten_terms"):
        return False
    call_terms = [t for t in program.flatten_terms() if getattr(t, "kind", "call") == "call"]
    if len(call_terms) < 6:
        return False
    candidates = list(getattr(deriv_res, "candidates", None) or ())
    if len(candidates) < 8:
        return False
    core_set = {str(m).strip().lower() for m in (core_modules or ()) if str(m).strip()}
    top_p = float(getattr(candidates[0], "posterior_prob", 0.0) or 0.0)
    win_mass = [
        cd for cd in candidates
        if float(getattr(cd, "posterior_prob", 0.0) or 0.0) >= 0.5 * top_p
    ]
    if len(win_mass) < 2:
        win_mass = candidates[: min(4, len(candidates))]
    shared_non_core: Optional[str] = None
    any_dropped = False
    for cd in win_mass:
        if int(getattr(cd, "dropped_param_count", 0) or 0) > 0:
            any_dropped = True
        non_core_mods = set()
        for st in (getattr(cd, "steps", None) or ()):
            if getattr(st, "is_coercion", False) or getattr(st, "is_prerequisite", False):
                continue
            m_obj = getattr(st, "morphism", None)
            if m_obj is None:
                continue
            mn = str(getattr(m_obj, "module_name", None) or (m_obj.get("module_name") if isinstance(m_obj, dict) else "") or "").strip().lower()
            if mn and mn not in core_set:
                non_core_mods.add(mn)
        if len(non_core_mods) != 1:
            return False
        only_mod = next(iter(non_core_mods))
        if shared_non_core is None:
            shared_non_core = only_mod
        elif shared_non_core != only_mod:
            return False
    if not shared_non_core or not any_dropped:
        return False
    grounded_param_count = 0
    for t in call_terms:
        t_params = getattr(t, "params", None) or {}
        if not isinstance(t_params, dict):
            continue
        for pa in t_params.values():
            if pa is None or getattr(pa, "value", None) is None:
                continue
            if getattr(pa, "provenance", None) == "prompt":
                grounded_param_count += 1
    return grounded_param_count >= 6


def can_escalate_j1_to_closed_j2(
    *,
    eligible_elaboration_fallback: bool,
    enable_bidirectional_elaboration: bool,
    has_llm: bool,
    generate_fn_present: bool,
    j1_entailment_incomplete: bool,
    j1_planner_capacity_exhausted: bool,
    j1_dropped_grounded_assets: bool,
    refusal_kind: Optional[str],
    synthesis_mode: str = "",
    same_domain_compound_ambiguity: bool = False,
) -> bool:
    """Determine whether a J1 failure may monotonically escalate to closed-universe J2."""
    s_mode = str(synthesis_mode or "").strip().lower()
    if s_mode in ("closed_verified", "judgment1_only"):
        return False
    blocked_refusals = (
        CLOSED_J2_NON_ESCALATABLE_REFUSALS - {"AMBIGUITY"}
        if same_domain_compound_ambiguity
        else CLOSED_J2_NON_ESCALATABLE_REFUSALS
    )
    return bool(
        not eligible_elaboration_fallback
        and enable_bidirectional_elaboration
        and has_llm
        and generate_fn_present
        and (j1_entailment_incomplete or j1_planner_capacity_exhausted or j1_dropped_grounded_assets)
        and (refusal_kind not in blocked_refusals)
    )


__all__ = [
    "CLOSED_J2_NON_ESCALATABLE_REFUSALS",
    "PRESERVABLE_J1_REFUSALS",
    "can_escalate_j1_to_closed_j2",
    "is_same_domain_compound_ambiguity",
    "retriever_has_conformal_support",
    "should_override_under_specified_with_ood",
]
