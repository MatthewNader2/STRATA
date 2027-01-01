"""
src/pipeline/repair_router.py — Surgical layer-targeted repair directive router.

Maps failure diagnostics directly to the owning pipeline layer so repair turns fix
only the broken stage instead of restarting the full synthesis pipeline unnecessarily.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

RepairTarget = Literal["layer0_decompose", "stage2_bind", "layer2_plan", "j2_hole", "stop"]

_TERMINAL_REFUSALS = {
    "UNAVAILABLE_DOMAIN",
    "SECURITY_VIOLATION",
    "FORMAT_MISMATCH",
    "MISSING_EXTERNAL_ASSET",
    "UNCLOSED_RESOURCE",
    "UNBALANCED_LOOP_RESOURCES",
    "UNBALANCED_BRANCH_RESOURCES",
    "UNCLOSED_LAMBDA_RESOURCE",
    "LINEAR_CLOSURE_CAPTURE_VIOLATION",
    "EFFECT_ROW_VIOLATION",
}


@dataclass(frozen=True)
class RepairDirective:
    """Structured routing decision identifying which layer should handle repair."""

    target: RepairTarget
    summary: str
    preserve_terms: bool = False
    preserve_candidates: bool = False


def route_repair_diagnostic(
    refusal_kind: Optional[str],
    stage_failed: Optional[str] = None,
    diagnostics: Sequence[str] = (),
    *,
    has_candidate_hits: bool = True,
) -> RepairDirective:
    """Route a refusal/diagnostic tuple to the narrowest owning synthesis layer."""
    rk = str(refusal_kind or "").strip().upper()
    st = str(stage_failed or "").strip().lower()
    diag_txt = " ".join(str(d) for d in (diagnostics or ())).lower()

    if rk in _TERMINAL_REFUSALS:
        return RepairDirective(target="stop", summary=f"Terminal refusal {rk}; do not retry.")

    if rk == "OUT_OF_UNIVERSE" and not has_candidate_hits:
        return RepairDirective(target="stop", summary="Zero in-universe candidates; halt.")

    if rk == "UNDER_SPECIFIED" and has_candidate_hits:
        return RepairDirective(
            target="stage2_bind",
            summary="Re-bind failing required slots in Stage 2 using evidence spans.",
            preserve_terms=True,
            preserve_candidates=True,
        )

    if rk in ("WITNESS_FAILED", "RETURN_TYPE_MISMATCH", "INVALID_KWARG", "RUNTIME_ERROR", "VERIFIER_FAILED") or st in (
        "witness",
        "elaboration",
    ):
        return RepairDirective(
            target="j2_hole",
            summary=f"Repair failing hole/implementation for {rk or st}.",
            preserve_terms=True,
            preserve_candidates=True,
        )

    if rk in ("UNCOMPOSABLE_TYPES", "UNBOUND_PORT"):
        if "disconnected_dataflow" in diag_txt or "uninstantiated_codomain_var" in diag_txt:
            return RepairDirective(
                target="layer2_plan",
                summary="Re-run Layer-2 DAG wiring/coercion constraint solving.",
                preserve_terms=True,
                preserve_candidates=True,
            )
        return RepairDirective(
            target="layer0_decompose",
            summary=f"Re-decompose terms to resolve {rk}.",
            preserve_terms=False,
            preserve_candidates=False,
        )

    if rk in ("ENTAILMENT_MISMATCH", "NO_MATCHING_OPERATION", "OUT_OF_UNIVERSE", "STRUCTURAL_DAG_INVALID"):
        return RepairDirective(
            target="layer0_decompose",
            summary=f"Re-decompose request with structured diff for {rk}.",
            preserve_terms=False,
            preserve_candidates=False,
        )

    return RepairDirective(
        target="layer0_decompose",
        summary=f"Fallback Layer-0 repair for {rk or 'UNKNOWN'}.",
        preserve_terms=False,
        preserve_candidates=False,
    )


__all__ = ["RepairDirective", "RepairTarget", "route_repair_diagnostic"]
