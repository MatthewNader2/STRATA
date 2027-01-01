"""
src/pipeline/hybrid_holes.py — Hybrid J1-with-J2-Holes scaffold builder.

When Judgment 1 partially succeeds (verified API derivations or high-confidence in-universe
operations) and escalates to Judgment 2 for algorithmic glue or missing morphisms, this
module preserves J1's verified anchor steps as an explicit typed scaffold instead of
discarding the SMC derivation and restarting J2 from scratch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from ..schema import get_attr
except (ImportError, ValueError):
    from schema import get_attr


@dataclass(frozen=True)
class HybridScaffold:
    """Compact verified J1 anchor scaffold passed into Judgment 2 elaboration."""

    prompt_suffix: str
    anchor_morphism_ids: Tuple[str, ...] = ()
    anchor_code_lines: Tuple[str, ...] = ()
    hole_vars: Tuple[str, ...] = ()


def build_hybrid_j1_j2_scaffold(
    *,
    program: Any = None,
    cands_by_term: Optional[Dict[str, Sequence[Any]]] = None,
    chosen_derivation: Any = None,
    lowered_steps: Sequence[Any] = (),
    ood_term_ids: Sequence[str] = (),
    max_anchors: int = 8,
) -> Optional[HybridScaffold]:
    """
    Build a concise verified J1 anchor scaffold for hybrid J1->J2 escalation.
    Returns `None` when no verified J1 anchors exist.
    """
    ood_set = {str(t).strip() for t in (ood_term_ids or ()) if str(t).strip()}
    anchor_mids: List[str] = []
    anchor_lines: List[str] = []
    hole_vars: List[str] = []

    if lowered_steps:
        for ls in lowered_steps:
            if len(anchor_mids) >= max_anchors:
                break
            mid = str(getattr(ls, "morphism_id", "") or "").strip()
            code_l = " ".join(str(getattr(ls, "code", "") or "").strip().splitlines())
            if not mid or mid == "CORE_EXPR" or not code_l:
                continue
            if mid not in anchor_mids:
                anchor_mids.append(mid)
            anchor_lines.append(code_l[:180])
    elif chosen_derivation is not None:
        for st in (getattr(chosen_derivation, "steps", None) or ()):
            if len(anchor_mids) >= max_anchors:
                break
            if getattr(st, "is_coercion", False):
                continue
            mid = str(getattr(st, "morphism_id", "") or "").strip()
            morph = getattr(st, "morphism", None)
            tmpl = str(get_attr(morph, "code_template", None) or "").strip() if morph is not None else ""
            if mid and mid not in anchor_mids:
                anchor_mids.append(mid)
            if tmpl:
                anchor_lines.append(" ".join(tmpl.splitlines())[:180])

    if not anchor_mids and program is not None and cands_by_term:
        for term in (program.flatten_terms() if hasattr(program, "flatten_terms") else ()):
            if len(anchor_mids) >= max_anchors:
                break
            tid = str(getattr(term, "id", "") or "").strip()
            if not tid or tid in ood_set:
                if tid in ood_set:
                    hole_vars.append(tid)
                continue
            cands = list(cands_by_term.get(tid) or ())
            if not cands:
                hole_vars.append(tid)
                continue
            top_c = cands[0]
            mid = str(getattr(top_c, "morphism_id", "") or "").strip()
            morph = getattr(top_c, "morphism", None)
            tmpl = str(get_attr(morph, "code_template", None) or "").strip() if morph is not None else ""
            if mid and mid not in anchor_mids:
                anchor_mids.append(mid)
            if tmpl:
                anchor_lines.append(f"{tid}: " + " ".join(tmpl.splitlines())[:160])

    if not anchor_mids:
        return None

    parts = [
        "[Verified J1 Anchor Scaffold — reuse these verified API forms and fill only missing glue/holes]",
        *[f"- {ln}" for ln in anchor_lines[:max_anchors]],
    ]
    if hole_vars:
        parts.append(f"Unresolved subgoal hole(s) requiring algorithmic glue: {', '.join(hole_vars[:6])}")

    return HybridScaffold(
        prompt_suffix="\n".join(parts),
        anchor_morphism_ids=tuple(anchor_mids),
        anchor_code_lines=tuple(anchor_lines[:max_anchors]),
        hole_vars=tuple(hole_vars[:6]),
    )


@dataclass(frozen=True)
class TypedHoleSpec:
    """Explicit typed hole `STRATA_HOLE(hole_id)` inside a certified J1 outer skeleton."""

    hole_id: str
    target_var: str = ""
    expected_carrier: str = "any"
    local_env: Tuple[Tuple[str, str], ...] = ()
    allowed_effects: Tuple[str, ...] = ()
    description: str = ""


def splice_filled_holes(
    skeleton_code: str,
    filled_by_id: Dict[str, str],
    *,
    driver: Any = None,
) -> Tuple[bool, str, List[str]]:
    """
    Splice validated hole implementations into a certified J1 outer skeleton containing
    `STRATA_HOLE(<hole_id>)` markers (balanced-paren safe, zero regex brittleness).
    Returns `(ok, spliced_code, errors)`.
    """
    src = str(skeleton_code or "")
    marker = "STRATA_HOLE("
    out: List[str] = []
    errors: List[str] = []
    pos = 0
    n = len(src)
    while pos < n:
        idx = src.find(marker, pos)
        if idx == -1:
            out.append(src[pos:])
            break
        out.append(src[pos:idx])
        depth = 0
        j = idx + len(marker) - 1
        end = -1
        while j < n:
            ch = src[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = j
                    break
            j += 1
        if end == -1:
            errors.append(f"Unclosed STRATA_HOLE marker near offset {idx}")
            out.append(src[idx:])
            break
        inner = src[idx + len(marker) : end].strip()
        hole_id = inner.split(":", 1)[0].split(",", 1)[0].strip().strip("'\"")
        replacement = filled_by_id.get(hole_id)
        if replacement is None or not str(replacement).strip():
            errors.append(f"Missing fill for typed hole '{hole_id}'")
            out.append(src[idx : end + 1])
        else:
            out.append(str(replacement).strip())
        pos = end + 1

    spliced = "".join(out)
    if not errors and driver is not None and hasattr(driver, "check_syntax"):
        ok_syn, syn_err = driver.check_syntax(spliced)
        if not ok_syn:
            errors.append(f"Spliced skeleton syntax error: {syn_err}")
    return (len(errors) == 0), spliced, errors


def build_hole_repair_prompt(
    prompt: str,
    skeleton_src: str,
    hole_id: str,
    *,
    prev_fill: str = "",
    diagnostic: str = "",
    local_env: Sequence[Tuple[str, str]] = (),
    fence: str = "```",
    lang_name: str = "target",
) -> Tuple[str, str]:
    """
    Build a targeted `(system_msg, user_msg)` pair to repair ONLY a single typed hole
    `STRATA_HOLE(hole_id)` while preserving the certified outer J1 skeleton intact.
    """
    sys_msg = (
        f"Repair ONLY the code replacing `STRATA_HOLE({hole_id})` in {lang_name}. "
        f"Do NOT modify or repeat the surrounding skeleton lines. "
        f"Emit ONLY one {fence} ... ``` block."
    )
    parts = [
        f"Goal: {str(prompt or '').strip()}",
        f"Skeleton:\n{fence}\n{str(skeleton_src or '').strip()}\n```",
    ]
    if local_env:
        env_txt = ", ".join(f"{k}: {v}" for k, v in local_env)
        parts.append(f"In-scope bindings: {env_txt}")
    if prev_fill and str(prev_fill).strip():
        parts.append(f"Previous fill for `{hole_id}`:\n{fence}\n{str(prev_fill).strip()}\n```")
    if diagnostic and str(diagnostic).strip():
        parts.append(f"Verification diagnostic to fix:\n{str(diagnostic).strip()[:900]}")
    parts.append(f"Emit the corrected replacement ONLY for `{hole_id}`:")
    return sys_msg, "\n\n".join(parts)


__all__ = [
    "HybridScaffold",
    "TypedHoleSpec",
    "build_hole_repair_prompt",
    "build_hybrid_j1_j2_scaffold",
    "splice_filled_holes",
]
