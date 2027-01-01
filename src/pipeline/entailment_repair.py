"""
src/pipeline/entailment_repair.py — Structured Layer-3.5 -> Layer-0 repair diagnostics.

Pure structural checks (zero English word lists, zero domain/library hardcodes):
  - `extract_explicit_prompt_literals`: quoted strings (excluding asset paths/URLs) and
    standalone numeric literals appearing explicitly in the prompt.
  - `find_unrepresented_explicit_literals`: quoted prompt literals absent from the
    lowered program text and bound terms.
  - `detect_duplicate_identical_calls`: exact duplicate `(morphism_id, normalized_args)`
    calls targeting identical inputs.
  - `format_entailment_repair_feedback`: concise structured feedback driving Layer-0
    re-decomposition.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


_DOUBLE_QUOTED_RE = re.compile(r'"([^"\n]{1,120})"')
_SINGLE_QUOTED_RE = re.compile(r"(?<![A-Za-z0-9_])'([^'\n]{1,120})'(?![A-Za-z0-9_])")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.\-])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_PATH_LIKE_RE = re.compile(r"^[A-Za-z0-9_.\-/\\]+(?:\.[A-Za-z0-9]{1,8})$")


def _norm_asset_set(external_assets: Iterable[str]) -> Set[str]:
    out: Set[str] = set()
    for a in external_assets:
        s = str(a or "").strip().lower()
        if s:
            out.add(s)
    return out


def extract_explicit_prompt_literals(
    prompt: str,
    *,
    external_assets: Iterable[str] = (),
) -> Dict[str, List[Any]]:
    """
    Extract explicitly quoted string literals (excluding owned asset paths/URLs)
    and explicit standalone numeric tokens from `prompt`.
    """
    text = str(prompt or "")
    assets_low = _norm_asset_set(external_assets)
    quoted_strs: List[str] = []
    seen_s: Set[str] = set()
    for rx in (_DOUBLE_QUOTED_RE, _SINGLE_QUOTED_RE):
        for m in rx.finditer(text):
            val = m.group(1).strip()
            if not val:
                continue
            low = val.lower()
            if low in assets_low or "://" in low:
                continue
            if ("/" in val or "\\" in val) and _PATH_LIKE_RE.match(val):
                continue
            if low not in seen_s:
                seen_s.add(low)
                quoted_strs.append(val)

    nums: List[float] = []
    seen_n: Set[float] = set()
    for m in _NUMBER_TOKEN_RE.finditer(text):
        raw = m.group(1)
        try:
            fv = float(raw)
        except ValueError:
            continue
        if fv not in seen_n:
            seen_n.add(fv)
            nums.append(fv)

    return {"strings": quoted_strs, "numbers": nums}


def _collect_program_values_text(program: Any) -> str:
    parts: List[str] = []
    if program is None:
        return ""
    terms = program.flatten_terms() if hasattr(program, "flatten_terms") else ()
    for t in terms:
        for pv in (getattr(t, "params", None) or {}).values():
            val = getattr(pv, "value", None)
            if val is not None:
                parts.append(str(val))
    for av in (getattr(program, "assets", None) or {}).values():
        val = getattr(av, "value", None)
        if val is not None:
            parts.append(str(val))
    return "\n".join(parts)


def find_unrepresented_explicit_literals(
    prompt: str,
    program: Any,
    lowered_code: str,
    *,
    external_assets: Iterable[str] = (),
) -> List[str]:
    """
    Return explicitly quoted prompt string literals that do not appear anywhere in
    `lowered_code` or the bound `program` parameters/assets.
    Intended purely to trigger bounded Layer-0/Stage-2 repair (never hard-refusal on prose numbers).
    """
    extracted = extract_explicit_prompt_literals(prompt, external_assets=external_assets)
    haystack = (str(lowered_code or "") + "\n" + _collect_program_values_text(program)).lower()
    missing: List[str] = []
    for lit in extracted["strings"]:
        if lit.lower() not in haystack:
            missing.append(lit)
    return missing


def detect_duplicate_identical_calls(lowered_steps: Sequence[Any]) -> List[str]:
    """
    Detect exact duplicate `(morphism_id, normalized_args)` calls across all non-coercion
    `LoweredStep` objects (including auto-inserted prerequisite steps).
    """
    counts: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], List[str]] = {}
    for st in lowered_steps or ():
        if bool(getattr(st, "is_coercion", False)):
            continue
        mid = str(getattr(st, "morphism_id", "") or "").strip()
        if not mid or mid in ("CORE_EXPR", "IDENTITY"):
            continue
        raw_args = getattr(st, "bound_args", None)
        if not isinstance(raw_args, dict):
            raw_args = getattr(st, "param_values", None)
        if not isinstance(raw_args, dict):
            raw_args = getattr(st, "bindings", None)
        if not isinstance(raw_args, dict):
            code_l = " ".join(str(getattr(st, "code", "") or "").strip().split())
            if "=" in code_l:
                rhs = code_l.split("=", 1)[1].strip()
            else:
                rhs = code_l
            sig_args: Tuple[Tuple[str, str], ...] = (("__expr__", rhs),)
        else:
            # Canonicalize non-output argument bindings so alpha-renamed prerequisite handles
            # (`_p_2 = op(x=1)` vs `r2 = op(x=1)`) collide cleanly.
            sig_args = tuple(
                sorted(
                    (str(k), repr(v))
                    for k, v in raw_args.items()
                    if not str(k).startswith("_out")
                )
            )
        key = (mid, sig_args)
        tid = str(getattr(st, "intent_term_id", "") or "").strip() or (
            f"prereq:{mid}" if bool(getattr(st, "is_prerequisite", False)) else mid
        )
        counts.setdefault(key, []).append(tid)

    dups: List[str] = []
    for (mid, _sig), tids in counts.items():
        if len(tids) >= 2:
            dups.append(f"{mid} called {len(tids)} identical times ({', '.join(tids)})")
    return dups


def format_entailment_repair_feedback(
    *,
    entailment_reason: str = "",
    missing_quoted_literals: Sequence[str] = (),
    duplicate_calls: Sequence[str] = (),
    dropped_ir_literals: Sequence[Any] = (),
    candidate_hints: str = "",
) -> str:
    """Format a compact, structured repair instruction for Layer-0 re-decomposition."""
    lines: List[str] = [
        "Re-decompose the user request into a complete, non-redundant sequence of operations."
    ]
    if entailment_reason:
        lines.append(f"- Entailment mismatch: {entailment_reason}")
    if duplicate_calls:
        lines.append("- Remove duplicate identical calls: " + "; ".join(str(x) for x in duplicate_calls))
    if dropped_ir_literals:
        lines.append("- Preserve dropped bound parameters: " + ", ".join(repr(x) for x in dropped_ir_literals))
    if missing_quoted_literals:
        lines.append("- Include missing quoted prompt literals: " + ", ".join(repr(x) for x in missing_quoted_literals))
    if candidate_hints:
        lines.append("Candidate signatures:\n" + candidate_hints)
    return "\n".join(lines)


__all__ = [
    "detect_duplicate_identical_calls",
    "extract_explicit_prompt_literals",
    "find_unrepresented_explicit_literals",
    "format_entailment_repair_feedback",
]
