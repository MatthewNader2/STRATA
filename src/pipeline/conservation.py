"""
src/pipeline/conservation.py — Structured LoweredStep IR conservation checks.

Verifies prompt-grounded external assets and scalar/string literals directly against
structured lowered IR bindings (`LoweredStep.bindings`, `input_assets`, `egress_paths`)
before falling back to identifier-aware code scanning for unbound expression steps.
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Set

try:
    from ..intent_ir import PROMPT_PROVENANCES
except (ImportError, ValueError):
    from intent_ir import PROMPT_PROVENANCES


def _extract_numeric_tokens(text: str) -> List[float]:
    """Identifier-aware numeric literal scanner with dimension-token (e.g. `5x5`) support."""
    nums: List[float] = []
    n_len = len(text)
    ci = 0
    while ci < n_len:
        ch = text[ci]
        prev_is_id = ci > 0 and (text[ci - 1].isalnum() or text[ci - 1] == "_")
        if not prev_is_id and (
            ch.isdigit()
            or (ch in ("-", "+") and ci + 1 < n_len and (text[ci + 1].isdigit() or text[ci + 1] == "."))
            or (ch == "." and ci + 1 < n_len and text[ci + 1].isdigit())
        ):
            cj = ci + 1
            while cj < n_len and (
                text[cj].isdigit()
                or text[cj] == "."
                or text[cj] in ("e", "E")
                or (text[cj] in ("-", "+") and text[cj - 1] in ("e", "E"))
            ):
                cj += 1
            first_tok = text[ci:cj]
            if cj < n_len and text[cj] in ("x", "X", "\u00d7") and cj + 1 < n_len and text[cj + 1].isdigit():
                if not (first_tok in ("0", "+0", "-0") and text[cj] in ("x", "X")):
                    dim_toks: List[str] = [first_tok]
                    ck = cj
                    while (
                        ck < n_len
                        and text[ck] in ("x", "X", "\u00d7")
                        and ck + 1 < n_len
                        and text[ck + 1].isdigit()
                    ):
                        dk = ck + 1
                        while dk < n_len and (text[dk].isdigit() or text[dk] == "."):
                            dk += 1
                        dim_toks.append(text[ck + 1 : dk])
                        ck = dk
                    if ck == n_len or not (text[ck].isalpha() or text[ck] == "_"):
                        parsed_dims: List[float] = []
                        ok_dims = True
                        for dt in dim_toks:
                            try:
                                parsed_dims.append(float(dt))
                            except ValueError:
                                ok_dims = False
                                break
                        if ok_dims:
                            nums.extend(parsed_dims)
                    ci = ck
                    continue
            if cj == n_len or not (text[cj].isalpha() or text[cj] == "_"):
                try:
                    nums.append(float(first_tok))
                except ValueError:
                    pass
            ci = cj
        else:
            ci += 1
    return nums


def find_dropped_assets(lower_res: Any, grounded_paths: Sequence[str]) -> List[str]:
    """
    Return grounded asset paths missing from structured LoweredStep bindings and
    input/egress asset sets (falls back to `lower_res.code` only if no steps exist).
    """
    if not grounded_paths:
        return []
    consumed: Set[str] = {
        str(p).strip() for p in (getattr(lower_res, "input_assets", None) or ()) if str(p).strip()
    } | {
        str(p).strip() for p in (getattr(lower_res, "egress_paths", None) or ()) if str(p).strip()
    }
    steps = list(getattr(lower_res, "steps", None) or ())
    bound_vals: List[str] = []
    for st in steps:
        bindings = getattr(st, "bindings", None) or {}
        if isinstance(bindings, dict):
            for bv in bindings.values():
                if bv is not None:
                    bound_vals.append(str(bv))
    code_txt = str(getattr(lower_res, "code", "") or "")
    dropped: List[str] = []
    for p in grounded_paths:
        p_s = str(p).strip()
        if not p_s:
            continue
        if p_s in consumed:
            continue
        if any(p_s in bv for bv in bound_vals):
            continue
        if (not steps or any(getattr(st, "morphism_id", "") == "CORE_EXPR" for st in steps)) and p_s in code_txt:
            continue
        dropped.append(p_s)
    return dropped


def _parse_unit_numeric_prefix(text: str) -> Optional[float]:
    """Parse a leading finite number followed by an optional short unit suffix (e.g. '20ft', '15 sq.ft.')."""
    s = str(text or "").strip()
    if not s:
        return None
    i = 0
    n = len(s)
    if s[i] in ("+", "-"):
        i += 1
    num_start = i
    seen_dot = False
    while i < n and (s[i].isdigit() or (s[i] == "." and not seen_dot)):
        if s[i] == ".":
            seen_dot = True
        i += 1
    if i == num_start or s[num_start:i] == ".":
        return None
    num_part = s[:i]
    suffix = s[i:].strip()
    if suffix and (len(suffix) > 12 or not all(ch.isalpha() or ch in (".", "/", " ", "^", "-") for ch in suffix)):
        return None
    try:
        fv = float(num_part)
        return fv if math.isfinite(fv) else None
    except ValueError:
        return None


def find_dropped_prompt_literals(program: Any, lower_res: Any) -> List[Any]:
    """
    Verify every prompt-grounded non-asset scalar/string parameter value survives
    lowering by checking structured `LoweredStep.bindings` first and falling back
    to identifier-aware code scanning only for expression/unstructured steps.
    """
    if program is None or not hasattr(program, "flatten_terms"):
        return []
    steps = list(getattr(lower_res, "steps", None) or ())
    bound_vals: List[str] = []
    bound_nums: List[float] = []
    has_unstructured = not steps
    for st in steps:
        mid = str(getattr(st, "morphism_id", "") or "")
        bindings = getattr(st, "bindings", None) or {}
        if mid == "CORE_EXPR" or not isinstance(bindings, dict) or not bindings:
            has_unstructured = True
        if isinstance(bindings, dict):
            for bv in bindings.values():
                if bv is None:
                    continue
                bv_s = str(bv)
                bound_vals.append(bv_s)
                bound_nums.extend(_extract_numeric_tokens(bv_s))

    code_txt = str(getattr(lower_res, "code", "") or "")
    code_nums: List[float] = _extract_numeric_tokens(code_txt) if has_unstructured else []

    dropped: List[Any] = []
    for pt_term in program.flatten_terms():
        for _pk, pa in (getattr(pt_term, "params", None) or {}).items():
            if (
                pa is None
                or pa.value is None
                or isinstance(pa.value, bool)
                or pa.value_class == "external_asset"
                or pa.provenance not in PROMPT_PROVENANCES
            ):
                continue
            pv = pa.value
            found = False
            if isinstance(pv, (int, float)) and not isinstance(pv, bool):
                fv = float(pv)
                if any(math.isclose(nc, fv, rel_tol=1e-6, abs_tol=1e-6) for nc in bound_nums):
                    found = True
                elif has_unstructured and any(math.isclose(nc, fv, rel_tol=1e-6, abs_tol=1e-6) for nc in code_nums):
                    found = True
            elif isinstance(pv, str):
                sv = pv.strip()
                if not sv:
                    found = True
                else:
                    sv_l = sv.lower()
                    if any(sv in bv or repr(sv) in bv or sv_l in bv.lower() for bv in bound_vals):
                        found = True
                    elif has_unstructured and (sv in code_txt or repr(sv) in code_txt or sv_l in code_txt.lower()):
                        found = True
                    else:
                        fv_u = _parse_unit_numeric_prefix(sv)
                        if fv_u is not None:
                            if any(math.isclose(nc, fv_u, rel_tol=1e-6, abs_tol=1e-6) for nc in bound_nums):
                                found = True
                            elif has_unstructured and any(math.isclose(nc, fv_u, rel_tol=1e-6, abs_tol=1e-6) for nc in code_nums):
                                found = True
            else:
                found = True
            if not found and pv not in dropped:
                dropped.append(pv)
    return dropped


def _extract_prompt_numbers_with_percent(prompt: str) -> List[float]:
    """
    Extract numeric tokens from `prompt`, recording both raw value and percentage-scaled
    equivalent (`v / 100.0`) when immediately followed by `%`.
    """
    text = str(prompt or "")
    out: List[float] = _extract_numeric_tokens(text)
    n_len = len(text)
    ci = 0
    while ci < n_len:
        ch = text[ci]
        prev_is_id = ci > 0 and (text[ci - 1].isalnum() or text[ci - 1] == "_")
        if not prev_is_id and (ch.isdigit() or (ch == "." and ci + 1 < n_len and text[ci + 1].isdigit())):
            cj = ci + 1
            while cj < n_len and (text[cj].isdigit() or text[cj] == "."):
                cj += 1
            if cj < n_len and text[cj] == "%":
                try:
                    fv = float(text[ci:cj])
                    if math.isfinite(fv):
                        out.append(fv / 100.0)
                except ValueError:
                    pass
            ci = cj
        else:
            ci += 1
    return out


def _prompt_value_multiplicity(prompt_nums: Sequence[float], val: float) -> int:
    """Count occurrences of `val` in `prompt_nums` within floating-point tolerance."""
    return sum(1 for pn in prompt_nums if math.isclose(pn, val, rel_tol=1e-6, abs_tol=1e-6))


def find_double_consumed_prompt_numbers(
    prompt: str,
    program: Any,
    *,
    morphisms_by_term: Optional[dict] = None,
) -> List[tuple]:
    """
    Affine Prompt-Literal Conservation check: flag any required numeric parameter value
    (excluding booleans, 0, and 1) bound to >= 2 distinct required numeric slots of the
    same step when the prompt supplies that value at strictly lower multiplicity (e.g.
    binding a single '25%' token simultaneously to both `price=0.25` and `discount_rate=0.25`).
    """
    if program is None or not hasattr(program, "flatten_terms"):
        return []
    prompt_nums = _extract_prompt_numbers_with_percent(prompt)
    if not prompt_nums:
        return []
    violations: List[tuple] = []
    for t in program.flatten_terms():
        params = getattr(t, "params", None) or {}
        if not isinstance(params, dict) or len(params) < 2:
            continue
        m_obj = (morphisms_by_term or {}).get(getattr(t, "id", "")) if morphisms_by_term else None
        dom = getattr(m_obj, "domain", None) if m_obj is not None else None
        val_to_slots: List[tuple] = []
        for pk, pa in params.items():
            if pa is None or pa.value is None or isinstance(pa.value, bool):
                continue
            if getattr(pa, "provenance", None) not in PROMPT_PROVENANCES:
                continue
            if not isinstance(pa.value, (int, float)):
                continue
            fv = float(pa.value)
            if not math.isfinite(fv) or math.isclose(fv, 0.0, abs_tol=1e-9) or math.isclose(fv, 1.0, abs_tol=1e-9):
                continue
            if isinstance(dom, dict):
                if pk not in dom:
                    continue
                slot = dom[pk]
                req = bool(slot.get("required", True) if isinstance(slot, dict) else getattr(slot, "required", True))
                dflt = slot.get("default_value", None) if isinstance(slot, dict) else getattr(slot, "default_value", None)
                if not req or dflt is not None:
                    continue
            matched_idx = None
            for idx, (existing_v, _slist) in enumerate(val_to_slots):
                if math.isclose(existing_v, fv, rel_tol=1e-6, abs_tol=1e-6):
                    matched_idx = idx
                    break
            if matched_idx is None:
                val_to_slots.append((fv, [str(pk)]))
            else:
                val_to_slots[matched_idx][1].append(str(pk))
        for fv, slots in val_to_slots:
            if len(slots) >= 2:
                mult = _prompt_value_multiplicity(prompt_nums, fv)
                if mult == 1:
                    violations.append((fv, sorted(slots)))
    return violations


def _alnum_tokens(text: str) -> Set[str]:
    toks: Set[str] = set()
    cur: List[str] = []
    for ch in str(text or "").lower():
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            if cur:
                toks.add("".join(cur))
                cur = []
    if cur:
        toks.add("".join(cur))
    return toks


def find_interrogative_prompt_echo_params(
    prompt: str,
    program: Any,
    *,
    morphisms_by_term: Optional[dict] = None,
) -> List[tuple]:
    """
    Reject hallucinated parameter-stuffing where an entire interrogative prompt
    (ending in `?`, >= 4 tokens) is echoed verbatim (>= 70% token coverage) into a
    structured string parameter slot (unless the slot declares `accepts_freeform_query=true`).
    """
    p_s = str(prompt or "").strip()
    if not p_s.endswith("?"):
        return []
    p_toks = _alnum_tokens(p_s)
    if len(p_toks) < 4:
        return []
    if program is None or not hasattr(program, "flatten_terms"):
        return []
    violations: List[tuple] = []
    for t in program.flatten_terms():
        params = getattr(t, "params", None) or {}
        if not isinstance(params, dict):
            continue
        m_obj = (morphisms_by_term or {}).get(getattr(t, "id", "")) if morphisms_by_term else None
        dom = getattr(m_obj, "domain", None) if m_obj is not None else None
        for pk, pa in params.items():
            if pa is None or not isinstance(pa.value, str):
                continue
            if getattr(pa, "value_class", None) == "external_asset":
                continue
            if isinstance(dom, dict) and pk in dom:
                slot = dom[pk]
                freeform = bool(
                    slot.get("accepts_freeform_query", False)
                    if isinstance(slot, dict)
                    else getattr(slot, "accepts_freeform_query", False)
                )
                if freeform:
                    continue
            sv = pa.value.strip()
            if not sv or len(sv) < 12:
                continue
            s_toks = _alnum_tokens(sv)
            if not s_toks:
                continue
            overlap = len(s_toks & p_toks) / float(len(p_toks))
            if sv == p_s or overlap >= 0.70:
                violations.append((str(pk), sv))
    return violations


def find_declared_format_violations(
    program: Any,
    *,
    morphisms_by_term: Optional[dict] = None,
) -> List[tuple]:
    """
    Declarative Parameter-Format Refinement Validator: inspects each bound string
    parameter's own slot `description` for explicit structural date/time format masks
    (`yyyy-mm-dd`, `mm-dd-yyyy`, `dd-mm-yyyy`, `yyyy/mm/dd`, `hh:mm`, `hh:mm:ss`,
    `iso-8601` / `iso 8601`) and rejects non-conforming literals (e.g. deictic words
    containing zero digits like `'now'` or `'today'`).
    """
    import re as _re

    _FORMAT_PATTERNS = (
        ("yyyy-mm-dd", _re.compile(r"^\d{4}-\d{2}-\d{2}$")),
        ("mm-dd-yyyy", _re.compile(r"^\d{2}-\d{2}-\d{4}$")),
        ("dd-mm-yyyy", _re.compile(r"^\d{2}-\d{2}-\d{4}$")),
        ("yyyy/mm/dd", _re.compile(r"^\d{4}/\d{2}/\d{2}$")),
        ("hh:mm:ss", _re.compile(r"^\d{1,2}:\d{2}:\d{2}$")),
        ("hh:mm", _re.compile(r"^\d{1,2}:\d{2}$")),
        ("iso-8601", _re.compile(r"^\d{4}-\d{2}-\d{2}")),
        ("iso 8601", _re.compile(r"^\d{4}-\d{2}-\d{2}")),
    )
    if program is None or not hasattr(program, "flatten_terms") or not morphisms_by_term:
        return []
    violations: List[tuple] = []
    for t in program.flatten_terms():
        m_obj = morphisms_by_term.get(getattr(t, "id", ""))
        dom = getattr(m_obj, "domain", None) if m_obj is not None else None
        if not isinstance(dom, dict):
            continue
        params = getattr(t, "params", None) or {}
        for pk, pa in params.items():
            if pa is None or not isinstance(pa.value, str):
                continue
            slot = dom.get(pk)
            if slot is None:
                continue
            desc = str(slot.get("description", "") if isinstance(slot, dict) else getattr(slot, "description", "") or "").lower()
            if not desc:
                continue
            sv = pa.value.strip()
            if not sv:
                continue
            for fmt_tok, rx in _FORMAT_PATTERNS:
                if fmt_tok in desc:
                    if not rx.match(sv):
                        violations.append((str(pk), sv, fmt_tok))
                    break
    return violations


__all__ = [
    "find_declared_format_violations",
    "find_double_consumed_prompt_numbers",
    "find_dropped_assets",
    "find_dropped_prompt_literals",
    "find_interrogative_prompt_echo_params",
]
